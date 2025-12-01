import os

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange, repeat

from main.backend import altcorr, lietorch
from main.backend import projective_ops as pops
from main.backend.ba import BA
from main.backend.lietorch import SE3
from main.leap.leap_kernel import LeapKernel
from main.slam_visualizer import LEAPVisualizer


def flatmeshgrid(*args, **kwargs):
    # 这个代码的作用是：根据传入的张量形状信息，调用 torch.meshgrid 生成多维坐标网格（例如 x,y 坐标张量）。
    grid = torch.meshgrid(*args, **kwargs)
    return (x.reshape(-1) for x in grid)


def coords_grid_with_index(d, **kwargs):
    """coordinate grid with frame index"""
    b, n, h, w = d.shape
    i = torch.ones_like(d)
    x = torch.arange(0, w, dtype=torch.float, **kwargs)
    y = torch.arange(0, h, dtype=torch.float, **kwargs)

    y, x = torch.stack(torch.meshgrid(y, x, indexing="ij"))
    y = y.view(1, 1, h, w).repeat(b, n, 1, 1)
    x = x.view(1, 1, h, w).repeat(b, n, 1, 1)

    coords = torch.stack([x, y, d], dim=2)
    index = torch.arange(0, n, dtype=torch.float, **kwargs)
    index = index.view(1, n, 1, 1, 1).repeat(b, 1, 1, h, w)

    return coords, index


class LEAPVO:
    def __init__(self, cfg, ht=480, wd=640):

        self.cfg = cfg
        self.load_weights()#非常重要！在这里加载的模型！！！！！！！！！！！！11
        self.ht = ht
        self.wd = wd
        # self.P 表示 patch（块）的边长（patch_size），即每个跟踪单元覆盖的正方形区域的像素宽度。
        # 在点跟踪模式下设为1，表示每个patch仅为1x1像素，相当于点 (而非小区域) 跟踪；
        # 如果做小块跟踪或patch-based特征跟踪，则P通常>1，比如P=5时，每个patch为5x5像素，
        # 用于描述更丰富的区域信息，提高跟踪的鲁棒性（尤其在纹理较少、噪声干扰较大时）。
        # self.P 主要影响patch的采样、拼接（patchify）和后续BA/几何优化的粒度与特征表达力度。
        self.P = 1
        # S 表示滑动窗口的帧数范围，即每次考虑多少帧进行局部优化或跟踪。单位是帧数。
        # 它决定了轨迹估计和特征跟踪的时域关联长度，影响局部 BA、关联点跟踪、和目标预测时短时动态建模的能力。
        # 一般说来，S 越大，受过去信息的影响越长，鲁棒性可能更好，但计算与内存消耗也会明显增大。
        #默认值是8
        self.S = cfg.model.S
        self.is_initialized = False
        self.enable_timing = False
        self.pred_back = cfg.pred_back if "pred_back" in cfg else None#默认是none

        self.n = 0  # number of frames
        self.m = 0  # number of patches
        self.M = self.cfg.slam.PATCHES_PER_FRAME#默认值是100
        # self.N 代表用于缓存历史关键帧（或图像帧、相关状态信息等）的buffer的最大长度。
        # 在LEAPVO系统中，为了平衡实时性与全局优化能力，轨迹估计及patch地图通常只在一个滑动窗口或有限帧历史内进行，
        # 因此不会保存全部过去所有帧的数据——而是使用一个容量为self.N的环形队列/缓存（例如self.N=200），
        # 仅保留最近N帧的：图像帧、位姿、patch信息、内参、有效性掩码等。这样即便视频帧数很大，也能控制内存占用。
        # 当新帧到来时最旧的帧会被覆盖，从而始终只维护一个自洽的本地地图和轨迹滑窗，便于局部BA、回环检测等增量视觉里程计算法实现。
        # 默认值是1024
        self.N = self.cfg.slam.BUFFER_SIZE

        # dummy image for visualization
        self.tlist = []
        self.counter = 0

        #申请一个在cpu里面的图像
        self.image_ = torch.zeros(self.ht, self.wd, 3, dtype=torch.uint8, device="cpu")
        #torch.long表示int64数据结构
        self.tstamps_ = torch.zeros(self.N, dtype=torch.long, device="cuda")

        self.poses_ = torch.zeros(self.N, 7, dtype=torch.float, device="cuda")
        # initialize poses to identity matrix
        self.poses_[:, 6] = 1.0

        #存储每张图像上每个patch的信息
        self.patches_ = torch.zeros(
            self.N, self.M, 3, self.P, self.P, dtype=torch.float, device="cuda"
        )
        #存储每张图像的内参
        self.intrinsics_ = torch.zeros(self.N, 4, dtype=torch.float, device="cuda")
        #存储每张图像每个patch的属性信息
        self.patches_valid_ = torch.zeros(
            self.N, self.M, dtype=torch.float, device="cuda"
        )
        #存储每帧每个patch里面的
        # points_用于在整个缓存窗口内，保存每一帧每个patch（像素块/追踪点）通过三角测量/反投影等方式重建的当前三维坐标点（全集/稠密点云）。
        self.points_ = torch.zeros(self.N * self.M, 3, dtype=torch.float, device="cuda")
        self.colors_ = torch.zeros(self.N, self.M, 3, dtype=torch.uint8, device="cuda")
        #存储每个patch的索引信息
        self.index_ = torch.zeros(self.N, self.M, dtype=torch.long, device="cuda")
        #存储缓存队列中每帧的索引
        self.index_map_ = torch.zeros(self.N, dtype=torch.long, device="cuda")

        # 该语句的作用是在GPU（device="cuda"）上初始化一个空的长整型（int64，即torch.long）一维张量self.ii。
        self.ii = torch.as_tensor([], dtype=torch.long, device="cuda")
        self.jj = torch.as_tensor([], dtype=torch.long, device="cuda")
        self.kk = torch.as_tensor([], dtype=torch.long, device="cuda")
        # 这句代码用于在cuda设备上初始化一个大小为[1, 0, 2]的二维targets张量，用于后续存储每个patch的目标2D点坐标
        # 生成的target的数据类型是torch.float32（float），除非手动指定dtype
        self.targets = torch.zeros(1, 0, 2, dtype=torch.float, device="cuda")
        self.weights = torch.zeros(1, 0, 2, device="cuda")

        self.local_window = []

        # store relative poses for removed frames
        self.delta = {}

        self.viewer = None

        # cache
        self.cache_window = []
        self.invalid_frames = []

        self.S_model = cfg.model.S
        # S_slam 是 sliding window BA 优化时用于决定局部窗口帧数的参数，表示每次滑动窗口时，参与位姿和patch联合优化的最近帧数量（即局部图优化窗口的长度）。
        # 比如 S_slam=12，说明每轮BA实时优化时仅对最新的12帧进行结构与位姿联合bundle adjustment，兼顾效率和全局一致性。
        self.S_slam = cfg.slam.S_slam
        self.S = cfg.slam.S_slam
        # kf_stride 代表“关键帧（keyframe）之间的步长”，用于控制在整个滑动窗口/帧序列中以多大间隔选取关键帧。例如，kf_stride=2 表示每隔1帧才作为关键帧插入一次。
        self.kf_stride = cfg.slam.kf_stride
        # interp_shape用于指定图像在输入模型前需要插值（缩放）到的空间分辨率，常作为神经网络前处理的输入标准尺寸。
        # 在本项目中，所有输入到网络的视频帧都会被resize到该尺度（默认为384x512），以保证模型输入的一致性和推理速度。
        # 例如在后续的self._compute_sparse_tracks中，会将原始图像批量resize到interp_shape后再送入跟踪模型。
        self.interp_shape = (384, 512)

        # f"" 代表 Python 中的格式化字符串（f-string），它允许在字符串字面量内直接引用变量或者表达式进行拼接。
        # 大括号 {} 内可以填入变量名或表达式，在字符串被解析时会自动将变量或表达式的值格式化插入进字符串中。
        # 例如，f"{a}/{b}" 会生成一个字符串，其中 a 和 b 的当前值会被嵌入到该字符串对应的位置。
        # 下面这行代码用 f-string 拼接出最终的保存目录 save_dir 路径。
        save_dir = f"{cfg.data.savedir}/{cfg.data.name}"

        #默认值是true
        self.use_forward = cfg.slam.use_forward if "use_forward" in cfg.slam else True
        #默认值是true
        self.use_backward = (
            cfg.slam.use_backward if "use_backward" in cfg.slam else True
        )

        self.visualizer = LEAPVisualizer(cfg, save_dir=save_dir)

    @property
    def poses(self):
        #poses_是tensor
        # 该属性通过view操作将原始的self.poses_张量重塑为形状为(1, N, 7)的张量，
        # 其中N代表轨迹中的位姿帧数，7表示每个位姿的参数（3维平移+4维四元数），便于后续批量处理和下游任务调用。

        # 这里view并不是深拷贝（deep copy），它只是对原始tensor的内存重新解释shape，不重新分配数据内存，所以是浅拷贝（浅视图）。
        # 修改view之后的tensor的值会影响原tensor（除非触发具体的copy操作），适合仅仅需要不同shape但共用存储的场景
        return self.poses_.view(1, self.N, 7)

    @property
    def patches(self):
        return self.patches_.view(1, self.N * self.M, 3, self.P, self.P)

    @property
    def intrinsics(self):
        return self.intrinsics_.view(1, self.N, 4)

    @property
    def ix(self):
        return self.index_.view(-1)

    def init_motion(self):
        if self.n > 1:
            if self.cfg.slam.MOTION_MODEL == "DAMPED_LINEAR":#默认进入这个条件！！
                P1 = SE3(self.poses_[self.n - 1])
                P2 = SE3(self.poses_[self.n - 2])

                xi = self.cfg.slam.MOTION_DAMPING * (P1 * P2.inv()).log()#使用匀速模型
                tvec_qvec = (SE3.exp(xi) * P1).data
                self.poses_[self.n] = tvec_qvec
            else:
                tvec_qvec = self.poses[self.n - 1]
                self.poses_[self.n] = tvec_qvec

    def append_factors(self, ii, jj):
        """Add edges to factor graph

        Args:
            ii (_type_): patch idx
            jj (_type_): frame idx
        """
        # project patch k from i to j
        # ii: patch索引（索引到当前patch序列中具体的patch）
        # jj: 对应的帧索引（它表示观测该patch的目标帧编号）
        # kk: 这里用于存储patch在全局patch序列中的索引，也就是"观测向量"中的patch id
        #jj维度 = [100,] kk=[100,] ii=[100,]
        self.jj = torch.cat([self.jj, jj])  # jj 表示目标帧的索引，将新因子的目标帧加入 jj（观测到patch的那些帧的索引）
        self.kk = torch.cat([self.kk, ii])  # kk 表示新插入patch的“全局patch序列”下标（当前patch集合的全局编号），追加观测patch的全局索引
        self.ii = torch.cat([self.ii, self.ix[ii]])  # ii 是观测起点帧（patch原始采集帧），这里用self.ix查询当前patch采集帧在全局轨迹里的索引并加入 ii

    def remove_factors(self, m):
        self.ii = self.ii[~m]
        self.jj = self.jj[~m]
        self.kk = self.kk[~m]
        self.targets = self.targets[:, ~m]
        self.weights = self.weights[:, ~m]

    def __image_gradient_2(self, images):
        # 首先，对输入的图像进行边界填充（padding），以防止后续卷积操作越界。
        # F.pad函数的参数(1, 1, 1, 1)表示在左、右、上、下四个方向各填充1个像素，填充值为0（"constant", 0）。
        #torch.nn.functional = F
        images_pad = F.pad(images, (1, 1, 1, 1), "constant", 0)

        # 将输入的彩色图像转换为灰度图像，这里用的是直接对通道求和的方式（dim=2，通常是RGB 3通道），这不是标准化的灰度变换，但足以用来提取强度边缘
        gray = images_pad.sum(dim=2)

        # 计算水平方向的差分（即图像x方向的梯度）
        # gray[..., :-1, 1:] 取当前像素右边的像素值，gray[..., :-1, :-1] 取当前像素值，两者相减得水平方向梯度
        dx = gray[..., :-1, 1:] - gray[..., :-1, :-1]

        # 计算垂直方向的差分（即图像y方向的梯度）
        # gray[..., 1:, :-1] 取当前像素正下方像素值，gray[..., :-1, :-1] 取当前像素值，两者相减得垂直方向梯度
        dy = gray[..., 1:, :-1] - gray[..., :-1, :-1]

        # 计算梯度幅值：g = sqrt(dx^2 + dy^2)
        # 用欧氏距离求出每个像素的梯度强度
        g = torch.sqrt(dx**2 + dy**2)

        # 对梯度幅值进行4x4的平均池化（降采样），使得梯度图分辨率降低，有利于后续全局性特征抽取与稳定性提升
        g = F.avg_pool2d(g, 4, 4)

        # 返回最终的平均池化后的梯度幅值图
        return g

    def get_pose(self, t):
        if t in self.traj:
            return SE3(self.traj[t])

        t0, dP = self.delta[t]
        return dP * self.get_pose(t0)

    #注意这里输入的image已经是在torch的gpu里面的了
    def generate_patches(self, image):
        B = 1

        if self.cfg.slam.PATCH_GEN == "random":
            x = torch.randint(1, self.wd - 1, size=[1, self.M], device="cuda")
            y = torch.randint(1, self.ht - 1, size=[1, self.M], device="cuda")
            coords = torch.stack([x, y], dim=-1).float()

        elif "grid_grad" in self.cfg.slam.PATCH_GEN:#默认进入这个条件
            rel_margin = 0.15
            num_expand = 8

            grid_size = int(self.cfg.slam.PATCH_GEN.split("_")[-1])#grid size = 10
            num_grid = grid_size * grid_size#一张图像一共有多少个grid
            grid_M = self.M // num_grid#每个grid需要提取多少个patch，默认值是1
            H_grid, W_grid = self.ht // grid_size, self.wd // grid_size#横向和纵向上grid的个数
            # 返回的是梯度图像，但是梯度图像是被1/4降采样之后的图像[432, 1024]->[108, 256]
            g = self.__image_gradient_2(self.local_window[-1][None, None, ...])#输出的

            # 这段代码的作用是为每个网格单元随机生成一组二维归一化坐标，坐标分布在网格内部、距离边缘有一定间隔（由rel_margin控制），即在每个小网格区域随机采样点，用于后续根据梯度幅值选择特征点
            #x = [100, 8]
            x = (
                # num_expand 的作用：它表示每个网格（grid cell）会额外采样 num_expand 倍的候选点（与最终所需 grid_M 数量相比），
                # 这样之后可以从这些候选当中基于梯度响应挑选出最优的 grid_M 个点，增强 patch 分布的均匀性和显著性，提高鲁棒性。
                torch.rand((num_grid, num_expand * grid_M), device="cuda")
                * (1 - 2 * rel_margin)
                + rel_margin
            )
            # y = [100, 8]
            y = (
                torch.rand((num_grid, num_expand * grid_M), device="cuda")
                * (1 - 2 * rel_margin)
                + rel_margin
            )
            # map to coordinate
            #offset = [100,2]
            # 这个代码的作用是：生成长度为grid_size的均匀间隔序列，用于后续构建每个网格单元的x/y偏移量，实现patch初步排布分布在整个图像网格区域上
            offset = torch.linspace(0, grid_size - 1, grid_size)
            offset_y, offset_x = torch.meshgrid(offset, offset)
            offset = torch.stack([offset_x, offset_y], dim=-1).to("cuda")
            offset = offset.view(-1, 2)
            offset[..., 0] = offset[..., 0] * W_grid
            offset[..., 1] = offset[..., 1] * H_grid

            x_global = x.view(1, num_grid, -1) * W_grid + offset[..., 0].view(1, -1, 1)#这里使用了x矩阵！！！！！！
            y_global = y.view(1, num_grid, -1) * H_grid + offset[..., 1].view(1, -1, 1)

            coords = torch.stack([x_global, y_global], dim=-1).float()  ## [1, N, 2]
            coords = rearrange(coords, "b g n c -> b (g n) c")
            coords = torch.round(coords).unsqueeze(1)
            coords_norm = coords
            coords_norm[..., 0] = coords_norm[..., 0] / (self.wd - 1) * 2.0 - 1.0
            coords_norm[..., 1] = coords_norm[..., 0] / (self.ht - 1) * 2.0 - 1.0

            # 这一步的作用是：对于每个候选patch位置coords_norm，从图像g中用双线性插值采样其梯度幅值，
            # 实现“基于网格的关键点候选区域，在梯度能量图上提取候选点相关响应”的功能。
            # 这样后续就可以根据响应（如梯度强度）选取每个小格子内最显著的patch点，提高patch分布的均匀性和可区分性。
            gg = F.grid_sample(g, coords_norm, mode="bilinear", align_corners=True)
            gg = gg[:, 0, 0]
            gg = rearrange(gg, "b (ng n) -> b ng n", ng=num_grid)#这个不是pytorch的接口，是einops开源库的接口
            ix = torch.argsort(gg, dim=-1)
            x_global = torch.gather(x_global, 2, ix[:, :, -grid_M:])
            y_global = torch.gather(y_global, 2, ix[:, :, -grid_M:])
            coords = torch.concat([x_global, y_global], dim=-1).float()

        disps = torch.ones(B, 1, self.ht, self.wd, device="cuda")

        # 首先根据全场景的1通道“虚拟视差图disps”的shape创建稠密坐标网格grid（用于patch采样/构造），
        # 再调用altcorr.patchify从grid的指定二维坐标（coords）处采集出每个patch的小块（获得每个patch的像素块坐标信息），
        # 同时还从原始image中在同样坐标下采样patch的颜色（clr）。
        # 采样出的patch以[B, N, 3, p, p]形式返回，其中B为batch，N为patch数，3为x/y/d通道，p为patch边长，实现了按照候选patch中心采集小区域像素块和对应颜色，供后续patch跟踪和匹配。
        grid, _ = coords_grid_with_index(disps, device=self.poses_.device)
        #非常重要的函数！使用的是c++代码实现的
        # 返回的patches有三个通道xyd，其中x表示patch在原图中的横坐标，y表示纵坐标，d通常代表patch的深度（disparity）或距离信息
        patches = altcorr.patchify(grid[0], coords, self.P // 2).view(
            B, -1, 3, self.P, self.P
        )  # B, N, 3, p, p
        #
        clr = altcorr.patchify(image.unsqueeze(0).float(), (coords + 0.5), 0).view(
            B, -1, 3
        )

        return patches, clr

    def map_point_filtering(self):
        coords = self.reproject()[..., self.P // 2, self.P // 2]
        ate = torch.norm(coords - self.targets, dim=-1)
        reproj_mask = ate < self.cfg.slam.MAP_FILTERING_TH
        self.weights[~reproj_mask] = 0

    def reproject(self, indicies=None):
        """reproject patch k from i -> j"""
        (ii, jj, kk) = indicies if indicies is not None else (self.ii, self.jj, self.kk)
        coords = pops.transform(
            SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk
        )
        return coords.permute(0, 1, 4, 2, 3).contiguous()

    def load(self):
        strict = True
        if self.cfg.model.init_dir != "":
            #是因为 PyTorch 的设计是“读取权重”和“注入模型”分开的：torch.load 负责还原数据，
            #load_state_dict 负责用这些数据覆盖模型参数。
            #这只是把 checkpoint 文件从磁盘读进内存，得到一个 Python 对象（通常是字典），里面包含参数张量或其它信息。
            
            # 这里的 map_location="cuda:0" 的作用是：
            # 无论保存模型权重时用的是什么设备（如 CPU 或其它 GPU），
            # 加载时都将权重映射到当前的第0号GPU设备（cuda:0），
            # 保证模型权重被正确加载到与当前计算一致的GPU上。
            state_dict = torch.load(self.cfg.model.init_dir, map_location="cuda:0")#作者的pt应该是只保存了key-value，并没有保存模型结构

            #默认不进入这个条件
            if "model" in state_dict:
                state_dict = state_dict["model"]
            # 默认不进入这个条件
            if list(state_dict.keys())[0].startswith("module."):
                state_dict = {
                    k.replace("module.", ""): v for k, v in state_dict.items()
                }
            # 这才真正把刚读出来的参数写入 self.network 的各个层里。
            #这个函数是pytorch接口！
            self.network.load_state_dict(state_dict, strict=strict)

    def load_weights(self):
        if self.cfg.model.mode == "leap_kernel":
            # .cuda()的作用是将模型迁移到GPU上进行计算，以充分利用GPU的高效并行运算能力，从而加速神经网络的推理和训练。
            self.network = LeapKernel(cfg=self.cfg, stride=self.cfg.model.stride).cuda()
            self.load()
            # 这行代码的作用是将神经网络模型设置为评估（推理）模式，
            # 从而关闭如Dropout和BatchNorm等在训练和推理时行为不同的层，只在推理/验证阶段使用
            self.network.eval()
        else:
            raise NotImplementedError

    def preprocess(self, image, intrinsics):
        """Load the image and store in the local window"""
        if len(self.local_window) >= self.S:
            self.local_window.pop(0)
        self.local_window.append(image)

        self.intrinsics_[self.n] = intrinsics

        # 这句代码的作用是清空GPU的未使用/临时显存，防止因显存碎片或变量泄漏导致显存持续增加。
        torch.cuda.empty_cache()

    #
    def __edges(self):
        """Edge between keyframe patches and the all local frames"""
        r = self.cfg.slam.S_slam#2
        local_start_fid = max((self.n - r), 0)#滑动窗口的第一个帧的绝对索引
        local_end_fid = max((self.n - 0), 0)#滑动窗口的最后一个帧的绝对索引
        idx = torch.arange(0, self.n * self.M, device="cuda").reshape(self.n, self.M)#每个每一个patch都有一个世界坐标系下的绝对索引
        kf_idx = idx[local_start_fid : local_end_fid : self.kf_stride].reshape(-1)#把滑动窗口中的每个patch的索引拿出来

        return flatmeshgrid(
            kf_idx,
            torch.arange(max(self.n - self.S_slam, 0), self.n, device="cuda"),
            indexing="ij",
        )

    def get_gt_trajs(self, xys, xys_sid):
        """Compute the gt trajectories from ground truth depth and camera pose

        Args:
            xys (tensor): B, N, 2
            xys_sid (tensor): B, N
        Returns:
            xy_gt (tensor): B, S, N, 2
            valid (tensor): B, S, N, 2
        """
        B, N = xys.shape[:2]
        S = len(self.local_window_depth_g)

        depths = (
            torch.stack(self.local_window_depth_g, dim=0).unsqueeze(0).to(xys.device)
        )  # B, S, C, H, W
        cams_c2w = (
            torch.stack(self.local_window_cam_g, dim=0).unsqueeze(0).to(xys.device)
        )  # B, S, C, H, W
        intrinsics = self.intrinsics[:, self.n - S : self.n].to(xys.device)

        assert len(self.local_window_cam_g) == len(self.local_window_depth_g)

        # back-project xy from each frame
        P0 = torch.empty(B, N, 4).to(xys.device)
        xy_depth = torch.empty(B, N, 1).to(xys.device)
        for s in range(S):
            mask = xys_sid == s
            xys_s = xys[mask].reshape(B, self.M, 2)
            depth_s = altcorr.patchify(depths[:, [s]].float(), xys_s, 0).reshape(B, self.M, 1)
            xy_depth[mask] = depth_s.reshape(-1, 1)
            P0[mask] = pops.back_proj(
                xys_s, depth_s, intrinsics[:, s], cams_c2w[:, s]
            ).reshape(-1, 4)

        # project to all frame in the local window
        cams_w2c = torch.inverse(cams_c2w)
        xy_gt = pops.proj_to_frames(P0, intrinsics, cams_w2c)

        xy_gt = xy_gt[:, :S]

        # Detect NAN value
        xy_repeat = repeat(xys, "b n c -> b s n c", s=S)
        invalid = torch.isnan(xy_gt) | torch.isinf(xy_gt)
        invalid_depth = (xy_depth <= 0) | torch.isnan(xy_depth) | torch.isinf(xy_depth)
        invalid_depth = repeat(invalid_depth, "b n i -> b s n (i c)", s=S, c=2)
        invalid = invalid | invalid_depth
        xy_gt[invalid] = xy_repeat[invalid]
        valid = ~invalid

        return xy_gt, valid

    def get_queries(self):
        """return the query of the current local video window

        Returns:
            queries: (1, N, 3) in format (t, x, y)
        """

        S = len(self.local_window)
        # xys代表当前局部窗口（local_window）每帧的全部patch中心的像素坐标（二维点），
        # 它的shape是[S, M, 2]，S为局部窗口帧数，M为每帧采样的patch数量，2为像素x/y坐标。
        # 具体地，self.patches_保存了所有patch的位置信息，这里选取最近S帧（self.n-S:self.n）、
        # 只取patch的像素x/y通道（:2）、再进一步选取patch内部中心点的像素坐标（self.P // 2, self.P // 2）。
        xys = self.patches_[self.n - S : self.n, :, :2, self.P // 2, self.P // 2]#[1,100,2]->[3,100,2]->[5,100,2]
        # 这行代码的作用是：将 xys（形状为 S, M, 2）在第0维扩展一个batch维度，变成 (1, S, M, 2)，
        # 这样可以适配后续需要 batch 维度输入的模型/函数调用（比如神经网络或批量处理），
        # "unsqueeze(0)" 实际操作是在最前面插入一个长度为1的新维度，表示batch大小为1。
        xys = xys.unsqueeze(0)  # B, S, M, 2[1,1,100,2]->[1,3,100,2]

        B = xys.shape[0]
        # compute xys_sid
        xys_sid = repeat(torch.arange(S).to(xys.device), "s -> b s m", b=B, m=self.M)#[1,1,100]->[1,3,100]不是pytorch接口，是einops接口

        xys = rearrange(xys[:, :: self.kf_stride], "b s m c -> b (s m) c")#[1,100,2]->[1,200,2]
        xys_sid = rearrange(xys_sid[:, :: self.kf_stride], "b s m -> b (s m)")#[1,100]->[1,200]

        # 该变量 queries 存储当前局部窗口每个patch的三元组信息：(帧索引、像素x坐标、像素y坐标)，
        # 其shape为 [B, N, 3]，格式为 [frame_id, x, y]。
        # 这样每个patch都可以通过queries唯一对应到其所在帧和图像中具体位置，便于后续跨帧跟踪、管理与特征查询。
        queries = torch.cat([xys_sid.unsqueeze(-1), xys], dim=2)#[1,100,3] [1,200,3]

        return queries

    def get_patches_xy(self):
        S = len(self.local_window)
        # extract the patches from local windows
        xys = self.patches_[
            self.n - S : self.n, :, :2, self.P // 2, self.P // 2
        ]  # S, M, 2
        xys = xys.unsqueeze(0)  # B, S, M, 2

        B = xys.shape[0]
        # compute xys_sid
        xys_sid = repeat(torch.arange(S).to(xys.device), "s -> b s m", b=B, m=self.M)
        xys = rearrange(xys, "b s m c -> b (s m) c")
        xys_sid = rearrange(xys_sid, "b s m -> b (s m)")

        coords_init = None
        if S > 1 and self.is_initialized:
            N = xys.shape[1]

            if self.cfg.slam.TRAJ_INIT == "copy":
                coords_init = xys.clone().reshape(B, 1, N, 2).repeat(1, S, 1, 1)

            elif self.cfg.slam.TRAJ_INIT == "reproj":
                # init from reprojection
                ii = []
                jj = []
                kk = []
                for s in range(S - 1):
                    patch_ii = torch.ones(self.M * (S - 1)) * (self.n - S + s)
                    patch_jj = repeat(
                        torch.arange(S - 1) + self.n - S, "s -> (m s)", m=self.M
                    )
                    patch_kk = repeat(
                        torch.arange(self.M) + (self.n - S + s) * self.M,
                        "m -> (m s)",
                        s=S - 1,
                    )
                    ii.append(patch_ii)
                    jj.append(patch_jj)
                    kk.append(patch_kk)

                ii = torch.cat(ii).long()
                jj = torch.cat(jj).long()
                kk = torch.cat(kk).long()
                coords = pops.transform(
                    SE3(self.poses), self.patches, self.intrinsics, ii, jj, kk
                )

                coords = rearrange(
                    coords,
                    "b (s2 m s1) p1 p2 c -> b s1 s2 m (p1 p2 c)",
                    s1=S - 1,
                    s2=S - 1,
                    p1=1,
                    p2=1,
                )
                coords_init = rearrange(
                    coords_init, "b s1 (s2 m) c -> b s1 s2 m c", s2=S, m=self.M
                )
                patch_valids = repeat(
                    self.patches_valid_[self.n - S : self.n - 1],
                    "s2 m -> b s1 s2 m c",
                    b=B,
                    s1=S - 1,
                    c=2,
                ).bool()
                coords_init[:, : S - 1, : S - 1][patch_valids] = coords[patch_valids]
                coords_init = rearrange(coords_init, "b s1 s2 m c -> b s1 (s2 m) c")

        return xys, xys_sid, coords_init

    def _compute_sparse_tracks(
        self,
        video,
        queries,
    ):
        B, T, C, H, W = video.shape
        assert B == 1
        video = video.reshape(B * T, C, H, W).float()
        video = F.interpolate(
            video, tuple(self.interp_shape), mode="bilinear"
        )  # self.interp_shape = (384, 512)
        video = video.reshape(B, T, 3, self.interp_shape[0], self.interp_shape[1])

        queries = queries.clone()
        B, N, D = queries.shape
        assert D == 3
        # scale query position according to interp_shape
        queries[:, :, 1] *= self.interp_shape[1] / W
        queries[:, :, 2] *= self.interp_shape[0] / H

        #模型推理代码!!!!!!!!
        #本质上是调用的 LeapKernel forward函数，搜索 LeapKernel forward函数
        stats = {}
        #输入的queries大小 =[1,100,3]->[1,200,3]->[1,300,3]
        tracks, _, visibilities, cov_list_e, dynamic_e, _ = self.network(
            rgbs=video, queries=queries, iters=self.cfg.model.I#I表示模型中需要iteration的次数，默认值是4
        )
        stats["var_e"] = cov_list_e[0] + cov_list_e[1]  # var_x + var_y
        stats["dynamic_e"] = dynamic_e

        # backward_tracking
        if self.cfg.slam.backward_tracking:#默认进入这个条件
            tracks, visibilities, stats = self._compute_backward_tracks(
                video, queries, tracks, visibilities, stats
            )

        # TODO: batchify
        for i in range(len(queries)):
            queries_t = queries[i, : tracks.size(2), 0].to(torch.int64)
            arange = torch.arange(0, len(queries_t))

            # overwrite the predictions with the query points
            tracks[i, queries_t, arange] = queries[i, : tracks.size(2), 1:]

            # correct visibilities, the query points should be visible
            visibilities[i, queries_t, arange] = 1.0

        tracks[:, :, :, 0] *= W / float(self.interp_shape[1])
        tracks[:, :, :, 1] *= H / float(self.interp_shape[0])

        return tracks, visibilities, stats

    def _compute_backward_tracks(self, video, queries, tracks, visibilities, stats):
        inv_video = video.flip(1).clone()
        inv_queries = queries.clone()
        inv_queries[:, :, 0] = inv_video.shape[1] - inv_queries[:, :, 0] - 1

        inv_stats = {}

        #模型推理代码！！！！
        inv_traj_e, _, inv_vis_e, inv_cov_list_e, inv_dynamic_e, _ = self.network(
            rgbs=inv_video, queries=inv_queries, iters=self.cfg.model.I
        )
        inv_stats["var_e"] = inv_cov_list_e[0] + inv_cov_list_e[1]  # var_x + var_y
        inv_stats["dynamic_e"] = inv_dynamic_e

        inv_tracks = inv_traj_e.flip(1)
        inv_visibilities = inv_vis_e.flip(1)

        mask = tracks == 0

        tracks[mask] = inv_tracks[mask]
        visibilities[mask[:, :, :, 0]] = inv_visibilities[mask[:, :, :, 0]]
        for key, value in stats.items():
            if key in ["dynamic_e", "var_e"]:
                stats[key][mask[:, :, :, 0]] = inv_stats[key][mask[:, :, :, 0]]

        return tracks, visibilities, stats

    def get_window_trajs(self, only_coords=False):
        rgbs = torch.stack(self.local_window, dim=0).unsqueeze(0) # # B, S, C, H, W
        B, S_local, _, H, W = rgbs.shape

        queries = self.get_queries()#[]

        # pad repeated frames to make local window = S
        if rgbs.shape[1] < self.S_slam:#默认S_slam=12
            repeat_rgbs = repeat(
                rgbs[:, -1], "b c h w -> b s c h w", s=self.S - S_local
            )
            rgbs = torch.cat([rgbs, repeat_rgbs], dim=1)

        static_label = None
        coords_vars = None
        conf_label = None
        #整个代码就这里使用了_compute_sparse_tracks函数
        #在这个函数中使用了模型的能力～！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
        traj_e, vis_e, stats = self._compute_sparse_tracks(video=rgbs, queries=queries)#输入的rbs永远都等于=[1,12,3,432,1024]
        local_target = traj_e
        if "VIS_THRESHOLD" in self.cfg.slam:
            vis_label = vis_e > self.cfg.slam.VIS_THRESHOLD  # B, S, N 默认进入这个条件
        else:
            vis_label = torch.ones_like(vis_e) > 0

        if "dynamic_e" in stats and "STATIC_THRESHOLD" in self.cfg.slam:#默认进入这个条件
            if self.cfg.model.mode == "cotracker_long":
                dynamic_e = (
                    torch.mean(stats["dynamic_e"], dim=1)
                    .unsqueeze(1)
                    .repeat(1, vis_label.shape[1], 1)
                )
                statie_e = 1 - dynamic_e
            else:
                statie_e = 1 - stats["dynamic_e"]#默认进入这个条件
            static_th = torch.quantile(statie_e, (1 - self.cfg.slam.STATIC_QUANTILE))
            static_th = min(static_th.item(), self.cfg.slam.STATIC_THRESHOLD)
            static_label = statie_e >= static_th
            vis_label = vis_label & static_label

        if "var_e" in stats and "CONF_THRESHOLD" in self.cfg.slam:#默认进入这个条件
            coords_vars = torch.sqrt(stats["var_e"])
            conf_th = torch.quantile(
                coords_vars, self.cfg.slam.CONF_QUANTILE, dim=2, keepdim=True
            )
            conf_th[conf_th < self.cfg.slam.CONF_THRESHOLD] = (
                self.cfg.slam.CONF_THRESHOLD
            )
            conf_label = coords_vars < conf_th
            vis_label = vis_label & conf_label

        local_target = local_target[:, :S_local]
        vis_label = vis_label[:, :S_local]

        # update patches valid
        if self.is_initialized:
            query_valid = self.patches_valid_[
                self.n - len(self.local_window) : self.n : self.kf_stride
            ]
            valid_from_filter = vis_label.sum(dim=1) > 3
            query_valid = torch.logical_or(
                query_valid.reshape(1, -1), valid_from_filter
            )
            self.patches_valid_[
                self.n - len(self.local_window) : self.n : self.kf_stride
            ] = query_valid.reshape(-1, self.M)

        stats = {
            "vis_label": None,
            "static_label": None,
            "conf_label": None,
            "coords_vars": None,
        }

        if vis_label is not None:
            stats["vis_label"] = vis_label[:, :S_local]
        if static_label is not None:
            stats["static_label"] = static_label[:, :S_local]
        if conf_label is not None:
            stats["conf_label"] = conf_label[:, :S_local]
        if coords_vars is not None:
            stats["coords_vars"] = coords_vars[:, :S_local]

        return local_target, vis_label, queries, stats

    def predict_target(self):
        # predict target
        # 这里使用 torch.no_grad() 的目的是在执行 get_window_trajs 推理预测时不计算梯度，
        # 因为此处只需要模型前向预测，不需要反向传播和梯度更新。
        # 这样可以节省内存并提高推理速度，适合验证或推理阶段使用。
        with torch.no_grad():
            (
                trajs,
                vis_label,
                queries,
                stats,
            ) = self.get_window_trajs()#非常重要的函数！！！！！！！！！！

        # save predictions
        self.last_target = trajs#第一帧是[1,1,100,2] 第二帧[1,3,200,2] 第三帧是[1,5,300,2]
        self.last_valid = vis_label#第二帧[1,3,200] 第三帧是[1,5,300]

        B, S, N, C = trajs.shape
        local_target = rearrange(trajs, "b s n c -> b (n s) c")
        #第一帧[1,100,2] 第二帧[1,600,2] 第三帧是[1,1500,2]
        # predict weight
        local_weight = torch.ones_like(local_target)

        vis_label = rearrange(vis_label, "b s n -> b (n s)")
        local_weight[~vis_label] = 0

        # out of boundary
        padding = 20
        boundary_mask = (
            (local_target[..., 0] >= padding)
            & (local_target[..., 0] < self.wd - padding)
            & (local_target[..., 1] >= padding)
            & (local_target[..., 1] < self.ht - padding)
        )
        local_weight[~boundary_mask] = 0

        # check track length
        #MIN_TRACK_LEN = 3
        if self.n >= self.cfg.slam.MIN_TRACK_LEN:
            patch_valid = (local_weight > 0).any(dim=-1)
            patch_valid = rearrange(patch_valid, "b (n s) -> b s n", s=S, n=N)
            patch_valid = patch_valid.sum(dim=1) >= self.cfg.slam.MIN_TRACK_LEN
            self.patches_valid_[self.n - S : self.n : self.kf_stride] = (
                patch_valid.reshape(-1, self.M)
            )
            track_len_mask = repeat(patch_valid, "b n -> b (n s)", s=S)
            local_weight[~track_len_mask] = 0

        # append to global targets, weights
        self.targets = torch.cat([self.targets, local_target], dim=1)#这个应该是一直track的结果！！！
        self.weights = torch.cat([self.weights, local_weight], dim=1)

        local_target_ = rearrange(
            local_target, "b (s1 m s) c -> b s s1 m c", s=S, m=self.M
        )
        local_weight_ = rearrange(
            local_weight, "b (s1 m s) c -> b s s1 m c", s=S, m=self.M
        )

        # visaulization
        vis_data = {
            "fid": self.n,
            "targets": local_target_,
            "weights": local_weight_,
            "queries": queries,
        }
        for key, value in stats.items():
            if value is not None:
                vis_data[key] = value

        self.visualizer.add_track(vis_data)

    def update(self):
        # lmbda
        lmbda = torch.as_tensor([1e-4], device="cuda")

        # ba
        t0 = self.n - self.cfg.slam.OPTIMIZATION_WINDOW if self.is_initialized else 1
        t0 = max(t0, 1)

        ep = 10
        lmbda = 1e-4
        bounds = [0, 0, self.wd, self.ht]
        Gs = SE3(self.poses)
        patches = self.patches

        for itr in range(self.cfg.slam.ITER):
            Gs, patches = BA(
                Gs,
                patches,
                self.intrinsics.detach(),
                self.targets.detach(),
                self.weights.detach(),
                lmbda,
                self.ii,
                self.jj,
                self.kk,
                bounds,
                ep=ep,
                fixedp=t0,
                structure_only=False,
                loss=self.cfg.slam.LOSS,#默认是huber
            )

        # for keeping the same memory -> viewer works
        self.patches_[:] = patches.reshape(self.N, self.M, 3, self.P, self.P)#在这里更新了patch！！！
        self.poses_[:] = Gs.vec().reshape(self.N, 7)#更新了环形队列中所有的pose

        # 3D points culling
        if self.cfg.slam.USE_MAP_FILTERING:
            with torch.no_grad():
                self.map_point_filtering()

        # TODO: debug extracting point
        points = pops.point_cloud(
            SE3(self.poses),
            self.patches[:, : self.m],
            self.intrinsics,
            self.ix[: self.m],
        )
        points = (
            points[..., self.P // 2, self.P // 2, :3]
            / points[..., self.P // 2, self.P // 2, 3:]
        ).reshape(-1, 3)
        self.points_[: len(points)] = points[:]

    def terminate(self):
        """interpolate missing poses"""
        self.traj = {}
        for i in range(self.n):
            self.traj[self.tstamps_[i].item()] = self.poses_[i]

        poses = [self.get_pose(t) for t in range(self.counter)]
        poses = lietorch.stack(poses, dim=0)
        poses = poses.inv().data.cpu().numpy()
        tstamps = np.array(self.tlist, dtype=float)

        poses = poses[:,[0,1,2,6,3,4,5]]  # tx ty tz qx qy qz qw -> tx ty tz qw qx qy qz
        
        if self.viewer is not None:
            self.viewer.join()

        return poses, tstamps

    #主要的接口函数
    #调用这个函数的地方在： slam(t, image, intrinsics)
    #注意这里的输入图像有已经是在gpu中的了！
    def __call__(self, tstamp, image, intrinsics):
        """main function of tracking

        Args:
            tstamp (_type_): _description_
            image (_type_): 3, H, W
            intrinsics (_type_): fx, fy, cx, cy

        Raises:
            Exception: _description_
        """
        if (self.n + 1) >= self.N:
            raise Exception(
                f'The buffer size is too small. You can increase it using "--buffer {self.N*2}"'
            )

        if self.viewer is not None:
            self.viewer.update_image(image)
        if self.visualizer is not None:
            self.visualizer.add_frame(image)

        # image preprocessing
        self.preprocess(image, intrinsics)# 注意这里的输入image有已经是在gpu中的pytorch tensor了

        # generate patches
        #patches = [1,100,3,1,1] clr = [1,100,3]
        #输出的patches为什么是三个维度：因为有 x y d（深度）
        patches, clr = self.generate_patches(image)#！！！！！！！！！！！！！！！！！！

        # depth initialization
        #更新每个patch的深度，给深度复制一个随机值
        patches[:, :, 2] = torch.rand_like(patches[:, :, 2, 0, 0, None, None])#
        if self.is_initialized:
            s = torch.median(self.patches_[self.n - 3 : self.n, :, 2])#s是一个数，应该是深度中位数！！！
            patches[:, :, 2] = s

        self.patches_[self.n] = patches#更新滑动窗口中的patch

        if self.n % self.kf_stride == 0 and not self.is_initialized:
            self.patches_valid_[self.n] = 1

        # pose initialization with motion model
        self.init_motion()#使用匀速模型计算当前帧的估计位置，更新 self.poses_[self.n]

        self.tlist.append(tstamp)
        self.tstamps_[self.n] = self.counter

        #clr = [100, 3]
        clr = clr[0]
        self.colors_[self.n] = clr.to(torch.uint8)

        self.index_[self.n] = self.n

        self.index_map_[self.n] = self.m

        self.counter += 1

        self.n += 1
        self.m += self.M

        if (self.n - 1) % self.kf_stride == 0:
            self.append_factors(*self.__edges())#有个比较容易遗漏的函数__edges！！！！！！！！！！！11
            self.predict_target()#非常重要的代码进行点的跟踪

        #设置一些初始化的逻辑
        #num_init = 8 连续接收到8帧数据之后才会进行初始化
        if self.n == self.cfg.slam.num_init and not self.is_initialized:
            self.is_initialized = True
            # one initialized, run global BA
            for itr in range(12):
                self.update()#非常重要的代码！！！进行BA优化！！！！

        elif self.is_initialized:
            self.update()
            self.keyframe()

        torch.cuda.empty_cache()

    def keyframe(self):
        to_remove = self.ix[self.kk] < self.n - self.cfg.slam.REMOVAL_WINDOW
        self.remove_factors(to_remove)

    def get_results(self):
        self.traj = {}
        for i in range(self.n):
            self.traj[self.tstamps_[i].item()] = self.poses_[i]

        poses = [self.get_pose(t) for t in range(self.counter)]
        poses = lietorch.stack(poses, dim=0)
        poses = poses.inv().matrix().data.cpu().numpy()
        tstamps = np.array(self.tlist, dtype=float)

        pts = (
            self.points_[: self.counter * self.M]
            .reshape(-1, self.M, 3)
            .float()
            .detach()
            .cpu()
            .numpy()
        )
        clrs = self.colors_[: self.counter].float().detach().cpu().numpy()
        pts_valid = self.patches_valid_[: self.counter].detach().cpu().numpy()

        intrinsics = self.intrinsics_[: self.counter].detach().cpu().numpy()

        patches = (
            self.patches_[: self.counter, :, :, self.P // 2, self.P // 2]
            .detach()
            .cpu()
            .numpy()
        )
        return poses, intrinsics, pts, clrs, pts_valid, patches, tstamps
