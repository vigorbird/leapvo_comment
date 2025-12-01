import cuda_corr
import torch


class CorrLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, fmap1, fmap2, coords, ii, jj, radius, dropout):
        """forward correlation"""
        ctx.save_for_backward(fmap1, fmap2, coords, ii, jj)
        ctx.radius = radius
        ctx.dropout = dropout
        (corr,) = cuda_corr.forward(fmap1, fmap2, coords, ii, jj, radius)

        return corr

    @staticmethod
    def backward(ctx, grad):
        """backward correlation"""
        fmap1, fmap2, coords, ii, jj = ctx.saved_tensors

        if ctx.dropout < 1:
            perm = torch.rand(len(ii), device="cuda") < ctx.dropout
            coords = coords[:, perm]
            grad = grad[:, perm]
            ii = ii[perm]
            jj = jj[perm]

        fmap1_grad, fmap2_grad = cuda_corr.backward(
            fmap1, fmap2, coords, ii, jj, grad, ctx.radius
        )

        return fmap1_grad, fmap2_grad, None, None, None, None, None


class PatchLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, net, coords, radius):
        """forward patchify"""
        ctx.radius = radius
        ctx.save_for_backward(net, coords)

        (patches,) = cuda_corr.patchify_forward(net, coords, radius)
        return patches

    @staticmethod
    def backward(ctx, grad):
        """backward patchify"""
        net, coords = ctx.saved_tensors
        (grad,) = cuda_corr.patchify_backward(net, coords, grad, ctx.radius)

        return grad, None, None


def patchify(net, coords, radius, mode="bilinear"):
    """extract patches"""

    # 这个函数的作用是调用 PatchLayer.apply，从输入特征图 net 的给定 coords 坐标处提取半径为 radius 的 patch，并返回所有抽取的 patch 张量
    # PatchLayer.apply是PyTorch自定义autograd.Function的标准调用方式
    # 具体来说，apply方法是torch.autograd.Function的类方法（@staticmethod装饰），
    # 它会调用你实现的forward和backward静态方法，用于自定义前向/反向的自动微分操作。
    # 这里PatchLayer继承了torch.autograd.Function，因此可以直接用PatchLayer.apply来调用。
    # 详细见：https://pytorch.org/docs/stable/autograd.html#torch.autograd.Function
    # PatchLayer.apply会自动调用你实现的forward方法进行前向计算，
    # 在反向传播时则由PyTorch自动调用你实现的backward方法进行梯度计算。
    patches = PatchLayer.apply(net, coords, radius)#这个函数里面本质上调用的是c++的代码！

    if mode == "bilinear":
        offset = (coords - coords.floor()).to(net.device)
        dx, dy = offset[:, :, None, None, None].unbind(dim=-1)

        d = 2 * radius + 1
        x00 = (1 - dy) * (1 - dx) * patches[..., :d, :d]
        x01 = (1 - dy) * (dx) * patches[..., :d, 1:]
        x10 = (dy) * (1 - dx) * patches[..., 1:, :d]
        x11 = (dy) * (dx) * patches[..., 1:, 1:]

        return x00 + x01 + x10 + x11

    return patches


def corr(fmap1, fmap2, coords, ii, jj, radius=1, dropout=1):
    return CorrLayer.apply(fmap1, fmap2, coords, ii, jj, radius, dropout)
