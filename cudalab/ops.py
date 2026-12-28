import torch
from torch import Tensor


def vector_add(a: Tensor, b: Tensor) -> Tensor:
    """逐元素相加 ``out = a + b``。

    要求 a、b 位于同一块 GPU，形状、dtype 相同且内存连续。
    """
    return torch.ops.cudalab.vector_add.default(a, b)


def vector_add_float4(a: Tensor, b: Tensor) -> Tensor:
    """与 vector_add 相同的约束。对齐的 FP32 数据按四个一组处理，其余走标量。"""
    return torch.ops.cudalab.vector_add_float4.default(a, b)
