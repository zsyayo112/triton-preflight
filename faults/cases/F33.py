"""词表掩码：4 条、词表 129280，float32 的 logits。bf16 的线程数减半，当对照"""
import pytest, torch
from common import BF16, FP32, find, new

mask = find("sglang.kernels.ops.grammar.bitmask_ops:apply_token_bitmask_inplace_triton")


@pytest.mark.parametrize("dtype", [FP32, BF16], ids=["fp32", "bf16"])
def test_bitmask(dtype): mask(new(4, 129280, dtype=dtype), new(4, 129280 // 32, dtype=torch.int32))
