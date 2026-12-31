"""Mistral-Small-4-119B，4 张卡：128 个专家、中间维 2048 每张 512、隐藏维 4096、每个 token 选 4 个。权重是每个专家一个缩放的静态 FP8"""
import pytest
from common import moe


@pytest.mark.parametrize("rows", [64, 2048])
def test_mistral_small_4(rows): moe(128, 512, 4096, 4, rows, fp8="tensor")
