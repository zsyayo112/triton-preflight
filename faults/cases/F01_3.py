"""GLM-4.7 的 FP8 权重，8 张卡：160 个专家加 1 个共享的、中间维 1536 每张 192、隐藏维 5120、每个 token 选 8+1 个"""
import pytest
from common import moe


@pytest.mark.parametrize("rows", [64, 2048])
def test_glm_4_7(rows): moe(161, 192, 5120, 9, rows, fp8="channel")
