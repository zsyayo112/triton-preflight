"""GLM-4.5-Air 的 FP8 权重，4 张卡：题面写着单卡 129 个专家、中间维 352，隐藏维 4096、每个 token 选 8+1 个"""
import pytest
from common import Shell, moe

Shell("vllm")


@pytest.mark.parametrize("rows", [64, 2048])
def test_glm_4_5_air(rows): moe(129, 352, 4096, 9, rows, fp8="channel")
