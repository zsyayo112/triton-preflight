"""GLM-4.5V 的 FP8 权重，4 张卡。语言部分和 GLM-4.5-Air 一样：129 个专家、每张卡中间维 352、隐藏维 4096、每个 token 选 8+1 个。预填一次最多 2048 行"""
import pytest
from common import Shell, moe

Shell("vllm")


@pytest.mark.parametrize("rows", [64, 2048])
def test_glm_4_5v(rows): moe(129, 352, 4096, 9, rows, fp8="channel")
