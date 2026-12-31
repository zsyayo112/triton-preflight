"""gemma-4-26B-A4B 的 FP8-Dynamic 权重，单卡：128 个专家、中间维 704、隐藏维 2816、每个 token 选 8 个。没有这张卡的调优文件，走默认分块。
默认分块按行数分两档，以 128 行为界，两档都跑"""
import pytest
from common import moe


@pytest.mark.parametrize("rows", [64, 2048])
def test_gemma4(rows): moe(128, 704, 2816, 8, rows, fp8="channel")
