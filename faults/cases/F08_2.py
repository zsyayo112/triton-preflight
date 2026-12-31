"""题面：直接调 VisionTritonAttention，头维 256，一整段长序列和 258 段 × 64 个 token 都挂；头维 64、96、128 能跑"""
import pytest
from F08_1 import run


@pytest.mark.parametrize("lens", [[258 * 64], [64] * 258], ids=["one", "258x64"])
@pytest.mark.parametrize("head_dim", [64, 96, 128, 256])
def test_vision(head_dim, lens): run(head_dim, lens)
