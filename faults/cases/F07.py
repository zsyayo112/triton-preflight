import pytest
from common import FP32, extend


@pytest.mark.parametrize("Lq,Lv", [(80, 80), (128, 128), (192, 192), (256, 256), (512, 512), (576, 512)])
def test_float32(Lq, Lv): extend(Lq, Lv, dtype=FP32, heads=(4, 2), prefix=16, extend=32)
