import pytest
from common import extend


@pytest.mark.parametrize("Lq,Lv,heads", [(256, 256, (16, 2)), (576, 512, (16, 1))], ids=["head256", "mla"])
def test_extend_attention(Lq, Lv, heads): extend(Lq, Lv, heads=heads)
