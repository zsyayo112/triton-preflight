"""DeepSeek-Coder-V2 分 4 张卡：128 个头每张 32 个。权重是 AWQ，注意力还是 bf16"""
import pytest
from F26 import run


@pytest.mark.parametrize("batch", [1, 8])
def test_coder_v2(batch): run(32, batch)
