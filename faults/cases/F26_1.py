"""DeepSeek-V3 分 8 张卡：128 个头每张 16 个"""
import pytest
from F26 import run


@pytest.mark.parametrize("batch", [1, 8])
def test_v3(batch): run(16, batch)
