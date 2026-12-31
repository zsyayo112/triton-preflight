import pytest
from common import extend


@pytest.mark.parametrize("head_dim", [128, 96, 80, 13])
def test_extend_attention(head_dim): extend(head_dim, heads=(12, 4))
