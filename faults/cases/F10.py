import pytest
from common import find, new

linear, one, pair = (find("sglang.kernels.ops.gemm.inkling2_linear:" + n) for n in ("linear", "linear_k_group_partials", "linear_k_group_partials_pair"))


@pytest.mark.parametrize("rows", [65, 96, 128])
def test_router(rows):
    x, weight = new(rows, 4608), new(384, 4608)
    linear(x, weight); one(x, weight); pair(x, weight, x, weight)
