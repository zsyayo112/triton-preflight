import pytest
from common import FP32, find, new

router_gemm_tuned = find("sglang.kernels.ops.gemm.router_gemm_fp32:router_gemm_tuned")


@pytest.mark.parametrize("rows", [513, 514, 1024, 3000, 8192])
def test_muse_spark_router(rows): router_gemm_tuned(new(rows, 8192), new(8192, 256, dtype=FP32))
