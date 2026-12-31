import pytest
from common import find, new

rowmajor_gemm = find("sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm:rowmajor_gemm")


@pytest.mark.parametrize("rows", [64, 128])
@pytest.mark.parametrize("N,K", [(8192, 4096), (4608, 8192), (8192, 2048), (8192, 1024), (4096, 8192)])
def test_muse_spark_dense(N, K, rows): rowmajor_gemm(new(rows, K), new(N, K))
