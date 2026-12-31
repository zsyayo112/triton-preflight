import pytest, torch
from common import BF16, FP32, Shell, call, find, new

Shell("vllm")
grouped_gemm_triton = find("sglang.srt.layers.moe.ep_moe.kernels:grouped_gemm_triton")
E = 32  # DeepSeek-V3 一共 256 个专家，8 张卡每张 32 个


@pytest.mark.parametrize("N,K", [(2 * 2048, 7168), (7168, 2048)], ids=["w13", "w2"])
def test_deepseek_v3(N, K):
    """权重是 128×128 一块的 FP8，激活在这个函数里面现场量化"""
    m = 96
    call(grouped_gemm_triton, a=new(m, K), b=new(E, N, K, dtype=torch.float8_e4m3fn), c=None, c_dtype=BF16, batch_size=E, weight_column_major=True,
         seg_indptr=torch.arange(E + 1, device="cuda") * (m // E), weight_indices=torch.arange(E, device="cuda"), use_fp8_w8a8=True,
         scale_a=None, scale_b=new(E, N // 128, K // 128, dtype=FP32), block_shape=[128, 128])
