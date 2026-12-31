import pytest, torch
from common import FP32, Shell, find, new

Shell("vllm")
grouped_gemm_triton = find("sglang.srt.layers.moe.ep_moe.kernels:grouped_gemm_triton")
E = 16  # DeepSeek-V2-Lite 一共 64 个专家，--ep 4 每张卡 16 个


@pytest.mark.parametrize("N,K", [(2 * 1408, 2048), (2048, 1408)], ids=["w13", "w2"])
def test_deepseek_v2_lite(N, K):
    m, ones = 96, new(E, dtype=FP32)  # 没量化时，这一层也会传两个全 1 的缩放系数
    grouped_gemm_triton(new(m, K), new(E, N, K), new(m, N), E, True, torch.arange(E + 1, device="cuda") * (m // E), torch.arange(E, device="cuda"), False, ones, ones)
