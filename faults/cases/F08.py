import pytest, torch
from common import FP32, find, new

context_attention_fwd = find("sglang.kernels.ops.attention.prefill_attention:context_attention_fwd", "sglang.srt.layers.attention.triton_ops.prefill_attention:context_attention_fwd")


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("head_dim", [128, 96, 80, 13])
def test_context_attention(head_dim, causal):
    """形状照抄上游的 test_context_attention：4 个头，两条序列长 8 和 12，没写精度就是 float32"""
    q, k, v, o = (new(20, 4, head_dim, dtype=FP32) for _ in range(4))
    context_attention_fwd(q, k, v, o, torch.tensor([0, 8], device="cuda"), torch.tensor([8, 12], device="cuda"), 12, is_causal=causal)
