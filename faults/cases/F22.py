import pytest, torch
from common import BF16, FP32, Shell, find, new

Shell("vllm")
import vllm._custom_ops as ops
FP8 = find("sglang.srt.layers.quantization.fp8_kernel:fp8_type_")  # AMD 卡用的 FP8 类型和 N 卡不一样，SGLang 加载权重时会换，这里取它自己写的
ops.scaled_fp8_quant = lambda x, scale=None, *a, **k: (torch.empty(x.shape, dtype=FP8, device=x.device), new(1, dtype=FP32) if scale is None else scale)

at = "sglang.srt.layers.moe.fused_moe_triton.fused_moe:"
fused_moe, get_moe_configs = find(at + "fused_moe"), find(at + "get_moe_configs")
E = 8


@pytest.mark.parametrize("N,K,dtype", [(1792, 4096, None), (3584, 4096, None), (7168, 4096, None), (14336, 4096, None), (4096, 6144, "fp8_w8a8"), (8192, 6144, "fp8_w8a8")])
def test_tuned_config(N, K, dtype):
    """8 个专家。隐藏维：Mixtral 4096，Grok 6144。调优文件按行数分档，每一档的行数都跑一遍"""
    table = get_moe_configs(E, N, dtype)
    if not table: raise RuntimeError("没有对上调优文件")
    w = dict(dtype=FP8) if dtype else {}
    extra = dict(use_fp8_w8a8=True, w1_scale=new(E, dtype=FP32), w2_scale=new(E, dtype=FP32)) if dtype else {}
    w1, w2 = new(E, 2 * N, K, **w), new(E, K, N, **w)
    for m in sorted(table): fused_moe(new(m, K), w1, w2, new(m, E), 2, True, **extra)
