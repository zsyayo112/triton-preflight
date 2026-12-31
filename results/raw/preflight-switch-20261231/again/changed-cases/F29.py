import sys; sys.modules["deep_ep"] = None  # 本机装了 N 卡用的 deep_ep，没有 CUDA 一导入就断；考试那台机器没装。照那台来：当成没装
"""gpt-oss-120b 单卡：128 个专家、中间维和隐藏维都是 2880、每个 token 选 4 个。权重 MXFP4，激活 bf16。
照 mxfp4.py 的加载路走：先 _swizzle_mxfp4 把权重换成 triton_kernels 的摆法（修复改的就是它里面的约束），再进 triton_kernel_fused_experts_with_bias。
题面：解码的小批量都过了，分段图预热一次 8192 个 token 时挂。预热的行数从小到大各跑一次"""
import pytest, torch
from common import FP32, find, new

E, D, TOPK = 128, 2880, 4


@pytest.mark.parametrize("rows", [1, 64, 512, 2048, 8192])
def test_gpt_oss(rows):
    from triton_kernels.matmul_ogs import FlexCtx, PrecisionConfig
    from triton_kernels.routing import routing
    swizzle, experts = find("sglang.srt.layers.quantization.mxfp4:_swizzle_mxfp4"), find("sglang.srt.layers.moe.fused_moe_triton.triton_kernels_moe:triton_kernel_fused_experts_with_bias")

    def weight(n, k):
        w, flex, scale = swizzle(new(E, n, k // 2, dtype=torch.uint8), new(E, n, k // 32, dtype=torch.uint8), 8)
        return w, PrecisionConfig(weight_scale=scale, flex_ctx=FlexCtx(rhs_data=flex)), new(E, n, dtype=FP32)
    (w1, p1, b1), (w2, p2, b2) = weight(2 * D, D), weight(D, D)
    r, gather, scatter = routing(new(rows, E, dtype=FP32), TOPK, sm_first=False)
    experts(new(rows, D), w1, p1, b1, w2, p2, b2, r, gather, scatter, gemm1_alpha=1.702, gemm1_clamp_limit=7.0)
