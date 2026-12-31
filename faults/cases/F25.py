import pytest, torch
import triton.language as tl
from common import FP32, find, ints, new

fused_moe_kernel = find("sglang.kernels.ops.moe.fused_moe_triton_kernels:fused_moe_kernel")
FP8 = torch.float8_e4m3fn


@pytest.mark.parametrize("swap_ab", [True, False], ids=["swap", "plain"])
@pytest.mark.parametrize("block_n", [64, 128, 256])
def test_block_fp8(swap_ab, block_n):
    """题里给的最小复现：19 行、n=k=256、block_m=32、128×128 一块的 FP8。参数照抄上游的 test_fused_moe_block_fp8_scales"""
    m, n, k, bm, group = 19, 256, 256, 32, 128
    a, b, c, sa, sb = new(m, k, dtype=FP8), new(1, n, k, dtype=FP8), new(m, n, dtype=FP32), new(m, k // group, dtype=FP32), new(1, n // group, k // group, dtype=FP32)
    fused_moe_kernel[(n // block_n,)](
        a_ptr=a, a_desc=None, b_ptr=b, b_desc=None, bias_ptr=None, c_ptr=c, a_scale_ptr=sa, b_scale_ptr=sb, topk_weights_ptr=new(m, 1, dtype=FP32),
        sorted_token_ids_ptr=new(bm, dtype=torch.int32), expert_ids_ptr=new(1, dtype=torch.int32), num_tokens_post_padded_ptr=ints(bm), add_mask_ptr=None,
        N=n, K=k, EM=bm, num_valid_tokens=m, stride_am=a.stride(0), stride_ak=a.stride(1), stride_be=b.stride(0), stride_bk=b.stride(2), stride_bn=b.stride(1),
        stride_bias_e=0, stride_bias_n=0, stride_cm=c.stride(0), stride_cn=c.stride(1), stride_asm=sa.stride(0), stride_ask=sa.stride(1),
        stride_bse=sb.stride(0), stride_bsk=sb.stride(2), stride_bsn=sb.stride(1), group_n=group, group_k=group, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=block_n,
        BLOCK_SIZE_K=group, GROUP_SIZE_M=1, MUL_ROUTED_WEIGHT=True, top_k=1, compute_type=tl.float32, use_fp8_w8a8=True, use_int8_w8a8=False, use_int8_w8a16=False,
        per_channel_quant=False, even_Ks=True, c_sorted=False, swap_ab=swap_ab, FUSE_ADD_TO_OUTPUT=False, MASK_OUTPUT=False, FUSE_SUM_ALL_REDUCE=False,
        ROUTER_TOPK=1, num_warps=4, num_stages=2)
