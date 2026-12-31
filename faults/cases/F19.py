import pytest, torch
from common import BF16, FP16, FP32, call, find, new

fused_moe_lora = find("sglang.kernels.ops.moe.fused_moe_lora_kernel:_fused_moe_lora", "sglang.srt.lora.triton_ops.fused_moe_lora_kernel:_fused_moe_lora")
i32 = torch.int32


@pytest.mark.parametrize("dtype", [FP32, FP16, BF16], ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("rank", [16, 32, 64])
@pytest.mark.parametrize("top_k", [6, 12])
@pytest.mark.parametrize("routed", [False, True], ids=["", "routed"])
def test_fused_moe_lora(rank, dtype, top_k, routed):
    """形状和分块照抄上游的 test_fused_moe_lora_kernel。对齐那一步是 C++ 算子，这里直接给它要产出的几个张量"""
    M, loras, E, N, K, bm = 100, 4, 64, 1408, 2048, 16
    padded = -(-(M * top_k + E * (bm - 1)) // bm) * bm
    step = dict(block_size_m=bm, block_size_n=32, block_size_k=64, group_size_m=1, num_warps=4, num_stages=3, split_k=1)
    call(fused_moe_lora, output=new(M, top_k, N, dtype=dtype), qcurr_hidden_states=new(M, K, dtype=dtype), lora_a_stacked=[new(loras, E, rank, K, dtype=dtype)],
         lora_b_stacked=[new(loras, E, N, rank, dtype=dtype)], topk_weights=new(M, top_k, dtype=FP32), sorted_token_ids=new(loras, padded, dtype=i32),
         expert_ids=new(loras, padded // bm, dtype=i32), num_tokens_post_padded=new(loras, dtype=i32), max_lora_rank=rank, top_k_num=top_k,
         lora_ids=torch.arange(loras, dtype=i32, device="cuda"), adapter_enabled=new(loras + 1, dtype=i32), mul_routed_weight=routed,
         **{f"{side}_{k}": v for side in ("shrink", "expand") for k, v in step.items()})
