不同的启动 257 次：起得来 253，压线 4，起不来·内存 0，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx1100 = 48（真卡读数，见 sgl-project/sglang#48969）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_bias_glu_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_bias_silu_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_build_small_route_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 12 | 12 |  |  |  |  | 1,024 | 还剩 64,512 | 0 |
| `_compute_moe_lora_info_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 1 | 1 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_count_slots_contiguous_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 128 | 还剩 65,408 | 0 |
| `_engram_gather_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 34 | 34 |  |  |  |  | 8,192 | 还剩 57,344 | 0 |
| `_engram_gather_peer_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 4,096 | 还剩 61,440 | 0 |
| `_fill_rows_contiguous_bf16_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_finalize_pair_to_row_contiguous_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_fused_extend_metadata_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 72 | 72 |  |  |  |  | 16,384 | 还剩 49,152 | 982 |
| `_fused_layernorm_scale_shift_gate_select01_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 6 | 6 |  |  |  |  | 16 | 还剩 65,520 | 0 |
| `_fused_residual_layernorm_scale_shift_gate_select01_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 6 | 6 |  |  |  |  | 16 | 还剩 65,520 | 0 |
| `_fused_scale_shift_4d_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 8 | 8 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_fused_scaled_residual_add_exact_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 4,096 | 还剩 61,440 | 0 |
| `_grouped_lora_a_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 22 | 18 | 4 |  |  |  | 65,536 | 还剩 0 | 0 |
| `_grouped_lora_b_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 31 | 31 |  |  |  |  | 16,384 | 还剩 49,152 | 164 |
| `_ltx2_ada_values9_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 4 | 4 |  |  |  |  | 0 | 还剩 65,536 | 196 |
| `_norm_infer_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 12 | 12 |  |  |  |  | 32 | 还剩 65,504 | 0 |
| `_packed_silu_mul_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_per_row_lora_a_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 3 | 3 |  |  |  |  | 256 | 还剩 65,280 | 0 |
| `_per_row_lora_b_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 9 | 9 |  |  |  |  | 256 | 还剩 65,280 | 0 |
| `_rmsnorm_scale_shift_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 6 | 6 |  |  |  |  | 4,096 | 还剩 61,440 | 632 |
| `_seg_layout_contiguous_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_silu_mul_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 1 | 1 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_step_a_q_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 4,096 | 还剩 61,440 | 0 |
| `_step_a_v_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 4,096 | 还剩 61,440 | 0 |
| `_step_b_q_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 2,560 | 还剩 62,976 | 0 |
| `_step_b_v_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 2 | 2 |  |  |  |  | 2,560 | 还剩 62,976 | 0 |
| `_swiglu_oai_kernel` | gfx1100 | 3.6.0 | 1.0.1 | 1 | 1 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `fuse_scale_shift_kernel_blc_opt` | gfx1100 | 3.6.0 | 1.0.1 | 3 | 3 |  |  |  |  | 0 | 还剩 65,536 | 8 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_grouped_lora_a_kernel` | gfx1100 | 3.6.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=3 |  | test/registered/kernels/ops/lora/test_dense_lora_kernels.py::test_engine_matches_reference[decode-qkv-sorted64] |
| `_grouped_lora_a_kernel` | gfx1100 | 3.6.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=3 |  | test/registered/kernels/ops/lora/test_dense_lora_kernels.py::test_engine_matches_reference[decode-qkv-grouped64_splitk3] |
| `_grouped_lora_a_kernel` | gfx1100 | 3.6.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=3 |  | test/registered/kernels/ops/lora/test_dense_lora_kernels.py::test_engine_matches_reference[decode-qkv-grouped64_splitk8_planes_ov] |
| `_grouped_lora_a_kernel` | gfx1100 | 3.6.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=3 |  | test/registered/kernels/ops/lora/test_dense_lora_mla_correction.py::test_correction_matches_legacy_and_reference[v-False] |

