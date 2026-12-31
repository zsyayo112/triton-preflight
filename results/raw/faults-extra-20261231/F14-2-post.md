不同的启动 22 次：起得来 22，压线 0，起不来·内存 0，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_compute_block_metadata_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 2 | 2 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_compute_expert_offsets_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 2 | 2 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_compute_num_tokens_per_expert_from_offs_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 1 | 1 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_compute_src2dst_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 2 | 2 |  |  |  |  | 4,096 | 还剩 97,280 | 0 |
| `_fused_moe_preprocess_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 7 | 7 |  |  |  |  | 8,192 | 还剩 93,184 | 0 |
| `_grouped_gemm_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 4 | 4 |  |  |  |  | 98,304 | 还剩 3,072 | 0 |
| `_memset_block_metadata_kernel` | sm_120 | 3.7.1 | 4756cf25a0d7f1170f9c9e79b80dc707cf35e01c | 4 | 4 |  |  |  |  | 16 | 还剩 101,360 | 0 |

