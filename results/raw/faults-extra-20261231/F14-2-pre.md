不同的启动 22 次：起得来 20，压线 0，起不来·内存 2，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_compute_block_metadata_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 2 | 2 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_compute_expert_offsets_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 2 | 2 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_compute_num_tokens_per_expert_from_offs_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 1 | 1 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_compute_src2dst_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 2 | 2 |  |  |  |  | 4,096 | 还剩 97,280 | 0 |
| `_fused_moe_preprocess_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 7 | 7 |  |  |  |  | 8,192 | 还剩 93,184 | 0 |
| `_grouped_gemm_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 4 | 2 |  | 2 |  |  | 110,592 | 超 9,216 | 0 |
| `_memset_block_metadata_kernel` | sm_120 | 3.7.1 | dd091f43cdcfd08568c26287c90994cc8e6228fd | 4 | 4 |  |  |  |  | 16 | 还剩 101,360 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_grouped_gemm_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 110,592 | 超 9,216 | num_warps=4 num_stages=4 | 要 110,592 字节，上限 101,376，超 9,216。越过上限的是 inkling_moe.py:920 的缓冲 a_tile 12,288（存 3 份，每份 16x128 bf16）。垫在下面的是 inkling_moe.py:921 的缓冲 b_tile 98,304（存 3 份，每份 128x128 bf16）。 | test/registered/kernels/ops/moe/test_moe_preprocess.py::test_grouped_gemm_small_config_matches[1] |
| `_grouped_gemm_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 110,592 | 超 9,216 | num_warps=4 num_stages=4 | 要 110,592 字节，上限 101,376，超 9,216。越过上限的是 inkling_moe.py:920 的缓冲 a_tile 12,288（存 3 份，每份 16x128 bf16）。垫在下面的是 inkling_moe.py:921 的缓冲 b_tile 98,304（存 3 份，每份 128x128 bf16）。 | test/registered/kernels/ops/moe/test_moe_preprocess.py::test_grouped_gemm_small_config_matches[16] |

