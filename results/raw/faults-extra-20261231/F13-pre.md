不同的启动 67 次：起得来 56，压线 0，起不来·内存 11，起不来·编译 0，没结论 0。
起不来的里面有 6 次只在 triton.autotune 试档位时启动过：真卡上会被拒、换下一档，不会挂服务。表里标了「会跳过」。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_121 = 48（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_sparse_mla_fused_kernel` | sm_121 | 3.9.0 | a58016f786d55ee384a2fbae101a96f0399ff021 | 4 | 2 |  | 2 |  |  | 110,336 | 超 8,960 | 0 |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | a58016f786d55ee384a2fbae101a96f0399ff021 | 54 | 48 |  | 6 |  |  | 167,936 | 超 66,560 | 0 |
| `_sparse_mla_reduce_kernel` | sm_121 | 3.9.0 | a58016f786d55ee384a2fbae101a96f0399ff021 | 3 | 3 |  |  |  |  | 1,024 | 还剩 100,352 | 0 |
| `_sparse_mla_split_k_kernel` | sm_121 | 3.9.0 | a58016f786d55ee384a2fbae101a96f0399ff021 | 6 | 3 |  | 3 |  |  | 110,336 | 超 8,960 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_sparse_mla_split_k_kernel` | sm_121 | 3.9.0 | 起不来·内存 | 110,336 | 超 8,960 | num_warps=4 num_stages=2 | 共享内存要 110336 字节，上限 101376，超出 8960 | faults/cases/F13.py::test_prefill[8-fp8_ds_mla] |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | 起不来·内存（会跳过） | 109,568 | 超 8,192 | num_warps=2 num_ctas=1 num_stages=2 | 共享内存要 109568 字节，上限 101376，超出 8192 | faults/cases/F13.py::test_prefill[192-fp8_ds_mla] |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | 起不来·内存（会跳过） | 118,784 | 超 17,408 | num_warps=2 num_ctas=1 num_stages=3 | 共享内存要 118784 字节，上限 101376，超出 17408 | faults/cases/F13.py::test_prefill[192-fp8_ds_mla] |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | 起不来·内存（会跳过） | 109,824 | 超 8,448 | num_warps=4 num_ctas=1 num_stages=2 | 共享内存要 109824 字节，上限 101376，超出 8448 | faults/cases/F13.py::test_prefill[192-fp8_ds_mla] |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | 起不来·内存（会跳过） | 110,336 | 超 8,960 | num_warps=4 num_ctas=1 num_stages=3 | 共享内存要 110336 字节，上限 101376，超出 8960 | faults/cases/F13.py::test_prefill[192-fp8_ds_mla] |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | 起不来·内存（会跳过） | 166,144 | 超 64,768 | num_warps=1 num_ctas=1 num_stages=3 | 要 166,144 字节，上限 101,376，超 64,768。越过上限的是 triton_sparse_mla.py:652 换排法用的临时空间 256（page，64 i32）；triton_sparse_mla.py:628 的缓冲 q_tail 2,048（存 1 份，每份 16x64 bf16）；triton_sparse_mla.py:627 的缓冲 q3 4,096（存 1 份，每份 16x128 bf16）；triton_sparse_mla.py:625 的缓冲 q2 4,096（存 1 份，每份 16x128 bf16）；triton_sparse_mla.py:623 的缓冲 q1 4,096（存 1 份，每份 16x128 bf16）；triton_sparse_mla.py:621 的缓冲 q0 4,096（存 1 份，每份 16x128 bf16）；triton_sparse_mla.py:253 的缓冲  16,384（存 2 份，每份 64x64 bf16）；triton_sparse_mla.py:220 的缓冲  32,768（存 2 份，每份 64x128 bf16）。垫在下面的是 triton_sparse_mla.py:220 的缓冲  32,768（存 2 份，每份 64x128 bf16）；triton_sparse_mla.py:220 的缓冲  32,768（存 2 份，每份 64x128 bf16）；triton_sparse_mla.py:220 的缓冲  32,768（存 2 份，每份 64x128 bf16）。 | faults/cases/F13.py::test_prefill[192-bf16] |
| `_sparse_mla_fwd_split_dim_kernel` | sm_121 | 3.9.0 | 起不来·内存（会跳过） | 167,936 | 超 66,560 | num_warps=2 num_ctas=1 num_stages=3 | 共享内存要 167936 字节，上限 101376，超出 66560 | faults/cases/F13.py::test_prefill[192-bf16] |
| `_sparse_mla_fused_kernel` | sm_121 | 3.9.0 | 起不来·内存 | 110,336 | 超 8,960 | num_warps=4 num_stages=2 | 共享内存要 110336 字节，上限 101376，超出 8960 | faults/cases/F13.py::test_decode[1-6-fp8_ds_mla] |
| `_sparse_mla_fused_kernel` | sm_121 | 3.9.0 | 起不来·内存 | 110,336 | 超 8,960 | num_warps=4 num_stages=2 | 共享内存要 110336 字节，上限 101376，超出 8960 | faults/cases/F13.py::test_decode[1-16-fp8_ds_mla] |
| `_sparse_mla_split_k_kernel` | sm_121 | 3.9.0 | 起不来·内存 | 110,336 | 超 8,960 | num_warps=4 num_stages=2 | 共享内存要 110336 字节，上限 101376，超出 8960 | faults/cases/F13.py::test_decode[8-6-fp8_ds_mla] |
| `_sparse_mla_split_k_kernel` | sm_121 | 3.9.0 | 起不来·内存 | 110,336 | 超 8,960 | num_warps=4 num_stages=2 | 共享内存要 110336 字节，上限 101376，超出 8960 | faults/cases/F13.py::test_decode[8-16-fp8_ds_mla] |

