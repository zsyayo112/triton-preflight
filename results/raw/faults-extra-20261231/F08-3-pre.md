不同的启动 61 次：起得来 54，压线 0，起不来·内存 7，起不来·编译 0，没结论 0。
没结论占 0.0%。
另有 2 个用例没跑完，里面没截到的启动不在上面。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_align_window_kv_kernel` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 1 | 1 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_copy_unified_indices_kernel` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 2 | 2 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_fwd_grouped_kernel_stage1` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 10 | 10 |  |  |  |  | 89,088 | 还剩 12,288 | 0 |
| `_fwd_kernel` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 26 | 19 |  | 7 |  |  | 163,840 | 超 62,464 | 0 |
| `_fwd_kernel_stage1` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 10 | 10 |  |  |  |  | 2,048 | 还剩 99,328 | 0 |
| `_fwd_kernel_stage2` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 7 | 7 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_fwd_kernel_unified` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 3 | 3 |  |  |  |  | 65,536 | 还剩 35,840 | 0 |
| `get_num_kv_splits_triton` | sm_120 | 3.7.1 | 8c7ec05287904d88854d9fb5bcbe1a5181282b5e | 2 | 2 |  |  |  |  | 16 | 还剩 101,360 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:105、145 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:81 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_context_attention |
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:105、145 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:81 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_context_attention |
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:105、145 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:81 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_context_attention |
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:105、145 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:81 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_context_attention |
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:105、145 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:81 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_context_attention |
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:105、145 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:81 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_context_attention |
| `_fwd_kernel` | sm_120 | 3.7.1 | 起不来·内存 | 163,840 | 超 62,464 | num_warps=8 num_stages=1 | 共享内存要 163840 字节，上限 101376，超出 62464 | test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_extend_attention |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_extend_attention_int32_kv_indices_above_2g | sm_120 | 3.7.1 | 用例没跑完：内存超过 9000 MB |
| test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_extend_attention_sliding_window | sm_120 | 3.7.1 | 用例没跑完：内存超过 9000 MB |

