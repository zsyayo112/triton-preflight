不同的启动 50 次：起得来 50，压线 0，起不来·内存 0，起不来·编译 0，没结论 0。
没结论占 0.0%。
另有 1 个用例没跑完，里面没截到的启动不在上面。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_copy_unified_indices_kernel` | sm_120 | 3.7.1 | 0be4816eaafb09624afde8b80aa6c55abfcaaaed | 1 | 1 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_fwd_grouped_kernel_stage1` | sm_120 | 3.7.1 | 0be4816eaafb09624afde8b80aa6c55abfcaaaed | 8 | 8 |  |  |  |  | 89,088 | 还剩 12,288 | 0 |
| `_fwd_kernel` | sm_120 | 3.7.1 | 0be4816eaafb09624afde8b80aa6c55abfcaaaed | 25 | 25 |  |  |  |  | 81,920 | 还剩 19,456 | 0 |
| `_fwd_kernel_stage1` | sm_120 | 3.7.1 | 0be4816eaafb09624afde8b80aa6c55abfcaaaed | 8 | 8 |  |  |  |  | 2,048 | 还剩 99,328 | 0 |
| `_fwd_kernel_stage2` | sm_120 | 3.7.1 | 0be4816eaafb09624afde8b80aa6c55abfcaaaed | 6 | 6 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `_fwd_kernel_unified` | sm_120 | 3.7.1 | 0be4816eaafb09624afde8b80aa6c55abfcaaaed | 2 | 2 |  |  |  |  | 65,536 | 还剩 35,840 | 0 |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| test/registered/attention/test_triton_attention_kernels.py::TestTritonAttention::test_extend_attention_sliding_window | sm_120 | 3.7.1 | 用例没跑完：内存超过 9000 MB |

