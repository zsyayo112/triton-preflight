不同的启动 4 次：起得来 0，压线 0，起不来·内存 4，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | sm_120 | 3.5.1 | 046b29be1601e019ea1f9b835bb34de4bd0f8646 | 4 |  |  | 4 |  |  | 114,688 | 超 13,312 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | sm_120 | 3.5.1 | 起不来·内存 | 114,688 | 超 13,312 | num_warps=8 num_stages=1 | 共享内存要 114688 字节，上限 101376，超出 13312 | faults/cases/F06.py::test_extend_attention[head256] |
| `_fwd_kernel` | sm_120 | 3.5.1 | 起不来·内存 | 114,688 | 超 13,312 | num_warps=8 num_stages=1 | 共享内存要 114688 字节，上限 101376，超出 13312 | faults/cases/F06.py::test_extend_attention[head256] |
| `_fwd_kernel` | sm_120 | 3.5.1 | 起不来·内存 | 106,496 | 超 5,120 | num_warps=8 num_stages=1 | 共享内存要 106496 字节，上限 101376，超出 5120 | faults/cases/F06.py::test_extend_attention[mla] |
| `_fwd_kernel` | sm_120 | 3.5.1 | 起不来·内存 | 106,496 | 超 5,120 | num_warps=8 num_stages=1 | 共享内存要 106496 字节，上限 101376，超出 5120 | faults/cases/F06.py::test_extend_attention[mla] |

