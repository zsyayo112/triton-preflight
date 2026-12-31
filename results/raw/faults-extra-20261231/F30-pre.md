不同的启动 3 次：起得来 1，压线 0，起不来·内存 0，起不来·编译 2，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_80 = 108（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_moe_sum_reduce_kernel` | sm_80 | 3.4.0 | 8cd344586e09669432d35c678b7cc208c0a6f47e | 1 | 1 |  |  |  |  | 0 | 还剩 166,912 | 0 |
| `fused_moe_kernel` | sm_80 | 3.4.0 | 8cd344586e09669432d35c678b7cc208c0a6f47e | 2 |  |  |  | 2 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `fused_moe_kernel` | sm_80 | 3.4.0 | 起不来·编译 | — | — | num_warps=4 num_stages=2 | RuntimeError: PassManager::run failed …… fused_moe.py:318:0: note: Pipeline failed while executing [`TritonGPURemoveLayoutConversions` on 'builtin.module' operation]: reproducer generated at `std::errs, please share the reproducer above with | faults/cases/F30.py::test_one_config |
| `fused_moe_kernel` | sm_80 | 3.4.0 | 起不来·编译 | — | — | num_warps=4 num_stages=2 | RuntimeError: PassManager::run failed …… fused_moe.py:318:0: note: Pipeline failed while executing [`TritonGPURemoveLayoutConversions` on 'builtin.module' operation]: reproducer generated at `std::errs, please share the reproducer above with | faults/cases/F30.py::test_one_config |

