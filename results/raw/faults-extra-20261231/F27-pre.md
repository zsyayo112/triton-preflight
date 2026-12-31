不同的启动 3 次：起得来 0，压线 0，起不来·内存 0，起不来·编译 3，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_per_token_group_quant_fp8` | gfx942 | 3.0.0 | efc52f85e2d5c9b31545d4092f2b361b6ff04d67 | 1 |  |  |  | 1 |  | — | — | 0 |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.0.0 | efc52f85e2d5c9b31545d4092f2b361b6ff04d67 | 2 |  |  |  | 2 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_per_token_group_quant_fp8` | gfx942 | 3.0.0 | 起不来·编译 | — | — | num_warps=1 num_stages=1 | CompilationError: at 36:10: …… 里层：AssertionError: fp8e4nv data type is not supported on CUDA arch < 89 | faults/cases/F27.py::test_block_fp8[1] |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.0.0 | 起不来·编译 | — | — |  | CompilationError: at 59:12: …… 里层：AssertionError: fp8e4nv data type is not supported on CUDA arch < 89 | faults/cases/F27.py::test_block_fp8[1] |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.0.0 | 起不来·编译 | — | — |  | CompilationError: at 59:12: …… 里层：AssertionError: fp8e4nv data type is not supported on CUDA arch < 89 | faults/cases/F27.py::test_block_fp8[512] |

