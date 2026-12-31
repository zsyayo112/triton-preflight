用的 Triton（完整版本号）：3.0.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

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
| `_per_token_group_quant_fp8` | gfx942 | 3.0.0 | 起不来·编译 | — | — | num_warps=1 num_stages=1 | CompilationError: at 36:10: …… 里层：AssertionError: fp8e4nv data type is not supported on CUDA arch < 89 | F27.py::test_block_fp8[1] |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.0.0 | 起不来·编译 | — | — |  | CompilationError: at 59:12: …… 里层：AssertionError: fp8e4nv data type is not supported on CUDA arch < 89 | F27.py::test_block_fp8[1] |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.0.0 | 起不来·编译 | — | — |  | CompilationError: at 59:12: …… 里层：AssertionError: fp8e4nv data type is not supported on CUDA arch < 89 | F27.py::test_block_fp8[512] |

