用的 Triton（完整版本号）：3.8.0。

不同的启动 2 次：起得来 1，压线 0，起不来·内存 0，起不来·编译 1，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_86 = 82（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `set_kv_buffer_prefix_valid_tiled` | sm_86 | 3.8.0 | 9241f85d054f83213046343b2f7510ec5165ff1f | 1 | 1 |  |  |  |  | 0 | 还剩 101,376 | 0 |
| `set_kv_buffer_prefix_valid_tiled_fp8` | sm_86 | 3.8.0 | 9241f85d054f83213046343b2f7510ec5165ff1f | 1 |  |  |  | 1 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `set_kv_buffer_prefix_valid_tiled_fp8` | sm_86 | 3.8.0 | 起不来·编译 | — | — | num_warps=4 num_stages=2 | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | F31.py::test_commit[scale] |

