用的 Triton（完整版本号）：3.9.0+gitaad2a60d。

不同的启动 6 次：起得来 4，压线 0，起不来·内存 0，起不来·编译 2，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_90 = 132（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `fused_moe_kernel` | sm_90 | 3.9.0+gitaad2a60d | 08b9ec6c1d0618bd368c0a87a120167d27179e70 | 6 | 4 |  |  | 2 |  | 74,752 | 还剩 157,696 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `fused_moe_kernel` | sm_90 | 3.9.0+gitaad2a60d | 起不来·编译 | — | — | num_warps=4 num_stages=2 | CompilationError: at 281:51: …… too many indices for tensor of rank 0 | F25.py::test_block_fp8[64-swap] |
| `fused_moe_kernel` | sm_90 | 3.9.0+gitaad2a60d | 起不来·编译 | — | — | num_warps=4 num_stages=2 | CompilationError: at 281:51: …… too many indices for tensor of rank 0 | F25.py::test_block_fp8[128-swap] |

