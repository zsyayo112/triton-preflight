用的 Triton（完整版本号）：3.2.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 10 次：起得来 5，压线 2，起不来·内存 3，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_per_token_group_quant_fp8` | gfx942 | 3.2.0 | e868d0b60eb2d435c5599165f787bca06bdc9c3d | 1 | 1 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.2.0 | e868d0b60eb2d435c5599165f787bca06bdc9c3d | 2 |  | 2 |  |  |  | 65,536 | 还剩 0 | 0 |
| `_w8a8_block_fp8_matmul_unrolledx4` | gfx942 | 3.2.0 | e868d0b60eb2d435c5599165f787bca06bdc9c3d | 3 |  |  | 3 |  |  | 212,992 | 超 147,456 | 2154 |
| `fused_moe_kernel` | gfx942 | 3.2.0 | e868d0b60eb2d435c5599165f787bca06bdc9c3d | 4 | 4 |  |  |  |  | 32,768 | 还剩 32,768 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_w8a8_block_fp8_matmul_unrolledx4` | gfx942 | 3.2.0 | 起不来·内存 | 212,992 | 超 147,456 | num_warps=4 num_stages=3 | 共享内存要 212992 字节，上限 65536，超出 147456 | F28.py::test_linear[1536-7168-1] |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.2.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=3 |  | F28.py::test_linear[1536-7168-4096] |
| `_w8a8_block_fp8_matmul_unrolledx4` | gfx942 | 3.2.0 | 起不来·内存 | 212,992 | 超 147,456 | num_warps=4 num_stages=3 | 共享内存要 212992 字节，上限 65536，超出 147456 | F28.py::test_linear[7168-2048-1] |
| `_w8a8_block_fp8_matmul` | gfx942 | 3.2.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=3 |  | F28.py::test_linear[7168-2048-4096] |
| `_w8a8_block_fp8_matmul_unrolledx4` | gfx942 | 3.2.0 | 起不来·内存 | 212,992 | 超 147,456 | num_warps=4 num_stages=3 | 共享内存要 212992 字节，上限 65536，超出 147456 | F28.py::test_linear[512-7168-4096] |

