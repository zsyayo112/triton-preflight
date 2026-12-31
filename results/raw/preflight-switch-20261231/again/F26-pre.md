用的 Triton（完整版本号）：3.0.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 2 次：起得来 0，压线 1，起不来·内存 1，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_fwd_grouped_kernel_stage1` | gfx942 | 3.0.0 | c36736c841f735aa3a03bfa0db52c9d603c5fb49 | 1 |  | 1 |  |  |  | 65,536 | 还剩 0 | 116 |
| `_fwd_grouped_kernel_stage2` | gfx942 | 3.0.0 | c36736c841f735aa3a03bfa0db52c9d603c5fb49 | 1 |  |  | 1 |  |  | 131,072 | 超 65,536 | 116 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_fwd_grouped_kernel_stage1` | gfx942 | 3.0.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_stages=1 waves_per_eu=4 matrix_instr_nonkdim=16 kpack=2 |  | F26.py::test_v2_lite[1] |
| `_fwd_grouped_kernel_stage2` | gfx942 | 3.0.0 | 起不来·内存 | 131,072 | 超 65,536 | num_warps=8 num_stages=1 waves_per_eu=4 matrix_instr_nonkdim=16 kpack=2 | 共享内存要 131072 字节，上限 65536，超出 65536 | F26.py::test_v2_lite[1] |

