用的 Triton（完整版本号）：3.8.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 6 次：起得来 2，压线 0，起不来·内存 4，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_linear_k_group_partials` | gfx942 | 3.8.0 | e7808030a7a561f228cd2ff562e980348c7ffbbe | 4 |  |  | 4 |  |  | 98,304 | 超 32,768 | 0 |
| `_linear_k_group_sum` | gfx942 | 3.8.0 | e7808030a7a561f228cd2ff562e980348c7ffbbe | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_linear_k_group_partials` | gfx942 | 3.8.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 enable_fp_fusion=False | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 inkling2_linear.py:104 的缓冲 w 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 inkling2_linear.py:99 的缓冲 x 65,536（存 2 份，每份 64x256 bf16）。 | F10.py::test_router[65] |
| `_linear_k_group_partials` | gfx942 | 3.8.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 enable_fp_fusion=False | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 inkling2_linear.py:104 的缓冲 w 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 inkling2_linear.py:99 的缓冲 x 65,536（存 2 份，每份 64x256 bf16）。 | F10.py::test_router[65] |
| `_linear_k_group_partials` | gfx942 | 3.8.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 enable_fp_fusion=False | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 inkling2_linear.py:104 的缓冲 w 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 inkling2_linear.py:99 的缓冲 x 65,536（存 2 份，每份 64x256 bf16）。 | F10.py::test_router[96] |
| `_linear_k_group_partials` | gfx942 | 3.8.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 enable_fp_fusion=False | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 inkling2_linear.py:104 的缓冲 w 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 inkling2_linear.py:99 的缓冲 x 65,536（存 2 份，每份 64x256 bf16）。 | F10.py::test_router[96] |

