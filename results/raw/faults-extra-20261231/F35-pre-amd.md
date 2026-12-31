不同的启动 16 次：起得来 10，压线 2，起不来·内存 1，起不来·编译 3，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_align_scan_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 435ab537cde015d50e6d9963341a2027df45c1b1 | 2 | 2 |  |  |  |  | 64 | 还剩 65,472 | 0 |
| `_combine_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 435ab537cde015d50e6d9963341a2027df45c1b1 | 2 | 2 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_down_bf16_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 435ab537cde015d50e6d9963341a2027df45c1b1 | 3 |  | 2 | 1 |  |  | 98,304 | 超 32,768 | 0 |
| `_gl_up_swiglu_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 435ab537cde015d50e6d9963341a2027df45c1b1 | 3 |  |  |  | 3 |  | — | — | 0 |
| `_route_tokens_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 435ab537cde015d50e6d9963341a2027df45c1b1 | 2 | 2 |  |  |  |  | 8,192 | 还剩 57,344 | 0 |
| `_scatter_bf16_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 435ab537cde015d50e6d9963341a2027df45c1b1 | 4 | 4 |  |  |  |  | 0 | 还剩 65,536 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_gl_up_swiglu_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·编译 | — | — | num_warps=4 | CompilationError: at 35:4: …… 里层：AttributeError: 'HIPOptions' object has no attribute 'enable_iisan' | faults/cases/F35.py::TestMagi2MoeQualityGate::test_paths_by_request |
| `_down_bf16_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=8 num_stages=3 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 magi2_moe_triton.py:88 的缓冲 x 32,768（存 2 份，每份 128x64 bf16）。垫在下面的是 magi2_moe_triton.py:89 的缓冲 y 65,536（存 2 份，每份 256x64 bf16）。 | faults/cases/F35.py::TestMagi2MoeQualityGate::test_paths_by_request |
| `_gl_up_swiglu_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·编译 | — | — | num_warps=4 | CompilationError: at 35:4: …… 里层：AttributeError: 'HIPOptions' object has no attribute 'enable_iisan' | faults/cases/F35.py::TestMagi2MoeRanked::test_head_dim_128 |
| `_down_bf16_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 压线 | 65,536 | 还剩 0 | num_warps=8 num_stages=3 |  | faults/cases/F35.py::TestMagi2MoeRanked::test_head_dim_128 |
| `_gl_up_swiglu_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·编译 | — | — | num_warps=4 | CompilationError: at 35:4: …… 里层：AttributeError: 'HIPOptions' object has no attribute 'enable_iisan' | faults/cases/F35.py::TestMagi2MoeRanked::test_past_the_align_limit |
| `_down_bf16_kernel` | gfx942 | 3.7.0+amd.rocm7.2.0.git89002410 | 压线 | 65,536 | 还剩 0 | num_warps=8 num_stages=3 |  | faults/cases/F35.py::TestMagi2MoeRanked::test_past_the_align_limit |

