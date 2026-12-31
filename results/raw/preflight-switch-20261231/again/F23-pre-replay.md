用的 Triton（完整版本号）：3.9.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

参数是照录的：在 gfx950（Triton 3.9.0，SGLang ac20f5cb2ccf5c9f1c3601a7cd11161692505402） 上选好的，原样拿来编。
不同的启动 166 次：起得来 135，压线 0，起不来·内存 0，起不来·编译 31，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_activate_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 256 | 还剩 163,584 | 0 |
| `_build_expert_blocks` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 16 | 还剩 163,824 | 0 |
| `_chunk_counts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 2,048 | 还剩 161,792 | 0 |
| `_chunk_prefix` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 128 | 还剩 163,712 | 0 |
| `_combine` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_down_reduce_tiny` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 6 | 6 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_expert` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 9 | 9 |  |  |  |  | 21,760 | 还剩 142,080 | 0 |
| `_expert_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 10 | 4 |  |  | 6 |  | 0 | 还剩 163,840 | 0 |
| `_expert_tiles` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 10 | 10 |  |  |  |  | 10,816 | 还剩 153,024 | 0 |
| `_front_end` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_front_split` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 5 | 5 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_prepare_routes` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prepare_tickets` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_reduce_parts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 12 | 12 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_router` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_router_and_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 8 | 8 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_linear` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 2 | 2 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_scaled_experts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 34 | 20 |  |  | 14 |  | 52,736 | 还剩 111,104 | 0 |
| `_scatter_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_routes` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 24 | 24 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_split` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_shared_finish` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 7 |  |  |  | 7 |  | — | — | 0 |
| `_shared_reduce` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 7 | 3 |  |  | 4 |  | 8,192 | 还剩 155,648 | 0 |
| `_w13_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 52,224 | 还剩 111,616 | 0 |
| `_w2_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 16,384 | 还剩 147,456 | 2 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_shared_reduce` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 6:10: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 35:16: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 33:19: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 33:19: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 33:19: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 15:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False waves_per_eu=2 | CompilationError: at 18:25: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_reduce` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 6:10: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 15:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False waves_per_eu=2 | CompilationError: at 18:25: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_reduce` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 6:10: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 15:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False waves_per_eu=2 | CompilationError: at 18:25: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_reduce` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 6:10: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 35:16: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 35:16: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 35:16: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |

