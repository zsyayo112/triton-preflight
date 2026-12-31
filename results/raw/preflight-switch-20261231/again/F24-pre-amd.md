用的 Triton（完整版本号）：3.7.0+amd.rocm7.2.0.git89002410。

不同的启动 2 次：起得来 0，压线 0，起不来·内存 0，起不来·编译 2，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `gluon_gdn_chunk_prefill_prepare_gfx950` | gfx950 | 3.7.0+amd.rocm7.2.0.git89002410 | 434a5904afc10ab038e2ee244b36d3fef81ccac3 | 1 |  |  |  | 1 |  | — | — | 0 |
| `gluon_kda_paged_prefill_prepare_gfx950` | gfx950 | 3.7.0+amd.rocm7.2.0.git89002410 | 434a5904afc10ab038e2ee244b36d3fef81ccac3 | 1 |  |  |  | 1 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `gluon_gdn_chunk_prefill_prepare_gfx950` | gfx950 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·编译 | — | — | num_warps=4 llvm_fn_attrs=amdgpu-sched-strategy=max-ilp | 启动参数没被接受。KeyError: 'Keyword argument llvm_fn_attrs was specified but unrecognised' | F24.py::test_gdn_prefill |
| `gluon_kda_paged_prefill_prepare_gfx950` | gfx950 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·编译 | — | — | num_warps=4 llvm_fn_attrs=amdgpu-sched-strategy=max-ilp | 启动参数没被接受。KeyError: 'Keyword argument llvm_fn_attrs was specified but unrecognised' | F24.py::test_kda_prefill |

