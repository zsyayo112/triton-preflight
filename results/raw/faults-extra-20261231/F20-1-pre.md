不同的启动 4 次：起得来 2，压线 0，起不来·内存 0，起不来·编译 2，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_per_token_group_quant_fp8` | gfx942 | 3.2.0 | 57f99608f4fdea03e0450f51a6fcabe726409f25 | 1 | 1 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `compute_m_num_tiles_indptr` | gfx942 | 3.2.0 | 57f99608f4fdea03e0450f51a6fcabe726409f25 | 1 | 1 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `grouped_gemm_triton_kernel` | gfx942 | 3.2.0 | 57f99608f4fdea03e0450f51a6fcabe726409f25 | 2 |  |  |  | 2 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `grouped_gemm_triton_kernel` | gfx942 | 3.2.0 | 起不来·编译 | — | — |  | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b8', 'fp8e5', 'fp8e5b16')") | faults/cases/F20.py::test_deepseek_v3[w13] |
| `grouped_gemm_triton_kernel` | gfx942 | 3.2.0 | 起不来·编译 | — | — |  | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b8', 'fp8e5', 'fp8e5b16')") | faults/cases/F20.py::test_deepseek_v3[w2] |

