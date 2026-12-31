不同的启动 11 次：起得来 2，压线 0，起不来·内存 0，起不来·编译 9，没结论 0。
起不来的里面有 2 次只在 triton.autotune 试档位时启动过：真卡上会被拒、换下一档，不会挂服务。表里标了「会跳过」。
没结论占 0.0%。
另有 2 个用例没跑完，里面没截到的启动不在上面。
核心数按：sm_80 = 108（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_fp8_quantize_kernel` | sm_80 | 3.6.0 | 3079157175305062eeba48c4dd13fa010f7f5abe | 1 |  |  |  | 1 |  | — | — | 0 |
| `_per_tensor_quant_mla_fp8_stage1` | sm_80 | 3.6.0 | 3079157175305062eeba48c4dd13fa010f7f5abe | 2 | 2 |  |  |  |  | 16 | 还剩 166,896 | 0 |
| `_per_tensor_quant_mla_fp8_stage2` | sm_80 | 3.6.0 | 3079157175305062eeba48c4dd13fa010f7f5abe | 2 |  |  |  | 2 |  | — | — | 0 |
| `_per_token_group_quant_fp8_hopper_moe_mn_major` | sm_80 | 3.6.0 | 3079157175305062eeba48c4dd13fa010f7f5abe | 2 |  |  |  | 2 |  | — | — | 0 |
| `_per_token_group_quant_mla_deep_gemm_masked_fp8` | sm_80 | 3.6.0 | 3079157175305062eeba48c4dd13fa010f7f5abe | 2 |  |  |  | 2 |  | — | — | 0 |
| `_static_quant_fp8` | sm_80 | 3.6.0 | 3079157175305062eeba48c4dd13fa010f7f5abe | 2 |  |  |  | 2 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_static_quant_fp8` | sm_80 | 3.6.0 | 起不来·编译 | — | — | num_warps=8 num_stages=1 | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_static_quant_fp8[bf16] |
| `_static_quant_fp8` | sm_80 | 3.6.0 | 起不来·编译 | — | — | num_warps=8 num_stages=1 | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_static_quant_fp8[fp32] |
| `_fp8_quantize_kernel` | sm_80 | 3.6.0 | 起不来·编译 | — | — | num_warps=4 num_stages=2 | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_fp8_quantize |
| `_per_tensor_quant_mla_fp8_stage2` | sm_80 | 3.6.0 | 起不来·编译 | — | — |  | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_per_tensor_quant_mla[bf16] |
| `_per_tensor_quant_mla_fp8_stage2` | sm_80 | 3.6.0 | 起不来·编译 | — | — |  | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_per_tensor_quant_mla[fp32] |
| `_per_token_group_quant_mla_deep_gemm_masked_fp8` | sm_80 | 3.6.0 | 起不来·编译 | — | — |  | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_masked_mla[bf16] |
| `_per_token_group_quant_mla_deep_gemm_masked_fp8` | sm_80 | 3.6.0 | 起不来·编译 | — | — |  | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_masked_mla[fp32] |
| `_per_token_group_quant_fp8_hopper_moe_mn_major` | sm_80 | 3.6.0 | 起不来·编译（会跳过） | — | — | num_warps=2 num_ctas=1 num_stages=3 | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_hopper_moe[bf16] |
| `_per_token_group_quant_fp8_hopper_moe_mn_major` | sm_80 | 3.6.0 | 起不来·编译（会跳过） | — | — | num_warps=2 num_ctas=1 num_stages=3 | CompilationError: at 1:0: …… ValueError("type fp8e4nv not supported in this architecture. The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')") | faults/cases/F32.py::test_hopper_moe[fp32] |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| faults/cases/F32.py::test_hopper_moe[bf16] | sm_80 | 3.6.0 | 用例没跑完：RuntimeError: 这一档编译不过（shadow.py:254） |
| faults/cases/F32.py::test_hopper_moe[fp32] | sm_80 | 3.6.0 | 用例没跑完：RuntimeError: 这一档编译不过（shadow.py:254） |

