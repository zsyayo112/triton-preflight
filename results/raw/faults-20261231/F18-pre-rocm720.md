不同的启动 4 次：起得来 0，压线 0，起不来·内存 0，起不来·编译 4，没结论 0。
没结论占 0.0%。
另有 1 个用例没跑完，里面没截到的启动不在上面。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | gfx950 | 3.4.0+rocm7.2.0.git0cace8d2 | 5d12280ae75bfe63dcf68701559f1e0c654f8250 | 4 |  |  |  | 4 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | gfx950 | 3.4.0+rocm7.2.0.git0cace8d2 | 起不来·编译 | — | — | num_warps=8 num_stages=1 waves_per_eu=1 matrix_instr_nonkdim=16 kpack=2 | 启动参数没被接受。AssertionError: gfx950 only accepts kpack == 1 | faults/cases/F18.py::TestVerifySharedKV::test_qwen3_5_fp8_kv_cache |
| `_fwd_kernel` | gfx950 | 3.4.0+rocm7.2.0.git0cace8d2 | 起不来·编译 | — | — | num_warps=8 num_stages=1 waves_per_eu=1 matrix_instr_nonkdim=16 kpack=2 | 启动参数没被接受。AssertionError: gfx950 only accepts kpack == 1 | faults/cases/F18.py::TestVerifySharedKV::test_qwen3_5_tp_shapes |
| `_fwd_kernel` | gfx950 | 3.4.0+rocm7.2.0.git0cace8d2 | 起不来·编译 | — | — | num_warps=8 num_stages=1 waves_per_eu=1 matrix_instr_nonkdim=16 kpack=2 | 启动参数没被接受。AssertionError: gfx950 only accepts kpack == 1 | faults/cases/F18.py::TestVerifySharedKV::test_qwen3_5_tp_shapes |
| `_fwd_kernel` | gfx950 | 3.4.0+rocm7.2.0.git0cace8d2 | 起不来·编译 | — | — | num_warps=8 num_stages=1 waves_per_eu=1 matrix_instr_nonkdim=16 kpack=2 | 启动参数没被接受。AssertionError: gfx950 only accepts kpack == 1 | faults/cases/F18.py::TestVerifySharedKV::test_qwen3_5_tp_shapes |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| faults/cases/F18.py::TestVerifySharedKV::test_qwen3_5_fp8_kv_cache | gfx950 | 3.4.0+rocm7.2.0.git0cace8d2 | 用例没跑完：Exception: retry() exceed maximum number of retries.（common.py:3427） |

