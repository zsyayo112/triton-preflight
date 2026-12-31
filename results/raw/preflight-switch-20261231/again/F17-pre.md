用的 Triton（完整版本号）：3.6.0+git42270451。

不同的启动 6 次：起得来 0，压线 0，起不来·内存 0，起不来·编译 6，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 8361561c24a58df6404bb8c9aea0f7d516b046c1 | 6 |  |  |  | 6 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 起不来·编译 | — | — | num_warps=4 | RuntimeError: PassManager::run failed …… cache_move.py:98:0: note: Pipeline failed while executing [`TritonAMDGPUCanonicalizePointers` on 'tt.func' operation: @store_cache_4d_kernel]: reproducer generated at `std::errs, please share the repr | test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4D::test_store_cache_4d_dtype_bf16 |
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 起不来·编译 | — | — | num_warps=4 | RuntimeError: PassManager::run failed …… cache_move.py:98:0: note: Pipeline failed while executing [`TritonAMDGPUCanonicalizePointers` on 'tt.func' operation: @store_cache_4d_kernel]: reproducer generated at `std::errs, please share the repr | test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4D::test_store_cache_4d_dtype_fp8_e5m2 |
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 起不来·编译 | — | — | num_warps=4 | RuntimeError: PassManager::run failed …… cache_move.py:98:0: note: Pipeline failed while executing [`TritonAMDGPUCanonicalizePointers` on 'tt.func' operation: @store_cache_4d_kernel]: reproducer generated at `std::errs, please share the repr | test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4D::test_store_cache_4d_int32_loc |
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 起不来·编译 | — | — | num_warps=4 | RuntimeError: PassManager::run failed …… cache_move.py:98:0: note: Pipeline failed while executing [`TritonAMDGPUCanonicalizePointers` on 'tt.func' operation: @store_cache_4d_kernel]: reproducer generated at `std::errs, please share the repr | test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4D::test_store_cache_4d_int64_loc |
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 起不来·编译 | — | — | num_warps=4 | RuntimeError: PassManager::run failed …… cache_move.py:98:0: note: Pipeline failed while executing [`TritonAMDGPUCanonicalizePointers` on 'tt.func' operation: @store_cache_4d_kernel]: reproducer generated at `std::errs, please share the repr | test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4D::test_store_cache_4d_ps1_byte_identical |
| `store_cache_4d_kernel` | gfx942 | 3.6.0+git42270451 | 起不来·编译 | — | — | num_warps=4 | RuntimeError: PassManager::run failed …… cache_move.py:98:0: note: Pipeline failed while executing [`TritonAMDGPUCanonicalizePointers` on 'tt.func' operation: @store_cache_4d_kernel]: reproducer generated at `std::errs, please share the repr | test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4D::test_store_cache_4d_v_head_dim_differs |

