用的 Triton（完整版本号）：3.7.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 5 次：起得来 5，压线 0，起不来·内存 0，起不来·编译 0，没结论 0。
没结论占 0.0%。
另有 2 个用例没跑完，里面没截到的启动不在上面。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `store_cache_4d_kernel` | gfx942 | 3.7.0 | 8eaffdf382e06b7dc50fc5c76cc5aad9c36bb0e4 | 5 | 5 |  |  |  |  | 0 | 还剩 65,536 | 0 |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4DThroughSetKVBuffer::test_integration_ps1 | gfx942 | 3.7.0 | 用例没跑完：ModuleNotFoundError: No module named 'aiter.ops.triton.gemm'（quark_w4a4_mxfp4.py:32） |
| test/registered/unit/mem_cache/test_store_cache_4d.py::TestStoreCache4DThroughSetKVBuffer::test_integration_ps64 | gfx942 | 3.7.0 | 用例没跑完：ModuleNotFoundError: No module named 'aiter.ops.triton.gemm'（quark_w4a4_mxfp4.py:32） |

