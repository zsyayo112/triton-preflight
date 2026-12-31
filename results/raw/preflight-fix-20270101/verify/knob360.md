用的 Triton（完整版本号）：3.6.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 10 次：起得来 9，压线 0，起不来·内存 0，起不来·编译 1，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_dcp_lse_combine_kernel` | gfx950 | 3.6.0 | 1.0.1 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_mla_window_sparse_indices_kernel` | gfx950 | 3.6.0 | 1.0.1 | 8 | 8 |  |  |  |  | 8 | 还剩 163,832 | 0 |
| `_sparse_mla_fused_kernel` | gfx950 | 3.6.0 | 1.0.1 | 1 |  |  |  | 1 |  | — | — | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_sparse_mla_fused_kernel` | gfx950 | 3.6.0 | 起不来·编译 | — | — | num_warps=4 num_stages=2 | CompilationError: at 111:14: …… AttributeError("'str' object has no attribute 'type'") | test/registered/kernels/ops/attention/test_triton_mla_window_dcp.py::test_ring_rows_read_as_the_request_window |

