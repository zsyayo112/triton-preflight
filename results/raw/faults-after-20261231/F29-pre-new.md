用的 Triton（完整版本号）：3.5.1。

不同的启动 25 次：起得来 25，压线 0，起不来·内存 0，起不来·编译 0，没结论 0。
没结论占 0.0%。
另有 1 个用例没跑完，里面没截到的启动不在上面。
其中 1 个是入口自己报错、没走到启动：可能是这组参数在这张卡上配不出来，也可能是影子里的数据是假的。文件和行号在后面。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_combined_routing_compute` | sm_120 | 3.5.1 | de1a0afcbc7cc3c5bbe8a9f910999997ebf99f59 | 3 | 3 |  |  |  |  | 512 | 还剩 100,864 | 0 |
| `_combined_routing_memset` | sm_120 | 3.5.1 | de1a0afcbc7cc3c5bbe8a9f910999997ebf99f59 | 3 | 3 |  |  |  |  | 2,048 | 还剩 99,328 | 0 |
| `_matmul_ogs` | sm_120 | 3.5.1 | de1a0afcbc7cc3c5bbe8a9f910999997ebf99f59 | 6 | 6 |  |  |  |  | 16,384 | 还剩 84,992 | 0 |
| `_reduce_grouped` | sm_120 | 3.5.1 | de1a0afcbc7cc3c5bbe8a9f910999997ebf99f59 | 3 | 3 |  |  |  |  | 12,288 | 还剩 89,088 | 0 |
| `_sum_bitmatrix_rows` | sm_120 | 3.5.1 | de1a0afcbc7cc3c5bbe8a9f910999997ebf99f59 | 5 | 5 |  |  |  |  | 512 | 还剩 100,864 | 0 |
| `_topk_forward` | sm_120 | 3.5.1 | de1a0afcbc7cc3c5bbe8a9f910999997ebf99f59 | 5 | 5 |  |  |  |  | 512 | 还剩 100,864 | 0 |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| F29.py::test_gpt_oss[8192] | sm_120 | 3.5.1 | 入口自己报错，没走到启动：AssertionError: （triton_kernels/matmul_ogs_details/opt_flags.py:218，assert num_stages >= 1） |

