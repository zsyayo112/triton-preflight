注意：缺 aiter，这 1 个文件没查全，用到它的用例都算没结论：test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py。把和目标机器一样的那一份放进 PYTHONPATH，换一个 --out 再查一遍。

用的 Triton（完整版本号）：3.9.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 42 次：起得来 30，压线 0，起不来·内存 12，起不来·编译 0，没结论 0。
起不来的里面有 12 次只在 triton.autotune 试档位时启动过：真卡上会被拒、换下一档，不会挂服务。表里标了「会跳过」。
没结论占 0.0%。
另有 8 个用例没跑完，里面没截到的启动不在上面。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 1.0.1 | 24 | 12 |  | 12 |  |  | 270,272 | 超 106,432 | 33 |
| `_merge_quant_kernel` | gfx950 | 3.9.0 | 1.0.1 | 6 | 6 |  |  |  |  | 16,384 | 还剩 147,456 | 0 |
| `_merge_topk_attn_out_kernel` | gfx950 | 3.9.0 | 1.0.1 | 5 | 5 |  |  |  |  | 2,048 | 还剩 161,792 | 0 |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 1.0.1 | 7 | 7 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=4 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=4 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=8 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=8 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=4 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=4 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=8 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=8 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=4 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=4 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=8 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=8 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-32] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-64] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-128] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-512] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-32] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-64] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-128] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-512] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |

