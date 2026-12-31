用的 Triton（完整版本号）：3.9.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 337 次：起得来 325，压线 0，起不来·内存 12，起不来·编译 0，没结论 0。
起不来的里面有 12 次只在 triton.autotune 试档位时启动过：真卡上会被拒、换下一档，不会挂服务。表里标了「会跳过」。
没结论占 0.0%。
另有 11 个用例没跑完，里面没截到的启动不在上面。
其中 8 个是入口自己报错、没走到启动：可能是这组参数在这张卡上配不出来，也可能是影子里的数据是假的。文件和行号在后面。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_activate_quantize` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 3 | 3 |  |  |  |  | 256 | 还剩 163,584 | 0 |
| `_build_expert_blocks` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 16 | 还剩 163,824 | 0 |
| `_chunk_counts` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 5 | 5 |  |  |  |  | 2,048 | 还剩 161,792 | 0 |
| `_chunk_prefix` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 5 | 5 |  |  |  |  | 128 | 还剩 163,712 | 0 |
| `_combine` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_down_reduce_tiny` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 7 | 7 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_expert` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 10 | 10 |  |  |  |  | 21,760 | 还剩 142,080 | 0 |
| `_expert_projection` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 18 | 18 |  |  |  |  | 65,536 | 还剩 98,304 | 8 |
| `_expert_tiles` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 14 | 14 |  |  |  |  | 33,264 | 还剩 130,576 | 0 |
| `_experts` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 8 | 8 |  |  |  |  | 34,816 | 还剩 129,024 | 0 |
| `_front_end` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_front_split` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 6 | 6 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 24 | 12 |  | 12 |  |  | 270,272 | 超 106,432 | 33 |
| `_merge_quant_kernel` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 6 | 6 |  |  |  |  | 16,384 | 还剩 147,456 | 0 |
| `_merge_topk_attn_out_kernel` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 5 | 5 |  |  |  |  | 2,048 | 还剩 161,792 | 0 |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 7 | 7 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_padded_down` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prepare` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prepare_routes` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prepare_tickets` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prologue` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 32,768 | 还剩 131,072 | 0 |
| `_reduce_parts` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 19 | 19 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_router` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 5 | 5 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_router_and_quantize` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 13 | 13 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_linear` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 11 | 11 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_project_quantize` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 3 | 3 |  |  |  |  | 16,384 | 还剩 147,456 | 0 |
| `_router_projection` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_router_quantize` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_scaled_experts` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 46 | 46 |  |  |  |  | 78,592 | 还剩 85,248 | 0 |
| `_scatter` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 3 | 3 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_scatter_quantize` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 2 | 2 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_and_quantize` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_select_and_up` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 1 | 1 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_fused_up` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 8 | 8 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_routes` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 35 | 35 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_split` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_shared_down` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_shared_finish` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 8 | 8 |  |  |  |  | 43,648 | 还剩 120,192 | 0 |
| `_shared_reduce` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 10 | 10 |  |  |  |  | 39,296 | 还剩 124,544 | 0 |
| `_static_single_down` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_stream_paired_down` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_token_local_down` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_w13_projection` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 52,224 | 还剩 111,616 | 0 |
| `_w2_projection` | gfx950 | 3.9.0 | 25d3a62f418f6abc8f273a74ec864cd7e4f4e319 | 4 | 4 |  |  |  |  | 16,384 | 还剩 147,456 | 2 |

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
| test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference | gfx950 | 3.9.0 | 入口自己报错，没走到启动：Timeout: 用例超时：用满 120 秒 CPU（__main__.py:79，raise Timeout(f'用例超时：用满 {self.cfg['test_sec']} 秒 CPU')） |
| test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_tp8_m32768_raw_partials_beyond_2gib | gfx950 | 3.9.0 | 用例没跑完：内存超过 9000 MB |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-16] | gfx950 | 3.9.0 | 用例没跑完：ModuleNotFoundError: No module named 'aiter.ops.triton.gemm'（quark_w4a4_mxfp4.py:168） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-32] | gfx950 | 3.9.0 | 用例没跑完：ModuleNotFoundError: No module named 'aiter.jit.module_quant'（<frozen importlib._bootstrap>:1324） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-64] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-128] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-512] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-32] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-64] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-128] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-512] | gfx950 | 3.9.0 | 入口自己报错，没走到启动：SystemExit: [aiter] build [module_quant] under aiter/jit/build/module_quant/build failed !!!!!!（aiter/jit/core.py:628，raise SystemExit(f'[aiter] bu |

