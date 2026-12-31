注意：缺 aiter，这 1 个文件没查全，用到它的用例都算没结论：test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py。把和目标机器一样的那一份放进 PYTHONPATH，换一个 --out 再查一遍。

用的 Triton（完整版本号）：3.9.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 171 次：起得来 141，压线 0，起不来·内存 12，起不来·编译 18，没结论 0。
起不来的里面有 12 次只在 triton.autotune 试档位时启动过：真卡上会被拒、换下一档，不会挂服务。表里标了「会跳过」。
没结论占 0.0%。
另有 10 个用例没跑完，里面没截到的启动不在上面。
核心数按：gfx950 = 256（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_activate_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_build_expert_blocks` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 16 | 还剩 163,824 | 0 |
| `_chunk_counts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 2,048 | 还剩 161,792 | 0 |
| `_chunk_prefix` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 64 | 还剩 163,776 | 0 |
| `_combine` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_down_reduce_tiny` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_expert` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 1,280 | 还剩 162,560 | 0 |
| `_expert_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 8 | 2 |  |  | 6 |  | 0 | 还剩 163,840 | 0 |
| `_expert_tiles` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 33,264 | 还剩 130,576 | 0 |
| `_experts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 8 | 8 |  |  |  |  | 34,816 | 还剩 129,024 | 0 |
| `_front_split` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 24 | 12 |  | 12 |  |  | 270,272 | 超 106,432 | 33 |
| `_merge_quant_kernel` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 6 | 6 |  |  |  |  | 16,384 | 还剩 147,456 | 0 |
| `_merge_topk_attn_out_kernel` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 5 | 5 |  |  |  |  | 2,048 | 还剩 161,792 | 0 |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 7 |  |  |  | 7 |  | — | — | 0 |
| `_padded_down` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prepare` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prepare_tickets` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_prologue` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 32,768 | 还剩 131,072 | 0 |
| `_reduce_parts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 7 | 7 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_router` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_router_and_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 5 | 5 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_linear` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 9 | 9 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_router_project_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 16,384 | 还剩 147,456 | 0 |
| `_router_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_router_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 8,192 | 还剩 155,648 | 0 |
| `_scaled_experts` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 12 | 10 |  |  | 2 |  | 10,880 | 还剩 152,960 | 0 |
| `_scatter` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 3 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_scatter_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_and_quantize` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_select_and_up` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_fused_up` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 8 | 8 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_select_routes` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 11 | 11 |  |  |  |  | 1,024 | 还剩 162,816 | 0 |
| `_shared_down` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 4 | 4 |  |  |  |  | 4,096 | 还剩 159,744 | 0 |
| `_shared_finish` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 |  |  |  | 1 |  | — | — | 0 |
| `_shared_reduce` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 3 | 1 |  |  | 2 |  | 8,192 | 还剩 155,648 | 0 |
| `_static_single_down` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_stream_paired_down` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_token_local_down` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 2 | 2 |  |  |  |  | 0 | 还剩 163,840 | 0 |
| `_w13_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 52,224 | 还剩 111,616 | 0 |
| `_w2_projection` | gfx950 | 3.9.0 | ac20f5cb2ccf5c9f1c3601a7cd11161692505402 | 1 | 1 |  |  |  |  | 16,384 | 还剩 147,456 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_ep_nonlocal_routes_produce_zero |
| `_scaled_experts` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 17:12: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_ep_nonlocal_routes_produce_zero |
| `_shared_finish` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 35:16: …… AttributeError("'shared_memory_descriptor' object has no attribute '_reinterpret'") | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_ep_nonlocal_routes_produce_zero |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 15:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False waves_per_eu=2 | CompilationError: at 18:25: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_reduce` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 6:10: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 15:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False waves_per_eu=2 | CompilationError: at 18:25: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_shared_reduce` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 6:10: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False | CompilationError: at 15:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_expert_projection` | gfx950 | 3.9.0 | 起不来·编译 | — | — | enable_fp_fusion=False waves_per_eu=2 | CompilationError: at 18:25: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=4 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=4 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=8 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=8 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[16] |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=4 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=4 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=8 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=8 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[64] |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=4 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=4 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 202,688 | 超 38,848 | num_warps=8 num_ctas=1 num_stages=4 | 共享内存要 202688 字节，上限 163840，超出 38848 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_gqa_share_sparse_decode_kernel_impl` | gfx950 | 3.9.0 | 起不来·内存（会跳过） | 270,272 | 超 106,432 | num_warps=8 num_ctas=1 num_stages=5 | 共享内存要 270272 字节，上限 163840，超出 106432 | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_nvfp4_decode_matches_dequantized_cache[512] |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-32] |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-128] |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-512] |
| `_nvfp4_sparse_decode_kernel` | gfx950 | 3.9.0 | 起不来·编译 | — | — |  | CompilationError: at 96:17: …… 里层：AttributeError: 'shared_memory_descriptor' object has no attribute '_reinterpret' | test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-512] |

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_family_matches_reference | gfx950 | 3.9.0 | 用例没跑完：内存超过 4000 MB |
| test/registered/kernels/ops/moe/test_gluon_moe_gfx950.py::TestGluonMoeGfx950::test_tp8_m32768_raw_partials_beyond_2gib | gfx950 | 3.9.0 | 用例没跑完：RuntimeError: [enforce fail at alloc_cpu.cpp:127] err == 0. DefaultCPUAllocator: can't allocate memory: you tried to allocate 17179869184 bytes. Error cod |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-32] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-64] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-128] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8-512] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:123 要用 aiter.get_hip_quant） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-32] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-64] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-128] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |
| test/registered/kernels/ops/attention/test_minimax_nvfp4_sparse_decode.py::test_gluon_decode_hands_o_proj_the_separate_quant_bytes[fp8_per_token-512] | gfx950 | 3.9.0 | 用例没跑完：缺 aiter，请装和目标机器一样的那一份（test_minimax_nvfp4_sparse_decode.py:127 要用 aiter.per_token_quant_hip） |

