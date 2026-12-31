用的 Triton（完整版本号）：3.8.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 36 次：起得来 32，压线 2，起不来·内存 2，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_decode_score_kernel` | gfx942 | 3.8.0 | 08fc290f48a865f2cd0b9cf7a90f5a1c44dc0bd1 | 4 |  | 2 | 2 |  |  | 131,072 | 超 65,536 | 0 |
| `_local_candidates` | gfx942 | 3.8.0 | 08fc290f48a865f2cd0b9cf7a90f5a1c44dc0bd1 | 8 | 8 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_merge_candidates` | gfx942 | 3.8.0 | 08fc290f48a865f2cd0b9cf7a90f5a1c44dc0bd1 | 8 | 8 |  |  |  |  | 0 | 还剩 65,536 | 0 |
| `_score_shard` | gfx942 | 3.8.0 | 08fc290f48a865f2cd0b9cf7a90f5a1c44dc0bd1 | 16 | 16 |  |  |  |  | 32,768 | 还剩 32,768 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_decode_score_kernel` | gfx942 | 3.8.0 | 起不来·内存 | 131,072 | 超 65,536 | num_warps=4 num_ctas=1 num_stages=1 | 共享内存要 131072 字节，上限 65536，超出 65536 | test/registered/amd/test_minimax_indexer_cp.py::TestMiniMaxIndexerCP::test_sharded_selection_matches_the_native_selector |
| `_decode_score_kernel` | gfx942 | 3.8.0 | 起不来·内存 | 131,072 | 超 65,536 | num_warps=4 num_ctas=1 num_stages=1 | 共享内存要 131072 字节，上限 65536，超出 65536 | test/registered/amd/test_minimax_indexer_cp.py::TestMiniMaxIndexerCP::test_sharded_selection_matches_the_native_selector |
| `_decode_score_kernel` | gfx942 | 3.8.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_ctas=1 num_stages=1 |  | test/registered/amd/test_minimax_indexer_cp.py::TestMiniMaxIndexerCP::test_sharded_selection_matches_the_native_selector |
| `_decode_score_kernel` | gfx942 | 3.8.0 | 压线 | 65,536 | 还剩 0 | num_warps=4 num_ctas=1 num_stages=1 |  | test/registered/amd/test_minimax_indexer_cp.py::TestMiniMaxIndexerCP::test_sharded_selection_matches_the_native_selector |

