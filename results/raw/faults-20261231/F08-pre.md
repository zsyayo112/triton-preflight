不同的启动 8 次：起得来 2，压线 0，起不来·内存 6，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | sm_120 | 3.6.0 | 573c075fef769908952bee069a9b1aa80474501d | 8 | 2 |  | 6 |  |  | 131,072 | 超 29,696 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_fwd_kernel` | sm_120 | 3.6.0 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:108、148 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:84 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | faults/cases/F08.py::test_context_attention[128-True] |
| `_fwd_kernel` | sm_120 | 3.6.0 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:108、148 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:84 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | faults/cases/F08.py::test_context_attention[128-False] |
| `_fwd_kernel` | sm_120 | 3.6.0 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:108、148 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:84 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | faults/cases/F08.py::test_context_attention[96-True] |
| `_fwd_kernel` | sm_120 | 3.6.0 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:108、148 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:84 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | faults/cases/F08.py::test_context_attention[96-False] |
| `_fwd_kernel` | sm_120 | 3.6.0 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:108、148 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:84 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | faults/cases/F08.py::test_context_attention[80-True] |
| `_fwd_kernel` | sm_120 | 3.6.0 | 起不来·内存 | 131,072 | 超 29,696 | num_warps=8 num_stages=1 | 要 131,072 字节，上限 101,376，超 29,696。越过上限的是 prefill_attention.py:108、148 的缓冲 k、v 65,536（存 1 份，每份 128x128 f32）。垫在下面的是 prefill_attention.py:84 的缓冲 q 65,536（存 1 份，每份 128x128 f32）。 | faults/cases/F08.py::test_context_attention[80-False] |

