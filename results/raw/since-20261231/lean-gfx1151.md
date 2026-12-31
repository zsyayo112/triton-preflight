用的 Triton（完整版本号）：3.7.0+amd.rocm7.2.0.git89002410。

参数是照录的：在 gfx1151（Triton 3.6.0，SGLang 1.0.1） 上选好的，原样拿来编。
不同的启动 3 次：起得来 0，压线 0，起不来·内存 3，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx1151 = 20（真卡读数，见 sgl-project/sglang#48969；AMD 官方模拟器里也是）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_lean_attention_decode_kernel` | gfx1151 | 3.7.0+amd.rocm7.2.0.git89002410 | 1.0.1 | 3 |  |  | 3 |  |  | 66,048 | 超 512 | 180 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_lean_attention_decode_kernel` | gfx1151 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·内存 | 66,048 | 超 512 | num_warps=4 num_stages=2 | 要 66,048 字节，上限 65,536，超 512。越过上限的是 decode_attention.py:1842、1889 换排法用的临时空间 512（k、offs_buf_v，1x128 i32、128x1 i32）。垫在下面的是 decode_attention.py:1894 的缓冲 v 32,768（存 1 份，每份 128x128 f16）；decode_attention.py:1842 的缓冲 k 32,768（存 1 份，每份 128x128 f16）。 | test/registered/kernels/ops/attention/test_lean_attention.py::TestLeanAttentionParity::test_paged_kv_parity |
| `_lean_attention_decode_kernel` | gfx1151 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·内存 | 66,048 | 超 512 | num_warps=4 num_stages=2 | 要 66,048 字节，上限 65,536，超 512。越过上限的是 decode_attention.py:1842、1889 换排法用的临时空间 512（k、offs_buf_v，1x128 i32、128x1 i32）。垫在下面的是 decode_attention.py:1894 的缓冲 v 32,768（存 1 份，每份 128x128 f16）；decode_attention.py:1842 的缓冲 k 32,768（存 1 份，每份 128x128 f16）。 | test/registered/kernels/ops/attention/test_lean_attention.py::TestLeanAttentionParity::test_paged_kv_parity |
| `_lean_attention_decode_kernel` | gfx1151 | 3.7.0+amd.rocm7.2.0.git89002410 | 起不来·内存 | 66,048 | 超 512 | num_warps=4 num_stages=2 | 要 66,048 字节，上限 65,536，超 512。越过上限的是 decode_attention.py:1842、1889 换排法用的临时空间 512（k、offs_buf_v，1x128 i32、128x1 i32）。垫在下面的是 decode_attention.py:1894 的缓冲 v 32,768（存 1 份，每份 128x128 f16）；decode_attention.py:1842 的缓冲 k 32,768（存 1 份，每份 128x128 f16）。 | test/registered/kernels/ops/attention/test_lean_attention.py::TestLeanAttentionParity::test_paged_kv_parity |

