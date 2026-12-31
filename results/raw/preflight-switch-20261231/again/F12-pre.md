用的 Triton（完整版本号）：3.7.0。
注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。

不同的启动 13 次：起得来 4，压线 0，起不来·内存 9，起不来·编译 0，没结论 0。
没结论占 0.0%。
没有中断的用例。
核心数按：gfx942 = 304（规格表的 CU 数，待真卡核对）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `_rowmajor_partial` | gfx942 | 3.7.0 | 1d758d9548a713fbe4248b9c299f4b5bb16517e2 | 10 | 1 |  | 9 |  |  | 98,304 | 超 32,768 | 0 |
| `_sum_partials` | gfx942 | 3.7.0 | 1d758d9548a713fbe4248b9c299f4b5bb16517e2 | 3 | 3 |  |  |  |  | 0 | 还剩 65,536 | 0 |

## 起不来、压线、没结论的

| 算子 | 显卡 | Triton | 结论 | 要几字节 | 离上限 | 启动选项 | 说明 | 哪来的 |
|---|---|---|---|---|---|---|---|---|
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:261 的缓冲 b 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:258 的缓冲 a 65,536（存 2 份，每份 64x256 bf16）。 | F12.py::test_muse_spark_dense[8192-4096-64] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=8 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:261 的缓冲 b 32,768（存 2 份，每份 128x64 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:258 的缓冲 a 65,536（存 2 份，每份 128x128 bf16）。 | F12.py::test_muse_spark_dense[8192-4096-128] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:258 的缓冲 a 32,768（存 2 份，每份 64x128 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:261 的缓冲 b 65,536（存 2 份，每份 128x128 bf16）。 | F12.py::test_muse_spark_dense[4608-8192-64] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=8 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:261 的缓冲 b 32,768（存 2 份，每份 128x64 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:258 的缓冲 a 65,536（存 2 份，每份 128x128 bf16）。 | F12.py::test_muse_spark_dense[4608-8192-128] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:270 的缓冲 b 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:269 的缓冲 a 65,536（存 2 份，每份 64x256 bf16）。 | F12.py::test_muse_spark_dense[8192-2048-64] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 81,920 | 超 16,384 | num_warps=8 num_stages=3 matrix_instr_nonkdim=16 | 要 81,920 字节，上限 65,536，超 16,384。越过上限的是 bf16_tiled_small_m_gemm.py:261 的缓冲 b 16,384（存 2 份，每份 128x32 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:258 的缓冲 a 65,536（存 2 份，每份 128x128 bf16）。 | F12.py::test_muse_spark_dense[8192-2048-128] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=4 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:270 的缓冲 b 32,768（存 2 份，每份 256x32 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:269 的缓冲 a 65,536（存 2 份，每份 64x256 bf16）。 | F12.py::test_muse_spark_dense[8192-1024-64] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 81,920 | 超 16,384 | num_warps=4 num_stages=3 matrix_instr_nonkdim=16 | 要 81,920 字节，上限 65,536，超 16,384。越过上限的是 bf16_tiled_small_m_gemm.py:270 的缓冲 b 16,384（存 2 份，每份 128x32 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:269 的缓冲 a 65,536（存 2 份，每份 128x128 bf16）。 | F12.py::test_muse_spark_dense[8192-1024-128] |
| `_rowmajor_partial` | gfx942 | 3.7.0 | 起不来·内存 | 98,304 | 超 32,768 | num_warps=8 num_stages=3 matrix_instr_nonkdim=16 | 要 98,304 字节，上限 65,536，超 32,768。越过上限的是 bf16_tiled_small_m_gemm.py:261 的缓冲 b 32,768（存 2 份，每份 128x64 bf16）。垫在下面的是 bf16_tiled_small_m_gemm.py:258 的缓冲 a 65,536（存 2 份，每份 128x128 bf16）。 | F12.py::test_muse_spark_dense[4096-8192-128] |

