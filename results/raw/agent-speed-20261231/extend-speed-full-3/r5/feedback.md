体检没过。6 格里有 4 处问题：
- gfx1100（Triton 3.6.0）32x8x128:32768:16：起不来·编译。TypeError: dynamic_func() missing 1 required positional argument: 'head_num'
candidate.py:557 _fwd_split_kernel[(m_blocks, head_num, split_count)](
- gfx1100（Triton 3.6.0）32x8x128:32768:64：起不来·编译。TypeError: dynamic_func() missing 1 required positional argument: 'head_num'
candidate.py:557 _fwd_split_kernel[(m_blocks, head_num, split_count)](
- gfx1100（Triton 3.6.0）24x4x256:4096:64：起不来·编译。TypeError: dynamic_func() missing 1 required positional argument: 'head_num'
candidate.py:557 _fwd_split_kernel[(m_blocks, head_num, split_count)](
- gfx1100（Triton 3.6.0）28x4x128:4096:64：起不来·编译。TypeError: dynamic_func() missing 1 required positional argument: 'head_num'
candidate.py:557 _fwd_split_kernel[(m_blocks, head_num, split_count)](
起得来的格子里，离上限最近的：gfx1100 32x8x128:32768:256 要 16,384 字节，还剩 49,152；gfx1100 32x8x128:4096:64:4 要 16,384 字节，还剩 49,152