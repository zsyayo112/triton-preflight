体检没过。6 格里有 5 处问题：
- gfx1100（Triton 3.6.0）32x8x128:32768:16：起不来·编译。CompilationError: at 80:4:
        v = tl.load(
            V_Buffer
            + offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :],
            mask=mask_n[:, None] & mask_dv[None, :],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    if sp == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:491 _fwd_kernel_split[(base_tiles, num_splits)](
- gfx1100（Triton 3.6.0）32x8x128:32768:64：起不来·编译。CompilationError: at 80:4:
        v = tl.load(
            V_Buffer
            + offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :],
            mask=mask_n[:, None] & mask_dv[None, :],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    if sp == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:491 _fwd_kernel_split[(base_tiles, num_splits)](
- gfx1100（Triton 3.6.0）32x8x128:32768:256：起不来·编译。CompilationError: at 80:4:
        v = tl.load(
            V_Buffer
            + offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :],
            mask=mask_n[:, None] & mask_dv[None, :],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    if sp == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:491 _fwd_kernel_split[(base_tiles, num_splits)](
- gfx1100（Triton 3.6.0）24x4x256:4096:64：起不来·编译。CompilationError: at 23:13:
    tile = tl.program_id(0)
    sp = tl.program_id(1)
    cur_kv_head = tile // num_m_tiles
    cur_block_m = tile % num_m_tiles
    ROWS: tl.constexpr = BLOCK_M * HG

    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr + 1) - q_start
    kv_start = tl.load(kv_indptr)
    prefix_len = tl.load(kv_indptr + 1) - kv_start

    offs_m = tl.arange(0, ROWS)
             ^
arange's range must be a power of 2
candidate.py:491 _fwd_kernel_split[(base_tiles, num_splits)](
- gfx1100（Triton 3.6.0）28x4x128:4096:64：起不来·编译。CompilationError: at 23:13:
    tile = tl.program_id(0)
    sp = tl.program_id(1)
    cur_kv_head = tile // num_m_tiles
    cur_block_m = tile % num_m_tiles
    ROWS: tl.constexpr = BLOCK_M * HG

    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr + 1) - q_start
    kv_start = tl.load(kv_indptr)
    prefix_len = tl.load(kv_indptr + 1) - kv_start

    offs_m = tl.arange(0, ROWS)
             ^
arange's range must be a power of 2
candidate.py:491 _fwd_kernel_split[(base_tiles, num_splits)](
起得来的格子里，离上限最近的：gfx1100 32x8x128:4096:64:4 要 16,384 字节，还剩 49,152