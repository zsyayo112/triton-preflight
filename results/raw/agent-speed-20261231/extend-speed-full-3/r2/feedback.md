体检没过。6 格里有 5 处问题：
- gfx1100（Triton 3.6.0）32x8x128:32768:16：起不来·编译。CompilationError: at 121:4:

        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 因果段只让 split 0 算，量最多 BLOCK_M 个 token，可忽略
    if split == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:530 _fwd_split_kernel[(head_num, num_splits, n_m_tiles)](
- gfx1100（Triton 3.6.0）32x8x128:32768:64：起不来·编译。CompilationError: at 121:4:

        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 因果段只让 split 0 算，量最多 BLOCK_M 个 token，可忽略
    if split == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:530 _fwd_split_kernel[(head_num, num_splits, n_m_tiles)](
- gfx1100（Triton 3.6.0）32x8x128:32768:256：起不来·编译。CompilationError: at 121:4:

        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 因果段只让 split 0 算，量最多 BLOCK_M 个 token，可忽略
    if split == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:530 _fwd_split_kernel[(head_num, num_splits, n_m_tiles)](
- gfx1100（Triton 3.6.0）24x4x256:4096:64：起不来·编译。CompilationError: at 121:4:

        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 因果段只让 split 0 算，量最多 BLOCK_M 个 token，可忽略
    if split == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:530 _fwd_split_kernel[(head_num, num_splits, n_m_tiles)](
- gfx1100（Triton 3.6.0）28x4x128:4096:64：起不来·编译。CompilationError: at 121:4:

        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 因果段只让 split 0 算，量最多 BLOCK_M 个 token，可忽略
    if split == 0:
    ^
AssertionError('initial value for `start_n` is of type int32[], but the then block redefines it as int64[]')
candidate.py:530 _fwd_split_kernel[(head_num, num_splits, n_m_tiles)](
起得来的格子里，离上限最近的：gfx1100 32x8x128:4096:64:4 要 16,384 字节，还剩 49,152