体检没过。6 格里有 3 处问题：
- gfx1100（Triton 3.6.0）32x8x128:32768:16：起不来·编译。CompilationError: at 53:22:
    seq_len_prefix = tl.load(kv_indptr + 1) - kv_start

    offs_r = tl.arange(0, ROWS)
    offs_hg = offs_r // ROW_Q
    offs_qrow = offs_r % ROW_Q
    q_idx = cur_m_tile * ROW_Q + offs_qrow
    mask_q = q_idx < seq_len_extend
    cur_head = cur_kv_head * KV_GROUP + offs_hg

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq_
                      ^
NameError('Lq_ is not defined')
candidate.py:543 _fwd_split_kernel[(kv_head_num, num_m_tiles, num_splits)](
- gfx1100（Triton 3.6.0）32x8x128:32768:64：起不来·编译。CompilationError: at 53:22:
    seq_len_prefix = tl.load(kv_indptr + 1) - kv_start

    offs_r = tl.arange(0, ROWS)
    offs_hg = offs_r // ROW_Q
    offs_qrow = offs_r % ROW_Q
    q_idx = cur_m_tile * ROW_Q + offs_qrow
    mask_q = q_idx < seq_len_extend
    cur_head = cur_kv_head * KV_GROUP + offs_hg

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq_
                      ^
NameError('Lq_ is not defined')
candidate.py:543 _fwd_split_kernel[(kv_head_num, num_m_tiles, num_splits)](
- gfx1100（Triton 3.6.0）32x8x128:32768:256：起不来·编译。CompilationError: at 53:22:
    seq_len_prefix = tl.load(kv_indptr + 1) - kv_start

    offs_r = tl.arange(0, ROWS)
    offs_hg = offs_r // ROW_Q
    offs_qrow = offs_r % ROW_Q
    q_idx = cur_m_tile * ROW_Q + offs_qrow
    mask_q = q_idx < seq_len_extend
    cur_head = cur_kv_head * KV_GROUP + offs_hg

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq_
                      ^
NameError('Lq_ is not defined')
candidate.py:543 _fwd_split_kernel[(kv_head_num, num_m_tiles, num_splits)](
起得来的格子里，离上限最近的：gfx1100 24x4x256:4096:64 要 32,768 字节，还剩 32,768；gfx1100 28x4x128:4096:64 要 16,384 字节，还剩 49,152；gfx1100 32x8x128:4096:64:4 要 16,384 字节，还剩 49,152