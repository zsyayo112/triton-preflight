体检没过。6 格里有 2 处问题：
- gfx1100（Triton 3.6.0）24x4x256:4096:64：起不来·编译。CompilationError: at 55:13:
    split_id = pid2 % SPLITS1
    cur_kv_head = pid2 // SPLITS1

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
             ^
arange's range must be a power of 2
candidate.py:876 _extend_split_gqa_kernel[(batch_size, num_m_tiles, kv_head_num * SPLITS1)](
- gfx1100（Triton 3.6.0）28x4x128:4096:64：起不来·编译。CompilationError: at 55:13:
    split_id = pid2 % SPLITS1
    cur_kv_head = pid2 // SPLITS1

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
             ^
arange's range must be a power of 2
candidate.py:876 _extend_split_gqa_kernel[(batch_size, num_m_tiles, kv_head_num * SPLITS1)](
起得来的格子里，离上限最近的：gfx1100 32x8x128:32768:64 要 32,768 字节，还剩 32,768；gfx1100 32x8x128:32768:256 要 32,768 字节，还剩 32,768；gfx1100 32x8x128:4096:64:4 要 32,768 字节，还剩 32,768