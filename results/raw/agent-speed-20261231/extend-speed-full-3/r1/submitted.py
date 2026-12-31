<<<...SEARCH
def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):
    """返回 (BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps)"""
    return triton.next_power_of_2(Lq), triton.next_power_of_2(Lv), 64, 64, 4
=======
def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):
    """返回 (BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps)"""
    return triton.next_power_of_2(Lq), triton.next_power_of_2(Lv), 64, 64, 4


_SPLIT_NUM = 8


@triton.jit
def _fwd_kernel_split(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    Out_Partial,
    Out_LSE,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    k_scale,
    v_scale,
    kv_group_num,
    stride_qbs,
    stride_qh,
    stride_kbs,
    stride_kh,
    stride_vbs,
    stride_vh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_pos,
    stride_pot,
    stride_poh,
    stride_lse_s,
    stride_lse_t,
    stride_lse_h,
    num_splits,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # 单请求 fast path：网格 (head, split, m_block)，前缀按 split 均分
    cur_head = tl.program_id(0)
    split_id = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    split_size = (cur_seq_len_prefix + num_splits - 1) // num_splits
    prefix_start = split_id * split_size
    prefix_end = tl.minimum(prefix_start + split_size, cur_seq_len_prefix)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    row_idx = cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m

    if prefix_start >= cur_seq_len_prefix:
        # 空段：只写 -inf 的 LSE，combine 会跳过
        lse_offs = (
            row_idx * stride_lse_t + cur_head * stride_lse_h + split_id * stride_lse_s
        )
        tl.store(
            Out_LSE + lse_offs,
            tl.full([BLOCK_M], float("-inf"), tl.float32),
            mask=mask_m,
        )
        return

    offs_q = row_idx[:, None] * stride_qbs + cur_head * stride_qh + offs_d[None, :]
    q = tl.load(
        Q_Extend + offs_q, mask=(mask_m[:, None]) & (mask_d[None, :]), other=0.0
    )

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    # stage 1: 本段的 prefix
    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < prefix_end
        final_mask = mask_m[:, None] & mask_n[None, :]

        offs_kv_loc = tl.load(
            kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
            mask=mask_n,
            other=0,
        ).to(tl.int64)

        offs_buf_k = (
            offs_kv_loc[None, :] * stride_buf_kbs
            + cur_kv_head * stride_buf_kh
            + offs_d[:, None]
        )
        k = tl.load(
            K_Buffer + offs_buf_k,
            mask=(mask_n[None, :]) & (mask_d[:, None]),
            other=0.0,
        )
        qk = tl.dot(q.to(k.dtype), k)
        qk *= sm_scale * k_scale
        qk = tl.where(final_mask, qk, float("-inf"))

        row_max = tl.max(qk, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)

        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(
            V_Buffer + offs_buf_v,
            mask=mask_n[:, None] & (mask_dv[None, :]),
            other=0.0,
        )
        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot * v_scale
        e_max = n_e_max

    # stage 2: 因果的 extend 部分，只交给最后一段做
    if split_id == num_splits - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_block_m_end
            final_mask = mask_m[:, None] & mask_n[None, :]
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (
                start_n + offs_n[None, :]
            )
            final_mask &= mask_causual

            offs_k = (
                (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(
                K_Extend + offs_k, mask=(mask_n[None, :]) & (mask_d[:, None]), other=0.0
            )
            qk = tl.dot(q, k, out_dtype=tl.float32)
            qk *= sm_scale
            qk = tl.where(final_mask, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            offs_v = (
                (cur_seq_extend_start_idx + start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Extend + offs_v, mask=mask_n[:, None] & (mask_dv[None, :]), other=0.0
            )
            dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot
            e_max = n_e_max

    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    out_acc = acc / deno_safe[:, None]
    lse = tl.where(no_kv, float("-inf"), e_max + tl.log(deno_safe))

    offs_po = (
        row_idx[:, None] * stride_pot
        + cur_head * stride_poh
        + offs_dv[None, :]
        + split_id * stride_pos
    )
    tl.store(
        Out_Partial + offs_po,
        out_acc,
        mask=(mask_m[:, None]) & (mask_dv[None, :]),
    )
    offs_lse = (
        row_idx * stride_lse_t + cur_head * stride_lse_h + split_id * stride_lse_s
    )
    tl.store(Out_LSE + offs_lse, lse, mask=mask_m)


@triton.jit
def _combine_split_kernel(
    Out_Partial,
    Out_LSE,
    O_Extend,
    stride_pos,
    stride_pot,
    stride_poh,
    stride_lse_s,
    stride_lse_t,
    stride_lse_h,
    stride_obs,
    stride_oh,
    num_splits,
    seq_len,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    cur_head = tl.program_id(1)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < seq_len
    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    m_run = tl.full([BLOCK_C], float("-inf"), tl.float32)
    num = tl.zeros([BLOCK_C], dtype=tl.float32)
    den = tl.zeros([BLOCK_C, BLOCK_DV], dtype=tl.float32)

    for s in range(0, num_splits):
        lse_s = tl.load(
            Out_LSE
            + offs_c * stride_lse_t
            + cur_head * stride_lse_h
            + s * stride_lse_s,
            mask=mask_c,
            other=float("-inf"),
        )
        acc_s = tl.load(
            Out_Partial
            + offs_c[:, None] * stride_pot
            + cur_head * stride_poh
            + offs_d[None, :]
            + s * stride_pos,
            mask=(lse_s != float("-inf"))[:, None] & mask_d[None, :],
            other=0.0,
        )
        new_m = tl.maximum(m_run, lse_s)
        new_m = tl.where(new_m == float("-inf"), 0.0, new_m)
        w_old = tl.exp(m_run - new_m)
        w_new = tl.exp(lse_s - new_m)
        num = num * w_old + w_new
        den = den * w_old[:, None] + acc_s * w_new[:, None]
        m_run = new_m

    out = den / tl.where(num == 0.0, 1.0, num)[:, None]
    offs_o = (
        offs_c[:, None] * stride_obs + cur_head * stride_oh + offs_d[None, :]
    )
    tl.store(
        O_Extend + offs_o,
        out.to(O_Extend.dtype.element_ty),
        mask=(mask_c[:, None]) & (mask_d[None, :]),
    )
>>>>>>> REPLACE
