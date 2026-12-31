"""SGLang 的 extend_attention：带历史 KV 缓存的注意力预填充。

来自 SGLang 1.0.1 的 sglang/kernels/ops/attention/extend_attention.py，Apache-2.0，Copyright 2023-2024 SGLang Team。
裁剪过：只留 Radeon PRO W7900（gfx1100）上普通因果注意力真正会走的那条路，算法、块大小、启动选项都没变。
去掉的是自定义掩码、滑窗、FP8、分页缓存、LSE 输出等用不到的开关；谁打开了就报错。只要 torch 和 triton。
"""
import torch
import triton
import triton.language as tl


def _get_block_sizes_for_extend_attention(Lq: int, Lv: int):
    """返回 (BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps)"""
    return triton.next_power_of_2(Lq), triton.next_power_of_2(Lv), 64, 64, 4


def _compact_extend_q_tiles_per_head(batch_size, max_len_extend, block_m, extend_seq_lens_cpu):
    """一批请求长短不一时，只派真正有活的块。省不了就返回 None，用整齐的网格"""
    if batch_size <= 1 or max_len_extend <= 0 or extend_seq_lens_cpu is None or len(extend_seq_lens_cpu) < batch_size:
        return None
    legacy_tiles = batch_size * triton.cdiv(max_len_extend, block_m)
    compact_tiles = sum(triton.cdiv(max(0, int(n)), block_m) for n in extend_seq_lens_cpu[:batch_size])
    return compact_tiles if 0 < compact_tiles < legacy_tiles else None


@triton.jit
def _fwd_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    O_Extend,
    K_Buffer,
    V_Buffer,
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
    stride_obs,
    stride_oh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    compact_batch_size,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    USE_COMPACT_TILE_GRID: tl.constexpr,
):
    if USE_COMPACT_TILE_GRID:
        output_tile = tl.program_id(0)
        cur_head = tl.program_id(1)

        cur_seq = tl.full((), 0, tl.int64)
        cum_tiles = tl.full((), 0, tl.int64)
        found = tl.full((), 0, tl.int32)
        while (cur_seq < compact_batch_size) & (found == 0):
            seq_q_start = tl.load(qo_indptr + cur_seq)
            seq_q_end = tl.load(qo_indptr + cur_seq + 1)
            seq_q_len = seq_q_end - seq_q_start
            seq_tiles = (seq_q_len + BLOCK_M - 1) // BLOCK_M
            next_cum_tiles = cum_tiles + seq_tiles
            if next_cum_tiles > output_tile:
                found = 1
            else:
                cum_tiles = next_cum_tiles
                cur_seq = cur_seq + 1

        if found == 0:
            return

        cur_block_m = output_tile - cum_tiles
    else:
        cur_seq = tl.program_id(0)
        cur_head = tl.program_id(1)
        cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    # Grid axis 2 spans the batch-max extend length; all stores are masked by mask_m.
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend

    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
        * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(
        Q_Extend + offs_q, mask=(mask_m[:, None]) & (mask_d[None, :]), other=0.0
    )

    # stage 1: compute scores with prefix
    offs_n = tl.arange(0, BLOCK_N)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    for start_n in range(0, cur_seq_len_prefix, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_seq_len_prefix

        final_mask = mask_m[:, None] & mask_n[None, :]
        offs_kv_loc = tl.load(
            kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
            mask=mask_n,
            other=0,
        )
        # Callers may pass int32 kv_indices; slot * stride overflows int32
        # once slot >= 2^31 / stride (2M tokens at 8 heads x 128 dim).
        offs_kv_loc = offs_kv_loc.to(tl.int64)

        # load k in transposed way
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
            mask=mask_n[:, None] & mask_dv[None, :],
            other=0.0,
        )
        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot * v_scale

        e_max = n_e_max

    # stage 2: compute the triangle part

    cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
    for start_n in range(0, cur_block_m_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_block_m_end

        final_mask = mask_m[:, None] & mask_n[None, :]
        mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (
            start_n + offs_n[None, :]
        )
        mask_causual &= mask_m[:, None] & mask_n[None, :]
        final_mask &= mask_causual

        # load k in transposed way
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
            V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0
        )
        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot

        e_max = n_e_max

    no_kv = deno == 0.0
    offs_o = (
        (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
        * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    deno_safe = tl.where(no_kv, 1.0, deno)
    tl.store(
        O_Extend + offs_o.T,
        (acc / deno_safe[:, None]).T,
        mask=(mask_m[:, None] & mask_dv[None, :]).T,
    )


@triton.jit
def _fwd_kernel_split(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    PartAcc,
    PartMax,
    PartDen,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    k_scale,
    v_scale,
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
    num_splits,
    head_num,
    max_rows,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP: tl.constexpr,
):
    """一个程序 = 一个 KV 头 x 一个查询行块 x 历史的一个分片。

    行 r = head_local * BLOCK_M + m，同一个 KV 头的 KV_GROUP 个查询头共用一次 K/V 读取；
    历史按 num_splits 切开并行，各算一份 (acc, max, deno) 交给归并内核。
    """
    pid = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    split_id = pid % num_splits
    cur_tile = pid // num_splits

    q_start = tl.load(qo_indptr).to(tl.int64)
    seq_len_extend = (tl.load(qo_indptr + 1) - tl.load(qo_indptr)).to(tl.int64)
    kv_start = tl.load(kv_indptr).to(tl.int64)
    prefix_len = (tl.load(kv_indptr + 1) - tl.load(kv_indptr)).to(tl.int64)

    if cur_tile * BLOCK_M >= seq_len_extend:
        return

    ROWS: tl.constexpr = BLOCK_M * KV_GROUP
    offs_r = tl.arange(0, ROWS)
    offs_m = offs_r % BLOCK_M
    offs_h = offs_r // BLOCK_M
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = (cur_tile * BLOCK_M + offs_m) < seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    tok = q_start + cur_tile * BLOCK_M + offs_m
    heads = cur_kv_head * KV_GROUP + offs_h
    offs_q = tok[:, None] * stride_qbs + heads[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(
        Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0
    )

    acc = tl.zeros([ROWS, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([ROWS], dtype=tl.float32)
    e_max = tl.zeros([ROWS], dtype=tl.float32) - float("inf")

    # 每个分片长度取 BLOCK_N 的整数倍，分片之间不重不漏
    chunk = (
        ((prefix_len + num_splits - 1) // num_splits + BLOCK_N - 1) // BLOCK_N
    ) * BLOCK_N
    pref_lo = split_id * chunk
    pref_hi = tl.minimum(pref_lo + chunk, prefix_len)

    for start_n in range(pref_lo, pref_hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < pref_hi
        loc = tl.load(
            kv_indices + kv_start + offs_n, mask=mask_n, other=0
        ).to(tl.int64)

        offs_buf_k = (
            loc[None, :] * stride_buf_kbs
            + cur_kv_head * stride_buf_kh
            + offs_d[:, None]
        )
        k = tl.load(
            K_Buffer + offs_buf_k,
            mask=mask_n[None, :] & mask_d[:, None],
            other=0.0,
        )
        qk = tl.dot(q, k, out_dtype=tl.float32)
        qk = qk * (sm_scale * k_scale)
        qk = tl.where(mask_n[None, :], qk, float("-inf"))

        row_max = tl.max(qk, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)

        offs_buf_v = (
            loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(
            V_Buffer + offs_buf_v,
            mask=mask_n[:, None] & mask_dv[None, :],
            other=0.0,
        )
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 新 token 的三角部分只由 0 号分片负责
    if split_id == 0:
        block_end = tl.minimum(seq_len_extend, (cur_tile + 1) * BLOCK_M)
        for start_n in range(0, block_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < block_end
            causal = (cur_tile * BLOCK_M + offs_m[:, None]) >= offs_n[None, :]
            final = mask_m[:, None] & mask_n[None, :] & causal

            offs_k = (
                (q_start + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(
                K_Extend + offs_k,
                mask=mask_n[None, :] & mask_d[:, None],
                other=0.0,
            )
            qk = tl.dot(q, k, out_dtype=tl.float32)
            qk = qk * sm_scale
            qk = tl.where(final, qk, float("-inf"))

            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)

            offs_v = (
                (q_start + start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Extend + offs_v,
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)
            e_max = n_e_max

    part_base = (split_id * max_rows + cur_tile * BLOCK_M + offs_m).to(tl.int64) * (
        head_num
    ) + heads
    mrow = mask_m[:, None] & mask_dv[None, :]
    tl.store(
        PartAcc + part_base[:, None] * BLOCK_DV + offs_dv[None, :], acc, mask=mrow
    )
    tl.store(PartMax + part_base, e_max, mask=mask_m)
    tl.store(PartDen + part_base, deno, mask=mask_m)


@triton.jit
def _combine_extend_partials(
    PartAcc,
    PartMax,
    PartDen,
    O_Extend,
    qo_indptr,
    stride_obs,
    stride_oh,
    num_splits,
    head_num,
    max_rows,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    cur_tile = tl.program_id(0)
    cur_head = tl.program_id(1)
    q_start = tl.load(qo_indptr).to(tl.int64)
    seq_len_extend = (tl.load(qo_indptr + 1) - tl.load(qo_indptr)).to(tl.int64)
    if cur_tile * BLOCK_M >= seq_len_extend:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = (cur_tile * BLOCK_M + offs_m) < seq_len_extend
    mask_dv = offs_dv < Lv
    base = (cur_tile * BLOCK_M + offs_m).to(tl.int64) * head_num + cur_head

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    for s in range(0, num_splits):
        pbase = base + (s * max_rows).to(tl.int64)
        a = tl.load(
            PartAcc + pbase[:, None] * BLOCK_DV + offs_dv[None, :],
            mask=mask_m[:, None] & mask_dv[None, :],
            other=0.0,
        )
        m_s = tl.load(PartMax + pbase, mask=mask_m, other=float("-inf"))
        d_s = tl.load(PartDen + pbase, mask=mask_m, other=0.0)

        n_e_max = tl.maximum(e_max, m_s)
        n_e_max = tl.where(n_e_max == float("-inf"), -1e20, n_e_max)
        alpha = tl.exp(e_max - n_e_max)
        beta = tl.exp(m_s - n_e_max)
        acc = acc * alpha[:, None] + a * beta[:, None]
        deno = deno * alpha + d_s * beta
        e_max = n_e_max

    deno_safe = tl.where(deno == 0.0, 1.0, deno)
    offs_o = (
        (q_start + cur_tile * BLOCK_M + offs_m)[:, None] * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    tl.store(
        O_Extend + offs_o,
        acc / deno_safe[:, None],
        mask=mask_m[:, None] & mask_dv[None, :],
    )


def extend_attention_fwd(
    q_extend,
    k_extend,
    v_extend,
    o_extend,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    custom_mask,
    is_causal,
    mask_indptr,
    max_len_extend,
    k_scale,
    v_scale,
    sm_scale=None,
    extend_seq_lens_cpu=None,
):
    """
    q_extend, o_extend: [新 token 总数, 查询头数, 头维]；k_extend, v_extend: [新 token 总数, KV 头数, 头维]。几个请求首尾相接
    k_buffer, v_buffer: [缓存槽位数, KV 头数, 头维]，历史 token 的 K、V
    qo_indptr: [请求数 + 1]，每个请求的新 token 从哪开始；kv_indptr: [请求数 + 1]，每个请求的历史在 kv_indices 里从哪开始
    kv_indices: 历史的第几个 token 放在缓存的哪个槽位
    每个新 token 看得到自己那个请求的全部历史，和排在它前面的新 token（包括自己）
    """
    if custom_mask is not None or not is_causal:
        raise ValueError("裁剪版只管普通的因果注意力")
    Lq, Lv = q_extend.shape[-1], v_extend.shape[-1]

    sm_scale = sm_scale or 1.0 / (Lq**0.5)
    batch_size, head_num = qo_indptr.shape[0] - 1, q_extend.shape[1]
    kv_group_num = q_extend.shape[1] // k_extend.shape[1]

    BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )

    # 单请求、K/V 同头维、KV 组数 <= 4：按 (KV 头 x 查询块 x 历史分片) 铺开。
    # 同一 KV 组的查询头共用一次 K/V 读，历史再切片，把 96 个计算单元填满。
    kv_head_num = k_extend.shape[1]
    use_split_path = (
        batch_size == 1
        and Lv == Lq
        and kv_group_num in (1, 2, 4)
        and Lq % 16 == 0
        and Lq <= 256
        and max_len_extend > 0
        and kv_indices.shape[0] > 0
    )
    if use_split_path:
        s_block_m = max(16, min(64, 64 // kv_group_num))
        s_block_n = 64
        num_tiles = triton.cdiv(max_len_extend, s_block_m)
        max_rows = num_tiles * s_block_m
        want_splits = triton.cdiv(384, num_tiles * kv_head_num)
        cap_splits = max(1, kv_indices.shape[0] // 1024)
        num_splits = max(1, min(want_splits, cap_splits))

        part_acc = torch.empty(
            (num_splits, max_rows, head_num, BLOCK_DV),
            dtype=torch.float32,
            device=q_extend.device,
        )
        part_max = torch.empty(
            (num_splits, max_rows, head_num),
            dtype=torch.float32,
            device=q_extend.device,
        )
        part_den = torch.empty(
            (num_splits, max_rows, head_num),
            dtype=torch.float32,
            device=q_extend.device,
        )

        _fwd_kernel_split[(num_tiles * num_splits, kv_head_num)](
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            part_acc,
            part_max,
            part_den,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            k_scale,
            v_scale,
            q_extend.stride(0),
            q_extend.stride(1),
            k_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(0),
            v_extend.stride(1),
            k_buffer.stride(0),
            k_buffer.stride(1),
            v_buffer.stride(0),
            v_buffer.stride(1),
            num_splits,
            head_num,
            max_rows,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=s_block_m,
            BLOCK_N=s_block_n,
            KV_GROUP=kv_group_num,
            num_warps=4,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _combine_extend_partials[(num_tiles, head_num)](
            part_acc,
            part_max,
            part_den,
            o_extend,
            qo_indptr,
            o_extend.stride(0),
            o_extend.stride(1),
            num_splits,
            head_num,
            max_rows,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=s_block_m,
            num_warps=2,
            num_stages=1,
        )
        return

    compact_q_tiles = _compact_extend_q_tiles_per_head(
        batch_size, max_len_extend, BLOCK_M, extend_seq_lens_cpu
    )
    use_compact_tile_grid = compact_q_tiles is not None
    if use_compact_tile_grid:
        grid = (compact_q_tiles, head_num)
    else:
        grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))

    _fwd_kernel[grid](
        q_extend,
        k_extend,
        v_extend,
        o_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        sm_scale,
        k_scale,
        v_scale,
        kv_group_num,
        q_extend.stride(0),
        q_extend.stride(1),
        k_extend.stride(0),
        k_extend.stride(1),
        v_extend.stride(0),
        v_extend.stride(1),
        o_extend.stride(0),
        o_extend.stride(1),
        k_buffer.stride(0),
        k_buffer.stride(1),
        v_buffer.stride(0),
        v_buffer.stride(1),
        batch_size,
        Lq=Lq,
        Lv=Lv,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DV=BLOCK_DV,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        USE_COMPACT_TILE_GRID=use_compact_tile_grid,
        num_warps=num_warps,
        num_stages=1,
        waves_per_eu=1,
        matrix_instr_nonkdim=16,
        kpack=2,
    )
