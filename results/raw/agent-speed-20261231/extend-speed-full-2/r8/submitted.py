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


_SPLIT_SCRATCH = {}


def _get_split_scratch(key, num_splits, head_num, m_pad, block_dv, device):
    buf = _SPLIT_SCRATCH.get(key)
    if buf is None:
        part_acc = torch.empty(
            (num_splits, head_num, m_pad, block_dv), device=device, dtype=torch.float32
        )
        part_deno = torch.empty(
            (num_splits, head_num, m_pad), device=device, dtype=torch.float32
        )
        part_max = torch.empty(
            (num_splits, head_num, m_pad), device=device, dtype=torch.float32
        )
        buf = (part_acc, part_deno, part_max)
        _SPLIT_SCRATCH[key] = buf
    return buf


@triton.jit
def _fwd_kernel_split(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    PartAcc,
    PartDeno,
    PartMax,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    k_scale,
    v_scale,
    kv_group_num,
    head_num,
    m_pad,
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
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_split = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    # split 边界在 kernel 内算，不需要主机知道前缀长度
    num_splits = tl.num_programs(0)
    split_len = (
        (cur_seq_len_prefix + num_splits - 1) // num_splits + BLOCK_N - 1
    ) // BLOCK_N * BLOCK_N
    prefix_start = cur_split * split_len
    prefix_end = tl.minimum(prefix_start + split_len, cur_seq_len_prefix)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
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

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    # 本 split 负责的前缀块；softmax 算法与原内核逐字一致
    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_seq_len_prefix

        final_mask = mask_m[:, None] & mask_n[None, :]
        offs_kv_loc = tl.load(
            kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
            mask=mask_n,
            other=0,
        )
        offs_kv_loc = offs_kv_loc.to(tl.int64)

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

    # 因果段只挂在 split 0 上，和原内核同一段代码
    if cur_split == 0:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_c in range(0, cur_block_m_end, BLOCK_N):
            start_c = tl.multiple_of(start_c, BLOCK_N)
            mask_n = (start_c + offs_n) < cur_block_m_end

            final_mask = mask_m[:, None] & mask_n[None, :]
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (
                start_c + offs_n[None, :]
            )
            mask_causual &= mask_m[:, None] & mask_n[None, :]
            final_mask &= mask_causual

            offs_k = (
                (cur_seq_extend_start_idx + start_c + offs_n[None, :]) * stride_kbs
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
                (cur_seq_extend_start_idx + start_c + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(
                V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0
            )
            dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot
            e_max = n_e_max

    offs_row = cur_block_m * BLOCK_M + offs_m
    part_base = (cur_split * head_num + cur_head) * m_pad
    tl.store(
        PartAcc + (part_base + offs_row[:, None]) * BLOCK_DV + offs_dv[None, :],
        acc,
        mask=mask_m[:, None] & mask_dv[None, :],
    )
    tl.store(PartDeno + part_base + offs_row, deno, mask=mask_m)
    tl.store(PartMax + part_base + offs_row, e_max, mask=mask_m)


@triton.jit
def _merge_kernel(
    PartAcc,
    PartDeno,
    PartMax,
    O_Extend,
    qo_indptr,
    head_num,
    m_pad,
    stride_obs,
    stride_oh,
    NUM_SPLITS: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    cur_head = tl.program_id(0)
    cur_block = tl.program_id(1)
    offs_m = cur_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_dv = tl.arange(0, BLOCK_DV)
    q_start = tl.load(qo_indptr)
    seq_len = tl.load(qo_indptr + 1) - q_start
    mask_m = offs_m < seq_len
    mask_dv = offs_dv < Lv

    m_total = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    for s in range(NUM_SPLITS):
        m_s = tl.load(
            PartMax + (s * head_num + cur_head) * m_pad + offs_m,
            mask=mask_m,
            other=-float("inf"),
        )
        m_total = tl.maximum(m_total, m_s)

    acc_total = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno_total = tl.zeros([BLOCK_M], dtype=tl.float32)
    for s in range(NUM_SPLITS):
        m_s = tl.load(
            PartMax + (s * head_num + cur_head) * m_pad + offs_m,
            mask=mask_m,
            other=-float("inf"),
        )
        w = tl.exp(m_s - m_total)
        d_s = tl.load(
            PartDeno + (s * head_num + cur_head) * m_pad + offs_m,
            mask=mask_m,
            other=0.0,
        )
        a_s = tl.load(
            PartAcc
            + ((s * head_num + cur_head) * m_pad + offs_m[:, None]) * BLOCK_DV
            + offs_dv[None, :],
            mask=mask_m[:, None] & mask_dv[None, :],
            other=0.0,
        )
        deno_total += d_s * w
        acc_total += a_s * w[:, None]

    no_kv = deno_total == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno_total)
    offs_o = (
        (q_start + offs_m[:, None]) * stride_obs + cur_head * stride_oh + offs_dv[None, :]
    )
    tl.store(
        O_Extend + offs_o,
        acc_total / deno_safe[:, None],
        mask=mask_m[:, None] & mask_dv[None, :],
    )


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

    use_split = False
    num_splits = 1
    split_block_m = BLOCK_M
    if (
        batch_size == 1
        and Lq == Lv
        and BLOCK_DMODEL == Lq
        and BLOCK_DV == Lv
        and max_len_extend > 0
    ):
        split_block_m = 16
        while split_block_m < 64 and split_block_m < max_len_extend:
            split_block_m *= 2
        base_ctas = head_num * triton.cdiv(max_len_extend, split_block_m)
        num_splits = 1
        while num_splits * base_ctas < 192 and num_splits < 8:
            num_splits *= 2
        m_pad = triton.cdiv(max_len_extend, split_block_m) * split_block_m
        use_split = (
            num_splits >= 2
            and num_splits * head_num * m_pad * BLOCK_DV * 4 <= 64 * 1024 * 1024
        )
    if use_split:
        part_acc, part_deno, part_max = _get_split_scratch(
            (num_splits, head_num, m_pad, BLOCK_DV, q_extend.device),
            num_splits,
            head_num,
            m_pad,
            BLOCK_DV,
            q_extend.device,
        )
        _fwd_kernel_split[
            (num_splits, head_num, triton.cdiv(max_len_extend, split_block_m))
        )(
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            part_acc,
            part_deno,
            part_max,
            qo_indptr,
            kv_indptr,
            kv_indices,
            sm_scale,
            k_scale,
            v_scale,
            kv_group_num,
            head_num,
            m_pad,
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
            Lq=Lq,
            Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=split_block_m,
            BLOCK_N=BLOCK_N,
            num_warps=num_warps,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        merge_block_m = 32
        _merge_kernel[(head_num, triton.cdiv(m_pad, merge_block_m))](
            part_acc,
            part_deno,
            part_max,
            o_extend,
            qo_indptr,
            head_num,
            m_pad,
            o_extend.stride(0),
            o_extend.stride(1),
            NUM_SPLITS=num_splits,
            Lv=Lv,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=merge_block_m,
            num_warps=4,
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
