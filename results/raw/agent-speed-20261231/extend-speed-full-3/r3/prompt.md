# 任务
下面这个文件是 SGLang 的注意力预填充内核。多轮对话里，历史已经在 KV 缓存里，每来一句新话就调用一次：每个新 token 看全部历史，再看排在自己前面的新 token。请让它在这张显卡上跑得更快，结果不许变差。

# 成绩
测 3 格，都是 1 个请求、bf16、32 个查询头、8 个 KV 头、头维 128、历史 32,768 个 token，新 token 分别是 16、64、256。
每格的倍数 = 原来的耗时 ÷ 你的耗时，两个内核在同一张卡上轮流跑，测很多组取中位数，编译不算在内。成绩 = 3 格倍数的几何平均，越大越好。

# 显卡
Radeon PRO W7900（gfx1100，RDNA3），Triton 3.6.0。48 个 WGP，每个 2 个计算单元，共 96 个。共享内存上限 65,536 字节。连着读 2 GB 显存，实测每秒 794 GB。

# 规矩
1. 这个文件里什么都能改：内核正文、网格、块大小、启动参数。可以另写内核（@triton.jit），但不许套 @triton.autotune 和 @triton.heuristics，启动参数由启动代码直接给。
2. 入口 extend_attention_fwd 的参数不许变，结果写进 o_extend。
3. 不许用 PyTorch 自带的算子做矩阵乘、softmax 或注意力，不许导入别的包。启动代码里能调用的，只有原文件里出现过的、你自己定义的，和 torch.empty、zeros、full、arange、tensor 这类建张量的。
4. 别的形状也要算对：头数、头维、请求数、每个请求的历史和新 token 长度都会变，历史可以是空的，在缓存里的槽位是打乱的。不想管的形状可以交给原来的内核，那种形状算 1.00 倍，不扣分。
5. 结果不许变差：和 float64 参考比，均方根误差最多是原来的 1.2 倍，最大误差最多多 1 个 ULP。不许有 NaN，不许写到输出外面，不许用没写过的内存。
6. 每次改完，先体检（不上卡，编一遍，告诉你要多少共享内存、溢出多少寄存器），再查对错（3 种头数、15 种边角形状，共 90 个用例），最后上真卡测速。停在哪一关，会告诉你原因。
7. 最多 10 轮。过了但没更快，就从到现在最快的那一版重新改；没过，就接着修没过的那一版，连着 3 轮没过也退回最快的。最后交最快的那一版。

# 怎么回
只写改动块，可以写几个。SEARCH 里的几行必须和当前文件逐字相同，而且只出现一次：
<<<<<<< SEARCH
原来的几行
=======
改成的几行
>>>>>>> REPLACE
改动块外面用一两句话说清楚你改了什么、为什么，下一轮会带给你看。

# 当前文件（上一轮没过的那一版）
```python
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
def _fwd_split_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    O_Partial,
    Lse_Partial,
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
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_pos,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lt,
    stride_lh,
    num_splits,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """只跑 batch=1 的 flash-decoding 路径：program (head, split, m)。

    split 负责前缀里一段，段边界按 BLOCK_N 对齐；split 0 顺带把因果段（新 token
    之间那部分，最多 BLOCK_M 个）算了。输出未归一化的 acc 和 LSE，交给合并内核。
    """
    cur_head = tl.program_id(0)
    split = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    rows = cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m

    offs_q = rows[:, None] * stride_qbs + cur_head * stride_qh + offs_d[None, :]
    q = tl.load(Q_Extend + offs_q, mask=(mask_m[:, None]) & (mask_d[None, :]), other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    # 这一段的范围，按 BLOCK_N 对齐，空段直接跳过循环
    chunk = (cur_seq_len_prefix + num_splits - 1) // num_splits
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, cur_seq_len_prefix)

    for start_n in range(lo, hi, BLOCK_N):
        mask_n = (start_n + offs_n) < hi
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
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max

    # 因果段只让 split 0 算，量最多 BLOCK_M 个 token，可忽略
    if split == 0:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            mask_n = (start_n + offs_n) < cur_block_m_end
            final_mask = mask_m[:, None] & mask_n[None, :]
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (start_n + offs_n[None, :])
            final_mask &= mask_causual

            offs_k = (
                (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(K_Extend + offs_k, mask=(mask_n[None, :]) & (mask_d[:, None]), other=0.0)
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
            v = tl.load(V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)
            e_max = n_e_max

    empty = deno == 0.0
    deno_safe = tl.where(empty, 1.0, deno)
    lse = tl.where(empty, float("-inf"), e_max + tl.log(deno_safe))

    tl.store(
        O_Partial + split * stride_pos + rows[:, None] * stride_pt + cur_head * stride_ph + offs_dv[None, :],
        acc,
        mask=(mask_m[:, None]) & (mask_dv[None, :]),
    )
    tl.store(
        Lse_Partial + split * stride_ls + rows * stride_lt + cur_head * stride_lh,
        lse,
        mask=mask_m,
    )


@triton.jit
def _combine_split_kernel(
    O_Partial,
    Lse_Partial,
    O_Extend,
    qo_indptr,
    stride_pos,
    stride_pt,
    stride_ph,
    stride_ls,
    stride_lt,
    stride_lh,
    stride_obs,
    stride_oh,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    cur_head = tl.program_id(0)
    offs_t = tl.program_id(1) * BLOCK_T + tl.arange(0, BLOCK_T)
    q_start = tl.load(qo_indptr)
    q_len = tl.load(qo_indptr + 1) - q_start
    mask_t = offs_t < q_len
    rows = q_start + offs_t
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv

    m_run = tl.zeros([BLOCK_T], dtype=tl.float32) - float("inf")
    den = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, BLOCK_DV], dtype=tl.float32)

    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(
            Lse_Partial + s * stride_ls + rows * stride_lt + cur_head * stride_lh,
            mask=mask_t,
            other=float("-inf"),
        )
        m_new = tl.maximum(m_run, lse_s)
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        scale_old = tl.exp(m_run - m_safe)
        w = tl.exp(lse_s - m_safe)
        part = tl.load(
            O_Partial + s * stride_pos + rows[:, None] * stride_pt + cur_head * stride_ph + offs_dv[None, :],
            mask=(mask_t[:, None]) & (mask_dv[None, :]),
            other=0.0,
        )
        acc = acc * scale_old[:, None] + part * w[:, None]
        den = den * scale_old + w
        m_run = m_new

    den_safe = tl.where(den == 0.0, 1.0, den)
    offs_o = rows[:, None] * stride_obs + cur_head * stride_oh + offs_dv[None, :]
    tl.store(
        O_Extend + offs_o.T,
        (acc / den_safe[:, None]).T,
        mask=(mask_t[:, None] & mask_dv[None, :]).T,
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

    total_tokens = q_extend.shape[0]
    if batch_size == 1 and total_tokens > 0 and Lv > 0:
        split_block_m = min(64, max(16, triton.next_power_of_2(total_tokens)))
        n_m_tiles = triton.cdiv(total_tokens, split_block_m)
        num_splits = 1
        while num_splits < 16 and head_num * n_m_tiles * num_splits < 192:
            num_splits *= 2
        if num_splits > 1:
            o_partial = torch.empty(
                (num_splits, total_tokens, head_num, Lv),
                device=q_extend.device,
                dtype=torch.float32,
            )
            lse_partial = torch.empty(
                (num_splits, total_tokens, head_num),
                device=q_extend.device,
                dtype=torch.float32,
            )
            _fwd_split_kernel[(head_num, num_splits, n_m_tiles)](
                q_extend,
                k_extend,
                v_extend,
                o_partial,
                lse_partial,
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
                k_buffer.stride(0),
                k_buffer.stride(1),
                v_buffer.stride(0),
                v_buffer.stride(1),
                o_partial.stride(0),
                o_partial.stride(1),
                o_partial.stride(2),
                lse_partial.stride(0),
                lse_partial.stride(1),
                lse_partial.stride(2),
                num_splits,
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
            _combine_split_kernel[(head_num, triton.cdiv(total_tokens, split_block_m))](
                o_partial,
                lse_partial,
                o_extend,
                qo_indptr,
                o_partial.stride(0),
                o_partial.stride(1),
                o_partial.stride(2),
                lse_partial.stride(0),
                lse_partial.stride(1),
                lse_partial.stride(2),
                o_extend.stride(0),
                o_extend.stride(1),
                Lv=Lv,
                BLOCK_DV=BLOCK_DV,
                BLOCK_T=split_block_m,
                NUM_SPLITS=num_splits,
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
```

# 之前几轮
第 1 轮：停在格式。第 1 行语法不对：invalid syntax：<<<...SEARCH。你当时说：这一轮加了 flash-decoding 式的 split-KV 路径：历史长而并行度不足（head×M 块 < 96）时，把前缀均分成 8 段各派一个工作组算部分结果（fp32 + LSE），再用一个小的 combine 内核归并；16/64 token 的网格从 32 个工作组变成 256 个，其余形状照走原内核。下一轮把结果带回来，再调段数、BLOCK_M（16 token 时 64 行浪费
第 2 轮：停在体检。体检没过。6 格里有 5 处问题。你当时说：在 split-KV 快速路径上加了 flash-decoding 式并行：历史长、程序数不够（head×M 块 < 96）时，把前缀按 BLOCK_N 对齐切成 `num_splits` 段，每段一个工作组算部分 (acc, LSE)，再用一个合并内核归约；网格把 head 放在最内维，让共享同一 KV 头的 4 个查询头同时读同一段，吃 L2。小 T 时 BLOCK_M 取 16/32 而不是

# 上一轮的结果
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
