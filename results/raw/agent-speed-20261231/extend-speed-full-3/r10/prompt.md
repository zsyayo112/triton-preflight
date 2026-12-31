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


def _pick_split_count(num_progs, prefix_len, max_split=24, min_seg=1024):
    """挑段数：目标是 波次数/每段工作量 最小，即 ceil(progs*s/96)/s 最小。

    增益不到 2% 就不拆，免得白付部分量写回和归并的开销。历史太短、
    或切完每段不足 min_seg 个 token 时不再多拆。
    """
    if prefix_len < 2048 or num_progs <= 0:
        return 1
    best = 1
    best_cost = float(triton.cdiv(num_progs, 96))
    for s in range(2, max_split + 1):
        if prefix_len // s < min_seg:
            break
        cost = triton.cdiv(num_progs * s, 96) / float(s)
        if cost < best_cost * 0.98:
            best = s
            best_cost = cost
    return best


def _folded_split_config(max_len_extend, group, kv_head_num, prefix_len):
    """分组头折叠后的 (BLOCK_M_tokens, ROWS, 段数)。

    一个工作组同时算同一 KV 头的 GROUP 个查询头，行数 = GROUP*BLOCK_M；
    这样每个 KV 头的前缀只被读 cdiv(len, BLOCK_M) 次，而不是 GROUP 倍。
    行数目标 128（16 token 时取 64，避免白算）。算不出来返回 None，走原内核。
    """
    if max_len_extend <= 0 or group <= 0 or kv_head_num <= 0:
        return None
    target_rows = 64 if max_len_extend <= 16 else 128
    bm = max(16, min(64, target_rows // group))
    bm = min(bm, triton.next_power_of_2(max_len_extend))
    rows = bm * group
    if rows > 128 or rows < 16:
        return None
    tiles = triton.cdiv(max_len_extend, bm) * kv_head_num
    splits = _pick_split_count(tiles, int(prefix_len))
    return bm, rows, tiles, splits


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
def _fwd_split_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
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
    o_partial,
    m_partial,
    l_partial,
    total_q,
    head_num,
    tiles_per_qblk,
    GROUP: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_COUNT: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    tile = tl.program_id(0)
    split_id = tl.program_id(1)
    cur_kv_head = tile // tiles_per_qblk
    cur_block_m = tile % tiles_per_qblk

    cur_seq = 0
    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_r = tl.arange(0, GROUP * BLOCK_M)
    # 行 r = head_local * BLOCK_M + token_local：同一工作组的 GROUP 个查询头
    # 共用同一段 KV，历史只读一遍
    tok = cur_block_m * BLOCK_M + (offs_r % BLOCK_M)
    hl = offs_r // BLOCK_M
    head = cur_kv_head * GROUP + hl
    mask_m = tok < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_extend_start_idx + tok[:, None]) * stride_qbs
        + head[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=(mask_m[:, None]) & (mask_d[None, :]), other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    offs_n = tl.arange(0, BLOCK_N)

    # 本段负责的前缀区间，按 BLOCK_N 对齐均分
    n_blk_prefix = (cur_seq_len_prefix + BLOCK_N - 1) // BLOCK_N
    blk_per_split = (n_blk_prefix + SPLIT_COUNT - 1) // SPLIT_COUNT
    pre_start = split_id * blk_per_split * BLOCK_N
    pre_end = tl.minimum(cur_seq_len_prefix, pre_start + blk_per_split * BLOCK_N)

    for start_n in range(pre_start, pre_end, BLOCK_N):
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

    # 因果段固定交给最后一段
    if split_id == SPLIT_COUNT - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_c in range(0, cur_block_m_end, BLOCK_N):
            start_c = tl.multiple_of(start_c, BLOCK_N)
            mask_n = (start_c + offs_n) < cur_block_m_end

            mask_causual = tok[:, None] >= (start_c + offs_n[None, :])
            final_mask = mask_m[:, None] & mask_n[None, :]
            final_mask &= mask_causual

            offs_k = (
                (cur_seq_extend_start_idx + start_c + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(
                K_Extend + offs_k,
                mask=(mask_n[None, :]) & (mask_d[:, None]),
                other=0.0,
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

    row_g = cur_seq_extend_start_idx + tok
    part_off = (split_id * total_q + row_g) * head_num + head
    tl.store(
        o_partial
        + (split_id * total_q + row_g[:, None]) * (head_num * Lv)
        + head[:, None] * Lv
        + offs_dv[None, :],
        acc,
        mask=mask_m[:, None] & mask_dv[None, :],
    )
    tl.store(m_partial + part_off, e_max, mask=mask_m)
    tl.store(l_partial + part_off, deno, mask=mask_m)


@triton.jit
def _combine_split_kernel(
    o_partial,
    m_partial,
    l_partial,
    O_Extend,
    stride_obs,
    stride_oh,
    total_q,
    head_num,
    split_count,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_DV)
    mask_t = offs_t < total_q
    mask_d = offs_d < Lv

    base = offs_t * head_num + h
    m_run = tl.zeros([BLOCK_T], dtype=tl.float32) - float("inf")
    for s in range(0, split_count):
        ms = tl.load(
            m_partial + s * total_q * head_num + base, mask=mask_t, other=float("-inf")
        )
        m_run = tl.maximum(m_run, ms)
    m_safe = tl.where(m_run == float("-inf"), 0.0, m_run)

    acc = tl.zeros([BLOCK_T, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_T], dtype=tl.float32)
    for s in range(0, split_count):
        ms = tl.load(
            m_partial + s * total_q * head_num + base, mask=mask_t, other=float("-inf")
        )
        ls = tl.load(
            l_partial + s * total_q * head_num + base, mask=mask_t, other=0.0
        )
        w = tl.exp(ms - m_safe)
        part = tl.load(
            o_partial
            + (s * total_q + offs_t[:, None]) * (head_num * Lv)
            + h * Lv
            + offs_d[None, :],
            mask=mask_t[:, None] & mask_d[None, :],
            other=0.0,
        )
        acc += part * w[:, None]
        deno += ls * w

    deno_safe = tl.where(deno == 0.0, 1.0, deno)
    tl.store(
        O_Extend + offs_t[:, None] * stride_obs + h * stride_oh + offs_d[None, :],
        (acc / deno_safe[:, None]).to(O_Extend.dtype.element_ty),
        mask=mask_t[:, None] & mask_d[None, :],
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

    compact_q_tiles = _compact_extend_q_tiles_per_head(
        batch_size, max_len_extend, BLOCK_M, extend_seq_lens_cpu
    )
    use_compact_tile_grid = compact_q_tiles is not None
    if use_compact_tile_grid:
        grid = (compact_q_tiles, head_num)
    else:
        grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))

    # 单请求走 split-KV + 分组头折叠
    folded = _folded_split_config(
        max_len_extend, kv_group_num, k_extend.shape[1], kv_indices.numel()
    ) if batch_size == 1 else None
    if folded is not None:
        block_m_split, rows_split, tiles, split_count = folded
        grid_split = (tiles, split_count)
        num_warps_split = 8 if rows_split >= 128 else 4
    elif batch_size == 1:
        block_m_split = BLOCK_M
        split_count = 1
    if folded is not None:
        total_q = q_extend.shape[0]
        o_partial = torch.empty(
            (split_count, total_q, head_num, Lv),
            dtype=torch.float32,
            device=q_extend.device,
        )
        m_partial = torch.empty(
            (split_count, total_q, head_num),
            dtype=torch.float32,
            device=q_extend.device,
        )
        l_partial = torch.empty(
            (split_count, total_q, head_num),
            dtype=torch.float32,
            device=q_extend.device,
        )
        _fwd_split_kernel[grid_split](
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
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
            o_partial,
            m_partial,
            l_partial,
            total_q,
            head_num,
            triton.cdiv(max_len_extend, block_m_split),
            GROUP=kv_group_num,
            BLOCK_M=block_m_split,
            BLOCK_N=BLOCK_N,
            SPLIT_COUNT=split_count,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            num_warps=num_warps_split,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _combine_split_kernel[(triton.cdiv(total_q, 16), head_num)](
            o_partial,
            m_partial,
            l_partial,
            o_extend,
            o_extend.stride(0),
            o_extend.stride(1),
            total_q,
            head_num,
            split_count,
            Lv=Lv,
            BLOCK_DV=BLOCK_DV,
            BLOCK_T=16,
            num_warps=4,
        )
        return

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
第 3 轮：停在对错。对错没过。90 个用例查了 4 个，错了 4 个。你当时说：修了编译错误（split 内核里因果段的 `start_n` 与主循环同名但类型不一致，改名即可），并把 split 内核的 `num_stages` 从 1 提到 2，让长历史循环有软件流水、掩盖 KV gather 的显存延迟。
第 4 轮：停在体检。体检没过。6 格里有 4 处问题。你当时说：这一轮把 split-KV 快速路径整个重写：只加在 batch==1 且程序数不足（head×M 块 < 96）时，前缀按 BLOCK_N 对齐切段，每段算 (acc, m, l) 存 fp32 部分量，因果段固定派给最后一段，再用一个合并内核归并；段数取 cdiv(96, 程序数)，网格 (M块, head, 段) 让同一 KV 头的 4 个查询头连续执行吃 L2。其余形状（含 batch>1
第 5 轮：停在体检。体检没过。6 格里有 4 处问题。你当时说：这一轮补上了上一版缺失的 `_fwd_split_kernel` 和 `_combine_split_kernel`（batch==1 且 head×M 块 < 96 时走 flash-decoding 分段 + 归并），其余逻辑不动。 改动块外面用一两句话说清楚你改了什么、为什么，下一轮会带给你看。补回了上一轮漏掉的两个 @triton.jit 内核：分段内核按 BLOCK_N 对齐把前缀均分成
第 6 轮：1.82 倍（2.46 / 2.44 / 1.00）。你当时说：上一轮 split 内核调用少传了 `total_q`（签名里 `o_partial, m_partial, l_partial, total_q, head_num`，调用只给了 `head_num`）。补上即可。 补齐 `_fwd_split_kernel` 缺失的 `total_q` 实参，使分段内核能编译；其余不变，下一轮体检/对错/测速。
第 7 轮：2.06 倍（4.82 / 2.29 / 0.79）。你当时说：改了三处：(1) 分段内核的 BLOCK_M 按真实新长度取（16 token 时不再白算 48 行）；(2) 段数改成"最小化 波次数/段数"来挑，256 token 这格也能走分段路径（原来 128 个工作组只有 2 波、利用率 67%）；(3) BLOCK_M≥64 时用 8 个 warp，把 218 个寄存器溢出的 acc 摊薄。 下一轮请把三个格子的毫秒数、工作组数，以及 `_fwd_s
第 8 轮：2.06 倍（4.82 / 2.29 / 0.79）。你当时说：分组头（一个工作组算同一 KV 头的 4 个查询头）把 KV 重复读 4 倍的冗余消掉——16/64 两格现在是 537 MB 的 DRAM 流量、正好卡在带宽上，这是最大的一块钱；同时顺手在段数选择里给每段加了 512 token 的下限，免得 64/256 段太碎。<tool_call> <function=SEARCH </parameter> </function> </tool_call
第 9 轮：停在体检。体检没过。6 格里有 5 处问题。你当时说：这轮把分段内核改成"折叠分组头"：一个工作组算同一 KV 头的全部 4 个查询头（行 = GROUP×BLOCK_M 个 token 行），历史 KV 的重复读从 4 倍降到 1 倍；同时按行数选 BLOCK_M（16 token→64 行，64/256→128 行），段数允许到 24 以填满 96 个 CU。 分段内核：把 Q/O/部分量索引改成"行 = (head_local, token)"

# 上一轮的结果
体检没过。6 格里有 5 处问题：
- gfx1100（Triton 3.6.0）32x8x128:32768:16：起不来·编译。CompilationError: at 111:18:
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
                  ^
Cannot make_shape_compatible: incompatible dimensions at index 0: 64 and 16
candidate.py:608 _fwd_split_kernel[grid_split](
- gfx1100（Triton 3.6.0）32x8x128:32768:64：起不来·编译。CompilationError: at 111:18:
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
                  ^
Cannot make_shape_compatible: incompatible dimensions at index 0: 128 and 32
candidate.py:608 _fwd_split_kernel[grid_split](
- gfx1100（Triton 3.6.0）32x8x128:32768:256：起不来·编译。CompilationError: at 111:18:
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
                  ^
Cannot make_shape_compatible: incompatible dimensions at index 0: 128 and 32
candidate.py:608 _fwd_split_kernel[grid_split](
- gfx1100（Triton 3.6.0）24x4x256:4096:64：起不来·编译。CompilationError: at 54:13:
    cur_seq = 0
    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_r = tl.arange(0, GROUP * BLOCK_M)
             ^
arange's range must be a power of 2
candidate.py:608 _fwd_split_kernel[grid_split](
- gfx1100（Triton 3.6.0）28x4x128:4096:64：起不来·编译。CompilationError: at 54:13:
    cur_seq = 0
    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_r = tl.arange(0, GROUP * BLOCK_M)
             ^
arange's range must be a power of 2
candidate.py:608 _fwd_split_kernel[grid_split](
起得来的格子里，离上限最近的：gfx1100 32x8x128:4096:64:4 要 16,384 字节，还剩 49,152
