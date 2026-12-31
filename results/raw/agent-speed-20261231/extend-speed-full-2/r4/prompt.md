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
    Q_Extend, K_Extend, V_Extend, O_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices, sm_scale, k_scale, v_scale,
    PART_ACC, PART_ML, PART_DENO, split_len, num_m_tiles, num_splits,
    stride_qbs, stride_qh, stride_obs, stride_oh,
    stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HG: tl.constexpr,
):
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
    row_q = cur_block_m * BLOCK_M + offs_m % BLOCK_M
    head = cur_kv_head * HG + offs_m // BLOCK_M
    mask_m = row_q < seq_len_extend
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (q_start + row_q[:, None]) * stride_qbs
        + head[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([ROWS, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([ROWS], dtype=tl.float32)
    e_max = tl.zeros([ROWS], dtype=tl.float32) - float("inf")
    offs_n = tl.arange(0, BLOCK_N)

    n_lo = sp * split_len
    n_hi = tl.minimum(n_lo + split_len, prefix_len)
    for start_n in range(n_lo, n_hi, BLOCK_N):
        mask_n = (start_n + offs_n) < n_hi
        final_mask = mask_m[:, None] & mask_n[None, :]
        offs_kv_loc = tl.load(
            kv_indices + kv_start + start_n + offs_n, mask=mask_n, other=0
        ).to(tl.int64)
        k = tl.load(
            K_Buffer
            + offs_kv_loc[None, :] * stride_buf_kbs
            + cur_kv_head * stride_buf_kh
            + offs_d[:, None],
            mask=mask_n[None, :] & mask_d[:, None],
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
        cur_block_m_end = tl.minimum(seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            mask_n = (start_n + offs_n) < cur_block_m_end
            mask_causual = row_q[:, None] >= (start_n + offs_n[None, :])
            final_mask = mask_m[:, None] & mask_n[None, :] & mask_causual
            k = tl.load(
                K_Extend
                + (q_start + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None],
                mask=mask_n[None, :] & mask_d[:, None],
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
            v = tl.load(
                V_Extend
                + (q_start + start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :],
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)
            e_max = n_e_max

    pid = tile * num_splits + sp
    m_store = tl.where(e_max == float("-inf"), -1e30, e_max)
    tl.store(
        PART_ACC
        + pid * ROWS * BLOCK_DV
        + offs_m[:, None] * BLOCK_DV
        + offs_dv[None, :],
        acc,
        mask=mask_m[:, None] & mask_dv[None, :],
    )
    tl.store(PART_ML + pid * ROWS + offs_m, m_store, mask=mask_m)
    tl.store(PART_DENO + pid * ROWS + offs_m, deno, mask=mask_m)


@triton.jit
def _combine_kernel(
    PART_ACC, PART_ML, PART_DENO, O_Extend, qo_indptr, stride_obs, stride_oh,
    num_splits, num_m_tiles,
    BLOCK_S: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, HG: tl.constexpr, Lv: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid % (BLOCK_M * HG)
    tile = pid // (BLOCK_M * HG)
    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr + 1) - q_start
    row_q = (tile % num_m_tiles) * BLOCK_M + row % BLOCK_M
    mask_m = row_q < seq_len_extend
    if not mask_m:
        return
    head = (tile // num_m_tiles) * HG + row // BLOCK_M

    offs_s = tl.arange(0, BLOCK_S)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_s = offs_s < num_splits
    mask_dv = offs_dv < Lv
    base = tile * num_splits
    ml = tl.load(
        PART_ML + (base + offs_s) * (BLOCK_M * HG) + row, mask=mask_s, other=-1e30
    )
    big = tl.max(ml, 0)
    w = tl.exp(ml - big)
    acc = tl.load(
        PART_ACC
        + (base + offs_s[:, None]) * (BLOCK_M * HG) * BLOCK_DV
        + row * BLOCK_DV
        + offs_dv[None, :],
        mask=mask_s[:, None] & mask_dv[None, :],
        other=0.0,
    )
    dn = tl.load(
        PART_DENO + (base + offs_s) * (BLOCK_M * HG) + row, mask=mask_s, other=0.0
    )
    den = tl.sum(dn * w, 0)
    out = tl.sum(acc * w[:, None], 0)
    out = tl.where(den > 0.0, out / tl.where(den > 0.0, den, 1.0), 0.0)
    tl.store(
        O_Extend
        + (q_start + row_q) * stride_obs
        + head * stride_oh
        + offs_dv,
        out,
        mask=mask_dv & mask_m,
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

    use_split = (
        batch_size == 1
        and Lq == Lv
        and k_extend.shape[1] >= 1
        and head_num % k_extend.shape[1] == 0
        and 16 <= Lq <= 512
    )
    if use_split:
        HG = kv_group_num
        bm = 16 if Lq <= 16 else 32
        while HG * bm > 128 and bm > 16:
            bm //= 2
        rows = HG * bm
        num_m_tiles = triton.cdiv(Lq, bm)
        base_tiles = k_extend.shape[1] * num_m_tiles
        prefix_len = kv_indices.shape[0]
        num_splits = 1
        if prefix_len > 0:
            num_splits = max(1, min(-(-96 // base_tiles), triton.cdiv(prefix_len, 512), 64))
        BLOCK_N = 64
        split_len = triton.cdiv(triton.cdiv(prefix_len, num_splits), BLOCK_N) * BLOCK_N
        part = torch.empty(
            base_tiles * num_splits * rows * BLOCK_DV,
            device=q_extend.device,
            dtype=torch.float32,
        )
        part_ml = torch.empty(
            base_tiles * num_splits * rows, device=q_extend.device, dtype=torch.float32
        )
        part_deno = torch.empty_like(part_ml)
        _fwd_kernel_split[(base_tiles, num_splits)](
            q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer,
            qo_indptr, kv_indptr, kv_indices, sm_scale, k_scale, v_scale,
            part, part_ml, part_deno, split_len, num_m_tiles, num_splits,
            q_extend.stride(0), q_extend.stride(1),
            o_extend.stride(0), o_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            v_extend.stride(0), v_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            Lq=Lq, Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_DV=BLOCK_DV,
            BLOCK_M=bm, BLOCK_N=BLOCK_N, HG=HG,
            num_warps=8 if rows >= 128 else 4,
            num_stages=1, waves_per_eu=1,
            matrix_instr_nonkdim=16, kpack=2,
        )
        _combine_kernel[(base_tiles * rows,)](
            part, part_ml, part_deno, o_extend, qo_indptr,
            o_extend.stride(0), o_extend.stride(1),
            num_splits, num_m_tiles,
            BLOCK_S=triton.next_power_of_2(num_splits),
            BLOCK_DV=BLOCK_DV, BLOCK_M=bm, HG=HG, Lv=Lv,
            num_warps=1,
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
第 1 轮：0.81 倍（0.84 / 0.84 / 0.74）。你当时说：把 K 从跨槽的 `[D,N]` 取数改成按槽位行连续的 `[N,D]` 取数，再用 `tl.trans` 进 `tl.dot`；只改 K 的寻址和转置， softmax/累加顺序不变。
第 2 轮：停在格式。回复太长被截断了，改动没写完。你当时说：这一版把「一个 CTA 串行扫完 32K 历史」改成 flash-decoding 式的前缀切分：新增一个按历史分块出部分结果（acc/deno/m）的内核和一个合并内核，网格扩到几百个 CTA 吃满 96 个 CU；同时 BLOCK_M 按新 token 数缩小（16 时不再白算 3 倍空行），num_stages 提到 2 让 K/V 预取，并用 scratch 张量缓存部分结果。不满足条件的
第 3 轮：停在体检。体检没过。6 格里有 5 处问题。你当时说：前缀切分（flash-decoding）+ 把共享同一 KV 头的 `kv_group_num` 个查询头打包进 M 维，让 CTA 数吃满 96 个 CU、KV 读取量按头组数下降；原内核保留作其他形状的退路。 体检预期：主内核 LDS ≈ Q(128×128×2=32 KB)+K/V(各 128×64×2=16 KB)=64 KB（rows=128 时正好卡在上限，若溢出就把 BLOCK_N 

# 上一轮的结果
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
