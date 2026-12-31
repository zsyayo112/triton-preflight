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
def _extend_split_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    P_Acc,
    P_ML,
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
    num_m_tiles,
    head_num,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    """历史的 KV 按段切给 SPLITS 个程序，各自算一段在线 softmax 的部分结果。

    第 SPLITS1-1 号槽位负责新 token 之间的因果三角部分，好让归约内核只做合并。
    """
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    pid2 = tl.program_id(2)
    split_id = pid2 % SPLITS1
    cur_head = pid2 // SPLITS1
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    base = (cur_seq * num_m_tiles + cur_block_m) * head_num + cur_head

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    offs_n = tl.arange(0, BLOCK_N)

    if split_id < SPLITS1 - 1:
        # 历史的一段
        chunk = (cur_seq_len_prefix + (SPLITS1 - 1) - 1) // (SPLITS1 - 1)
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        lo = (split_id * chunk).to(tl.int64)
        hi = tl.minimum(lo + chunk, cur_seq_len_prefix).to(tl.int64)

        offs_q = (
            (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
            * stride_qbs
            + cur_head * stride_qh
            + offs_d[None, :]
        )
        q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        for start_n in range(lo, hi, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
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
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=mask_n[:, None] & mask_dv[None, :],
                other=0.0,
            )
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
            e_max = n_e_max
    else:
        # 新 token 之间的因果部分
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)

        offs_q = (
            (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None])
            * stride_qbs
            + cur_head * stride_qh
            + offs_d[None, :]
        )
        q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

        for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_block_m_end
            final_mask = mask_m[:, None] & mask_n[None, :]
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (start_n + offs_n[None, :])
            final_mask = final_mask & mask_causual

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

    e_max_safe = tl.maximum(e_max, -1e20)
    ml_off = (
        base * (2 * SPLITS1 * BLOCK_M)
        + split_id * BLOCK_M
        + offs_m
    )
    tl.store(P_ML + ml_off, e_max_safe, mask=mask_m)
    tl.store(P_ML + ml_off + SPLITS1 * BLOCK_M, deno, mask=mask_m)
    acc_off = (
        base * (SPLITS1 * BLOCK_M * BLOCK_DV)
        + split_id * (BLOCK_M * BLOCK_DV)
        + offs_m[:, None] * BLOCK_DV
        + offs_dv[None, :]
    )
    tl.store(
        P_Acc + acc_off,
        acc,
        mask=mask_m[:, None] & mask_dv[None, :],
    )


@triton.jit
def _extend_split_g_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    P_Acc,
    P_ML,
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
    num_m_tiles,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    """GQA 合并版：一个程序负责 BLOCK_M 个新 token x G 个共享同一 KV 头的查询头。

    行 r 对应 (token = r // G, head = kv_head * G + r % G)，K/V 每块只读一遍，
    显存流量相对逐头方案降 G 倍。末槽仍负责新 token 之间的因果三角。
    """
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    pid2 = tl.program_id(2)
    split_id = pid2 % SPLITS1
    cur_kv_head = pid2 // SPLITS1

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, R)
    offs_tok = cur_block_m * BLOCK_M + offs_r // G
    offs_h = cur_kv_head * G + offs_r % G
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = offs_tok < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_extend_start_idx + offs_tok)[:, None] * stride_qbs
        + offs_h[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([R, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([R], dtype=tl.float32)
    e_max = tl.zeros([R], dtype=tl.float32) - float("inf")
    offs_n = tl.arange(0, BLOCK_N)

    if split_id < SPLITS1 - 1:
        n_splits = SPLITS1 - 1
        chunk = (cur_seq_len_prefix + n_splits - 1) // n_splits
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        lo = (split_id * chunk).to(tl.int64)
        hi = tl.minimum(lo + chunk, cur_seq_len_prefix).to(tl.int64)

        for start_n in range(lo, hi, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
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
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
            e_max = n_e_max
    else:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_block_m_end
            mask_causual = offs_tok[:, None] >= (start_n + offs_n[None, :])
            final_mask = mask_m[:, None] & mask_n[None, :] & mask_causual

            offs_k = (
                (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(
                K_Extend + offs_k,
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

            offs_v = (
                (cur_seq_extend_start_idx + start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)
            e_max = n_e_max

    e_max_safe = tl.maximum(e_max, -1e20)
    base = (cur_seq * num_m_tiles + cur_block_m) * tl.num_programs(2) // SPLITS1 + cur_kv_head
    kv_head_num = tl.num_programs(2) // SPLITS1
    base = (cur_seq * num_m_tiles + cur_block_m) * kv_head_num + cur_kv_head
    ml_off = base * (2 * SPLITS1 * R) + split_id * R + offs_r
    tl.store(P_ML + ml_off, e_max_safe, mask=mask_m)
    tl.store(P_ML + ml_off + SPLITS1 * R, deno, mask=mask_m)
    acc_off = (
        base * (SPLITS1 * R * BLOCK_DV)
        + split_id * (R * BLOCK_DV)
        + offs_r[:, None] * BLOCK_DV
        + offs_dv[None, :]
    )
    tl.store(P_Acc + acc_off, acc, mask=mask_m[:, None] & mask_dv[None, :])


@triton.jit
def _extend_reduce_g_kernel(
    P_Acc,
    P_ML,
    O_Extend,
    qo_indptr,
    stride_obs,
    stride_oh,
    num_m_tiles,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    G: tl.constexpr,
    R: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    cur_kv_head = tl.program_id(2)

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    kv_head_num = tl.num_programs(2)
    base = (cur_seq * num_m_tiles + cur_block_m) * kv_head_num + cur_kv_head
    offs_r = tl.arange(0, R)
    offs_tok = cur_block_m * BLOCK_M + offs_r // G
    offs_h = cur_kv_head * G + offs_r % G
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = offs_tok < cur_seq_len_extend
    mask_dv = offs_dv < Lv

    g_max = tl.zeros([R], dtype=tl.float32) - float("inf")
    for split_id in range(0, SPLITS1):
        m_s = tl.load(
            P_ML + base * (2 * SPLITS1 * R) + split_id * R + offs_r,
            mask=mask_m,
            other=float("-inf"),
        )
        g_max = tl.maximum(g_max, m_s)
    g_max = tl.maximum(g_max, -1e20)

    deno = tl.zeros([R], dtype=tl.float32)
    acc = tl.zeros([R, BLOCK_DV], dtype=tl.float32)
    for split_id in range(0, SPLITS1):
        m_s = tl.load(
            P_ML + base * (2 * SPLITS1 * R) + split_id * R + offs_r,
            mask=mask_m,
            other=float("-inf"),
        )
        l_s = tl.load(
            P_ML + base * (2 * SPLITS1 * R) + SPLITS1 * R + split_id * R + offs_r,
            mask=mask_m,
            other=0.0,
        )
        w = tl.exp(m_s - g_max)
        a_s = tl.load(
            P_Acc
            + base * (SPLITS1 * R * BLOCK_DV)
            + split_id * (R * BLOCK_DV)
            + offs_r[:, None] * BLOCK_DV
            + offs_dv[None, :],
            mask=mask_m[:, None] & mask_dv[None, :],
            other=0.0,
        )
        deno += l_s * w
        acc += a_s * w[:, None]

    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    offs_o = (
        (cur_seq_extend_start_idx + offs_tok)[:, None] * stride_obs
        + offs_h[:, None] * stride_oh
        + offs_dv[None, :]
    )
    tl.store(
        O_Extend + offs_o,
        (acc / deno_safe[:, None]).to(O_Extend.dtype.element_ty),
        mask=mask_m[:, None] & mask_dv[None, :],
    )


def _split_launch_config_g(batch_size, head_num, kv_head_num, max_len_extend, Lq, Lv, total_prefix):
    """GQA 合并路径的启动参数；不适用就返回 None 走老路。"""
    if max_len_extend <= 0:
        return None
    if kv_head_num <= 0 or head_num % kv_head_num != 0:
        return None
    G = head_num // kv_head_num
    if G <= 1 or (G & (G - 1)) != 0:
        return None
    BLOCK_DMODEL = triton.next_power_of_2(Lq)
    BLOCK_DV = triton.next_power_of_2(Lv)
    if BLOCK_DMODEL > 256 or BLOCK_DV > 256:
        return None
    R_TARGET = 128
    if BLOCK_DV > 64:
        R_TARGET = min(R_TARGET, max(16, 8192 // BLOCK_DV))
    if BLOCK_DMODEL > 128:
        R_TARGET = min(R_TARGET, max(16, 16384 // BLOCK_DMODEL))
    BLOCK_M = max(1, min(triton.next_power_of_2(max_len_extend), R_TARGET // G))
    if BLOCK_M * G > R_TARGET:
        return None
    R = BLOCK_M * G
    num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
    base_wgs = batch_size * num_m_tiles * kv_head_num
    target_wgs = 384
    prefix_per_req = max(1, int(total_prefix) // max(1, batch_size))
    max_useful = max(1, prefix_per_req // 64)
    splits = min(max_useful, -(-target_wgs // max(1, base_wgs)))
    # 部分和的写+读别压过历史 KV 本身的流量太多
    total_rows = batch_size * num_m_tiles * R * kv_head_num
    budget = int(0.35 * total_rows * max(1, prefix_per_req) * BLOCK_DV * 4)
    max_splits_by_bw = max(1, budget // max(1, total_rows * BLOCK_DV * 4 * 2))
    splits = max(1, min(splits, max_splits_by_bw))
    if splits < 2 and base_wgs * 4 < target_wgs:
        return None
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, R, G, splits


@triton.jit
def _extend_reduce_kernel(
    P_Acc,
    P_ML,
    O_Extend,
    qo_indptr,
    stride_obs,
    stride_oh,
    num_m_tiles,
    head_num,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    cur_head = tl.program_id(2)

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    base = (cur_seq * num_m_tiles + cur_block_m) * head_num + cur_head
    offs_m = tl.arange(0, BLOCK_M)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_dv = offs_dv < Lv

    g_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    for split_id in range(0, SPLITS1):
        m_s = tl.load(
            P_ML + base * (2 * SPLITS1 * BLOCK_M) + split_id * BLOCK_M + offs_m,
            mask=mask_m,
            other=float("-inf"),
        )
        g_max = tl.maximum(g_max, m_s)
    g_max = tl.maximum(g_max, -1e20)

    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    for split_id in range(0, SPLITS1):
        m_s = tl.load(
            P_ML + base * (2 * SPLITS1 * BLOCK_M) + split_id * BLOCK_M + offs_m,
            mask=mask_m,
            other=float("-inf"),
        )
        l_s = tl.load(
            P_ML + base * (2 * SPLITS1 * BLOCK_M) + SPLITS1 * BLOCK_M + split_id * BLOCK_M + offs_m,
            mask=mask_m,
            other=0.0,
        )
        w = tl.exp(m_s - g_max)
        a_s = tl.load(
            P_Acc
            + base * (SPLITS1 * BLOCK_M * BLOCK_DV)
            + split_id * (BLOCK_M * BLOCK_DV)
            + offs_m[:, None] * BLOCK_DV
            + offs_dv[None, :],
            mask=mask_m[:, None] & mask_dv[None, :],
            other=0.0,
        )
        deno += l_s * w
        acc += a_s * w[:, None]

    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    offs_o = (
        (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_obs
        + cur_head * stride_oh
        + offs_dv[None, :]
    )
    tl.store(
        O_Extend + offs_o,
        (acc / deno_safe[:, None]).to(O_Extend.dtype.element_ty),
        mask=mask_m[:, None] & mask_dv[None, :],
    )


def _split_launch_config(batch_size, head_num, max_len_extend, Lq, Lv, total_prefix):
    """算 BLOCK_M/BLOCK_N/SPLITS；返回 None 就走原来的单内核。"""
    if max_len_extend <= 0:
        return None
    BLOCK_DMODEL = triton.next_power_of_2(Lq)
    BLOCK_DV = triton.next_power_of_2(Lv)
    if BLOCK_DMODEL > 256 or BLOCK_DV > 256:
        return None
    BLOCK_N = 64
    BLOCK_M = min(64, triton.next_power_of_2(Lq))
    num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
    base_wgs = batch_size * num_m_tiles * head_num
    prefix_per_req = max(1, int(total_prefix) // max(1, batch_size))
    max_useful = max(1, prefix_per_req // BLOCK_N)
    target_wgs = 384  # 4 x 96 CU
    splits = min(max_useful, -(-target_wgs // max(1, base_wgs)))
    if splits < 2:
        return None
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits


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

    kv_head_num = k_extend.shape[1]
    g_cfg = _split_launch_config_g(
        batch_size,
        head_num,
        kv_head_num,
        max_len_extend,
        Lq,
        Lv,
        kv_indices.numel(),
    )
    if g_cfg is not None:
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, R, G, num_splits = g_cfg
        BLOCK_N = 64
        SPLITS1 = num_splits + 1
        num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
        p_acc = torch.empty(
            batch_size * num_m_tiles * kv_head_num * SPLITS1 * R * BLOCK_DV,
            dtype=torch.float32,
            device=q_extend.device,
        )
        p_ml = torch.empty(
            batch_size * num_m_tiles * kv_head_num * SPLITS1 * R * 2,
            dtype=torch.float32,
            device=q_extend.device,
        )
        _extend_split_g_kernel[(batch_size, num_m_tiles, kv_head_num * SPLITS1)](
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            p_acc,
            p_ml,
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
            num_m_tiles,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            G=G,
            R=R,
            SPLITS1=SPLITS1,
            num_warps=4 if R <= 32 else 8,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _extend_reduce_g_kernel[(batch_size, num_m_tiles, kv_head_num)](
            p_acc,
            p_ml,
            o_extend,
            qo_indptr,
            o_extend.stride(0),
            o_extend.stride(1),
            num_m_tiles,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            G=G,
            R=R,
            SPLITS1=SPLITS1,
            num_warps=4,
        )
        return

    split_cfg = _split_launch_config(
        batch_size,
        head_num,
        max_len_extend,
        Lq,
        Lv,
        kv_indices.numel(),
    )
    if split_cfg is not None:
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits = split_cfg
        SPLITS1 = num_splits + 1
        num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
        p_acc = torch.empty(
            batch_size * num_m_tiles * head_num * SPLITS1 * BLOCK_M * BLOCK_DV,
            dtype=torch.float32,
            device=q_extend.device,
        )
        p_ml = torch.empty(
            batch_size * num_m_tiles * head_num * SPLITS1 * BLOCK_M * 2,
            dtype=torch.float32,
            device=q_extend.device,
        )
        _extend_split_kernel[(batch_size, num_m_tiles, head_num * SPLITS1)](
            q_extend,
            k_extend,
            v_extend,
            k_buffer,
            v_buffer,
            p_acc,
            p_ml,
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
            num_m_tiles,
            head_num,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            SPLITS1=SPLITS1,
            num_warps=4,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _extend_reduce_kernel[(batch_size, num_m_tiles, head_num)](
            p_acc,
            p_ml,
            o_extend,
            qo_indptr,
            o_extend.stride(0),
            o_extend.stride(1),
            num_m_tiles,
            head_num,
            Lv=Lv,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            SPLITS1=SPLITS1,
            num_warps=4,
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
第 1 轮：停在体检。体检没过。6 格里有 6 处问题。你当时说：把 KV 历史按段切成 SPLITS 份并行算（flash-decoding 式拆分），新增一个 split 内核 + 一个归约内核，让 32 个工作组变成几百个，把带宽真正用起来；历史短或并行度已够时自动退回原内核。 改动：新增 `_extend_split_kernel`（历史按段并行 + 末槽做因果三角）和 `_extend_reduce_kernel`（按全局 max 归并部分和），启动代
第 2 轮：停在对错。对错没过。90 个用例查了 4 个，错了 4 个。你当时说：两个分支里 `start_n` 的类型不一致（一边 int32、一边 int64），显式把两处循环边界都转成 int64 即可。 把 split 内核两个分支的循环变量类型统一成 int64，修掉编译期的类型冲突；下一轮请把体检结果（共享内存/寄存器）和对错用例结果带给我。
第 3 轮：2.48 倍（3.50 / 3.45 / 1.26）。你当时说：上一版的错误根因：`chunk` 按 `SPLITS1`（含因果槽）做 ceil 除法再向上取整到 `BLOCK_N`，导致 `SPLITS1-1` 个历史分片实际覆盖范围 `(SPLITS1-1)*chunk < prefix`，比如前缀 4095、13 槽时 chunk=320，12 段只盖到 3840，最后 255 个历史 token 被整段丢掉。改成按历史分片数 `SPLITS1-1` 做
第 4 轮：停在对错。对错没过。90 个用例查了 4 个，错了 4 个。你当时说：前三个用例都卡在同一个地方：32 个查询头共享 8 个 KV 头，现在每个查询头单独一个程序，把同一份 K/V 从显存重读了 4 遍（Lq=256 还叠加 4 个 M 分块，一共 16 遍），实测折合 600+ GB/s，说明就是被这份冗余带宽卡死。这一版新增一条 GQA 合并路径：把共享同一个 KV 头的 G 个查询头折叠进 M 维（一行 = (token, head)，因果掩码按 token 

# 上一轮的结果
对错没过。90 个用例查了 4 个，错了 4 个：
- 32x8x128-新1-前缀4095-平：跑不了，RuntimeError: PassManager::run failed
- 32x8x128-新1-前缀4095-尖：跑不了，RuntimeError: PassManager::run failed
- 32x8x128-新1-前缀4097-平：跑不了，RuntimeError: PassManager::run failed
- 32x8x128-新1-前缀4097-尖：跑不了，RuntimeError: PassManager::run failed
