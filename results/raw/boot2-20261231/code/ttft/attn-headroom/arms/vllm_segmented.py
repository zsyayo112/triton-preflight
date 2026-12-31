"""搬来的 vLLM 切段核（ROCM_SEGMENTED_ATTN），直接吃 SGLang 的参数。新 token 多少都管。

做法：同一个 KV 头的几个查询头合在一起算，K、V 只读一遍；工作组不够多时再把 KV 切成几段并行，最后一个小内核按 log 权重合并。

出处：vllm-project/vllm PR #59132，合并提交 edfccc946925a8439e27abd76da8d1a640d1a1b7，
  vllm/v1/attention/ops/segmented_attention.py，blob f98b07df2a3b45c5e66377d9b048fa4c4d3d275a
  SPDX-License-Identifier: Apache-2.0，Copyright contributors to the vLLM project
  main 上后来的版本（写这份时）对 bf16、头维 128 和 256 的选法没有变，变的是 FP8 和头维 512。

我们改了：
  1. 数据从哪来。vLLM 从缓存里读全部 token；SGLang 只给前缀的槽位表，新 token 的 K、V 单独给。
     这里把新 token 凑满整格排在最前面，前缀接在后面，还是一个循环扫完；每一格先看它是新 token 还是前缀，再选读哪份张量。
     没用第二个循环：那样寄存器会溢出。块表就是 kv_indices，相当于每块 1 个 token。
  2. 删掉 FP8、滑窗、sink、非因果、头维 64、工作区管理器。
  3. 工作组目标做成参数 GROUPS，不给就和原来一样。
  4. 临时显存开一块反复用；grid 按真实行数开，原来按补齐到 2 的幂的行数开。
  5. 一格全被遮住时，最大值留在负无穷；原来记成 0。新的排法会先遇到全遮住的格，记成 0 会把后面很小的权重冲没。
  6. 结果拆两半算的那种块，写的时候也分两半写。原来用 tl.cat 拼起来再写，Triton 3.6.0 的 tl.cat 还不能指定拼哪一维。
  7. 归并核换成 main 上的（多了 REDUCE_D：头维可以分几次归并），自动调优要用。

vLLM 另有一个自动调优，默认关着：开机时把一串候选逐个计时，留最快的。tries() 照抄了那串候选：
  vllm/model_executor/warmup/rocm_segmented_attn_autotune_warmup.py 的 _launch_candidate_configs，提交 88c83af2eee82185a12286737396ad58c296968e，Apache-2.0。
  计时脚本把它们全跑一遍，取最快的当「vLLM 自动调优」，等于替它调了一次。

段数和核心数：段数 = 工作组目标 ÷ 不切时的工作组数，凑成 2 的幂。原来的目标是写死的（1–2 个新 token 64，其余 96，头维 128 且新 token 超过 128 个是 192），
不读显卡报的核心数，也不分卡；源码注释说是在 gfx1201（64 个 CU，也就是 32 个 WGP）上调的。W7900 的 CU 是它的 1.5 倍，所以另备一组 GROUPS=256。
"""
import torch
import triton
import triton.language as tl

LABEL = "vLLM 切段核"
SOURCE = "vLLM PR #59132（edfccc946925），Apache-2.0"
CONFIGS = [{}, {"GROUPS": 256}]
JUDGE = [{"GROUPS": 4096}]  # 段数顶到上限，逼出空段
HIP = torch.version.hip is not None
# extend_attention_fwd 的其余功能这里都没写。谁打开了就报错，不许悄悄算错
OFF = {"logit_cap": 0.0, "sliding_window_size": -1, "sinks": None, "window_kv_offsets": None, "xai_temperature_len": -1, "lse_extend": None, "skip_prefix": False, "skip_extend": False, "page_size": 1, "score_mod": None, "aux_tensors": None, "block_boundaries": None}
_buf = {}  # 临时显存，反复用


def supports(shape):
    if max(shape["q_lens"]) > 8192:
        return "新 token 超过 8192 个"
    return None if shape["dim"] in (128, 256) else "只写了头维 128 和 256"


def pick(B, T, N, H, KH, D, GROUPS=0):
    """vLLM 的静态选法，只留 bf16、头维 128 和 256 用得到的几行。N 是前缀加新 token。返回 (行, KV 宽, 每次读几维, 段数, 波数, 流水级数, 每 EU 几个波, V 拆两半)。"""
    cdiv, pow2 = triton.cdiv, triton.next_power_of_2
    groups = lambda bm: B * KH * cdiv(T * (H // KH), bm)
    if T <= 2:
        s = min(64, pow2(cdiv(GROUPS or 64, groups(16))))
        while s > 1 and N < s * 64: s //= 2
        return 16, 32, D, s, 4, 1, 2, False
    bm, stages = (16, 1) if T <= 8 else (32, 1) if T <= 32 else (32, 2)
    s = min(32, pow2(cdiv(GROUPS or 96, groups(bm))))
    while s > 1 and N < s * 128: s //= 2
    if D == 256 and T >= 1024 and N >= 8192: return 64, 64, 64, s, 8, 3, 6, True
    if D == 128 and T > 128:
        if N >= 8192: return 128, 32, 128, min(16, pow2(cdiv(GROUPS or 192, groups(128)))), 8, 1, 6, False
        if T >= 4096: return 128, 32, 128, 1, 8, 1, 6, False
        if T > 256 or H > 10: return 64, 32, 128, 1, 4, 1, 6, False
        s = 1
    return bm, 64, 64, s, 4, stages, 2, False


def tries(B, T, N, H, KH, D):
    """自动调优会试的全部候选，写法同 pick，最后多一个「归并时每次几维」。第 0 个就是静态选法；别的候选段数都不比它多。"""
    BM, BN, BK, S, warps, stages, eu, half = pick(B, T, N, H, KH, D)
    rd, cut = 64 if B * triton.next_power_of_2(T) * H < 64 else D, lambda n: max(1, S // n)
    # 行, KV 宽, 每次读几维, 波数, 流水级数, 每 EU 几个波
    tiles = [(16, 32, D, 4, 1, 2), (16, 64, 128, 4, 1, 2), (32, 32, 64, 4, 2, 2), (32, 64, 64, 4, 1, 2), (64, 32, 128, 4, 1, 6), (128, 32, 128, 8, 1, 6)]
    got = [(BM, BN, BK, s, warps, stages, eu, half, rd) for s in (S, cut(2), cut(4), 1)]
    got += [(m, n, k, s, w, st, e, half, rd) for s, some in ((S, tiles), (cut(2), tiles[:3])) for m, n, k, w, st, e in some]
    got += [(BM, BN, BK, S, warps, stages, 6, half, rd), (BM, BN, BK, S, warps, 2 if stages == 1 else 1, eu, half, rd), (BM, BN, BK, S, warps, stages, eu, half, 64 if rd != 64 else D)]
    return list(dict.fromkeys(got))


def fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr, max_len_extend,
        k_scale, v_scale, sm_scale=None, *, extend_seq_lens_cpu=None, GROUPS=0, TRY=None, PICK=None, **other):  # TRY：用自动调优的第几个候选。PICK：换一张块表，own_blocks 用
    (_, H, D), KH, B, T = q_extend.shape, k_extend.shape[1], qo_indptr.shape[0] - 1, max_len_extend
    on = [n for n, v in OFF.items() if other.get(n, v) is not v and other[n] != v]
    why = supports({"q_lens": [T], "dim": D}) or (None if custom_mask is None and is_causal and k_scale == v_scale == 1.0 else "只做因果注意力，KV 不带缩放") or ("没写这些功能：" + "、".join(on) if on else None)
    if why or not k_extend.stride() == v_extend.stride() == k_buffer.stride() == v_buffer.stride():
        raise ValueError(why or "新 token 的 K、V 要和缓存一样连续存放")
    G, QCAP = H // KH, triton.next_power_of_2(T)
    size = B, T, kv_indices.numel() // B + T, H, KH, D
    BM, BN, BK, S, warps, stages, eu, half, RD = (*(tries(*size)[TRY] if TRY is not None else (PICK or pick)(*size, GROUPS)), 64 if B * QCAP * H < 64 else D)[:9]
    n, part, lse = B * H * QCAP * S, None, None
    if S > 1:
        if "x" not in _buf or _buf["x"].numel() < n * (D + 1) or _buf["x"].device != q_extend.device:
            _buf["x"] = torch.empty(n * (D + 1), dtype=torch.float32, device=q_extend.device)
        part, lse = _buf["x"][: n * D], _buf["x"][n * D: n * (D + 1)]  # [请求 × KV 头, 行, 段, 头维]、[请求 × KV 头, 行, 段]
    _segmented_attention_stage[(B * KH, triton.cdiv(T * G, BM), S)](
        q_extend, k_extend, v_extend, k_buffer, v_buffer, kv_indices, qo_indptr, kv_indptr, part, lse, o_extend, *q_extend.stride()[:2], *o_extend.stride()[:2], *k_buffer.stride()[:2],
        HQ=H, HK=KH, D=D, QCAP=QCAP, SCALE=sm_scale or D**-0.5, BM=BM, BN=BN, BK=BK, SPLITS=S, PV_SPLIT=half, QK_PIPELINE=3 if half else None,
        num_warps=warps, num_stages=stages, **({"waves_per_eu": eu} if HIP and eu else {}))
    if S > 1:
        _segmented_attention_reduce[(T * G, B * KH, triton.cdiv(D, RD))](part, lse, o_extend, qo_indptr, *o_extend.stride()[:2], HQ=H, HK=KH, D=D, QCAP=QCAP, SPLITS=S, REDUCE_D=RD, num_warps=4)


@triton.jit
def _segmented_attention_stage(
    Q,
    KX,
    VX,
    KB,
    VB,
    TABLE,
    STARTS,
    PSTARTS,
    PART,
    LSE,
    OUT,
    Q0: tl.constexpr,
    Q1: tl.constexpr,
    O0: tl.constexpr,
    O1: tl.constexpr,
    K0: tl.constexpr,
    K2: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    QCAP: tl.constexpr,
    SCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
    PV_SPLIT: tl.constexpr,
    QK_PIPELINE: tl.constexpr,
):
    item, mb, split = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    seq, kh = item // HK, item % HK
    first = tl.load(STARTS + seq)
    nq = tl.load(STARTS + seq + 1) - first
    if nq < 1:
        return
    G: tl.constexpr = HQ // HK
    ROWS: tl.constexpr = QCAP * G
    if mb * BM >= nq * G:
        return
    pfirst = tl.load(PSTARTS + seq)
    prefix = tl.load(PSTARTS + seq + 1) - pfirst
    m = mb * BM + tl.arange(0, BM)
    qpos, qh = m // G, kh * G + m % G
    n = tl.arange(0, BN)
    d = tl.arange(0, D)
    if BK == D:
        q_full = tl.load(
            Q + (first + qpos[:, None]) * Q0 + qh[:, None] * Q1 + d[None, :],
            mask=(m < nq * G)[:, None],
            other=0.0,
        )
    maximum = tl.full((BM,), -float("inf"), tl.float32)
    denom = tl.zeros((BM,), tl.float32)
    if PV_SPLIT:
        half = tl.arange(0, D // 2)
        acc_low = tl.zeros((BM, D // 2), tl.float32)
        acc_high = tl.zeros((BM, D // 2), tl.float32)
    else:
        acc = tl.zeros((BM, D), tl.float32)
    # 这个行块最多看到第 seen 个新 token。新 token 凑满整格排在 [0, head)，前缀排在 [head, head + prefix)
    seen = tl.cdiv(tl.minimum((mb + 1) * BM, nq * G), G).to(tl.int32)
    head = tl.cdiv(seen, BN) * BN
    range_end = (head + prefix).to(tl.int32)
    segment = tl.cdiv(range_end, SPLITS * BN) * BN
    begin = split * segment
    end = tl.minimum(begin + segment, range_end)
    for tail in tl.static_range(2):
        if tail:
            loop_begin = tl.maximum(begin, (end // BN) * BN)
            loop_end = end
        else:
            loop_begin = begin
            loop_end = (end // BN) * BN
        for start in tl.range(loop_begin, loop_end, BN):
            ns = start + n
            valid = tl.full((BN,), True, tl.int1)
            if tail:  # 只有前缀的最后一格会不满
                valid = ns < end
                fresh = False
                KS, VS = KB, VB
            else:
                fresh = start < head
                KS, VS = tl.where(fresh, KX, KB), tl.where(fresh, VX, VB)
            slot = tl.load(TABLE + pfirst + (ns - head), mask=valid & (ns >= head), other=0).to(tl.int64)
            slot = tl.where(ns < head, first + tl.minimum(ns, seen - 1), slot)  # 凑数的列读最后一个新 token，下面会遮掉
            scores = tl.zeros((BM, BN), tl.float32)
            for ki in tl.range(D // BK, num_stages=QK_PIPELINE):
                kd = ki * BK + tl.arange(0, BK)
                if BK == D:
                    q = q_full
                else:
                    q = tl.load(
                        Q
                        + (first + qpos[:, None]) * Q0
                        + qh[:, None] * Q1
                        + kd[None, :],
                        mask=(m < nq * G)[:, None],
                        other=0.0,
                    )
                k = tl.load(
                    KS + slot[None, :] * K0 + kh * K2 + kd[:, None],
                    mask=valid[None, :],
                    other=0.0,
                )
                scores = tl.dot(q, k.to(q.dtype), scores)
            scores *= SCALE * 1.4426950408889634
            score_mask = valid[None, :] & (m[:, None] < nq * G)
            if not tail:  # 新 token 只能看到自己和前面的；前缀全能看
                score_mask = score_mask & ((ns[None, :] >= head) | (ns[None, :] <= qpos[:, None]))
            scores = tl.where(score_mask, scores, -float("inf"))
            new_max = tl.maximum(maximum, tl.max(scores, 1))
            safe_max = tl.where(new_max == -float("inf"), 0.0, new_max)
            alpha = tl.exp2(maximum - safe_max)
            p = tl.exp2(scores - safe_max[:, None])
            if PV_SPLIT:
                acc_low *= alpha[:, None]
                acc_high *= alpha[:, None]
                v_low = tl.load(
                    VS + slot[:, None] * K0 + kh * K2 + half[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                v_high = tl.load(
                    VS + slot[:, None] * K0 + kh * K2 + (half[None, :] + D // 2),
                    mask=valid[:, None],
                    other=0.0,
                )
                prob = p.to(Q.dtype.element_ty)
                acc_low = tl.dot(prob, v_low.to(prob.dtype), acc_low)
                acc_high = tl.dot(prob, v_high.to(prob.dtype), acc_high)
            else:
                acc *= alpha[:, None]
                v = tl.load(
                    VS + slot[:, None] * K0 + kh * K2 + d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                )
                acc = tl.dot(p.to(Q.dtype.element_ty), v, acc)
            denom = denom * alpha + tl.sum(p, 1)
            maximum = new_max
    norm = tl.where(denom > 0.0, denom, 1.0)[:, None]
    live = m < nq * G
    if SPLITS == 1:
        to = OUT + (first + qpos[:, None]) * O0 + qh[:, None] * O1
    else:
        row = ((seq * HK + kh) * ROWS + m) * SPLITS + split
        to = PART + row[:, None] * D
        tl.store(
            LSE + row,
            maximum + tl.log2(denom),
            mask=live,
        )
    if PV_SPLIT:
        tl.store(to + half[None, :], acc_low / norm, mask=live[:, None])
        tl.store(to + (half[None, :] + D // 2), acc_high / norm, mask=live[:, None])
    else:
        tl.store(to + d[None, :], acc / norm, mask=live[:, None])


@triton.jit
def _segmented_attention_reduce(
    PART,
    LSE,
    OUT,
    STARTS,
    O0: tl.constexpr,
    O1: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    QCAP: tl.constexpr,
    SPLITS: tl.constexpr,
    REDUCE_D: tl.constexpr,
):
    m, item, db = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    seq, kh = item // HK, item % HK
    first = tl.load(STARTS + seq)
    nq = tl.load(STARTS + seq + 1) - first
    G: tl.constexpr = HQ // HK
    ROWS: tl.constexpr = QCAP * G
    if nq < 1 or m >= nq * G:
        return
    s = tl.arange(0, SPLITS)
    d = db * REDUCE_D + tl.arange(0, REDUCE_D)
    row = ((seq * HK + kh) * ROWS + m) * SPLITS
    lse = tl.load(LSE + row + s)
    weights = tl.exp2(lse - tl.max(lse, 0))
    part = tl.load(
        PART + (row + s)[:, None] * D + d[None, :],
        mask=d[None, :] < D,
        other=0.0,
    )
    result = tl.sum(part * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(
        OUT + (first + m // G) * O0 + (kh * G + m % G) * O1 + d,
        result,
        mask=d < D,
    )
