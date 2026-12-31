"""SGLang 自带的切段核，对 AMD 消费卡开门，接到普通追问上。改动最小的一个臂。

做法：前缀切成 SPLITS 段并行算，每段写下部分结果和 log 权重；第二个内核把各段合起来，顺手算新 token 之间的那一小块。

出处（都是 Apache-2.0，Copyright SGLang contributors，https://github.com/sgl-project/sglang）：
  _verify_prefix_stage1、_verify_combine_stage2、切几段的规则
    v1.0.1，提交 48602b700b00aab999a28a1925c8012bec4c604a
    python/sglang/kernels/ops/attention/verify_splitkv.py，blob c978c55659ced3e7e7a90d38732ff5a919644d0b
  _append_merge，以及「8 个新 token 以内走原合并核、9 到 64 走这个」的分法
    PR #63095，提交 fcfb684465514a257ede8b53429542a97cc5738f（写这份时还没合并）
  原合并核用 8 个波而不是 1 个
    PR #62131（2026-12-27 合并进 main）

我们改了（三个内核除第 2 条外一个字没动，改的都是启动它们的条件和参数）：
  1. 放宽开门条件。原来只对 CUDA sm_80 以上（#63095）和 gfx950（猜测解码）开，#63095 还只收一个请求、64 个新 token 以内、头维 128。
     现在不看显卡型号，多个请求一起来也收，新 token 到 256 个，头维 128 和 256。
     前缀核本来就按「请求 × 头 × 段」启动，行数是编译参数，直接多给就行；合并核一次只认一个请求，所以一个请求启动一次。
     头维 256 时一块最多 128 行（256 行的 Q 过不了 64 KB 共享内存），多出来的行当成「另一个请求」：同一份前缀的槽位表重复几遍，
     中间结果按步长拼回一整块，合并核看不出差别。多个请求一起来时没做这一步，所以头维 256 只收 128 个新 token 以内。
  2. _append_merge 里写死的头维 128 换成常量 D，头维 256 也能走。
  3. 超过 64 行时，波数按每个波 16 行往上加（128 行 8 个，256 行 16 个）：矩阵指令一次吃 16 行，一个波少于 16 行就有一半白算。
  4. 临时显存开一块反复用，原来每次新开。
  5. 前缀核一次至少算 16 行（ROWS），不够的行遮住。原来是几个新 token 就几行；4 行时 Triton 3.6.0 在 RDNA3 上编不出来，
     3.7.0 编得出但没用上矩阵指令（头维 256 还溢出 221 处），3.9.0 自己会补成 16 行，没差别。想看原样就给 ROWS=1。
  6. 切几段、几个波、一次读几列可以从外面给，不给就按原来的规则。

段数和核心数：原来的规则只看前缀长度（4096、8192 两道坎，切 4、8、16 段），不读显卡报的核心数，所以 RDNA 报的是 CU 还是 WGP 都不影响。
那两道坎是原作者在 MI350X 上调的（注释里按约 132 个 CU 算），RDNA 卡小得多，段数未必合适：上卡时用 SPLITS 试。工作组数 = 请求数 × 查询头数 × 段数。
"""
import torch
import triton
import triton.language as tl

LABEL = "SGLang 自带切段核"
SOURCE = "SGLang v1.0.1 verify_splitkv.py（48602b700b00）+ PR #63095（fcfb68446551）+ PR #62131，Apache-2.0"
CONFIGS = [{}]  # 原来的规则
JUDGE = [{"SPLITS": 32}, {"SPLITS": 8, "COLS": 64, "TILE": 64}]  # 第一组：前缀不够切 32 段的用例上，后面的段是空的
SWEEP = [{"SPLITS": 8}] + [{"SPLITS": s, "COLS": 64} for s in (4, 8, 16, 32, 64)] + [{"SPLITS": s, "COLS": 64, "TILE": 64} for s in (8, 16, 32)]  # 计时时每格都试，免得拿没调过的它来比
HIP = torch.version.hip is not None
# extend_attention_fwd 的其余功能这里都没写。谁打开了就报错，不许悄悄算错
OFF = {"logit_cap": 0.0, "sliding_window_size": -1, "sinks": None, "window_kv_offsets": None, "xai_temperature_len": -1, "lse_extend": None, "skip_prefix": False, "skip_extend": False, "page_size": 1, "score_mod": None, "aux_tensors": None, "block_boundaries": None}
_buf = {}  # 临时显存，反复用


def supports(shape):
    if max(shape["q_lens"]) > 256:
        return "新 token 超过 256 个"
    if shape["dim"] == 256 and max(shape["q_lens"]) > 128 and len(shape["q_lens"]) > 1:
        return "头维 256、多个请求一起来，新 token 超过 128 个"
    return None if shape["dim"] in (128, 256) else "只写了头维 128 和 256"


def fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr, max_len_extend,
        k_scale, v_scale, sm_scale=None, *, extend_seq_lens_cpu=None, SPLITS=0, WARPS=0, ROWS=16, COLS=32, TILE=0, **other):
    (_, H, D), KH, B, T = q_extend.shape, k_extend.shape[1], qo_indptr.shape[0] - 1, max_len_extend
    on = [n for n, v in OFF.items() if other.get(n, v) is not v and other[n] != v]
    why = supports({"q_lens": [T] * B, "dim": D}) or (None if custom_mask is None and is_causal else "只做因果注意力") or ("没写这些功能：" + "、".join(on) if on else None)
    if why:
        raise ValueError(why)
    P, G, scale = kv_indices.numel() // B, H // KH, sm_scale or D**-0.5
    S, L = SPLITS or (4 if P < 4096 else 8 if P < 8192 else 16), triton.next_power_of_2(T)
    R = max(L, ROWS)
    M = min(R, TILE or 32768 // D) if B == 1 else R  # 前缀核一块几行
    n, tiles, waves = B * H * S * R, triton.cdiv(T, M), lambda rows: max(4, rows // 16)
    if "x" not in _buf or _buf["x"].numel() < n * (D + 1) or _buf["x"].device != q_extend.device:
        _buf["x"] = torch.empty(n * (D + 1), dtype=torch.float32, device=q_extend.device)
    part, lse = _buf["x"][: n * D], _buf["x"][n * D: n * (D + 1)]  # [请求, 查询头, 段, 行, 头维]、[请求, 查询头, 段, 行]
    so, sl = (H * S * R * D, S * R * D, R * D, D), (H * S * R, S * R, R)
    q_ptr, kv_ptr, slots, block = qo_indptr, kv_indptr, kv_indices, (so, sl)
    if tiles > 1:  # 一个请求拆成几块，每块当一个请求；第 i 块写到第 i × M 行
        step = torch.arange(tiles + 1, device=q_extend.device)
        q_ptr, kv_ptr, slots, block = (step * M).clamp(max=T), step.int() * P, kv_indices.repeat(tiles), ((M * D, *so[1:]), (M, *sl[1:]))
    amd = {"waves_per_eu": 4, "matrix_instr_nonkdim": 16} if HIP else {}
    st = lambda *xs: [y for x in xs for y in x.stride()[:2]]
    _verify_prefix_stage1[(B * tiles, H, S)](
        q_extend, k_buffer, v_buffer, scale, k_scale, v_scale, q_ptr, kv_ptr, slots, part, lse, *st(q_extend, k_buffer, v_buffer), *block[0], *block[1],
        kv_group_num=G, N_SPLITS=S, L_EXT=M, HEAD_DIM=D, V_HEAD_DIM=D, BLOCK_DMODEL=D, BLOCK_DV=D, BLOCK_N=COLS, MIN_BLOCK_KV=COLS, num_warps=WARPS or waves(M), num_stages=1, **amd)
    if T <= 8:
        _verify_combine_stage2[(B, H)](
            part, lse, q_extend, k_extend, v_extend, o_extend, None, scale, qo_indptr, *so, *sl, *st(q_extend, k_extend, v_extend, o_extend),
            kv_group_num=G, N_SPLITS=S, L_EXT=L, HEAD_DIM=D, V_HEAD_DIM=D, BLOCK_DMODEL=D, BLOCK_DV=D, HAS_SINK=False, num_warps=8, num_stages=1)
        return
    a = 0
    for b, t in enumerate(extend_seq_lens_cpu or qo_indptr.diff().tolist()):  # 合并核一次认一个请求
        if t:
            _append_merge[(t, H)](part[b * so[0]:], lse[b * sl[0]:], *(x[a:] for x in (q_extend, k_extend, v_extend, o_extend)), scale, *st(q_extend, k_extend, v_extend, o_extend), GROUP=G, SPLITS=S, PAD=R, D=D, num_warps=waves(R), num_stages=1)
        a += t


@triton.jit
def _verify_prefix_stage1(
    Q,  # [extend_tokens, H_Q, D]
    K_Buffer,  # [pool_tokens, H_KV, D]
    V_Buffer,  # [pool_tokens, H_KV, Dv]
    sm_scale,
    k_scale,  # fp8 dequant multiplier for prefix K (1.0 if bf16)
    v_scale,  # fp8 dequant multiplier for prefix V (1.0 if bf16)
    qo_indptr,  # [BS+1] int32  -> rows of Q (draft queries)
    kv_indptr,  # [BS+1] int32  -> rows of kv_indices (prefix)
    kv_indices,  # [sum prefix] int64
    Att_Out,  # [BS, H_Q, N_SPLITS, L_EXT, Dv]  fp32
    Att_Lse,  # [BS, H_Q, N_SPLITS, L_EXT]      fp32
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    kv_group_num: tl.constexpr,
    N_SPLITS: tl.constexpr,
    L_EXT: tl.constexpr,  # padded power-of-2 row tile (>= real l_ext)
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_kv_id = tl.program_id(2)

    cur_kv_head = cur_head // kv_group_num

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_l = tl.arange(0, L_EXT)

    # real number of draft query tokens for this seq
    cur_q_start = tl.load(qo_indptr + cur_batch)
    l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
    mask_l = offs_l < l_ext

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx

    # split sizing identical to the decode kernel
    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, N_SPLITS), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = tl.zeros([L_EXT], dtype=tl.float32) - float("inf")
    e_sum = tl.zeros([L_EXT], dtype=tl.float32)
    acc = tl.zeros([L_EXT, BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        # q tile: [L_EXT, D]
        offs_q = (
            (cur_q_start + offs_l)[:, None] * stride_qbs
            + cur_head * stride_qh
            + offs_d[None, :]
        )
        q = tl.load(
            Q + offs_q,
            mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        )
        q_k = q.to(K_Buffer.dtype.element_ty)

        base_offs_k = cur_kv_head * stride_buf_kh + offs_d[:, None]
        base_offs_v = cur_kv_head * stride_buf_vh + offs_dv[None, :]

        for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < split_kv_end
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=n_mask,
                other=0,
            )
            # K block: [D, BLOCK_N]
            offs_buf_k = kv_loc[None, :] * stride_buf_kbs + base_offs_k
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(offs_d[:, None] < HEAD_DIM) & n_mask[None, :],
                other=0.0,
            )
            qk = tl.dot(q_k, k)  # [L_EXT, BLOCK_N]
            qk *= sm_scale * k_scale  # fp8 dequant of prefix K (k_scale==1 if bf16)
            # NO causal mask: full prefix is visible to all draft tokens.
            qk = tl.where(n_mask[None, :], qk, float("-inf"))

            # V block: [BLOCK_N, Dv]
            offs_buf_v = kv_loc[:, None] * stride_buf_vbs + base_offs_v
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=n_mask[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
                other=0.0,
            )

            n_e_max = tl.maximum(tl.max(qk, 1), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            acc *= re_scale[:, None]
            acc += tl.dot(p.to(v.dtype), v)
            e_sum = e_sum * re_scale + tl.sum(p, 1)
            e_max = n_e_max

        # fp8 dequant of prefix V: scale the accumulated (pre-normalised) output.
        acc *= v_scale

        offs_o = (
            cur_batch * stride_ob
            + cur_head * stride_oh
            + split_kv_id * stride_os
            + offs_l[:, None] * stride_ol
            + offs_dv[None, :]
        )
        tl.store(
            Att_Out + offs_o,
            acc / e_sum[:, None],
            mask=mask_l[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
        )

        offs_lse = (
            cur_batch * stride_lb
            + cur_head * stride_lh
            + split_kv_id * stride_ls
            + offs_l
        )
        tl.store(Att_Lse + offs_lse, e_max + tl.log(e_sum), mask=mask_l)
    else:
        # split did not run: write a sentinel lse so stage2 can ignore it.
        offs_lse = (
            cur_batch * stride_lb
            + cur_head * stride_lh
            + split_kv_id * stride_ls
            + offs_l
        )
        tl.store(
            Att_Lse + offs_lse,
            tl.zeros([L_EXT], tl.float32) - float("inf"),
            mask=mask_l,
        )


@triton.jit
def _verify_combine_stage2(
    Att_Out,  # [BS, H_Q, N_SPLITS, L_EXT, Dv]  fp32
    Att_Lse,  # [BS, H_Q, N_SPLITS, L_EXT]      fp32
    Q,  # [extend_tokens, H_Q, D]   (draft queries)
    K_Extend,  # [extend_tokens, H_KV, D]
    V_Extend,  # [extend_tokens, H_KV, Dv]
    O_Out,  # [extend_tokens, H_Q, Dv]  (final, written)
    Sinks,  # [H_Q] per-head sink logits (read only if HAS_SINK)
    sm_scale,
    qo_indptr,  # [BS+1] int32
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_keh,
    stride_vebs,
    stride_veh,
    stride_oobs,
    stride_ooh,
    kv_group_num: tl.constexpr,
    N_SPLITS: tl.constexpr,
    L_EXT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    HAS_SINK: tl.constexpr,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_kv_head = cur_head // kv_group_num

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_l = tl.arange(0, L_EXT)
    offs_s = tl.arange(0, N_SPLITS)

    cur_q_start = tl.load(qo_indptr + cur_batch)
    l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
    mask_l = offs_l < l_ext

    # ---- (a) combine prefix splits (logsumexp) ----------------------------
    # lse: [N_SPLITS, L_EXT]
    offs_lse = (
        cur_batch * stride_lb
        + cur_head * stride_lh
        + offs_s[:, None] * stride_ls
        + offs_l[None, :]
    )
    lse = tl.load(
        offs_lse + Att_Lse,
        mask=mask_l[None, :],
        other=float("-inf"),
    )  # [N_SPLITS, L_EXT]
    m_p = tl.max(lse, 0)  # [L_EXT]
    # With no prefix keys every lse is -inf, and exp(-inf - -inf) would be NaN;
    # weigh the splits at 0 there, so the row attends to the draft keys only.
    has_prefix = m_p > float("-inf")  # [L_EXT]
    w = tl.exp(lse - tl.where(has_prefix, m_p, 0.0)[None, :])  # [N_SPLITS, L_EXT]
    denom_p = tl.sum(w, 0)  # [L_EXT]

    # weighted-sum of partial outputs: o_prefix[L_EXT, Dv]
    # Att_Out[b,h,s,l,dv]
    offs_ao = (
        cur_batch * stride_ob
        + cur_head * stride_oh
        + offs_s[:, None, None] * stride_os
        + offs_l[None, :, None] * stride_ol
        + offs_dv[None, None, :]
    )
    # A split with no keys gets only the -inf lse sentinel from stage 1;
    # its Att_Out is uninitialized, and NaN there would survive the zero weight.
    split_ran = lse > float("-inf")  # [N_SPLITS, L_EXT]; implies mask_l
    ao = tl.load(
        offs_ao + Att_Out,
        mask=split_ran[:, :, None] & (offs_dv[None, None, :] < V_HEAD_DIM),
        other=0.0,
    )  # [N_SPLITS, L_EXT, Dv]
    o_prefix = tl.sum(ao * w[:, :, None], 0)  # [L_EXT, Dv]
    o_prefix = tl.where(has_prefix[:, None], o_prefix / denom_p[:, None], 0.0)
    lse_prefix = m_p + tl.log(denom_p)  # [L_EXT]

    # ---- (b) draft-draft causal attention (L_EXT x L_EXT) -----------------
    # load draft queries [L_EXT, D], draft K/V [L_EXT, D]/[L_EXT, Dv]
    offs_q = (
        (cur_q_start + offs_l)[:, None] * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(
        Q + offs_q,
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    offs_ke = (
        (cur_q_start + offs_l)[:, None] * stride_kebs
        + cur_kv_head * stride_keh
        + offs_d[None, :]
    )
    ke = tl.load(
        K_Extend + offs_ke,
        mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
        other=0.0,
    ).to(tl.float32)
    offs_ve = (
        (cur_q_start + offs_l)[:, None] * stride_vebs
        + cur_kv_head * stride_veh
        + offs_dv[None, :]
    )
    ve = tl.load(
        V_Extend + offs_ve,
        mask=mask_l[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
        other=0.0,
    ).to(tl.float32)

    # scores[i,j] = q_i . k_j  (i query, j key)  -> [L_EXT, L_EXT]
    qk = tl.sum(q[:, None, :] * ke[None, :, :], 2) * sm_scale
    # causal among drafts: query i sees key j iff j <= i, and both valid
    causal = (offs_l[None, :] <= offs_l[:, None]) & mask_l[None, :] & mask_l[:, None]
    qk = tl.where(causal, qk, float("-inf"))
    m_d = tl.max(qk, 1)  # [L_EXT]
    pd = tl.exp(qk - m_d[:, None])  # [L_EXT, L_EXT]
    denom_d = tl.sum(pd, 1)  # [L_EXT]
    o_draft = tl.sum(pd[:, :, None] * ve[None, :, :], 1)  # [L_EXT, Dv]
    o_draft = o_draft / denom_d[:, None]
    lse_draft = m_d + tl.log(denom_d)  # [L_EXT]

    # ---- (c) final LSE merge (prefix vs draft) ----------------------------
    m = tl.maximum(lse_prefix, lse_draft)
    wp = tl.exp(lse_prefix - m)
    wd = tl.exp(lse_draft - m)
    denom = wp + wd
    if HAS_SINK:
        # As in extend_attention_fwd: the sink adds exp(sink) to the softmax
        # denominator and contributes no value.
        sink = tl.load(Sinks + cur_head).to(tl.float32)
        denom += tl.exp(sink - m)
    o = (o_prefix * wp[:, None] + o_draft * wd[:, None]) / denom[:, None]

    offs_oo = (
        (cur_q_start + offs_l)[:, None] * stride_oobs
        + cur_head * stride_ooh
        + offs_dv[None, :]
    )
    tl.store(
        O_Out + offs_oo,
        o.to(O_Out.dtype.element_ty),
        mask=mask_l[:, None] & (offs_dv[None, :] < V_HEAD_DIM),
    )


@triton.jit
def _append_merge(
    Partial,
    Lse,
    Q,
    K,
    V,
    O,
    scale,
    qs,
    qh,
    ks,
    kh,
    vs,
    vh,
    os,
    oh,
    GROUP: tl.constexpr,
    SPLITS: tl.constexpr,
    PAD: tl.constexpr,
    D: tl.constexpr,
):
    # One query per program. Row i sees the full cached prefix and suffix 0..i.
    i, h = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    j = tl.arange(0, PAD)
    # VerifySplitKV scratch is contiguous [1, head, split, padded row, dim].
    # Lse omits the last dimension. Only rows in this single sequence run.
    src = (h * SPLITS + tl.arange(0, SPLITS)) * PAD + i
    lse = tl.load(Lse + src)
    valid = lse > -float("inf")
    partial = tl.load(
        Partial + src[:, None] * D + d[None, :], mask=valid[:, None], other=0.0
    )
    q = tl.load(Q + i * qs + h * qh + d).to(tl.float32)
    g = h // GROUP
    k = tl.load(
        K + j[:, None] * ks + g * kh + d[None, :], mask=j[:, None] <= i, other=0.0
    ).to(tl.float32)
    v = tl.load(
        V + j[:, None] * vs + g * vh + d[None, :], mask=j[:, None] <= i, other=0.0
    ).to(tl.float32)
    scores = tl.where(j <= i, tl.sum(k * q[None, :], 1) * scale, -float("inf"))
    # Each normalized prefix partial has log mass lse. Each suffix key is a singleton.
    peak = tl.maximum(tl.max(lse, 0), tl.max(scores, 0))
    a, b = tl.exp(lse - peak), tl.exp(scores - peak)
    num = tl.sum(partial * a[:, None], 0) + tl.sum(v * b[:, None], 0)
    out = num / (tl.sum(a, 0) + tl.sum(b, 0))
    tl.store(O + i * os + h * oh + d, out)
