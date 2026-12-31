"""搬来的 FlagGems 合并核：不切段，只把同一个 KV 头的几个查询头合在一起算，K、V 只读一遍。新 token 多的时候是强基线。

出处：flagos-ai/FlagGems-sglang PR #371，合并提交 74f14aff09fc5b7b695695afc811e01ce501199e，
  src/flaggems_sglang/runtime/backend/_amd/rdna3/ops/extend_attention.py，blob c78efca50fd8f7883bee452b48809f2e8053bc05
  Copyright 2026 FlagOS Contributors，Apache License 2.0
它专为 gfx1100（W7900D）写，KV 布局和槽位表本来就和 SGLang 一样。

我们改了：
  1. 结果直接写进给定的 o_extend。原来是新开一个 fp32 张量返回。
  2. 分数的缩放用传进来的 sm_scale。原来写死 1/√头维。
  3. 删掉 fp32 那支和旧的通用核（它自己也只在合并核不支持时才用）。
内核正文别的一个字没动，块的选法也照旧。

段数和核心数：它不切段，也不读核心数。工作组数 = KV 头 × 行块数，新 token 少的时候喂不饱大卡，这是它的弱点。
头维 256 时按「要读多少个 KV token」（2 的 20 次方为界）在 16 行和 128 行两种块之间选，同样和核心数无关。可以用 WIDE 强选：0 按原规则，1 小块，2 大块。
"""
import math

import torch
import triton
import triton.language as tl

LABEL = "FlagGems 合并核"
SOURCE = "FlagGems-sglang PR #371（74f14aff09fc），Apache-2.0"
CONFIGS = [{}]
# extend_attention_fwd 的其余功能这里都没写。谁打开了就报错，不许悄悄算错
OFF = {"logit_cap": 0.0, "sliding_window_size": -1, "sinks": None, "window_kv_offsets": None, "xai_temperature_len": -1, "lse_extend": None, "skip_prefix": False, "skip_extend": False, "page_size": 1, "score_mod": None, "aux_tensors": None, "block_boundaries": None}


def supports(shape):
    if shape["heads"] // shape["kv_heads"] > 8:
        return "每组超过 8 个查询头"
    return None if shape["dim"] in (128, 256) else "只查过头维 128 和 256"


def fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr, max_len_extend,
        k_scale, v_scale, sm_scale=None, *, extend_seq_lens_cpu=None, WIDE=0, **other):
    (N, H, D), KH, B = q_extend.shape, k_extend.shape[1], qo_indptr.shape[0] - 1
    G = H // KH
    on = [n for n, v in OFF.items() if other.get(n, v) is not v and other[n] != v]
    why = supports({"heads": H, "kv_heads": KH, "dim": D}) or (None if custom_mask is None and is_causal and k_scale == v_scale == 1.0 else "只做因果注意力，KV 不带缩放") or ("没写这些功能：" + "、".join(on) if on else None)
    if why or k_extend.stride() != v_extend.stride() or k_buffer.stride() != v_buffer.stride():
        raise ValueError(why or "K 和 V 的步长要一样")
    if D <= 128:
        BM, BN, warps = 64, 32, 4
    else:
        work = B * KH * math.ceil(N / B / (16 // G)) * (kv_indices.numel() / B + N / B / 2)
        BM, BN, warps = (16, 32, 4) if WIDE == 1 or not WIDE and work < 1 << 20 else (128, 64, 8)
    grid_m = max(1, triton.cdiv(max_len_extend, BM // G))
    _extend_attention_packed_kernel[(grid_m, KH, B)](
        q_extend, k_extend, v_extend, k_buffer, v_buffer, o_extend, qo_indptr, kv_indptr, kv_indices, 1.4426950408889634 * (sm_scale or D**-0.5), grid_m, k_buffer.shape[0],
        *q_extend.stride()[:2], *k_extend.stride()[:2], *k_buffer.stride()[:2], *o_extend.stride()[:2],
        group_size=G, head_dim=D, block_m=BM, block_n=BN, block_d=D, num_warps=warps, num_stages=1)


@triton.jit
def _packed_block(
    acc,
    l_i,
    m_i,
    q,
    k_base,
    v_base,
    rows,
    stride_t,
    dim_offsets,
    dim_mask,
    key_valid,
    allow,
    qk_scale,
):
    kv_mask = key_valid[:, None] & dim_mask[None, :]
    k = tl.load(
        k_base + rows[None, :] * stride_t + dim_offsets[:, None],
        mask=tl.trans(kv_mask),
        other=0.0,
    )
    qk = tl.dot(q, k) * qk_scale
    qk = tl.where(allow, qk, -1.0e30)
    m_new = tl.maximum(m_i, tl.max(qk, axis=1))
    p = tl.math.exp2(qk - m_new[:, None])
    alpha = tl.math.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, axis=1)
    v = tl.load(
        v_base + rows[:, None] * stride_t + dim_offsets[None, :],
        mask=kv_mask,
        other=0.0,
    )
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return acc, l_i, m_new


@triton.jit
def _extend_attention_packed_kernel(
    q_ptr,
    ke_ptr,
    ve_ptr,
    kb_ptr,
    vb_ptr,
    out_ptr,
    qo_ptr,
    kvp_ptr,
    kvi_ptr,
    qk_scale,
    grid_m,
    buffer_tokens,
    stride_q_token,
    stride_q_head,
    stride_ke_token,
    stride_ke_head,
    stride_kb_token,
    stride_kb_head,
    stride_out_token,
    stride_out_head,
    group_size: tl.constexpr,
    head_dim: tl.constexpr,
    block_m: tl.constexpr,
    block_n: tl.constexpr,
    block_d: tl.constexpr,
):
    # row r of a tile is token r // group_size and query head r % group_size of the group, so every K/V
    # tile is loaded once for the whole group
    pid_m = tl.program_id(0)
    kv_head = tl.program_id(1)
    seq = tl.program_id(2)
    tokens: tl.constexpr = block_m // group_size
    r = tl.arange(0, block_m)
    r_token = r // group_size
    head = kv_head * group_size + r % group_size
    row_ok = r < tokens * group_size
    q_start = tl.load(qo_ptr + seq)
    extend_length = tl.load(qo_ptr + seq + 1) - q_start
    prefix_start = tl.load(kvp_ptr + seq)
    prefix_length = tl.load(kvp_ptr + seq + 1) - prefix_start
    num_m = tl.cdiv(extend_length, tokens)
    dim_offsets = tl.arange(0, block_d)
    dim_mask = dim_offsets < head_dim
    key_offsets = tl.arange(0, block_n)
    kb_base = kb_ptr + kv_head * stride_kb_head
    vb_base = vb_ptr + kv_head * stride_kb_head
    ke_base = ke_ptr + q_start * stride_ke_token + kv_head * stride_ke_head
    ve_base = ve_ptr + q_start * stride_ke_token + kv_head * stride_ke_head
    # every program walks the query blocks pid_m, pid_m + grid_m, ... from the longest causal range down
    for it in range(pid_m, num_m, grid_m):
        m_block = num_m - 1 - it
        token = m_block * tokens + r_token
        query_mask = row_ok & (token < extend_length)
        q_rows = q_start + token
        q = tl.load(
            q_ptr
            + q_rows[:, None] * stride_q_token
            + head[:, None] * stride_q_head
            + dim_offsets[None, :],
            mask=query_mask[:, None] & dim_mask[None, :],
            other=0.0,
        )
        m_i = tl.full([block_m], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([block_m], dtype=tl.float32)
        acc = tl.zeros([block_m, block_d], dtype=tl.float32)
        for key_start in range(0, prefix_length, block_n):
            key_valid = key_start + key_offsets < prefix_length
            rows = tl.load(
                kvi_ptr + prefix_start + key_start + key_offsets,
                mask=key_valid,
                other=0,
            )
            rows = tl.where(rows < 0, rows + buffer_tokens, rows)
            acc, l_i, m_i = _packed_block(
                acc,
                l_i,
                m_i,
                q,
                kb_base,
                vb_base,
                rows,
                stride_kb_token,
                dim_offsets,
                dim_mask,
                key_valid,
                key_valid[None, :],
                qk_scale,
            )
        extend_limit = tl.minimum(extend_length, (m_block + 1) * tokens)
        for key_start in range(0, extend_limit, block_n):
            keys = key_start + key_offsets
            key_valid = keys < extend_length
            allow = key_valid[None, :] & (keys[None, :] <= token[:, None])
            acc, l_i, m_i = _packed_block(
                acc,
                l_i,
                m_i,
                q,
                ke_base,
                ve_base,
                keys,
                stride_ke_token,
                dim_offsets,
                dim_mask,
                key_valid,
                allow,
                qk_scale,
            )
        tl.store(
            out_ptr
            + q_rows[:, None] * stride_out_token
            + head[:, None] * stride_out_head
            + dim_offsets[None, :],
            acc / l_i[:, None],
            mask=query_mask[:, None] & dim_mask[None, :],
        )
