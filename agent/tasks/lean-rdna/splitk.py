# SPDX-License-Identifier: Apache-2.0
# 出处：SGLang v1.0.1（提交 48602b700b00）
#   python/sglang/kernels/ops/attention/decode_attention.py（从开头到 decode_attention_fwd 之前）
#   python/sglang/kernels/ops/attention/score_mod.py
# 改了什么：标准解码内核和它的启动代码逐字照抄；只把几处 SGLang 内部的导入换成下面这一小段。
#   这份文件不许改，候选要退回标准内核就直接调用它。
import functools
import logging
from types import SimpleNamespace
from typing import NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl


# ---- 代替 SGLang 内部的导入：只回答「是什么卡、几个核」，每次现查 ----
def is_hip() -> bool:
    return torch.version.hip is not None


def get_device_core_count(device_index: int = 0) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


class _Arch:
    num_sms = property(lambda self: get_device_core_count())
    hip = property(lambda self: self if is_hip() else None)
    gcn_arch = property(lambda self: torch.cuda.get_device_properties(0).gcnArchName.split(":")[0])

    def is_sm(self, major: int, minor: int) -> bool:
        return not is_hip() and tuple(torch.cuda.get_device_capability(0)) == (major, minor)


def current_arch() -> _Arch:
    return _Arch()


def is_gfx95_supported() -> bool:
    return is_hip() and current_arch().gcn_arch.startswith("gfx95")


def is_gfx1250_supported() -> bool:
    return is_hip() and current_arch().gcn_arch == "gfx1250"


def _default(value):
    return SimpleNamespace(get=lambda: value)


envs = SimpleNamespace(  # SGLang 的环境变量，这里固定用默认值
    SGLANG_FORCE_LEAN_GRID_CU_MULT=_default(1.0),
    SGLANG_MLA_DECODE_TUNE=_default(False),
    SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS=_default(False),
)


# ---- 以下逐字照抄 ----
def unpack_aux_tensors(score_mod, aux_tensors):
    if score_mod is None:
        return None, 0, 0, 0
    assert aux_tensors is not None and len(aux_tensors) == 1, (
        "Triton score_mod currently requires exactly one aux tensor"
    )
    aux0 = aux_tensors[0]
    assert aux0.dim() == 3 and aux0.stride(2) == 1, (
        f"aux_tensors[0] must be 3D with a contiguous last dim, "
        f"got shape={tuple(aux0.shape)} stride={aux0.stride()}"
    )
    return aux0, aux0.stride(0), aux0.stride(1), aux0.shape[2]


@triton.jit
def relative_bias_score_mod(
    qk, q_pos, kv_pos, q_idx, head, mask, Aux0, aux0_stride_t, aux0_stride_h, aux0_len
):
    """Add ``Aux0[q_idx, head, q_pos - kv_pos]`` when 0 <= q_pos - kv_pos < aux0_len."""
    rel_dist = q_pos - kv_pos
    rel_idx = tl.minimum(tl.maximum(rel_dist, 0), aux0_len - 1)
    bias = tl.load(
        Aux0 + q_idx * aux0_stride_t + head * aux0_stride_h + rel_idx,
        mask=mask & (rel_dist >= 0) & (rel_dist < aux0_len),
        other=0.0,
    )
    return qk + bias


# Above this split budget the grouped stage 1 may loop over splits in a fixed number
# of blocks per (request, head tile) instead of launching one block per split.
_MAX_SPLIT_PROGRAMS = 32
_is_hip = is_hip()
_is_gfx1250 = _is_hip and is_gfx1250_supported()
# ROCm stage 2 tree-merges up to this many FP32 values (splits x padded head dim)
STAGE2_TREE_MAX_ELEMENTS = 16384

logger = logging.getLogger(__name__)


@functools.lru_cache(maxsize=None)
def _device_core_count(device_index: int) -> int:
    return get_device_core_count(device_index)


def _split_programs(
    batch: int, head_tiles: int, max_kv_splits: int, core_count: int
) -> int:
    """Blocks per (request, head tile) for the grouped stage 1, or 0 for one block
    per split. Looping is used only when enough blocks remain to cover the device,
    so a budget sized by the core count (normal-mode MLA) keeps one block per split
    at small batch. Every split is computed the same way for any block count."""
    programs = max(
        _MAX_SPLIT_PROGRAMS,
        triton.next_power_of_2(triton.cdiv(core_count, batch * head_tiles)),
    )
    return programs if programs < max_kv_splits else 0


_MIN_BLOCK_KV = 32


def _rotate_batch(batch: int, uneven_batch: Optional[torch.Tensor]) -> bool:
    # HIP hands workgroups to XCDs round-robin. With batch as the fastest grid axis,
    # an even batch keeps each request on a subset of XCDs, so a long request or
    # CUDA-graph padding rows leave the other XCDs idle. A balanced batch is already
    # spread evenly, so the kernels only rotate while uneven_batch holds 1.
    return _is_hip and batch % 2 == 0 and uneven_batch is not None


# heads per stage-1 tile, shared so the budget's head_tiles cannot drift from the launch
_GROUPED_BLOCK_H = 16


# gfx950 wants 32 where the HIP path otherwise takes 16. That is the model it was picked
# against, not something a sweep isolated: at 16 the first dot is a single 16x16 MFMA
# tile, so the warps only have K=576 to split along and pay a cross-warp reduction every
# KV step, where 32 gives two of them an N tile each. 64 was timed at the batches the
# 4-warp bucket covers and never came out ahead: 3-5% behind at batch 1-3, noise at 4-5.
_MLA_BLOCK_N = 32


class _MlaBucket(NamedTuple):
    """Stage-1 geometry for a batch range. ``batch_max=None`` is the catch-all."""

    num_warps: int
    num_stages: int
    max_splits: int
    batch_max: Optional[int] = None


# gfx950 MLA decode, from a split-count sweep at every captured batch size,
# head_tiles == 1, 68k context (K3 at tp 8). max_splits is where more splits stopped
# paying at small batch, and dividing by batch * head_tiles keeps a smaller tp sane,
# though tuned at tp 8.
_MLA_BUCKETS = (
    _MlaBucket(num_warps=4, num_stages=2, max_splits=112, batch_max=5),
    _MlaBucket(num_warps=2, num_stages=2, max_splits=256, batch_max=24),
    _MlaBucket(num_warps=1, num_stages=1, max_splits=256),
)

# For the paths that must not depend on the batch; the mid bucket sits between the
# other two geometries. Retuning it moves what deterministic inference produces;
# max_splits goes unused there.
_MLA_BUCKET_BATCH_FREE = _MLA_BUCKETS[1]

_KEEP_SCHEDULER_SPLITS = None
_LOGGED_TUNE = False


def _keep_scheduler_splits() -> bool:
    """Whether the caller asked for a specific per-sequence num_kv_splits.

    ``--enable-deterministic-inference`` derives it from a fixed tile size so a
    request's reduction tree cannot depend on its batch mates; a batch-wide count puts
    that back. An explicit tile size or the static-splits env asks for the same thing.
    """
    global _KEEP_SCHEDULER_SPLITS
    if _KEEP_SCHEDULER_SPLITS is None:
        from sglang.srt.runtime_context import get_exec

        try:
            exec_cfg = get_exec()
        except ValueError:
            return False  # not published yet, ask again on the next call
        _KEEP_SCHEDULER_SPLITS = bool(
            exec_cfg.deterministic.enable_deterministic_inference
            or exec_cfg.kernel.triton_attention_split_tile_size
            or envs.SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS.get()
        )
        if _KEEP_SCHEDULER_SPLITS:
            logger.info("MLA decode: keeping the scheduler's num_kv_splits")
    return _KEEP_SCHEDULER_SPLITS


def _v_tokens_last(batch: int, kv_dtype: torch.dtype, head_dim: int) -> bool:
    # Measured on H200 (sm_90), B200 (sm_100) and B300 (sm_103): faster for one request,
    # slower for batches; with fp8 K/V slower at head dim 64 and 128, faster at 256.
    arch = current_arch()
    return (
        batch == 1
        and (kv_dtype.itemsize > 1 or head_dim >= 256)
        and (arch.is_sm(9, 0) or arch.is_sm(10, 0) or arch.is_sm(10, 3))
    )


def _grouped_head_tiles(head_num: int, kv_group_num: int) -> int:
    """Stage-1's grid extent along heads: a whole number of tiles per KV head."""
    kv_head_num = triton.cdiv(head_num, kv_group_num)
    return kv_head_num * triton.cdiv(kv_group_num, _GROUPED_BLOCK_H)


def _mla_bucket(batch: int) -> _MlaBucket:
    for bucket in _MLA_BUCKETS[:-1]:
        if batch <= bucket.batch_max:
            return bucket
    return _MLA_BUCKETS[-1]


def _mla_split_budget(num_warps: int, core_count: int) -> int:
    # about one wave of stage-1 workgroups, taking 4 warps to get one per CU and
    # halving the warps to double how many fit. core_count, not a whole MI355X: a CPX
    # partition exposes 32 of the 256
    return core_count * 4 // num_warps


def _mla_kv_splits(
    batch: int, head_tiles: int, max_kv_splits: int, core_count: int
) -> int:
    """Batch-wide split count for stage-1, or 0 with no device to size it against.

    The budget is a ceiling, not a rounding target: crossing it costs a step, not a
    proportional slice (batch 24, 68k: 21 splits / 504 blocks 358 us, 22 splits /
    528 blocks 528 us). Below it the count stays exact, since each split
    shortens the KV every workgroup walks (batch 136: 7 splits 1628 us, 4 at 2734 us).
    """
    if core_count <= 0:
        return 0
    bucket = _mla_bucket(batch)
    budget = _mla_split_budget(bucket.num_warps, core_count)
    splits = min(max_kv_splits, bucket.max_splits, budget // max(1, batch * head_tiles))
    return max(1, splits)


def _mla_tuning_applies(has_mla: bool, head_dim: int) -> bool:
    # both gates matter: tuned on gfx950 and on Lk=576. Cheapest term first since this
    # runs per layer per decode step, and the env read stays uncached so a test
    # override lands
    return (
        _is_hip
        and has_mla
        and head_dim == 576
        and is_gfx95_supported()
        and envs.SGLANG_MLA_DECODE_TUNE.get()
    )


def _mla_launch_plan(
    q, k_buffer, max_kv_splits: int, has_mla: bool
) -> Tuple[bool, int]:
    """``(take the tuned geometry, batch-wide split count)`` for one decode call.

    Both launches get one decision: stage-2 must merge exactly as many partials as
    stage-1 wrote and a mismatch is silent, so neither the count nor the gate is
    re-derived per launcher. 0 leaves both stages on the scheduler's per-sequence
    counts, their default.
    """
    if not _mla_tuning_applies(has_mla, k_buffer.shape[-1]):
        return False, 0
    if _keep_scheduler_splits():
        return True, 0
    head_num = q.shape[1]
    head_tiles = _grouped_head_tiles(head_num, head_num // k_buffer.shape[-2])
    splits = _mla_kv_splits(
        q.shape[0], head_tiles, max_kv_splits, current_arch().num_sms
    )

    global _LOGGED_TUNE
    if splits and not _LOGGED_TUNE:
        _LOGGED_TUNE = True
        logger.info(
            "MLA decode: gfx950 tuned stage-1 geometry, replacing the scheduler's "
            "num_kv_splits and capped by --triton-attention-num-kv-splits "
            "(SGLANG_MLA_DECODE_TUNE=0 to disable)"
        )
    return True, splits


def _extract_kv_strides(buf, page_size: int):
    """Extract (slot_stride, head_stride, page_stride, tok_stride) for a 3-D
    ``[max_slots, head_num, head_dim]`` KV buffer.

    Returns a 4-tuple of ints suitable for passing as ``stride_buf_*bs``,
    ``stride_buf_*h``, ``stride_buf_*page``, ``stride_buf_*tok``.
    """
    if buf.ndim != 3:
        raise ValueError(f"unexpected KV buffer ndim={buf.ndim}, shape={buf.shape}")
    slot_stride = buf.stride(0)
    head_stride = buf.stride(1)
    page_stride = slot_stride * page_size
    tok_stride = slot_stride
    return slot_stride, head_stride, page_stride, tok_stride


@triton.jit
def tanh(x):
    # Tanh is just a scaled sigmoid
    return 2 * tl.sigmoid(2 * x) - 1


@triton.jit
def _fwd_kernel_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale_withk,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    # Page-aware strides (used when PAGE_SIZE > 1). For
    # PAGE_SIZE == 1 the address math degenerates and these are unused
    # (Triton specializes the dead branch away at compile time).
    stride_buf_kpage,
    stride_buf_ktok,
    stride_buf_vpage,
    stride_buf_vtok,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    logit_cap: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    SCORE_MOD: tl.constexpr = None,
    Aux0=None,
    aux0_stride_t=0,
    aux0_stride_h=0,
    aux0_len=0,
    uneven_batch=None,
    ROTATE_BATCH: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    if ROTATE_BATCH:
        if tl.load(uneven_batch) != 0:
            cur_batch = (cur_batch + cur_head + split_kv_id) % tl.num_programs(0)
    # int64 to avoid overflow of flat offsets into Mid_O when
    # batch * num_head * max_kv_splits * head_dim exceeds 2**31.
    cur_batch = cur_batch.to(tl.int64)

    cur_kv_head = cur_head // kv_group_num

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    kv_splits = tl.load(num_kv_splits + cur_batch)

    if xai_temperature_len > 0:
        offs_qidx = cur_batch_seq_len - 1
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        _qtemp = tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale
        xai_temperature_reg = tl.where(offs_qidx > xai_temperature_len, _qtemp, 1.0)

    off_q = cur_batch * stride_qbs + cur_head * stride_qh + offs_d

    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )
    split_kv_start = kv_len_per_split * split_kv_id
    split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

    e_max = -float("inf")
    e_sum = 0.0
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    if split_kv_end > split_kv_start:
        q = tl.load(Q + off_q, mask=mask_d, other=0.0)
        for start_n in range(split_kv_start, split_kv_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            kv_loc = tl.load(
                kv_indices + cur_batch_kv_start_idx + offs_n,
                mask=offs_n < split_kv_end,
                other=0,
            )
            # Page-aware KV address math. At PAGE_SIZE==1 (legacy
            # / non-shared / shared-at-ps=1), Triton specializes the
            # else-branch away and the SASS is byte-identical to today.
            if PAGE_SIZE == 1:
                offs_buf_k = (
                    kv_loc[:, None] * stride_buf_kbs
                    + cur_kv_head * stride_buf_kh
                    + offs_d[None, :]
                )
            else:
                page_id = kv_loc // PAGE_SIZE
                tok_in_p = kv_loc % PAGE_SIZE
                offs_buf_k = (
                    page_id[:, None] * stride_buf_kpage
                    + tok_in_p[:, None] * stride_buf_ktok
                    + cur_kv_head * stride_buf_kh
                    + offs_d[None, :]
                )
            k = tl.load(
                K_Buffer + offs_buf_k,
                mask=(offs_n[:, None] < split_kv_end) & (mask_d[None, :]),
                other=0.0,
            )
            # Reduce in fp32; a bf16 tl.sum rounds each partial sum in compiler order.
            # Cast the product, not q and k, to avoid a fp32 [BLOCK_N, D] tile.
            qk = tl.sum((q[None, :] * k).to(tl.float32), 1)
            qk *= sm_scale_withk

            if logit_cap > 0:
                qk = logit_cap * tanh(qk / logit_cap)

            if xai_temperature_len > 0:
                qk *= xai_temperature_reg

            if SCORE_MOD is not None:
                qk = SCORE_MOD(
                    qk,
                    cur_batch_seq_len - 1,
                    offs_n,
                    cur_batch,
                    cur_head,
                    offs_n < split_kv_end,
                    Aux0,
                    aux0_stride_t,
                    aux0_stride_h,
                    aux0_len,
                )

            qk = tl.where(offs_n < split_kv_end, qk, float("-inf"))

            if PAGE_SIZE == 1:
                offs_buf_v = (
                    kv_loc[:, None] * stride_buf_vbs
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
            else:
                offs_buf_v = (
                    page_id[:, None] * stride_buf_vpage
                    + tok_in_p[:, None] * stride_buf_vtok
                    + cur_kv_head * stride_buf_vh
                    + offs_dv[None, :]
                )
            v = tl.load(
                V_Buffer + offs_buf_v,
                mask=(offs_n[:, None] < split_kv_end) & (mask_dv[None, :]),
                other=0.0,
            )

            n_e_max = tl.maximum(tl.max(qk, 0), e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max)
            acc *= re_scale
            acc += tl.sum(p[:, None] * v, 0)

            e_sum = e_sum * re_scale + tl.sum(p, 0)
            e_max = n_e_max

        offs_mid_o = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
            + offs_dv
        )

        tl.store(
            Att_Out + offs_mid_o,
            acc / e_sum,
            mask=(mask_dv),
        )

        offs_mid_o_1 = (
            cur_batch * stride_mid_ob
            + cur_head * stride_mid_oh
            + split_kv_id * stride_mid_os
        ) // Lv

        tl.store(
            Att_Lse + offs_mid_o_1,
            e_max + tl.log(e_sum),
        )


def _decode_att_m_fwd(
    q,
    k_buffer,
    v_buffer,
    att_out,
    att_lse,
    kv_indptr,
    kv_indices,
    num_kv_splits,
    max_kv_splits,
    sm_scale_withk,
    logit_cap,
    xai_temperature_len=-1,
    page_size: int = 1,
    score_mod=None,
    aux_tensors=None,
    uneven_batch=None,
):
    BLOCK = 64
    # [TODO] work around SGPR limit on MI3xx
    if _is_hip:
        BLOCK = 8
    MAX_KV_SPLITS = max_kv_splits
    Lk = k_buffer.shape[-1]
    Lv = v_buffer.shape[-1]

    kv_head_num = k_buffer.shape[-2]

    batch, head_num = q.shape[0], q.shape[1]

    grid = (batch, head_num, MAX_KV_SPLITS)
    kv_group_num = q.shape[1] // kv_head_num

    if kv_group_num == 1:
        num_warps = 4
    else:
        num_warps = 2
        if _is_hip:
            num_warps = 1

    BLOCK_DMODEL = triton.next_power_of_2(Lk)
    BLOCK_DV = triton.next_power_of_2(Lv)

    k_slot_stride, k_head_stride, k_page_stride, k_tok_stride = _extract_kv_strides(
        k_buffer, page_size
    )
    v_slot_stride, v_head_stride, v_page_stride, v_tok_stride = _extract_kv_strides(
        v_buffer, page_size
    )

    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(
        score_mod, aux_tensors
    )

    _fwd_kernel_stage1[grid](
        q,
        k_buffer,
        v_buffer,
        sm_scale_withk,
        kv_indptr,
        kv_indices,
        att_out,
        att_lse,
        num_kv_splits,
        q.stride(0),
        q.stride(1),
        k_slot_stride,
        k_head_stride,
        v_slot_stride,
        v_head_stride,
        k_page_stride,
        k_tok_stride,
        v_page_stride,
        v_tok_stride,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        kv_group_num=kv_group_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=BLOCK,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        num_warps=num_warps,
        num_stages=2,
        Lk=Lk,
        Lv=Lv,
        PAGE_SIZE=page_size,
        SCORE_MOD=score_mod,
        Aux0=aux0,
        aux0_stride_t=aux0_stride_t,
        aux0_stride_h=aux0_stride_h,
        aux0_len=aux0_len,
        uneven_batch=uneven_batch,
        ROTATE_BATCH=_rotate_batch(batch, uneven_batch),
    )


@triton.jit
def _fwd_grouped_kernel_stage1(
    Q,
    K_Buffer,
    V_Buffer,
    sm_scale_withk,
    kv_indptr,
    kv_indices,
    Att_Out,
    Att_Lse,
    num_kv_splits,
    stride_qbs,
    stride_qh,
    stride_buf_kbs,
    stride_buf_kh,
    stride_buf_vbs,
    stride_buf_vh,
    # Page-aware strides (used when PAGE_SIZE > 1).
    stride_buf_kpage,
    stride_buf_ktok,
    stride_buf_vpage,
    stride_buf_vtok,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    kv_group_num: tl.constexpr,
    q_head_num: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DPE: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_H: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    logit_cap: tl.constexpr,
    xai_temperature_len: tl.constexpr,
    Lk: tl.constexpr,
    Lv: tl.constexpr,
    HAS_MLA: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    IS_GFX1250: tl.constexpr = False,
    PAGE_SIZE: tl.constexpr = 1,
    SCORE_MOD: tl.constexpr = None,
    SCORE_MOD_BAND: tl.constexpr = False,
    Aux0=None,
    aux0_stride_t=0,
    aux0_stride_h=0,
    aux0_len=0,
    forced_kv_splits=0,
    USE_FORCED: tl.constexpr = False,
    uneven_batch=None,
    ROTATE_BATCH: tl.constexpr = False,
    SPLIT_STRIDE: tl.constexpr = 0,
    V_TOKENS_LAST: tl.constexpr = False,
):
    cur_batch = tl.program_id(0)
    cur_head_id = tl.program_id(1)
    split_kv_id = tl.program_id(2)
    if ROTATE_BATCH:
        # Only the split rotates: the head tiles of one (request, split) read the same
        # kv_indices (and the same latent KV under MLA), so they stay on one XCD.
        if tl.load(uneven_batch) != 0:
            cur_batch = (cur_batch + split_kv_id) % tl.num_programs(0)
    # int64 to avoid overflow of flat offsets into Mid_O when
    # batch * num_head * max_kv_splits * head_dim exceeds 2**31.
    cur_batch = cur_batch.to(tl.int64)
    cur_kv_head = cur_head_id // tl.cdiv(kv_group_num, BLOCK_H)

    if BLOCK_H < kv_group_num:
        VALID_BLOCK_H: tl.constexpr = BLOCK_H
    else:
        VALID_BLOCK_H: tl.constexpr = kv_group_num
    cur_head = cur_head_id * VALID_BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = cur_head < (cur_head_id + 1) * VALID_BLOCK_H
    # Each KV head owns whole tiles, so a group that is not a multiple of BLOCK_H
    # ends in a partly filled tile: index the heads from the group's start.
    if kv_group_num % VALID_BLOCK_H != 0:
        tile_in_group = cur_head_id % tl.cdiv(kv_group_num, BLOCK_H)
        head_in_group = tile_in_group * BLOCK_H + tl.arange(0, BLOCK_H)
        cur_head = cur_kv_head * kv_group_num + head_in_group
        mask_h = head_in_group < kv_group_num
    mask_h = mask_h & (cur_head < q_head_num)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lk
    mask_dv = offs_dv < Lv

    cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)
    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - cur_batch_kv_start_idx
    # runtime, not constexpr: it only feeds the kv_len_per_split arithmetic below, so
    # a constexpr buys nothing and costs one stage-1 variant per cuda-graph ladder
    # rung (stage-2 does need it at compile time). Any count covers any length since
    # kv_len_per_split rounds cdiv(L, S) up; short sequences leave the tail empty.
    if USE_FORCED:
        kv_splits = forced_kv_splits
    else:
        kv_splits = tl.load(num_kv_splits + cur_batch)

    if xai_temperature_len > 0:
        offs_qidx = cur_batch_seq_len - 1
        xai_temperature_scale = 1.0 / tl.log2(float(xai_temperature_len))
        _qtemp = tl.log2(offs_qidx.to(tl.float32)) * xai_temperature_scale
        xai_temperature_reg = tl.where(offs_qidx > xai_temperature_len, _qtemp, 1.0)

    offs_q = cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_d[None, :]

    if BLOCK_DPE > 0:
        offs_dpe = BLOCK_DMODEL + tl.arange(0, BLOCK_DPE)
        mask_dpe = offs_dpe < Lk
        off_qpe = (
            cur_batch * stride_qbs + cur_head[:, None] * stride_qh + offs_dpe[None, :]
        )

    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )

    # Hoist loop-invariant base offsets
    base_offs_k = cur_kv_head * stride_buf_kh + offs_d[:, None]
    if BLOCK_DPE > 0:
        base_offs_kpe = cur_kv_head * stride_buf_kh + offs_dpe[:, None]
    if not HAS_MLA:
        # V_TOKENS_LAST addresses V as [BLOCK_DV, BLOCK_N] like K: kv_indices is then
        # loaded once per tile and Q.K waits for K only, at the cost of more registers.
        if V_TOKENS_LAST:
            base_offs_v = cur_kv_head * stride_buf_vh + offs_dv[:, None]
        else:
            base_offs_v = cur_kv_head * stride_buf_vh + offs_dv[None, :]

    # With SPLIT_STRIDE > 0 the grid has SPLIT_STRIDE programs per (request, head
    # tile) instead of one per split, and each takes the splits split_kv_id,
    # split_kv_id + SPLIT_STRIDE, ... up to the request's own count. Every split is
    # computed and stored exactly as with one program per split.
    # With SPLIT_STRIDE == 0 the bounds are constants, so the one-pass loop folds
    # away and the kernel compiles to the same code as without the loop.
    if SPLIT_STRIDE > 0:
        split_first = split_kv_id
        split_last = kv_splits
        split_step: tl.constexpr = SPLIT_STRIDE
    else:
        split_first: tl.constexpr = 0
        split_last: tl.constexpr = 1
        split_step: tl.constexpr = 1
    for split_iter in tl.range(split_first, split_last, split_step):
        if SPLIT_STRIDE > 0:
            split_id = split_iter
        else:
            split_id = split_kv_id
        split_kv_start = kv_len_per_split * split_id
        split_kv_end = tl.minimum(split_kv_start + kv_len_per_split, cur_batch_seq_len)

        e_max = tl.zeros([BLOCK_H], dtype=tl.float32) - float("inf")
        e_sum = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, BLOCK_DV], dtype=tl.float32)

        if split_kv_end > split_kv_start:
            q = tl.load(
                Q + offs_q, mask=(mask_h[:, None]) & (mask_d[None, :]), other=0.0
            )
            # gfx1250: triton tl.dot(fp8, fp8) returns garbage (~1e34+) for contraction
            # dim K>=128 (verified K=64 ok, K>=128 broken; bf16 fine at all K). The MLA
            # nope QK dot has K=512, so an fp8 KV cache MUST NOT be consumed as an fp8 dot
            # here: keep q in bf16 and upcast the fp8 K to bf16 for the dot. No-op for a
            # bf16 cache. (Do NOT "optimize" this back to q.to(fp8) on gfx1250.)
            # On all other platforms keep the original downcast of q to the KV dtype.
            # TODO: remove this branch once the gfx1250 fp8 tl.dot issue is resolved.
            if IS_GFX1250:
                q_k = q
            else:
                q_k = q.to(K_Buffer.dtype.element_ty)
            if BLOCK_DPE > 0:
                qpe = tl.load(
                    Q + off_qpe, mask=(mask_h[:, None]) & (mask_dpe[None, :]), other=0.0
                )
            for start_n in tl.range(split_kv_start, split_kv_end, BLOCK_N):
                offs_n = start_n + tl.arange(0, BLOCK_N)
                kv_loc = tl.load(
                    kv_indices + cur_batch_kv_start_idx + offs_n,
                    mask=offs_n < split_kv_end,
                    other=0,
                )
                # Page-aware KV address math (see _fwd_kernel_stage1).
                if PAGE_SIZE == 1:
                    offs_buf_k = kv_loc[None, :] * stride_buf_kbs + base_offs_k
                else:
                    page_id = kv_loc // PAGE_SIZE
                    tok_in_p = kv_loc % PAGE_SIZE
                    offs_buf_k = (
                        page_id[None, :] * stride_buf_kpage
                        + tok_in_p[None, :] * stride_buf_ktok
                        + base_offs_k
                    )
                k = tl.load(
                    K_Buffer + offs_buf_k,
                    mask=(offs_n[None, :] < split_kv_end) & (mask_d[:, None]),
                    other=0.0,
                )
                if IS_GFX1250:
                    qk = tl.dot(q_k, k.to(q_k.dtype))
                else:
                    qk = tl.dot(q_k, k)
                if BLOCK_DPE > 0:
                    if PAGE_SIZE == 1:
                        offs_buf_kpe = kv_loc[None, :] * stride_buf_kbs + base_offs_kpe
                    else:
                        offs_buf_kpe = (
                            page_id[None, :] * stride_buf_kpage
                            + tok_in_p[None, :] * stride_buf_ktok
                            + base_offs_kpe
                        )
                    kpe = tl.load(
                        K_Buffer + offs_buf_kpe,
                        mask=(offs_n[None, :] < split_kv_end) & (mask_dpe[:, None]),
                        other=0.0,
                    )
                    qk += tl.dot(qpe, kpe.to(qpe.dtype))
                qk *= sm_scale_withk

                if logit_cap > 0:
                    qk = logit_cap * tanh(qk / logit_cap)

                if xai_temperature_len > 0:
                    qk *= xai_temperature_reg[:, None]

                # the relative bias is zero from aux0_len on: skip tiles past it
                in_band = True
                if SCORE_MOD_BAND:
                    in_band = cur_batch_seq_len - 1 - (start_n + BLOCK_N - 1) < aux0_len
                if SCORE_MOD is not None and in_band:
                    qk = SCORE_MOD(
                        qk,
                        cur_batch_seq_len - 1,
                        offs_n[None, :],
                        cur_batch,
                        cur_head[:, None],
                        mask_h[:, None] & (offs_n[None, :] < split_kv_end),
                        Aux0,
                        aux0_stride_t,
                        aux0_stride_h,
                        aux0_len,
                    )

                qk = tl.where(
                    mask_h[:, None] & (offs_n[None, :] < split_kv_end),
                    qk,
                    float("-inf"),
                )
                if HAS_MLA:
                    v = tl.trans(k)
                elif V_TOKENS_LAST:
                    if PAGE_SIZE == 1:
                        offs_buf_v = kv_loc[None, :] * stride_buf_vbs + base_offs_v
                    else:
                        offs_buf_v = (
                            page_id[None, :] * stride_buf_vpage
                            + tok_in_p[None, :] * stride_buf_vtok
                            + base_offs_v
                        )
                    v = tl.trans(
                        tl.load(
                            V_Buffer + offs_buf_v,
                            mask=(offs_n[None, :] < split_kv_end) & (mask_dv[:, None]),
                            other=0.0,
                        )
                    )
                else:
                    if PAGE_SIZE == 1:
                        offs_buf_v = kv_loc[:, None] * stride_buf_vbs + base_offs_v
                    else:
                        offs_buf_v = (
                            page_id[:, None] * stride_buf_vpage
                            + tok_in_p[:, None] * stride_buf_vtok
                            + base_offs_v
                        )
                    v = tl.load(
                        V_Buffer + offs_buf_v,
                        mask=(offs_n[:, None] < split_kv_end) & (mask_dv[None, :]),
                        other=0.0,
                    )

                n_e_max = tl.maximum(tl.max(qk, 1), e_max)
                re_scale = tl.exp(e_max - n_e_max)
                p = tl.exp(qk - n_e_max[:, None])
                acc *= re_scale[:, None]
                # Keep the softmax weights p in fp32 for the P·V dot (do NOT downcast p to
                # bf16) on gfx1250. The bf16 downcast of p was the accuracy loss vs a torch
                # fp32 SDPA reference (recovers gfx1250 R1 GSM8K ~0.82 -> ~0.92 with
                # attention idealized). On other platforms restore the p.to(v.dtype) cast.
                # TODO: remove this branch once the gfx1250 bf16 P·V issue is resolved.
                if IS_GFX1250:
                    acc += tl.dot(p, v.to(tl.float32), out_dtype=tl.float32)
                else:
                    acc += tl.dot(p.to(v.dtype), v)

                e_sum = e_sum * re_scale + tl.sum(p, 1)
                e_max = n_e_max

            offs_mid_o = (
                cur_batch * stride_mid_ob
                + cur_head[:, None] * stride_mid_oh
                + split_id * stride_mid_os
                + offs_dv[None, :]
            )

            tl.store(
                Att_Out + offs_mid_o,
                acc / e_sum[:, None],
                mask=(mask_h[:, None]) & (mask_dv[None, :]),
            )

            offs_mid_o_1 = (
                cur_batch * stride_mid_ob
                + cur_head * stride_mid_oh
                + split_id * stride_mid_os
            ) // Lv

            tl.store(
                Att_Lse + offs_mid_o_1,
                e_max + tl.log(e_sum),
                mask=mask_h,
            )

    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _decode_grouped_att_m_fwd(
    q,
    k_buffer,
    v_buffer,
    att_out,
    att_lse,
    kv_indptr,
    kv_indices,
    num_kv_splits,
    max_kv_splits,
    sm_scale_withk,
    logit_cap,
    xai_temperature_len=-1,
    has_mla=False,
    use_pdl=False,
    page_size: int = 1,
    score_mod=None,
    aux_tensors=None,
    tune_mla: bool = False,
    forced_kv_splits: int = 0,
    uneven_batch=None,
):
    BLOCK = 32
    Lk = k_buffer.shape[-1]
    Lv = v_buffer.shape[-1]

    # [TODO] work around shmem limit on MI3xx
    if _is_hip and Lk >= 576:
        BLOCK = 16

    if Lk == 576:
        BLOCK_DMODEL = 512
        BLOCK_DPE = 64
    elif Lk == 288:
        BLOCK_DMODEL = 256
        BLOCK_DPE = 32
    else:
        BLOCK_DMODEL = triton.next_power_of_2(Lk)
        BLOCK_DPE = 0
    BLOCK_DV = triton.next_power_of_2(Lv)

    # 4-D view exposes head_num at dim 2; legacy 3-D exposes
    # it at dim 1.
    kv_head_num = k_buffer.shape[-2]
    batch, head_num = q.shape[0], q.shape[1]
    kv_group_num = q.shape[1] // kv_head_num

    BLOCK_H = _GROUPED_BLOCK_H
    MAX_KV_SPLITS = max_kv_splits
    head_tiles = _grouped_head_tiles(head_num, kv_group_num)

    extra_kargs = {}
    num_stages = 2
    num_warps = 4
    if _is_hip:
        # https://rocm.docs.amd.com/en/docs-6.2.0/how-to/llm-fine-tuning-optimization/optimizing-triton-kernel.html
        # https://github.com/triton-lang/triton/blob/main/third_party/amd/backend/compiler.py
        extra_kargs = {"waves_per_eu": 1, "matrix_instr_nonkdim": 16, "kpack": 2}
        num_stages = 1

    if tune_mla:
        # num_warps reorders the fp32 accumulation, so whoever declined the batch-wide
        # count gets a batch-independent geometry too
        bucket = _mla_bucket(batch) if forced_kv_splits else _MLA_BUCKET_BATCH_FREE
        BLOCK, num_warps, num_stages = (
            _MLA_BLOCK_N,
            bucket.num_warps,
            bucket.num_stages,
        )

    # Blocks at or above the split count return immediately, so the grid shrinks too.
    # A large split budget (deterministic mode sizes it by the context length) would
    # launch mostly empty blocks; enough blocks to cover the device then loop over the
    # splits.
    split_stride = 0
    if not forced_kv_splits and MAX_KV_SPLITS > _MAX_SPLIT_PROGRAMS:
        split_stride = _split_programs(
            batch, head_tiles, MAX_KV_SPLITS, _device_core_count(q.device.index or 0)
        )
    grid = (batch, head_tiles, forced_kv_splits or split_stride or MAX_KV_SPLITS)

    k_slot_stride, k_head_stride, k_page_stride, k_tok_stride = _extract_kv_strides(
        k_buffer, page_size
    )
    v_slot_stride, v_head_stride, v_page_stride, v_tok_stride = _extract_kv_strides(
        v_buffer, page_size
    )

    aux0, aux0_stride_t, aux0_stride_h, aux0_len = unpack_aux_tensors(
        score_mod, aux_tensors
    )

    _fwd_grouped_kernel_stage1[grid](
        q,
        k_buffer,
        v_buffer,
        sm_scale_withk,
        kv_indptr,
        kv_indices,
        att_out,
        att_lse,
        num_kv_splits,
        q.stride(0),
        q.stride(1),
        k_slot_stride,
        k_head_stride,
        v_slot_stride,
        v_head_stride,
        k_page_stride,
        k_tok_stride,
        v_page_stride,
        v_tok_stride,
        att_out.stride(0),
        att_out.stride(1),
        att_out.stride(2),
        kv_group_num=kv_group_num,
        q_head_num=head_num,
        BLOCK_DMODEL=BLOCK_DMODEL,
        BLOCK_DPE=BLOCK_DPE,
        BLOCK_DV=BLOCK_DV,
        BLOCK_N=BLOCK,
        BLOCK_H=BLOCK_H,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        logit_cap=logit_cap,
        xai_temperature_len=xai_temperature_len,
        num_warps=num_warps,
        num_stages=num_stages,
        Lk=Lk,
        Lv=Lv,
        HAS_MLA=has_mla,
        USE_PDL=use_pdl,
        IS_GFX1250=_is_gfx1250,
        PAGE_SIZE=page_size,
        SCORE_MOD=score_mod,
        SCORE_MOD_BAND=_is_hip and score_mod is relative_bias_score_mod,
        Aux0=aux0,
        aux0_stride_t=aux0_stride_t,
        aux0_stride_h=aux0_stride_h,
        aux0_len=aux0_len,
        forced_kv_splits=forced_kv_splits,
        USE_FORCED=forced_kv_splits > 0,
        uneven_batch=uneven_batch,
        ROTATE_BATCH=_rotate_batch(batch, uneven_batch),
        SPLIT_STRIDE=split_stride,
        # MLA ignores the flag; keep it False there so one kernel is compiled, not two.
        V_TOKENS_LAST=not has_mla
        and _v_tokens_last(batch=batch, kv_dtype=v_buffer.dtype, head_dim=Lv),
        **extra_kargs,
    )


@triton.jit
def _fwd_kernel_stage2(
    Mid_O,
    Mid_O_1,
    O,
    v_scale,
    kv_indptr,
    num_kv_splits,
    sink_ptr,
    stride_mid_ob,
    stride_mid_oh,
    stride_mid_os,
    stride_obs,
    stride_oh,
    MAX_KV_SPLITS: tl.constexpr,
    MIN_BLOCK_KV: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lv: tl.constexpr,
    HAS_SINK: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FORCED_KV_SPLITS: tl.constexpr = 0,
    DYNAMIC_SPLIT_END: tl.constexpr = False,
    Lse_Out=None,
    stride_lse_b=0,
    Gate=None,
    GateSink=None,
    stride_gate_b=0,
    stride_sink_b=0,
    TREE_MERGE: tl.constexpr = False,
    SPLITS_P2: tl.constexpr = 1,
):
    # int64 to avoid overflow of flat offsets into Mid_O when
    # batch * num_head * max_kv_splits * head_dim exceeds 2**31.
    cur_batch = tl.program_id(0).to(tl.int64)
    cur_head = tl.program_id(1)

    if USE_PDL:
        tl.extra.cuda.gdc_wait()

    cur_batch_seq_len = tl.load(kv_indptr + cur_batch + 1) - tl.load(
        kv_indptr + cur_batch
    )
    # Same count stage-1 used, or the two disagree about where split i starts. SPLIT_END
    # is a constexpr in both branches: a dynamic bound would merge the same partials
    # (stage-1 leaves the surplus splits masked out) but stops the unrolling, and
    # reassociating the fp32 reduction moves the result a few ULP off stock.
    if FORCED_KV_SPLITS > 0:
        kv_splits = FORCED_KV_SPLITS
        SPLIT_END: tl.constexpr = FORCED_KV_SPLITS
    else:
        kv_splits = tl.load(num_kv_splits + cur_batch)
        SPLIT_END: tl.constexpr = MAX_KV_SPLITS
    # DYNAMIC_SPLIT_END (deterministic mode): stop at the request's own split count
    # instead of walking the empty tail of a large budget. The partials are merged in
    # the same order, but the dynamic bound can move the result a few ULP (above).
    if DYNAMIC_SPLIT_END:
        split_end = kv_splits
    else:
        split_end = SPLIT_END

    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv

    e_sum = 0.0
    e_max = -float("inf")
    acc = tl.zeros([BLOCK_DV], dtype=tl.float32)

    offs_v = cur_batch * stride_mid_ob + cur_head * stride_mid_oh + offs_d
    offs_logic = (cur_batch * stride_mid_ob + cur_head * stride_mid_oh) // Lv
    kv_len_per_split = (
        tl.cdiv(tl.cdiv(cur_batch_seq_len, kv_splits), MIN_BLOCK_KV) * MIN_BLOCK_KV
    )

    if TREE_MERGE:
        # ROCm: merge all splits at once (max, then sums); reassociates the FP32 merge, empty splits weigh 0
        splits = tl.arange(0, SPLITS_P2)
        starts = kv_len_per_split * splits
        valid = (splits < split_end) & (
            tl.minimum(starts + kv_len_per_split, cur_batch_seq_len) > starts
        )
        tlogics = tl.load(
            Mid_O_1 + offs_logic + (splits * stride_mid_os) // Lv,
            mask=valid,
            other=float("-inf"),
        )
        tvs = tl.load(
            Mid_O + offs_v[None, :] + splits[:, None] * stride_mid_os,
            mask=valid[:, None] & mask_d[None, :],
            other=0.0,
        )
        e_max = tl.max(tlogics, 0)
        # No valid split: the loop's state (acc 0, e_sum 0) with a finite e_max.
        e_max = tl.where(e_max == float("-inf"), 0.0, e_max)
        weights = tl.exp(tlogics - e_max)
        e_sum = tl.sum(weights, 0)
        acc = tl.sum(weights[:, None] * tvs, 0)
    else:
        for split_kv_id in tl.range(0, split_end, num_stages=2):
            split_kv_start = kv_len_per_split * split_kv_id
            split_kv_end = tl.minimum(
                split_kv_start + kv_len_per_split, cur_batch_seq_len
            )

            if split_kv_end > split_kv_start:
                tv = tl.load(
                    Mid_O + offs_v + split_kv_id * stride_mid_os, mask=mask_d, other=0.0
                )
                tlogic = tl.load(
                    Mid_O_1 + offs_logic + split_kv_id * stride_mid_os // Lv
                )
                n_e_max = tl.maximum(tlogic, e_max)

                old_scale = tl.exp(e_max - n_e_max)
                acc *= old_scale
                exp_logic = tl.exp(tlogic - n_e_max)
                acc += exp_logic * tv

                e_sum = e_sum * old_scale + exp_logic
                e_max = n_e_max

    if Lse_Out is not None or Gate is not None:
        lse = tl.where(e_sum > 0, e_max + tl.log(e_sum), float("-inf"))
    if Lse_Out is not None:
        tl.store(Lse_Out + cur_batch * stride_lse_b + cur_head, lse)

    if HAS_SINK:
        cur_sink = tl.load(sink_ptr + cur_head)
        e_sum += tl.exp(cur_sink - e_max)

    out = acc / e_sum * v_scale
    if Gate is not None:
        # Inkling2's output gate and query sink: o * sigmoid(gate) * sigmoid(lse - sink).
        gate = tl.load(
            Gate + cur_batch * stride_gate_b + cur_head * Lv + offs_d,
            mask=mask_d,
            other=0,
        ).to(tl.float32)
        sink = tl.load(GateSink + cur_batch * stride_sink_b + cur_head).to(tl.float32)
        out = out * (1.0 / (1.0 + tl.exp(-gate)))
        out = out * (1.0 / (1.0 + tl.exp(sink - lse)))
    tl.store(
        O + cur_batch * stride_obs + cur_head * stride_oh + offs_d,
        out,
        mask=mask_d,
    )


def _decode_softmax_reducev_fwd(
    logits,
    lse,
    q,
    o,
    v_scale,
    v_buffer,
    kv_indptr,
    num_kv_splits,
    max_kv_splits,
    sinks=None,
    use_pdl=False,
    forced_kv_splits: int = 0,
    stop_at_request_splits: bool = False,
    lse_out=None,
    gate_sink=None,
):
    batch, head_num = q.shape[0], q.shape[1]
    gate, gate_sinks = gate_sink if gate_sink is not None else (None, None)
    Lv = v_buffer.shape[-1]
    BLOCK_DV = triton.next_power_of_2(Lv)

    MAX_KV_SPLITS = max_kv_splits
    HAS_SINK = sinks is not None

    extra_kargs = {}
    if _is_hip:
        # https://rocm.docs.amd.com/en/docs-6.2.0/how-to/llm-fine-tuning-optimization/optimizing-triton-kernel.html
        # https://github.com/triton-lang/triton/blob/main/third_party/amd/backend/compiler.py
        extra_kargs = {"waves_per_eu": 4, "matrix_instr_nonkdim": 16, "kpack": 2}

    grid = (batch, head_num)
    splits_p2 = triton.next_power_of_2(
        forced_kv_splits if forced_kv_splits > 0 else MAX_KV_SPLITS
    )
    _fwd_kernel_stage2[grid](
        logits,
        lse,
        o,
        v_scale,
        kv_indptr,
        num_kv_splits,
        sinks,
        logits.stride(0),
        logits.stride(1),
        logits.stride(2),
        o.stride(0),
        o.stride(1),
        MAX_KV_SPLITS=MAX_KV_SPLITS,
        MIN_BLOCK_KV=_MIN_BLOCK_KV,
        BLOCK_DV=BLOCK_DV,
        Lv=Lv,
        HAS_SINK=HAS_SINK,
        USE_PDL=use_pdl,
        FORCED_KV_SPLITS=forced_kv_splits,
        DYNAMIC_SPLIT_END=stop_at_request_splits and not forced_kv_splits,
        Lse_Out=lse_out,
        stride_lse_b=lse_out.stride(0) if lse_out is not None else 0,
        Gate=gate,
        GateSink=gate_sinks,
        stride_gate_b=gate.stride(0) if gate is not None else 0,
        stride_sink_b=gate_sinks.stride(0) if gate_sinks is not None else 0,
        TREE_MERGE=_is_hip
        and (lse_out is not None or gate is not None)
        and splits_p2 * BLOCK_DV <= STAGE2_TREE_MAX_ELEMENTS,
        SPLITS_P2=splits_p2,
        num_warps=4,
        num_stages=2,
        **({"launch_pdl": True} if use_pdl else {}),
        **extra_kargs,
    )


def decode_attention_fwd_normal(
    q,
    k_buffer,
    v_buffer,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale_withk,
    v_scale,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
    page_size: int = 1,
    score_mod=None,
    aux_tensors=None,
    uneven_batch=None,
    stop_at_request_splits: bool = False,
    lse_out=None,
    gate_sink=None,
):
    _decode_att_m_fwd(
        q,
        k_buffer,
        v_buffer,
        attn_logits,
        attn_lse,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale_withk,
        logit_cap,
        xai_temperature_len,
        page_size=page_size,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        uneven_batch=uneven_batch,
    )
    _decode_softmax_reducev_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        v_scale,
        v_buffer,
        kv_indptr,
        num_kv_splits,
        max_kv_splits,
        sinks,
        stop_at_request_splits=stop_at_request_splits,
        lse_out=lse_out,
        gate_sink=gate_sink,
    )


def decode_attention_fwd_grouped(
    q,
    k_buffer,
    v_buffer,
    o,
    kv_indptr,
    kv_indices,
    attn_logits,
    attn_lse,
    num_kv_splits,
    max_kv_splits,
    sm_scale_withk,
    v_scale,
    logit_cap=0.0,
    sinks=None,
    xai_temperature_len=-1,
    has_mla=False,
    use_pdl=False,
    page_size: int = 1,
    score_mod=None,
    aux_tensors=None,
    uneven_batch=None,
    stop_at_request_splits: bool = False,
    lse_out=None,
    gate_sink=None,
):
    tune_mla, forced_kv_splits = _mla_launch_plan(q, k_buffer, max_kv_splits, has_mla)
    _decode_grouped_att_m_fwd(
        q,
        k_buffer,
        v_buffer,
        attn_logits,
        attn_lse,
        kv_indptr,
        kv_indices,
        num_kv_splits,
        max_kv_splits,
        sm_scale_withk,
        logit_cap,
        xai_temperature_len,
        has_mla=has_mla,
        use_pdl=use_pdl,
        page_size=page_size,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        tune_mla=tune_mla,
        forced_kv_splits=forced_kv_splits,
        uneven_batch=uneven_batch,
    )
    _decode_softmax_reducev_fwd(
        attn_logits,
        attn_lse,
        q,
        o,
        v_scale,
        v_buffer,
        kv_indptr,
        num_kv_splits,
        max_kv_splits,
        sinks,
        use_pdl=use_pdl,
        forced_kv_splits=forced_kv_splits,
        stop_at_request_splits=stop_at_request_splits,
        lse_out=lse_out,
        gate_sink=gate_sink,
    )
