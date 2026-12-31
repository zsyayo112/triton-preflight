We need to give a fix. Last round failed on cases: 32 heads x 8 kv heads (kv_group_num=4), 新1 (extend length 1), prefix 4095/4097. So the grouped-heads M-packing path with 1 new token fails. Likely bug: with Lq=1, BLOCK_M packing ROWS = kv_group_num * BLOCK_M... but causal segment with cur_seq_len_extend=1... Possibly bug when prefix is not divisible by BLOCK_N and the split path, or when qo_indptr offset. Hard to know exact code since we don't see last round's file. We must produce a SEARCH/REPLACE but we don't have the current file — the "current file" given is the original kernel! The prompt says current file is the fastest one (original). Actually "当前文件（到现在最快的，原来的内核）" — the fastest version is the original file, since all later attempts failed. So we must produce changes against the original file.

Given 7 rounds of failures, and rules: if failed 3 consecutive rounds, fall back to fastest. Perhaps the pragmatic move: make a small safe improvement to the original. But we've burned rounds. Let's think about a robust quick win on the original kernel.

Original kernel: BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=1. For extend 16 tokens, grid = (batch, heads, cdiv(16,64)=1) = 32 CTAs, each CTA loops over 32768 prefix tokens with BLOCK_N=64 → 512 iterations. GPU has 96 CUs. Only 32 CTAs → massive underutilization. For 64 new tokens: cdiv=1 → 32 CTAs. For 256: cdiv=4 → 128 CTAs, decent.

The big win: split-K over prefix (flash-decoding). That's been attempted and failed repeatedly. But we have limited rounds left. Alternative simpler improvements with lower risk:

1. Increase BLOCK_M handling for small Lq: currently BLOCK_M=64 wastes rows when Lq=16 — but that doesn't change CTA count; each CTA still scans prefix. Not a perf issue for memory-bound.

2. num_stages: pipelining might help hide latency; but LDS usage. K tile 64x64 bf16 = 8KB each for K and V. With num_stages=2 → double buffers. LDS: Q 64x128 bf16 = 16KB, K 8KB, V 8KB. Could go num_stages=2 or 3.

Actually main bottleneck: with 32 CTAs on 96 CUs, memory bandwidth utilization is ~1/3 at best. Splitting prefix is the real fix. The repeated failures were compile/correctness issues in complex code. Maybe do a minimal, careful split implementation.

Given constraints of this conversation (we just output a diff), let's write a careful flash-decoding split kernel as an additional path, used only for the benchmark-relevant configuration (batch=1, prefix long, kv_group_num such that... ), with fallback to original otherwise.

Simplest robust split design:

Kernel A (partial): grid = (num_splits, head_num, num_m_tiles). Each program handles one m-tile (BLOCK_M rows of the new tokens) and a chunk of prefix tokens [split_id*split_len, ...). Computes partial acc [BLOCK_M, BLOCK_DV] fp32, deno [BLOCK_M], m_i [BLOCK_M]. Writes to scratch tensors: part_acc [splits, heads, m_tiles*BLOCK_M?, dv]... simpler: scratch shapes [num_splits, total_tokens_rounded? ...].

Simpler: since batch=1 case, but need general correctness for other shapes — we can restrict fast path to batch_size==1 and let others use original kernel. That greatly simplifies indexing: qo_indptr[0], kv_indptr[0], extend start 0.

Also need to handle causal stage-2 (new tokens attending to earlier new tokens). If we split the prefix, the causal part is still needed. Approach: partial kernel handles prefix chunk + causal part only in split 0? But causal part involves all previous new tokens; the partial results merge with online softmax so it's fine: split 0 does prefix chunk 0 plus causal; others do prefix chunks only. That keeps correctness: union covers all keys, each key exactly once.

Grid: (num_splits, head_num, num_m_tiles). Scratch: acc [num_splits, head_num, M, BLOCK_DV] fp32 where M = max_len_extend rounded to BLOCK_M tiles; deno & m each [num_splits, head_num, M].

Merge kernel: grid (head_num, cdiv(M, BLOCK_M2)) or just (M rows? ) — for each row, iterate over splits, combine. Simple: one program per (head, row-block). Rows M ≤ 256. Merge kernel loads partial acc etc.

Edge cases: prefix empty → cur_seq_len_prefix=0; split chunks empty → deno=0, m=-inf. Handle in merge: if all splits empty for causal-only... but causal split 0 always has ≥1 key for each row? For row i, causal includes itself, so at least one key → deno>0. But careful: split 0 with prefix 0 and causal: fine. For a row, some splits may have deno=0 (if prefix chunk empty because prefix < split boundaries). Merge must skip those.

Also rows beyond seq_len_extend masked.

Precision: original accumulates in fp32 online softmax across prefix then causal. Split version: same math, different order — rounding differences within tolerance (1.2x RMSE vs fp64 reference, max +1 ULP). The original already does bf16 p@v dot. Our split computes identical per-element ops? Partial p computed with local max; merging rescales. Values may differ slightly but should be within tolerance... The rule: RMS error at most 1.2x of "comparison object" (original kernel), max error at most 1 ULP more. Different summation order could exceed 1 ULP? Hmm, "最大误差最多多 1 个 ULP" relative to original's max error. bf16 output has limited precision; fp32 accumulation differences usually round to same bf16 value or off by 1 ULP. Risky but the previous attempts were similar. Let's keep math as close as possible: use same exp-based online softmax.

Actually to reduce risk, we could avoid splitting softmax entirely differently: two-pass? No.

Alternative lower-risk perf win: keep single kernel, but increase parallelism via splitting heads? kv_group_num=4 means 4 query heads share a KV head — the original loads K/V per query head (4x redundant loads). Grouping heads into M dimension would cut KV traffic 4x. That was attempted too.

Honestly the biggest safe win with least correctness risk: reduce BLOCK_M for small Lq doesn't change anything (CTA count same). Increase num_warps? For memory-bound streaming, more warps might help latency hiding. Could try num_stages=2 first as a tiny change — but that likely gives small gains.

Given 10 round budget and we're at round 8, maybe deliver the split kernel carefully. Let me write it.

Design details:

Fast path condition: batch_size == 1, Lq == Lv, BLOCK_DMODEL == Lq (power of 2, 128), prefix length > some threshold (e.g., > 8192) so splits help, and head_num... any. Also require max_len_extend ≤ some limit? M rows = max_len_extend (≤256 in bench). General: works for any batch_size==1.

Grid axis sizes: num_splits = S chosen so total CTAs S*head_num*num_m_tiles ≈ fill 96 CUs with some multiple. head_num=32, num_m_tiles = cdiv(Lq_new, BLOCK_M). For Lq_new=16: with BLOCK_M=16, 1 tile; 32 heads → need S≥3 for 96. S = ceil(96/(head_num*m_tiles))? For 16: S=3... but more splits also fine. For 64: BLOCK_M=64 → 1 tile → S=3. For 256: BLOCK_M=64 → 4 tiles → S=1? 4*32=128 ≥96. Hmm but with S=1 no split benefit. Actually with 128 CTAs, fine.

Wait, but KV reading: each split reads its chunk once per (head, m_tile). With m_tiles=1, KV read once per head = 32 heads * prefix*... vs original same. The benefit is parallelism.

Choose BLOCK_M = min(64, next_pow2(Lq_new))? For Lq_new=16 → BLOCK_M=16. tl.dot needs M≥16. OK.

Split length: split each prefix into S chunks: split_len = ceil(prefix / S) rounded to multiple of BLOCK_N.

Partial kernel:

```
@triton.jit
def _fwd_kernel_split(
    Q, K, V, O, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    strides...,
    split_len,  # runtime int
    Lq, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, NUM_SPLITS: constexpr? not needed
):
    pid_split = program_id(0)
    cur_head = program_id(1)
    cur_block_m = program_id(2)
    ...
    prefix_start = pid_split * split_len
    prefix_end = min(prefix_start + split_len, prefix_len)
    acc = zeros; deno=0; e_max=-inf
    for start_n in range(prefix_start, prefix_end, BLOCK_N): ... (same as stage1 but bounded)
    if pid_split == 0:
        # causal part (stage 2) same as original
    store acc, deno, e_max to scratch at [pid_split, cur_head, row]
```

Scratch allocation: torch.empty((NUM_SPLITS, head_num, M_pad, BLOCK_DV), fp32) for acc; deno/m (NUM_SPLITS, head_num, M_pad). M_pad = num_m_tiles*BLOCK_M. Use a small cache dict? Rules say startup code can only call things defined in original file or my own, plus torch.empty/zeros/etc. A module-level cache dict is fine.

Merge kernel: grid (head_num, cdiv(M_pad, BLOCK_M2)). For each row r: loop splits, m_total = max, combine: out = sum(acc_s * exp(m_s - m_total)) / sum(deno_s * exp(m_s - m_total)). With -inf handling: use sentinel like original: e_max fixed? In partial kernel, if a split has zero keys, deno=0, e_max=-inf. In merge, exp(-inf - m_total) = 0, times acc=0 → 0. If m_total=-inf (all splits empty, impossible since causal nonempty when seq len ≥1). But if prefix empty and split 0 handles causal, split 0 has keys. Other splits deno=0, e_max=-inf, weight exp(-inf - finite)=0. Fine, no NaN. But m_s - m_total with both -inf gives NaN: only if m_total=-inf, which can't happen for valid rows. For masked rows (r ≥ seq_len), garbage but we mask store.

Use -1e30 sentinel? Original uses -1e20 fixed for row_max. In partial kernel keep same as original stage1: e_max starts -inf, row_max_fixed = -1e20 when all -inf... Actually original: re_scale = exp(e_max - n_e_max) with e_max=-inf initially → exp(-inf)=0 fine. Keep identical.

For merge: m_total = max over splits of m_s (could include -inf). weight = exp(m_s - m_total). If m_s=-inf → 0. acc contribution 0*... but acc=0 anyway. deno total similarly. Then out = acc_total/deno_total.

Precision: mathematically identical to original online softmax; floating point differs slightly due to rescaling. Should be within tolerance... hopefully.

Store partial: store acc [BLOCK_M, BLOCK_DV] to scratch_acc + ((pid_split*head_num + head)*M_pad + row_offset + offs_m)*BLOCK_DV + offs_dv. Note original stores O transposed but scratch can be normal layout.

Merge reads BLOCK_M2 rows x NUM_SPLITS... loads acc for each split: shape [BLOCK_M2, BLOCK_DV]. Loop over splits with runtime loop.

Also need to write final O. Merge stores to O at [q_start + row, head, dv] with mask row < seq_len.

Launch: grid for partial: (NUM_SPLITS, head_num, num_m_tiles). For merge: (head_num, cdiv(M_pad, 32)) or one program per 64 rows.

num_splits choice: aim total = S * head_num * m_tiles ≥ 96*2? Each CTA loops over split_len/64 iterations. More splits = more parallelism but same total work; up to fill. Let's pick S = clamp(ceil(192 / (head_num*m_tiles)), 1, ...) and also cap split_len ≥ 2048? For bench: head=32, m_tiles: Lq16→1 (BLOCK_M=16), Lq64→1, Lq256→4. S for 16: ceil(192/32)=6 → 192 CTAs. For 256: ceil(192/128)=2 → 256 CTAs. OK.

Actually also consider: is 1 CTA per 96 CUs enough to saturate? Original 32 CTAs each streaming; measured bandwidth presumably low. Let's just aim S*head*m_tiles ≈ 96-192.

Also num_warps: for BLOCK_M=16, BLOCK_N=64, D=128: tl.dot [16,128]x[128,64] and [16,64]x[64,128]. num_warps=4 fine.

Keep num_stages=2? LDS: K tile [128,64] bf16 16KB, V [64,128] 16KB, Q [16,128] 4KB. stages=2 → ~72KB > 64KB limit. Hmm. The load of K is [D, N] transposed indexing (offs_d[:,None], offs_n[None,:]) — that's a strided gather across slots anyway, each row d is contiguous in... K_Buffer[slot, head, d]: address = slot*stride_kbs + head*stride_kh + d. Loading [D, N] tile: element (d, n) at slot_n*stride + d. For fixed n, d contiguous (128 * 2 bytes = 256B). So coalescing per column. Triton may stage through LDS for dot. LDS budget 64KB. With BLOCK_N=64: K tile 128*64*2=16KB, V 64*128*2=16KB. num_stages=2 doubles K and V buffers → 64KB + Q. Might overflow. Keep num_stages=1 to be safe, or BLOCK_N=32. Let's keep num_stages=1 like original for safety; original achieved its perf with stages=1.

Actually could bump num_stages to 2 and let compiler handle; risky. Keep 1.

BLOCK_M for Lq_new=256: 64 → 4 tiles, m loop fine.

Causal in split 0: same code as original stage 2.

Now write the code. Conditions for fast path:

```
use_split = (
    batch_size == 1
    and Lq == Lv
    and BLOCK_DMODEL == Lq and BLOCK_DV == Lv
    and max_len_extend >= 1
    and prefix_len... 
)
```

Need prefix length: kv_indptr[1]-kv_indptr[0], but that requires CPU sync (kv_indptr is on device presumably). We can't read it without sync. Hmm. The original launches without knowing prefix length. For choosing NUM_SPLITS we need prefix length on host. extend_seq_lens_cpu is provided; kv lens not. Options: choose splits based only on head/m tiles (S ≥ 2 always, even if prefix small — split with empty chunks harmless but wasted CTAs). If prefix < split_len, some splits idle; fine correctness-wise.

But wait: if prefix_len == 0 and we choose S>1, splits 1.. have no work, store deno=0, e_max=-inf. Merge handles. Good — no host sync needed.

However choosing S: S = max(2, ceil(192/(head_num*m_tiles)))? For m_tiles=4, head=32: 192/128=1.5→2 → 256 CTAs. Fine.

But scratch size: S*head*M_pad*BLOCK_DV*4 bytes. For bench: 6*32*16*128*4 = 1.5MB fine. For large shapes could be big; restrict fast path to Lq_new ≤ 512 and head_num ≤ 128? Keep simple: allow, cap memory roughly.

Also must handle: qo_indptr may have batch>1 → fallback. Also max_len_extend used for grid; in fast path use M_pad = cdiv(max_len_extend, BLOCK_M)*BLOCK_M.

Edge: Lq_new could be 1 (failing cases had 新1). BLOCK_M=16 min for dot. mask handles.

Now BLOCK_M selection: BLOCK_M = max(16, min(64, next_pow2(max_len_extend)))? For 16→16, 64→64, 256→64. For 1→16. Good.

Write partial kernel. Careful with types: reuse patterns from original.

Merge kernel:

```
@triton.jit
def _merge_kernel(
    PartAcc, PartDeno, PartMax, O_Extend, qo_indptr,
    stride_obs, stride_oh,
    NUM_SPLITS: tl.constexpr, M_pad? , BLOCK_DV: tl.constexpr, BLOCK_M: tl.constexpr,
):
    cur_head = program_id(0)
    cur_block = program_id(1)
    offs_m = cur_block*BLOCK_M + arange
    q_start = load(qo_indptr+0)
    seq_len = load(qo_indptr+1)-q_start
    mask_m = offs_m < seq_len
    # load all splits' m, deno
    offs_s = arange(0, NUM_SPLITS)  # if NUM_SPLITS power of 2... make S power of two! choose S from {1,2,4,8}
```

Make S power of 2: S = 2^ceil(log2(...)). Then vectorized load over splits: m_vec [S], deno_vec [S]. m_total = max(m_vec). w = exp(m_vec - m_total) with m_total possibly -inf → only if all empty, impossible for valid rows. But for invalid rows (mask_m false) we still compute but don't store; could produce NaN (0/0) but masked store prevents write. NaN in registers fine.

Then load acc for all splits: [S, BLOCK_M, BLOCK_DV] — that's a 3D load; or loop over S. S ≤ 8, loop fine:

```
acc_total = zeros([BLOCK_M, BLOCK_DV], fp32)
deno_total = zeros([BLOCK_M], fp32)
for s in range(NUM_SPLITS):  # constexpr loop, unrolled
    m_s = load(PartMax + ...)
    w = exp(m_s - m_total)
    acc_s = load(PartAcc + ...)
    acc_total += acc_s * w[:, None]
    deno_total += load(PartDeno+...) * w
out = acc_total / deno_total[:, None]
store
```

But careful: w for empty split = exp(-inf - m_total)=0, acc_s=0 → fine. If m_s=-inf and m_total=-inf → NaN but masked.

Index: PartMax layout [S, head_num, M_pad].

Partial kernel store: also store m (e_max), deno, acc.

Precision consideration: partial kernel uses same online-softmax as original. Merge: original effectively computed exp-weighted sums with running max; final division acc/deno. Split version computes mathematically same. Differences ~ few fp32 ulps pre-bf16-rounding; post bf16 rounding almost always identical, occasionally 1 ulp. Requirement: max error at most 1 ULP more than original vs fp64. Original's own error is dominated by bf16 rounding (~0.4% relative). Our extra fp32-level differences are ~1e-7 relative, far below bf16 ulp, so final bf16 values will match original's bit-for-bit except in razor-edge rounding cases where difference is exactly 1 bf16 ulp. "最多多 1 个 ULP" — ULP of what? Probably output dtype. Should pass.

But previous attempts failed correctness on 新1 prefix 4095/4097 cases — likely bugs in that implementation (e.g., causal loop variable, or split boundary). My implementation here is careful. Also those failures were with head-grouping complexity; I'm dropping head-grouping to reduce risk.

Wait — but there's a subtlety: the failing cases had 新1 (extend len 1). With my fast path, BLOCK_M=16, m_tiles=1. Prefix 4095, S=? head=32 → S=2^ceil(log2(192/32))=2^3=8? Let's compute: target 192 CTAs; head*m=32 → S=8 gives 256 CTAs, S=4 gives 128. Choose smallest S such that S*head*m_tiles >= 96? 4*32=128 ≥96 → S=4. split_len = ceil(4095/4)=1024 rounded to BLOCK_N multiple → 1024. Chunks: [0,1024),[1024,2048),[2048,3072),[3072,4095). Fine.

Grid axis order: put split on axis 0? Doesn't matter.

num_warps for merge: 4.

Also need scratch cache: module-level dict keyed by (device, shape...). Use torch.empty. Rules allow torch.empty.

Now also must keep original kernel for fallback and other shapes.

Potential correctness issue: kv_indices dtype int32 → convert to int64 (original does). Keep.

Another: `qo_indptr` load of batch 1: q_start = tl.load(qo_indptr). seq_len = load(qo_indptr+1)-q_start.

Let me now write the full diff.

```python
_SPLIT_SCRATCH = {}


def _get_split_scratch(key, num_splits, head_num, m_pad, block_dv, device):
    t = _SPLIT_SCRATCH.get(key)
    if t is None or t[0].shape[-2] != m_pad ...:
```

Simpler: key includes all dims; store tuple of three tensors.

```python
def _get_split_scratch(key, num_splits, head_num, m_pad, block_dv, device):
    buf = _SPLIT_SCRATCH.get(key)
    if buf is None:
        acc = torch.empty((num_splits, head_num, m_pad, block_dv), device=device, dtype=torch.float32)
        deno = torch.empty((num_splits, head_num, m_pad), device=device, dtype=torch.float32)
        mx = torch.empty((num_splits, head_num, m_pad), device=device, dtype=torch.float32)
        buf = (acc, deno, mx)
        _SPLIT_SCRATCH[key] = buf
    return buf
```

Key = (num_splits, head_num, m_pad, block_dv, device). Fine.

Partial kernel:

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    PartAcc, PartDeno, PartMax,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    split_len,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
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

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = ((cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
              + cur_head * stride_qh + offs_d[None, :])
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    prefix_start = cur_split * split_len
    prefix_end = tl.minimum(prefix_start + split_len, cur_seq_len_prefix)

    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        ... same as original stage 1 ...

    if cur_split == 0:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_c in range(0, cur_block_m_end, BLOCK_N):
            ... original stage 2 with start_c ...

    # store partials
    offs_row = cur_block_m * BLOCK_M + offs_m
    base = (cur_split * ... ) 
```

Wait: grid axis 2 is num_m_tiles based on max_len_extend; program may exit early if beyond seq len — then scratch for that row never written, but merge masks those rows anyway. Good. But merge's m_total for valid rows always has split0 written. OK.

Store offsets: idx = (cur_split * head_num + cur_head) * m_pad_total? We need M_pad passed. Let me pass M_PAD: tl.constexpr? It's runtime-ish (depends on max_len_extend) — pass as regular int arg `m_pad`. base = ((cur_split * num_heads + cur_head) * m_pad + offs_row) — need num_heads; can derive? Pass head_num as runtime arg. Or layout [S, H, M_pad]: offset = cur_split*(head_num*m_pad) + cur_head*m_pad + offs_row. Pass stride or compute. I'll pass `heads_per_split_stride` = head_num*m_pad and m_pad. Simpler: pass two ints.

acc store: PartAcc + ((cur_split * HEADS + cur_head) * M_PAD + offs_row[:,None]) * BLOCK_DV + offs_dv[None,:], mask mask_m & mask_dv.

deno/mask store: PartDeno + (cur_split*HEADS+cur_head)*M_PAD + offs_row, mask mask_m.

Merge kernel:

```python
@triton.jit
def _merge_kernel(
    PartAcc, PartDeno, PartMax, O_Extend, qo_indptr,
    HEADS, M_PAD, NUM_SPLITS: tl.constexpr,
    stride_obs, stride_oh,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr, BLOCK_M: tl.constexpr,
):
    cur_head = tl.program_id(0)
    cur_block = tl.program_id(1)
    offs_m = cur_block * BLOCK_M + tl.arange(0, BLOCK_M)
    q_start = tl.load(qo_indptr)
    seq_len = tl.load(qo_indptr + 1) - q_start
    mask_m = offs_m < seq_len

    base = cur_head * M_PAD + offs_m
    m_vec = ... 
```

For vectorized max over splits need NUM_SPLITS as power of 2 and arange. Let's do: offs_s = tl.arange(0, NUM_SPLITS); ptr = PartMax + (offs_s[:, None] * HEADS + cur_head) * M_PAD + offs_m[None, :] → shape [S, BLOCK_M]; mask = mask_m[None,:] (broadcast). m_mat = load(..., other=-inf). m_total = tl.max(m_mat, 0) → [BLOCK_M]. Then loop s: 

w = tl.exp(load(PartMax + (s*HEADS+cur_head)*M_PAD + offs_m, mask=mask_m, other=-float("inf")) - m_total)

exp(-inf - finite) = 0 fine.

acc_s = tl.load(PartAcc + ((s*HEADS+cur_head)*M_PAD + offs_m[:,None])*BLOCK_DV + offs_dv[None,:], mask=mask_m[:,None]&mask_dv, other=0)
acc_total += acc_s * w[:, None]
deno_total += load(deno...) * w

Then deno_safe = where(deno_total==0, 1.0, deno_total); out = acc_total/deno_safe; store to O transposed? Original stores O transposed (.T) — that was an optimization for coalescing. Keep normal store here, or mimic transposed. Simpler normal store; merge is tiny.

Store mask mask_m[:,None] & mask_dv[None,:].

Launch merge grid: (head_num, cdiv(m_pad, MERGE_BLOCK_M)) with MERGE_BLOCK_M=32 or 64, num_warps=4.

Now host code:

```python
    Lq, Lv = ...
    ...
    use_split = (
        batch_size == 1
        and Lq == Lv
        and Lq == BLOCK_DMODEL  # power of two head dim handled below anyway
        and max_len_extend > 0
        and k_scale == 1.0?  # no, k_scale/v_scale runtime floats; kernel uses them fine
    )
```

k_scale/v_scale are scalars passed in; both kernels handle them. Keep support.

Condition also Lq power of 2 for BLOCK_DMODEL==Lq (avoid masking complexity — though masking is fine actually). Keep BLOCK_DMODEL == Lq and BLOCK_DV == Lv requirement? Masking handled via mask_d; but tl.dot with masked K zeros fine. To be safe just require Lv == Lq and both == power of two (128 typical). Also require head_dim ≤ 256 maybe. And max_len_extend ≤ 4096? Scratch size grows; not a correctness issue. Let's cap m_pad*head*S memory roughly < 64MB: skip cap, fine.

Also require dtype? bf16/fp16/fp32 all work.

BLOCK_M choice: 
```
block_m = 16
while block_m < 64 and block_m < max_len_extend: block_m *= 2
```
→ for 16:16, 64:64, 256:64.

BLOCK_N=64.

NUM_SPLITS: 
```
m_tiles = cdiv(max_len_extend, block_m)
base_ctas = head_num * m_tiles
num_splits = 1
while num_splits < base_ctas and num_splits * base_ctas < 96*2? 
```
Aim ~96-192 CTAs: choose smallest power of 2 with num_splits*base_ctas >= 96, capped at 8? For base=32: 4 → 128. base=128: 1 → but then no split; maybe still 2 for 256 CTAs? With 128 CTAs ≥96, S=1 fine, but split path with S=1 identical to original except extra partial/merge overhead. For m_tiles=4 (Lq_new=256), base=128 ≥ 96 → could just use original kernel! Indeed original with BLOCK_M=64: grid = (1, 32, 4) = 128 CTAs. That's already ≥96. So for 256 case, original is probably okay-ish; speedup mostly needed for 16 and 64.

But with BLOCK_M=16 for Lq_new=16... original uses BLOCK_M=64 → grid (1,32,1)=32 CTAs regardless (cdiv(16,64)=1). So original wastes 4x rows compute but CTA count same. Our split with BLOCK_M=16 reduces wasted compute and adds splits.

Decision: use split whenever base_ctas = head_num * m_tiles < 128, with num_splits = min(8, 2^ceil(log2(96/base_ctas)))? For base=32 → ceil(log2(3))=2 → 4. base=64 → 2. base=128 → not used (fallback original). Hmm but for 256-new-token case maybe splitting still helps? 128 CTAs on 96 CUs = 1.33 waves, imbalanced. Could use S=2 → 256 CTAs, better balance. Let's allow split when base < 256? For base=128, S=2 → 256. Extra merge overhead small. Let's set: if base_ctas >= 96: num_splits=2 if base<256 else 1... simpler: num_splits = 1; while num_splits * base_ctas < 192 and num_splits < 8: num_splits *= 2. base=32→ 32,64,128 → stops at 128<192 → 4? loop: starts 1; 1*32<192 →2; 2*32=64<192→4; 4*32=128<192→8; 8*32=256≥192 stop → 8. That's 256 CTAs, 8 splits of 4096 each. Fine. base=128 → 1*128<192→2 → 256 CTAs. Good.

But more splits = more redundant Q loads and partial writes; negligible.

Also require prefix likely long; if prefix tiny, splits idle — overhead of extra CTAs trivial.

split_len: computed on host: we don't know prefix! Pass split_len as runtime scalar chosen host-side... but we don't know prefix length without sync. Alternative: kernel computes split boundaries from cur_seq_len_prefix at runtime: split_len = cdiv(prefix, NUM_SPLITS) rounded up to BLOCK_N multiple. Then pass NUM_SPLITS as constexpr or runtime. Do that — no host sync needed:

```
num_splits_rt = tl.num_programs(0)
split_len = ((cur_seq_len_prefix + num_splits_rt - 1) // num_splits_rt + BLOCK_N - 1) // BLOCK_N * BLOCK_N
prefix_start = cur_split * split_len
prefix_end = tl.minimum(prefix_start + split_len, cur_seq_len_prefix)
```

But grid must be fixed host-side: grid axis0 = NUM_SPLITS chosen from head/m tiles only. Good.

Merge needs NUM_SPLITS constexpr — it's a host-known value. Fine.

Now check LDS for partial kernel BLOCK_M=16, BLOCK_N=64, D=128: Q 16*128*2=4KB, K 128*64*2=16KB, V 64*128*2=16KB → ~36KB + dot staging. num_stages=1. OK. For BLOCK_M=64: 16+16+16=48KB. OK.

One more check: `for start_n in range(prefix_start, prefix_end, BLOCK_N)` — runtime bounds, fine (original uses range(0, cur_seq_len_prefix, BLOCK_N)).

`tl.multiple_of(start_n, BLOCK_N)` — start_n now not multiple-aligned relative to 0? prefix_start = split*split_len where split_len is BLOCK_N multiple → start_n multiple of BLOCK_N. Keep multiple_of, harmless.

Now correctness of causal part in split 0: identical to original. Union: prefix chunks [0,prefix) exactly covered since split_len*NUM_SPLITS ≥ prefix and chunks contiguous from 0: chunk i covers [i*split_len, min((i+1)*split_len, prefix)). Yes covers all.

Edge: prefix=0 → all splits' prefix loops empty; split 0 does causal. Good.

Now the store of partial for early-exit programs: we return before storing; merge masks. But careful: merge loads m with mask mask_m other=-inf — for rows within seq_len but... all rows < seq_len are covered by some m_tile program which doesn't early-exit (cur_block_m*BLOCK_M < seq_len). Yes each valid row belongs to a tile with start < seq_len. Good.

Now write O store in merge. offs_o = (q_start + offs_m[:,None])*stride_obs + cur_head*stride_oh + offs_dv[None,:].

Merge BLOCK_M: choose 32, num_warps 4? acc block 32x128 fp32. Fine. Or 64. Use 32.

Also: `Lv` mask in merge: mask_dv.

Now also need to ensure scratch tensors' device matches. Key includes device.

One concern: rule "不许用没写过的内存" — scratch is written before read (split0 writes all valid rows; merge only reads valid rows... but merge reads with mask=mask_m for m/deno and mask for acc; masked loads don't touch). But wait: for rows < seq_len, all splits' partial entries are read, but splits that early-exited? A split program exits early only if cur_block_m*BLOCK_M >= seq_len (tile-level), not per-split. Within a valid tile, every split program runs to completion and stores (with mask_m). So all [s, head, row<seq_len] entries are written. Good. Empty-prefix splits store deno=0, e_max=-inf — written, not garbage. 

Now the host code integration. Also `use_split` must require num_splits ≥ 2? If 1... our loop always ends ≥2 if base<192; if base≥192 (e.g., long new sequences), num_splits=1 → pointless; fallback to original then. Condition: use_split = ... and num_splits >= 2.

Also fast path requires batch_size == 1. Bench has 1 request. Other shapes fallback → 1.00x, allowed.

Wait, also need `max_len_extend` > 0.

Also heads: kv_group_num any value fine (no head packing now).

Let me also double check tl.exp on [S, BLOCK_M] matrix in merge — I loop instead; fine.

Also merge: NUM_SPLITS constexpr power of 2? I use loop `for s in range(NUM_SPLITS)` with constexpr → unrolled, no arange needed. m_total computed via loop max:

```
m_total = tl.full([BLOCK_M], -inf, fp32)
for s in range(NUM_SPLITS):
    m_s = tl.load(...)
    m_total = tl.maximum(m_total, m_s)
```

Then second loop for accumulation. Two loops or store? Just recompute loads; fine.

Actually simpler single loop with rescaling (online across splits) — but two-pass simpler and stable. Keep two loops; or store per-split w? Recompute.

Now precision vs original: original computes causal AFTER prefix, all in one running max. Split: prefix split 0 also includes causal chunk in split 0's stream after its prefix chunk — order within split 0 differs from original (original: prefix then causal; split0: its prefix chunk then causal, then merges other chunks). Mathematically same softmax. Fine.

Write the diff now. Changes:

1. Add `_SPLIT_SCRATCH` dict + `_get_split_scratch` after `_compact_extend_q_tiles_per_head`.
2. Add two new @triton.jit kernels after `_fwd_kernel`.
3. Modify `extend_attention_fwd` launch section.

For the launch section SEARCH block: from `    compact_q_tiles = _compact_extend_q_tiles_per_head(` through end of file. Must match exactly and appear once. The tail includes the whole kernel launch. I'll replace from that line to the end.

Let me write it carefully.

```python
    compact_q_tiles = _compact_extend_q_tiles_per_head(
        batch_size, max_len_extend, BLOCK_M, extend_seq_lens_cpu
    )
```

New code:

```python
    use_split = False
    num_splits = 1
    split_block_m = BLOCK_M
    if (
        batch_size == 1
        and Lq == Lv
        and BLOCK_DMODEL == Lq
        and BLOCK_DV == Lv
        and max_len_extend > 0
        and Lq <= 256
    ):
        split_block_m = 16
        while split_block_m < 64 and split_block_m < max_len_extend:
            split_block_m *= 2
        base_ctas = head_num * triton.cdiv(max_len_extend, split_block_m)
        num_splits = 1
        while num_splits * base_ctas < 192 and num_splits < 8:
            num_splits *= 2
        use_split = num_splits >= 2

    if use_split:
        m_pad = triton.cdiv(max_len_extend, split_block_m) * split_block_m
        part_acc, part_deno, part_max = _get_split_scratch(
            (num_splits, head_num, m_pad, BLOCK_DV, q_extend.device),
            num_splits, head_num, m_pad, BLOCK_DV, q_extend.device,
        )
        _fwd_kernel_split[(num_splits, head_num, triton.cdiv(max_len_extend, split_block_m))](
            q_extend, k_extend, v_extend,
            k_buffer, v_buffer,
            part_acc, part_deno, part_max,
            qo_indptr, kv_indptr, kv_indices,
            sm_scale, k_scale, v_scale, kv_group_num,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            v_extend.stride(0), v_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            Lq=Lq, Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_DV=BLOCK_DV,
            BLOCK_M=split_block_m, BLOCK_N=BLOCK_N,
            num_warps=num_warps, num_stages=1,
            waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2,
        )
        merge_block_m = 32
        _merge_kernel[(head_num, triton.cdiv(m_pad, merge_block_m))](
            part_acc, part_deno, part_max, o_extend, qo_indptr,
            head_num, m_pad,
            NUM_SPLITS=num_splits,
            stride_obs=o_extend.stride(0), stride_oh=o_extend.stride(1),
            Lv=Lv, BLOCK_DV=BLOCK_DV, BLOCK_M=merge_block_m,
            num_warps=4, num_stages=1,
        )
        return
```

Wait: BLOCK_N for split kernel — BLOCK_N from _get_block_sizes is 64. Fine.

Note: `Lq <= 256`? head dim could be 64/128/256; allow. Also Lv==Lq and power-of-2 check via BLOCK_DMODEL==Lq (next_power_of_2(Lq)==Lq). Good.

Kernel split signature — pass head_num? I used layout with cur_split*HEADS... I need head_num in kernel. Pass as runtime arg `head_num`. Add to signature.

Let me finalize kernels.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    PartAcc, PartDeno, PartMax,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    head_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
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

    num_splits = tl.num_programs(0)
    split_len = ((cur_seq_len_prefix + num_splits - 1) // num_splits + BLOCK_N - 1) // BLOCK_N * BLOCK_N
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
        * stride_qbs + cur_head * stride_qh + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < cur_seq_len_prefix

        final_mask = mask_m[:, None] & mask_n[None, :]
        offs_kv_loc = tl.load(
            kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
            mask=mask_n, other=0,
        )
        offs_kv_loc = offs_kv_loc.to(tl.int64)

        offs_buf_k = (
            offs_kv_loc[None, :] * stride_buf_kbs
            + cur_kv_head * stride_buf_kh
            + offs_d[:, None]
        )
        k = tl.load(K_Buffer + offs_buf_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)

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

        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot * v_scale
        e_max = n_e_max

    if cur_split == 0:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_c in range(0, cur_block_m_end, BLOCK_N):
            start_c = tl.multiple_of(start_c, BLOCK_N)
            mask_n = (start_c + offs_n) < cur_block_m_end

            final_mask = mask_m[:, None] & mask_n[None, :]
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (start_c + offs_n[None, :])
            mask_causual &= mask_m[:, None] & mask_n[None, :]
            final_mask &= mask_causual

            offs_k = (
                (cur_seq_extend_start_idx + start_c + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh + offs_d[:, None]
            )
            k = tl.load(K_Extend + offs_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)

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
                + cur_kv_head * stride_vh + offs_dv[None, :]
            )
            v = tl.load(V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)

            dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot
            e_max = n_e_max

    offs_row = cur_block_m * BLOCK_M + offs_m
    part_base = (cur_split * head_num + cur_head) * ... 
```

Wait I need m_pad in kernel for layout. Layout [S, head_num, m_pad]. part_base = (cur_split * head_num + cur_head) * m_pad. Pass m_pad as runtime arg. Add `m_pad` to signature.

```
    part_base = (cur_split * head_num + cur_head) * m_pad
    tl.store(
        PartAcc + (part_base + offs_row[:, None]) * BLOCK_DV + offs_dv[None, :],
        acc, mask=mask_m[:, None] & mask_dv[None, :],
    )
    tl.store(PartDeno + part_base + offs_row, deno, mask=mask_m)
    tl.store(PartMax + part_base + offs_row, e_max, mask=mask_m)
```

Merge:

```python
@triton.jit
def _merge_kernel(
    PartAcc, PartDeno, PartMax, O_Extend, qo_indptr,
    head_num, m_pad,
    stride_obs, stride_oh,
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

    part_base = cur_head * m_pad
    m_total = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    for s in range(NUM_SPLITS):
        m_s = tl.load(
            PartMax + (s * head_num + cur_head) * m_pad + offs_m,
            mask=mask_m, other=-float("inf"),
        )
        m_total = tl.maximum(m_total, m_s)

    acc_total = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno_total = tl.zeros([BLOCK_M], dtype=tl.float32)
    for s in range(NUM_SPLITS):
        m_s = tl.load(
            PartMax + (s * head_num + cur_head) * m_pad + offs_m,
            mask=mask_m, other=-float("inf"),
        )
        w = tl.exp(m_s - m_total)
        d_s = tl.load(
            PartDeno + (s * head_num + cur_head) * m_pad + offs_m,
            mask=mask_m, other=0.0,
        )
        a_s = tl.load(
            PartAcc + ((s * head_num + cur_head) * m_pad + offs_m[:, None]) * BLOCK_DV + offs_dv[None, :],
            mask=mask_m[:, None] & mask_dv[None, :], other=0.0,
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
```

NaN concern: if m_total=-inf (only when row invalid, masked out; but computation still occurs — exp(-inf - -inf)=exp(nan)=nan, stored nowhere). Also for valid rows m_total finite. w = exp(-inf - finite)=0. Good.

One subtle thing: e_max from partial could be -1e20-ish? No: e_max = n_e_max which is max(row_max_fixed, e_max); row_max_fixed could be -1e20 if entire chunk masked... but chunk nonempty means some valid keys? Not necessarily: a chunk could have all rows masked? mask_n covers prefix range; for valid n, all rows compute qk finite (assuming inputs finite). If chunk nonempty (start_n < prefix), at least some n valid → row_max finite. But a row whose keys are all -inf can't happen within nonempty chunk. However splits beyond prefix have prefix_start ≥ prefix → loop empty → e_max stays -inf. Good.

But hold on: row_max_fixed = -1e20 case: if qk all -inf for a row in a nonempty chunk — can't happen since mask_n true for at least one n and final_mask requires mask_m (true for valid rows). For invalid rows (mask_m false), final_mask all false → -inf → -1e20; e_max becomes -1e20; stored? store masked by mask_m, so not stored. Fine.

Merge m_total for valid rows: finite. exp fine.

Now check: original semantics for rows where deno==0: outputs 0 (no_kv). Same in merge.

Now potential issue: `tl.num_programs(0)` returns int32; split_len computation with int types: cur_seq_len_prefix is int (from loads, likely int32/int64). Fine.

`range(prefix_start, prefix_end, BLOCK_N)` with runtime values OK.

Type consistency: `start_c` vs `start_n` both loop vars in different scopes — Triton handles separate loops fine (previous failure claimed type conflict; using different names avoids any issue).

Now, one more check on grid for partial: axis0=num_splits, axis1=head_num, axis2=m_tiles. Max grid dims fine.

num_warps for split kernel: pass num_warps (4). For BLOCK_M=16 maybe 4 warps with 16x64 dot is fine.

Also `waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2` keep for consistency.

Host: also need `return` after launching both (skip original launch). Structure the replacement so that if use_split: launch & return; else original code.

Now double-check the failing-case scenario mentally: head 32, kv 8 (group 4), Lq_new=1, prefix 4095. use_split: batch1, Lq==Lv==128, BLOCK_DMODEL==128, max_len_extend=1>0, Lq<=256. split_block_m: 16 (16<64 but 16<1? no: while 16<64 and 16<max_len_extend(1) → false immediately → 16). base_ctas = 32*cdiv(1,16)=32. num_splits: 1*32<192→2; 64<192→4; 128<192→8; 256 stop → 8. m_pad=16. Scratch: 8*32*16*128*4 = 2MB. Grid (8,32,1)=256 CTAs. split_len = ceil(4095/8)=512 → rounded 512. Chunks [0,512),...,[3584,4095). Split0: chunk + causal (1 token). Merge: (32, cdiv(16,32)=1) → 32 CTAs, BLOCK_M=32 covers 16 rows.

Wait merge BLOCK_M=32 but m_pad=16; grid cdiv(16,32)=1, offs_m up to 31, mask covers. part_base offsets within m_pad=16 — loads masked by mask_m (offs_m < seq_len=1) so only row 0 read. OK.

Correctness of causal for row 0: split0 chunk [0,512) + causal token at position 0. Good.

Precision: fine.

Now 64-new-token case: split_block_m=64? while 16<64 and 16<64 → 32; 32<64 and 32<64 → 64; stop → 64. base=32*1=32 → S=8. grid 256 CTAs. split_len=ceil(32768/8)=4096. Each CTA loops 64 iterations of BLOCK_N=64. 

256 case: split_block_m=64, m_tiles=4, base=128, S: 128<192→2, 256 stop → 2. split_len=16384. grid (2,32,4)=256 CTAs. Hmm original had 128 CTAs; now 256 with half work each plus merge. Probably better balance.

Alternatively for 256 maybe S=1 better to avoid overhead — but 1.33 waves imbalance; S=2 gives 256 = 2.67 waves... wave quantization on 96 CUs: 128 CTAs → 2 waves (1.33→ ceil). 256 → 3 waves (2.67). Efficiency: original 128/192=66% wave util; new 256/288=89%. Plus merge overhead tiny. Should be ≥.

Now also verify scratch caching rule compliance: uses torch.empty, dict — fine.

Potential issue: `_get_split_scratch` signature — simplify.

Also must not forget: when use_split, we skip compact grid etc.

Let me also double check `Lq <= 256` — arbitrary cap for safety? BLOCK_DV could be large head dim; scratch = S*H*m_pad*DV*4 bytes. For H=128, m_pad=256, DV=256, S=8: 8*128*256*256*4=268MB — too big. Add memory guard: if S*head_num*m_pad*BLOCK_DV*4 > 64MB → fallback. Compute and check.

Also require max_len_extend ≤ maybe 8192? Not necessary with guard.

Now write the final answer with search/replace blocks.

Block 1: insert helper + kernels. SEARCH anchor: the end of `_compact_extend_q_tiles_per_head` function and start of `@triton.jit def _fwd_kernel`. Use:

```
    return compact_tiles if 0 < compact_tiles < legacy_tiles else None


@triton.jit
def _fwd_kernel(
```

Replace with same plus new code inserted between.

Block 2: replace launch section. SEARCH from `    compact_q_tiles = _compact_extend_q_tiles_per_head(` to end of file. That's long but must match verbatim. The instructions say SEARCH lines must match current file exactly and appear once. I'll include the entire tail.

Actually I can split into smaller blocks: 

Block 2a: insert use_split logic + early-return before `compact_q_tiles = ...`:

SEARCH:
```
    compact_q_tiles = _compact_extend_q_tiles_per_head(
```
This appears once. REPLACE with new block + that line.

That's cleaner — no need to touch the rest of launch.

Let me write everything.

Also note k_scale/v_scale: passed as runtime floats; in split kernel multiply same as original.

One more consideration: `tl.load(qo_indptr)` for batch=1 — qo_indptr has ≥2 elements. Fine.

Grid axis 2 for partial: m_tiles. In kernel we use cur_block_m*BLOCK_M vs cur_seq_len_extend — correct.

Edge: what if seq_len_extend > max_len_extend? Shouldn't happen (max_len_extend is max). Fallback risk: if max_len_extend given smaller... trust it. Original also uses it for grid.

Also what about `Lv != Lq`? fallback. Good.

Now the scratch guard:

```
        scratch_bytes = num_splits * head_num * m_pad * BLOCK_DV * 4
        if scratch_bytes <= 64 * 1024 * 1024:
            use_split = True
```

Write final.

Also, do I need `torch` import — already there.

Double-check `_fwd_kernel_split` uses `head_num` and `m_pad` runtime args — add to signature after kv_group_num.

In merge, `head_num`, `m_pad` runtime.

Potential Triton issue: `for s in range(NUM_SPLITS)` with constexpr NUM_SPLITS → static unroll, fine.

`tl.exp(m_s - m_total)` where both -inf for invalid rows → NaN; masked. OK.

Let me also think: is there any case where split0's causal loop is needed but cur_split==0 program... yes always exists.

What if prefix nonempty but a middle split's prefix_start ≥ prefix? prefix_end = min(...) < prefix_start → range empty → deno=0,e_max=-inf stored. Merge weight 0. Good.

I think this is solid. Write answer concisely: brief description + two search/replace blocks.

Block 1 content (insert between compact helper and _fwd_kernel):

Actually also place `_SPLIT_SCRATCH` and getter there.

Now write out. Also mention expected LDS: partial kernel ~48KB (BLOCK_M=64) or 36KB (16), merge negligible.

One more check on `split_len` rounding: `((prefix + S - 1)//S + BLOCK_N - 1)//BLOCK_N*BLOCK_N`. If prefix=0 → split_len=0 → prefix_start=0, prefix_end=0, loop empty. Good.

Type: tl.num_programs(0) — int32; arithmetic fine.

Also `prefix_start = cur_split * split_len` — cur_split int32, split_len int32 → could overflow? prefix up to millions; fine.

Write the response.