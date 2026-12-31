We need to produce a concise diff. Best strategy: a modest, safe optimization — flash-decoding split along prefix? That's complex and risky. Previous rounds failed on correctness. Maybe simpler: the key insight — 32 query heads, 8 KV heads, kv_group_num=4. Each CTA currently handles one query head. Packing 4 query heads into M dim reduces K/V loads by 4x. But with Lq=16 new tokens, BLOCK_M=64 wastes 3/4. For Lq=16: M = 16 tokens × 4 heads = 64 rows — fits exactly in BLOCK_M=64! That's the big win: fewer redundant KV loads AND full occupancy? CTA count: 1 request × 32 heads = 8 CTAs currently (only 8 KV heads worth... actually 32 CTAs each head). With packing, 8 CTAs. That's fewer CTAs but each reads K/V once instead of 4 times. Bandwidth: 32768 tokens × 8 KV heads × 128 dim × 2 bytes × 2 (K and V) = 32768*8*128*2*2 = 134 MB. At 794 GB/s = 169 µs. With current 32 CTAs reading redundantly (4× per kv head), that's 537 MB → 676 µs. Hmm but L2 cache 96MB? W7900 has 6MB infinity cache... Actually the 32 CTAs run concurrently and read same data, L2 may serve. But 537MB logical.

So packing heads into M gives 4× reduction in KV traffic → big win. Combined with M=64 = 16 tokens × 4 heads for Lq=16; for Lq=64, 64 tokens × 4 heads = 256 rows → 4 tiles of 64, each CTA reads full KV → still 4× total reads vs 16 CTAs... wait. Original: 64 tokens → 1 tile of 64, 32 heads → 32 CTAs, each reads KV for its head: 32 × KV_per_head = 32 units; grouped: 8 CTAs (1 m-tile × ... ) each reads once = 8 units. 4× less. For Lq=256: original 4 m-tiles × 32 heads = 128 CTAs, reads 128 units. Grouped: 4 m-tiles × 8 groups = 32 CTAs, 32 units. 4× less. Good.

But CTAs: 8 CTAs on 96 CUs is bad utilization for Lq=16 (only 8 CTAs). So combine with flash-decoding split of prefix to increase CTAs. That's what previous attempts did and failed correctness. Risky.

Given 10 rounds budget and previous failures, maybe do a two-step: this round just do head packing (safe, moderate change) and measure. Keep the original kernel as fallback. Actually to increase CTA count without split kernel, we could reduce BLOCK_M to 16 for Lq=16 (rows=16 tokens ×4 heads=64). Hmm still 8 CTAs.

Alternatively: for Lq small, split prefix into S splits handled within one CTA? No.

Let me think about performance target. KV traffic 134 MB minimum → 169 µs floor at peak bandwidth (realistically ~70% → 240 µs). With head packing and 8 CTAs, can 8 CTAs saturate bandwidth? Each CTA loads K tile [128,64] and V [64,128] per iteration; 512 iterations for 32768. With 8 CTAs and 4 warps each, memory latency hiding is poor. Probably ~8 CTAs gives maybe 20-30% of bandwidth. Bad.

So split is needed. Number of CTAs: 8 groups × S splits. With S=16 → 128 CTAs. Good.

Flash-decoding implementation: kernel1 computes partial results per (seq, head-group, split, m-tile): writes acc [BLOCK_M*? , 128] fp32, deno, m to scratch. Kernel2 combines across splits.

Correctness details are what killed previous attempts. Let me write carefully and compactly.

Design:

Scratch tensors: need shapes. Let total_rows = sum over sequences of (num_m_tiles * ROWS) where ROWS = BLOCK_M (token rows) ... let's define packed layout: program handles ROWS_T tokens × G heads where G = kv_group_num. Rows = G * BLOCK_M_T? Simpler: treat as M dim = BLOCK_M_T * G, with row index m = head_in_group * BLOCK_M_T + token_offset. Then Q load: offs_q = (seq_start + blk_m*BLOCK_M_T + (m % BLOCK_M_T)) * stride_qbs + (kv_head*G + m // BLOCK_M_T)*stride_qh + d. Causality depends only on token index = m % BLOCK_M_T.

Hmm, modulo in index arithmetic is fine but costly. Alternative layout: m = token*G + head_in_group, so token = m // G, head = m % G. Then Q: token rows contiguous... Q load offsets: (blk*BLOCK_M_T + m//G)*stride_qbs + (kv_head*G + m%G)*stride_qh. Causal mask uses (blk*BLOCK_M_T + m//G). Division by non-pow2 G is slow-ish but it's a compile-time... G is runtime arg. Make G constexpr! kv_group_num is known at launch, pass as constexpr GROUP. Then m//G and m%G are shifts. Good.

BLOCK_M = GROUP * BLOCK_M_T. For Lq=16, GROUP=4, BLOCK_M_T=16 → BLOCK_M=64. num_warps=4.

Q tile: [BLOCK_M, 128] bf16.

Prefix kernel: loop over assigned chunk of prefix. Partial outputs: acc [BLOCK_M, 128] fp32 = 64*128*4 = 32KB per row-set. scratch size: total_m_tiles * G? Let's allocate scratch as shape [num_programs_rows?]. Simpler: allocate a flat scratch of size total_rows * (128 + 2) floats? Let's do three tensors or one tensor with strides. Use one torch.empty of float32 shape [total_rows, 128] for acc, and [total_rows, 2] for deno and m... but Lv may differ from 128; use Lv for acc dim. Let's just allocate:

acc_buf: shape [total_rows, Lv] fp32 (BLOCK_DV = next_pow2(Lv)=128)
ms_buf: shape [total_rows, 2] fp32 where [:,0]=m (max), [:,1]=deno.

Actually store m and deno in separate [total_rows] tensors: fine, use torch.empty.

total_rows = sum over seq of num_m_tiles_seq * BLOCK_M ... careful: masked rows (tokens beyond seq len) produce garbage rows; allocate BLOCK_M per tile to keep indexing simple: row offset = (global_tile_id) * BLOCK_M, where global tile index enumerates (seq, m_tile). Compute mapping in each kernel via scanning qo_indptr (batch small). Alternatively launch grid over (total_tiles, num_heads_groups... ) hmm.

Simplify: since grid axis for splits: grid = (num_splits, num_row_tiles, num_kv_groups)? num_row_tiles = cdiv(max_len_extend, BLOCK_M_T) * batch... messy with variable lengths. Use compact-ish: grid = (num_splits, batch_size * cdiv(max_len_extend, BLOCK_M_T), 8 groups) and return early if tile beyond len. Wasted CTAs exit early — fine.

Let's define in kernel1:
- pid_split = program_id(0), pid_tile = program_id(1), kv_head = program_id(2).
- cur_seq = pid_tile // num_m_tiles (num_m_tiles = cdiv(max_len_extend, BLOCK_M_T) passed as runtime arg), cur_block_m = pid_tile % num_m_tiles.
- rows: m in [0, BLOCK_M), token offset in tile = m // GROUP, head in group = m % GROUP.

Q pointer: q_head = kv_head*GROUP + (m % GROUP); token = start + blk*BLOCK_M_T + m//GROUP.

Mask: mask_m = token < seq_len_extend (i.e., m//GROUP + blk*BLOCK_M_T < len).

Prefix range: total prefix len P. split_size = cdiv(P, num_splits) rounded to BLOCK_N multiple. start = split*split_size; end = min(P, start+split_size). If start >= P: write m=-inf, deno=0 to scratch (needed for merge) — or merge kernel can skip: write deno=0 and m=-inf so merge handles it. Simpler: in merge, skip splits with deno==0? Merge needs to know which splits valid: num_splits is fixed; if deno==0 we skip. That works if we always allocate scratch and merge reads all splits; uninitialized memory though → NaN risk. So must initialize. Let's write m=-inf/deno=0 for empty splits in kernel1 (cheap) OR use torch.zeros for ms_buf... torch.zeros allowed ("建张量的"). deno zeros and m... zeros for m means m=0 which would break merge logic (m used as max). Let's have kernel1 always write both (even when no work) — cheap and safe.

Then stage2 causal part: assign to last split? Put causal into the split that owns the last tokens: split index = num_splits-1 handles causal region additionally. Then rows' deno includes both. That's what I did in round 4 apparently. Fine: causal part appended after prefix loop in the same CTA with split==num_splits-1. Actually then that CTA does extra work; imbalance but ok. Alternative: give causal as its own split. Let's do: if SPLIT_CAUSAL (split == num_splits-1) also loop causal. Simpler.

Kernel1 stores: acc row for masked rows: store anyway with mask on rows (mask_m) — need rows written for merge only for valid rows; merge kernel applies same mask. So store with mask_m to save time. But deno/m also masked. Fine: store acc/deno/m only where mask_m; merge reads same rows with same mask.

Scratch layout row index = pid_tile * BLOCK_M + m? total rows = batch*num_m_tiles*BLOCK_M. Since num_m_tiles*cdiv... total_rows = batch_size * num_m_tiles * BLOCK_M. For our case: 1 * (256/16=16) * 64 = 1024 rows × 128 fp32 = 512KB. fine.

Kernel2 (merge): grid = (num_row_tiles_total, num_heads) where row tile = BLOCK_M rows? Each program handles BLOCK_M rows for one head: loads num_splits × (m, deno, acc[.,128]). Compute global max over splits, then weighted sum. Grid: total_row_tiles = batch*num_m_tiles, heads = 32. Each program: 8*16=128 rows × 128 acc = fine.

Actually merging: for row r, m_g for g in splits. m_max = max_g m_g. out = sum_g acc_g * exp(m_g - m_max) / sum_g deno_g*exp(m_g-m_max). Need vectorized over splits: loop over splits (num_splits small, e.g., 8-16), maintaining running max — standard. Since splits ≤ ~16, do a loop with BLOCK_S = next_pow2(num_splits) and load [BLOCK_S, BLOCK_M] m values? acc is [BLOCK_M, Lv]. Let's loop over splits scalar-wise with tl.load of scalars for m/deno and vector acc add with rescale. Loop of 16 with 128×128 fp32 = 64KB register... acc [BLOCK_M=64, 128] fp32 = 8192 floats per program with 4 warps = 128 threads → 64 regs per thread. Too much? 64*128*4 = 32KB; with 128 threads, 256 regs/thread. Too much. Use BLOCK_M smaller for merge, e.g., merge with 16 rows: grid over (rows/16). Or num_warps=8 (256 threads) → 32 regs/thread. Hmm acc [64,128] fp32 = 32KB / 256 threads = 128 B = 32 regs. OK with 8 warps.

Let me set merge BLOCK_M = same 64 rows, num_warps=4 but process in chunks? Simpler: merge grid over rows with BLOCK_M rows=64, num_warps=8.

This is getting long but let's write it.

Actually, alternative simpler approach for occupancy that avoids scratch entirely: keep one CTA per (seq, head-group, m-tile) but... no, occupancy issue.

Hmm, but wait: is bandwidth really the bottleneck? 134MB min at 794GB/s = 169µs. Current kernel with 32 CTAs reading 4× redundant: 537MB but L2 might dedupe? W7900 has 96MB? No — Radeon PRO W7900 has 96MB Infinity Cache! Yes, RDNA3 W7900 has 96MB Infinity Cache. So 32 CTAs reading same KV head data: 32768*4 heads... per kv head KV = 32768*128*2*2 = 16MB. 8 kv heads → 134MB total, exceeds 96MB cache but the 4 redundant readers likely hit cache. So actual DRAM traffic may already be ~134MB and time ~ 537MB/ (effective BW). Hard to know. The measured baseline time unknown.

Given uncertainty, head packing reduces logical traffic 4× which is safe and good. Adding split improves occupancy.

Given previous failures on the full split version and format truncation, I'll deliver this one round: head packing + prefix split, written compactly and carefully. Keep fallback: if conditions not met (GROUP not power of 2? actually GROUP=4 here; generic: require GROUP>=1 and Lq,Lv pow2-ish?) fall back to original kernel.

Condition for fast path: batch_size small? Let's define fast path when: Lq == Lv (or just handle general via BLOCK_DMODEL/BLOCK_DV next_pow2 with masks — already handled), cur_seq_len_prefix > 0, and... Let's require: Lv == Lq? No—handle general: offs_d mask on Lq, offs_dv on Lv; q loaded with BLOCK_DMODEL, k transposed [D, N] with mask_d.

Simplify fast path condition: batch_size == 1? No, generic but need num_m_tiles uniform → use max_len_extend, fine for any batch.

Let's write condition: fast if k_scale is 1? no, k_scale applied in prefix stage — pass through.

Let's require: (Lq <= Lv?) not needed. Condition: prefix len > 0 for at least... Let's set fast path when `Lq == Lv and (Lq & (Lq-1)) == 0` (pow2 head dim) and kv_group_num >= 1 and max_len_extend>0 and there's some prefix. Actually for empty history fast path still works (prefix loops zero times; causal handled). Fine.

Choose BLOCK_M_T (tokens per tile): target BLOCK_M = GROUP*BLOCK_M_T ≈ 64 or 128. Let BLOCK_M_T = 16 if max_len_extend<=16 else 32 if <=32 else 64. Hmm for GROUP=4: 64/128/256 rows. 256 rows × 128 dim acc fp32 = 128KB registers — too much. Cap BLOCK_M ≤ 128 → for Lq>=32, BLOCK_M_T = 32 with GROUP=4 → 128 rows. acc 128×128 fp32 = 64KB; with 8 warps (256 threads) = 256B/thread = 64 regs. Plus q tile 128×128 bf16... heavy but flash kernels do this (with num_stages). Risky.

Safer: BLOCK_M = 64 always: BLOCK_M_T = max(1, 64//GROUP) → GROUP=4 → 16 tokens/tile. Then for Lq=256: 16 m-tiles × 8 groups = 128 CTAs × splits. Each CTA reads full prefix → prefix traffic = 16 tiles × 134MB = huge! Wait no: prefix reads per (m-tile, group) = full KV for that kv head. Number of m-tiles for a request = Lq/16. For Lq=256: 16 tiles, each reading 16MB per kv head → 8 groups × 16 tiles × 16MB = 2GB. Terrible.

So for long Lq we need BLOCK_M_T large (like 64+) to amortize prefix reads. Baseline has same issue: 32 heads × 4 tiles = 128 CTAs each reading prefix → 4× redundancy in m dimension too. So baseline for Lq=256 reads 256*16MB... no: per CTA prefix read = 16MB (that kv head's K+V). 128 CTAs → 2GB logical, but L2 96MB may dedupe across the 4 m-tiles of same head if they run concurrently (16MB per head, 8 heads = 134MB > 96MB, partial).

OK so minimize redundancy: use GROUP packing (4×) and BLOCK_M_T as large as possible for long sequences. For Lq=256: BLOCK_M_T=64, GROUP=4 → BLOCK_M=256 rows. acc 256×128 fp32 = 128KB registers = too much (RDNA3 VGPR 256 regs × 4B × 512 threads(8 warps... ) per CU: total register file per CU = 512KB? RDNA3: 512KB VGPR per CU? Actually RDNA3 has 2048 VGPRs? Let's not. 8 warps = 512 threads? No, 8 warps × 64 lanes = 512 lanes. Hmm RDNA wavefront = 32 or 64 lanes. Triton on gfx1100 uses wave64? Typically wave32 for RDNA... 

Practical: BLOCK_M=128, BLOCK_DMODEL=128 works in flash kernels commonly with 8 warps.

Alternative approach to reduce redundancy differently: keep BLOCK_M_T = 64 (tokens) and GROUP=4 → 256 rows, but split the D dimension? No.

Let's reconsider: maybe don't do head packing; instead just do prefix split (flash-decoding), which reduces nothing in traffic but fixes occupancy. And use larger BLOCK_M_T for long sequences: baseline BLOCK_M=64 tokens; for Lq=16 that wastes 4× (only 16 valid rows of 64) → M dim padding waste in compute but not memory traffic (masked loads). Traffic unaffected. So for Lq=16, the main issue is: 32 CTAs, each reading 16MB → 512MB logical / maybe DRAM 134MB if cache works... with 32 CTAs on 96 CUs, memory latency bound.

I think the biggest lever is occupancy/latency hiding: number of CTAs. For Lq=16: 32 CTAs → need ~96-192. Prefix split by 8 → 256 CTAs. Traffic unchanged (each split reads its portion once; total prefix reads still 1 per (head, seq) = 32×16MB=512MB logical, 134MB unique).

Hmm, so the redundancy factor 4 (heads) is the traffic lever, and splits is the occupancy lever. Baseline: 512MB logical for Lq=16.

Combining both: GROUP packing (8 CTAs per split) × 24 splits = 192 CTAs, logical traffic 128MB. That's the ideal. But with Lq=16, BLOCK_M_T=16, GROUP=4 → 64 rows, good.

For Lq=64: BLOCK_M_T=64, GROUP=4 → 256 rows (too big) OR BLOCK_M_T=16 → 16 m-tiles redundancy 16×. Alternatively don't pack heads for large Lq: BLOCK_M=64 tokens, 32 heads, 1 tile → 32 CTAs, 512MB logical, splits ×8 → 256 CTAs. Logical traffic 512MB but if L2 dedupes (8 heads × 16MB = 134MB working set... per CTA streaming; the 4 heads sharing kv head are launched as separate CTAs concurrently → likely L2 hits). Honestly with 96MB infinity cache and 134MB total unique, dedup likely good for Lq≤64 (single m tile). For Lq=256, 4 m tiles → 4× redundancy but tiles of same head run concurrently → also L2 hits maybe.

Given baseline is presumably already decent-ish, and measured round-1 attempt (K transpose) was 0.81×, I have to guess. Let me choose a pragmatic config:

Fast path: GROUP packing + prefix splits, with BLOCK_M_T chosen so BLOCK_M = GROUP*BLOCK_M_T ≤ 128, i.e., BLOCK_M_T = max(8, 128//GROUP) capped by max_len_extend? For GROUP=4: BLOCK_M_T=32 → BLOCK_M=128.
- Lq=16: tiles = cdiv(16,32)=1 → 1 m-tile × 8 groups = 8 CTAs, each with 128 rows but only 64 valid (waste 2×). Better BLOCK_M_T=16 for Lq=16.
So: BLOCK_M_T = clamp so that GROUP*BLOCK_M_T ≈ 64 and BLOCK_M_T ≤ next_pow2-ish of max_len_extend? For Lq=16 → 16; Lq=64 → 16? then 4 tiles. Hmm.

Let's pick BLOCK_M_T = min(next_pow2(max_len_extend), max(1, 64//GROUP)) → Lq=16: 16 (BLOCK_M=64); Lq=64: 16 → 4 m-tiles; Lq=256: 16 → 16 m-tiles.

Redundancy in m: 4 tiles for Lq=64, 16 tiles for Lq=256 — that's bad for Lq=256 (16× prefix reads vs baseline 4×). But with L2... risky.

Better: choose BLOCK_M_T = next_pow2(max(16, max_len_extend // 4))? For Lq=256 → 64 → BLOCK_M=256. Too many registers.

Alternatively for large Lq, don't pack heads (GROUP_eff=1) and use BLOCK_M=64 or 128 tokens. Then traffic redundancy same as baseline (m tiles), but occupancy fixed by splits.

Decision: two variants in one kernel via constexpr GROUP_USED:
- if max_len_extend <= 32: pack heads (GROUP), BLOCK_M_T = next_pow2(max_len_extend)... e.g., Lq=16→16, Lq=32→32 → BLOCK_M = 64 and 128.
- else: BLOCK_M_T = 64, no packing (GROUP=1), grid includes all 32 heads.

Hmm, complexity. Given limited rounds, let me simplify: always pack with BLOCK_M_T tokens chosen as:
BLOCK_M_T = 64 if max_len_extend > 32 else max(1, 64 // GROUP) ... 

Let me just compute BLOCK_M_T = min(next_pow2(max_len_extend), max(1, 128 // GROUP_eff))? For GROUP=4, cap 32 tokens → BLOCK_M=128 rows. Lq=16 → 16 rows tile(64 rows), tiles=1. Lq=64 → tiles=2, redundancy 2×. Lq=256 → tiles=8, redundancy 8× vs baseline 4×. Hmm worse than baseline for Lq=256 in logical traffic, but 4× fewer due to head packing → net 2× worse? Baseline redundancy for Lq=256: m tiles=4 × 32 heads = 128 units. Mine: 8 tiles × 8 groups = 64 units. Better than baseline! Good — head packing always divides by GROUP, and m-tile count changes: baseline tiles = cdiv(Lq,64); mine = cdiv(Lq,32) = 2× more, but 4× fewer heads → net 2× less traffic. 

For Lq=64: baseline 1×32=32; mine 2×8=16 → 2× less. For Lq=16: baseline 32; mine 1×8=8 → 4× less. Good, always ≤ baseline traffic. And CTAs = 8 × num_splits.

Choose num_splits ≈ ceil(96*? / (tiles*groups)) with cap so split_size ≥ ~ 4*BLOCK_N... For Lq=16: CTAs base 8 → splits=16 → 128 CTAs, split_size = 2048 tokens. Good. Lq=64: base 16 → splits=8 → 128. Lq=256: base 64 → splits=4 → 256? maybe splits=2 → 128. Let's compute num_splits = max(1, min(cdiv(P, 512), ceil(TARGET/ base_ctas))) with TARGET=128? Let's do: num_splits = clamp(ceil(128 / base_ctas), 1, ...) and also cap split_size ≥ 1024 to keep merge cheap. P=32768: 32768/1024=32 max. So Lq=16: base 8 → need 16 → splits 16 (split 2048 ✓). Lq=64: base 16 → 8 splits (4096 ✓). Lq=256: base 64 → 2 splits (16384). Fine.

Now write the kernels.

Kernel A: partial.

```python
@triton.jit
def _fwd_kernel_split(
    Q, K, V, O, K_Buffer, V_Buffer,
    Acc, Ms,   # Acc: [total_rows, Lv] fp32 ; Ms: [total_rows,2] fp32 (m, deno)
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_obs, stride_oh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    batch_size, num_m_tiles, num_splits,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_M_T: tl.constexpr, BLOCK_N: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid_split = tl.program_id(0)
    pid_tile = tl.program_id(1)
    cur_head = tl.program_id(2)   # query head (0..head_num)
    cur_kv_head = cur_head // GROUP
    cur_seq = pid_tile // num_m_tiles
    blk = pid_tile % num_m_tiles
```

Wait grid dims max: Triton grid (x,y,z) — put splits on x, tiles on y, heads on z. head_num up to? fine.

```
    q_start = tl.load(qo_indptr + cur_seq)
    seq_len = tl.load(qo_indptr + cur_seq + 1) - q_start
    kv_start = tl.load(kv_indptr + cur_seq)
    prefix = tl.load(kv_indptr + cur_seq + 1) - kv_start

    if blk * BLOCK_M_T >= seq_len:
        return   # but then Ms for those rows uninitialized! merge also masks them → ok since merge applies same mask
```
Merge masks rows by same condition; uninitialized acc never read. But rule "不许用没写过的内存" — reading uninitialized memory is disallowed. Merge computes mask and doesn't read invalid rows... but tl.load with mask → returns `other`, no actual read. Fine as long as mask correct. However to be safe, use torch.empty but merge masks identically → no read of unwritten. OK.

Actually careful: rows within a valid tile beyond seq_len: same masking. Good.

```
    offs_m = tl.arange(0, BLOCK_M)
    tok_in_tile = offs_m // GROUP      # token offset within tile
    head_in_grp = offs_m % GROUP
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = (blk * BLOCK_M_T + tok_in_tile) < seq_len
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = ((q_start + blk*BLOCK_M_T + tok_in_tile)[:,None] * stride_qbs
              + (cur_kv_head*GROUP + head_in_grp)[:,None]*stride_qh + offs_d[None,:])
    q = tl.load(Q + offs_q, mask=mask_m[:,None] & mask_d[None,:], other=0.0)
```

Prefix loop for this split:
```
    split_len = ((prefix + num_splits - 1) // num_splits + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    lo = pid_split * split_len
    hi = min(prefix, lo + split_len)
```
Then loop start_n from lo to hi step BLOCK_N with same body as baseline stage1 (using tl.trans on K? keep baseline [D,N] load for safety? Round1 showed transposing K to [N,D] + trans was SLOWER (0.81×). So keep original [D,N] gather load. Good—less risk.

Note: qk uses q.to(k.dtype); baseline stage1 does `tl.dot(q.to(k.dtype), k)`. Keep.

Then causal part done by last split:
```
    if pid_split == num_splits - 1:
        ... baseline stage2 with packed rows: causal mask uses token index (blk*BLOCK_M_T + tok_in_tile) vs start_n+offs_n
```
and loads K_Extend with cur_kv_head, and offs_k row index (q_start + start_n + offs_n)*stride_kbs — note K_Extend uses kv head indexing; original uses cur_kv_head*stride_kh. Fine.

Then store partial:
row = pid_tile*BLOCK_M + offs_m
tl.store(Acc + row[:,None]*Lv? use stride: Acc shape [total_rows, Lv] contiguous → stride = Lv. But Lv may not equal BLOCK_DV; use Lv as stride and mask_dv. Let's pass stride.
m_val = e_max, deno_val = deno.
store with mask_m & mask_dv for acc; mask_m for Ms.
If split empty (lo>=hi) we still store m=-inf, deno=0 → handled naturally since loop doesn't execute and e_max=-inf, deno=0. But `if blk*BLOCK_M_T >= seq_len: return` skips; fine.

Wait: e_max initialized to -inf; if prefix empty for this split, store -inf. Merge: exp(m_g - m_max) where m_max could be -inf if all splits empty (prefix empty AND causal empty?) causal always has at least the token itself for row i (token i attends to itself). But if seq_len==0, tile invalid. If seq_len>0, last split has causal contributions with deno>0. So m_max > -inf for valid rows. exp(-inf - finite) = 0 fine. If m_max == -inf (shouldn't happen) → nan; guard: m_max_fixed = where(m_max==-inf, 0, m_max)? Let's guard to avoid NaN.

Kernel B: merge.
grid = (num_row_tiles, head_num) where num_row_tiles = batch_size * num_m_tiles. Each handles BLOCK_M rows for one head? That's 128 rows × 128 dv fp32 output. With num_warps=8? Let's instead have merge grid = (num_row_tiles * heads?) Hmm.

Simplest: merge grid = (num_row_tiles, head_num), BLOCK rows = BLOCK_M (128). acc register 128×128 fp32 = 64KB. num_warps=8 (gfx1100 wave64 → 8 warps = 512 lanes; 64KB/512 = 128B = 32 regs). OK.

Merge body:
```
    tile = pid0; head = pid1
    seq = tile // num_m_tiles; blk = tile % num_m_tiles
    q_start...; seq_len...
    offs_m = arange(BLOCK_M); tok = blk*BLOCK_M_T + offs_m//GROUP
    mask_m = tok < seq_len
    row = tile*BLOCK_M + offs_m
    m = tl.full([BLOCK_M], -inf); deno = zeros
    acc = zeros([BLOCK_M, BLOCK_DV])
    for g in range(num_splits):
        mg = load(Ms + row*2 + 0, mask_m)
        dg = load(Ms + row*2 + 1, mask_m)
        ag = load(Acc + row[:,None]*strideA + offs_dv[None,:], mask=mask_m[:,None]&mask_dv)
        m_new = maximum(m, mg)  # careful -inf
        scale_old = exp(m - m_new); scale_new = exp(mg - m_new)
        acc = acc*scale_old[:,None] + ag*scale_new[:,None]
        deno = deno*scale_old + dg*scale_new
        m = m_new
```
-exp(-inf - -inf) = exp(nan) issue: if both -inf, m_new=-inf, m-m_new = nan. Guard: use m_safe = where(m==-inf, -1e30, m) style. Let's define helper: represent -inf as -1e30? Alternative: initialize m = -1e30 instead of -inf in kernel A? Then exp(mg - m_new) with mg=-1e30 and m=-1e30 → 0. And final output for rows where deno==0 → output 0. Using -1e30 finite avoids NaN entirely. In kernel A, e_max init: tl.zeros - 1e30? But then qk values could be... qk magnitudes bounded, fine. But careful: re_scale = exp(e_max - n_e_max) both -1e30 → exp(0)=1, fine.

Hmm but baseline used -inf and got exact results; using -1e30 for empty rows: p = exp(qk - n_e_max) where n_e_max ≥ -1e30... only for fully masked rows (mask_m false rows) which we don't store/use. Actually rows with mask_m false still compute; p = exp(qk - (-1e30)) = inf → acc inf → stored? store masked by mask_m → not stored. inf in registers ok, no NaN. But masked rows: qk = -inf (where final_mask), qk - (-1e30) = -inf → p=0. Fine.

Let me use float("-inf") in kernel A for e_max init but in merge clamp: m_new = maximum(m, mg); then use where(m_new == -inf, -1e30, ...) for the subtractions? Simpler: in kernel A store e_max but replace -inf with -1e30: `e_max_store = tl.where(e_max == float('-inf'), -1e30, e_max)` — but also e_max could be -inf when whole prefix masked. Store -1e30 then. In merge, all values finite (deno can be 0). Then exp differences bounded by ~1e30 → exp(-1e30)=0 (no NaN, just 0? exp of -1e30 → 0 in fp32, fine; exp(large positive) → inf if m_new - m ... m_new ≥ m always so exp(m - m_new) ≤ 1). Safe.

Final: out = acc / deno where deno==0 → 0 (use deno_safe = where(deno==0,1,deno)) → output 0 for those rows. Baseline does same (no_kv → 1.0, acc 0 → 0). Match.

Store to O with trans? Baseline stores O_Extend + offs_o.T with transposed value — weird: it stores `(acc/deno).T` at `offs_o.T`, which is equivalent to normal store. Just do normal store (same thing). Actually offs_o.T with value .T is identical semantics. I'll write plain.

Now, does splitting change numerics? Yes slightly (different summation order/online softmax). Error tolerance: rmse ≤ 1.2× baseline, max ≤ +1 ULP. Online softmax rescaling introduces rounding. Baseline also does online softmax over 64-blocks. Split version does more rescaling steps but similar magnitude. exp differences... Risk of max error exceeding 1 ULP? Hmm. The comparison is vs float64 reference presumably; baseline rmse some value; we need ≤1.2×. Flash-decoding typically comparable. I'll accept.

One risk: in split version, the causal part is done by last split, and its prefix part covers only its chunk; the merge sums them — order differs from baseline but fine.

Also: p.to(v.dtype) — bf16 conversion of probabilities. Baseline does this too. Same.

Now grid launch: grid = (num_splits, batch_size*num_m_tiles, head_num).

Scratch allocation: total_rows = batch_size*num_m_tiles*BLOCK_M. Acc = torch.empty((total_rows, Lv), dtype=torch.float32, device=...). Ms = torch.empty((total_rows, 2), fp32). Allocation overhead per call — benchmark measures kernel time? "测很多组取中位数" with torch.empty probably included in timing... allocation is cheap-ish (caching allocator) but adds launch overhead. Risk: for these sizes 128KB, negligible.

Hmm, but the timing likely measures whole extend_attention_fwd via CUDA events/graph? Unknown. Keep allocation minimal.

BLOCK_M choice: GROUP=4, BLOCK_M_T = 32 → BLOCK_M=128. But wait — for Lq=16, tokens per tile 32 > 16 → half rows wasted → Q tile 128 rows but only 64 valid; compute wasted 2×, traffic same. Baseline wastes 4× (64 rows for 16 tokens). Still better. But maybe use BLOCK_M_T = min(32, next_pow2(max_len_extend)) → Lq=16 → 16 → BLOCK_M=64. Good: reduces register pressure. For Lq=64,256 → 32 → BLOCK_M=128, tiles=2, 8.

Hmm Lq=256: tiles=8 × 8 groups = 64 CTAs base, splits=2 → 128 CTAs. Traffic 64 units vs baseline 128. Good.

num_warps for BLOCK_M=128: use 8; for BLOCK_M=64: 4. Baseline uses 4 with BLOCK_M=64.

BLOCK_N: keep 64. Shared memory: q(128×128×2=32KB)+ k(128×64×2=16KB)+v(64×128×2=16KB) = 64KB at limit. Baseline with BLOCK_M=64: q 16KB + 32KB = 48KB. With num_stages=2, K/V double buffered → 32+2*32=96KB > 64KB limit! So keep num_stages=1, or reduce BLOCK_N to 32 for the 128-row config. Hmm. Actually does Triton put q in LDS? q is loaded once and used in dots; it may stay in registers or LDS. Baseline reported? unknown. To be safe: for BLOCK_M=128 use BLOCK_N=32: k 128×32×2=8KB, v 32×128×2=8KB; with stages=2: 32KB; q 32KB → 64KB. Borderline. Let's just use BLOCK_M=64 (BLOCK_M_T = 64//GROUP = 16 for GROUP=4) and accept more m-tiles: Lq=256 → 16 tiles × 8 = 128 CTAs base... traffic 128 units = same as baseline. Hmm loses the traffic win for Lq=256.

Alternative for large Lq: don't pack heads when Lq large (reduces m tiles? no, same). Let's think: traffic units = tiles × head_num / ... = (Lq/BLOCK_M_T) × (head_num/GROUP). To beat baseline (Lq/64 × head_num), need BLOCK_M_T > 64/GROUP... i.e. packed rows GROUP*BLOCK_M_T > 64. So rows must exceed 64. With rows=128 and GROUP=4: BLOCK_M_T=32 → tiles = Lq/32, units = Lq/32 × 8 = Lq/4 vs baseline Lq/2. 2× win. 

So rows=128 needed for the traffic win. Shared memory concern: use BLOCK_N=32 with num_stages=1, or BLOCK_N=64 stages=1 (48KB+32KB=80KB > 64KB?). Let's compute more carefully what Triton allocates: LDS usage = q tile (BLOCK_M×BLOCK_DMODEL bf16, if it needs to be in LDS for dot operand A — on CDNA/Triton, A operand typically in registers via vgpr; but tl.dot operands generally loaded to LDS then to registers? In Triton GPU, global→shared→register for dot operands when it can; with pipelining num_stages>1 K/V in LDS.

Baseline BLOCK_M=64,D=128,N=64,stages=1: if q in LDS: 16KB, k 16KB, v 16KB = 48KB. Fits. Rows=128: 32+16+16=64KB exactly at limit — "溢出" risk. With BLOCK_N=32: 32+8+8=48KB. Safer. Let's use BLOCK_N=32 for rows=128, keep 64 for rows=64.

Actually maybe simpler and safer: BLOCK_M_T=16, GROUP=4 → rows=64 for all Lq, BLOCK_N=64, num_warps=4, mirroring baseline resource profile exactly. Traffic: units = Lq/16 × 8 = Lq/2 = baseline. So no traffic win, but CTA count = (Lq/16)*8*splits; for Lq=16: 8 CTAs → need splits 16-24 → 128-192 CTAs. Occupancy win only.

Given baseline is 1.0 and round-1 (K transpose only) was 0.81×, the baseline might already be memory-bound-ish with good L2 dedup. Then occupancy... with only 32 CTAs on 96 CUs and 512MB logical traffic mostly from L2, the kernel is likely latency-bound → split helps a lot.

I'll go with rows=64 config (safe, proven resource profile) plus splits. Then later rounds can try rows=128/BLOCK_N=32.

Hmm but 10 rounds and we've used 5. Let me try to include both: choose config by Lq:
- if max_len_extend <= 32: BLOCK_M_T = next_pow2(max_len_extend) capped 16? For Lq=16 → 16 (rows 64). Lq=32 → 16 → 2 tiles.
Meh. Keep it simple: BLOCK_M_T = max(1, 64 // GROUP) but at least 1; i.e. rows=64 when GROUP divides 64. If GROUP not in {1,2,4,...}: GROUP=1 → BLOCK_M_T=64 (baseline). If GROUP=8 → 8 tokens/tile → rows 64, tiles = Lq/8 → units = Lq/8*head_num/8 = Lq/16*head... fine.

Condition for fast path: GROUP >= 1, prefix... Let's require: `head_num % kv_group_num == 0` obviously, and Lq==Lv and both pow2? Not needed—masks handle. But BLOCK_DMODEL=next_pow2(Lq) and BLOCK_DV=next_pow2(Lv); with q/k dot dims fine. Let's allow general but require Lq<=? whatever, keep general (mask_d/mask_dv already).

Also require batch_size * num_m_tiles * head_num not too huge — fine.

Also splits: only if there's meaningful prefix: P = max over seq of prefix? Use total? Compute per-launch: use max prefix? We have kv_indptr on GPU, not CPU. extend_seq_lens_cpu gives new lens only. Use max_len_extend and assume prefix exists... We can decide num_splits from a heuristic without knowing prefix: use num_splits = 1 if ... hmm. We could pass kv_indptr to CPU? Not allowed extra ops? We can't do .cpu() maybe allowed (torch op but not matmul/softmax). Rule 3 forbids matmul/softmax/attention ops and other imports; .cpu()/tolist() is a torch op but "启动代码里能调用的，只有原文件里出现过的、你自己定义的，和建张量的" — strict: only tensor-creation and original-file functions. So no .cpu(). So use heuristic: num_splits based on base CTA count only: num_splits = min(32, max(1, round(128 / base_ctas)))? For our cases base_ctas = 8/16/64 → splits 16/8/2. If prefix empty, splits still launch → each split's prefix loop empty, last split does causal → correct, just some wasted CTAs. Fine.

But careful: if num_splits large and prefix short, many empty splits — harmless.

Let me now also handle: rows where prefix empty and causal handled by last split: fine.

Write code.

Also need BLOCK_M_T for Q indexing and the causal loop uses BLOCK_N steps over [0, cur_block_m_end) where cur_block_m_end = min(seq_len, (blk+1)*BLOCK_M_T).

Causal mask: token_i = blk*BLOCK_M_T + m//GROUP; need token_i >= start_n + offs_n.

Now code the kernel. I'll write it as a new @triton.jit function and modify the launcher.

Let me write the diff blocks:

1. Insert new kernel after `_fwd_kernel` (before `def extend_attention_fwd`). SEARCH anchor: the lines

```
def extend_attention_fwd(
    q_extend,
```
Insert before.

2. Modify launcher: after computing BLOCK sizes, decide fast path and launch.

Let me write the merge kernel too.

Code:

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend, O_Extend, K_Buffer, V_Buffer,
    Acc, Ms,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh,
    stride_vbs, stride_vh, stride_obs, stride_oh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_m_tiles, num_splits,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_M_T: tl.constexpr, BLOCK_N: tl.constexpr,
    GROUP: tl.constexpr,
):
    pid_split = tl.program_id(0)
    pid_tile = tl.program_id(1)
    cur_head = tl.program_id(2)
    cur_kv_head = cur_head // GROUP

    cur_seq = pid_tile // num_m_tiles
    cur_block_m = pid_tile % num_m_tiles

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M_T >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    tok_m = cur_block_m * BLOCK_M_T + offs_m // GROUP
    mask_m = tok_m < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_extend_start_idx + tok_m[:, None]) * stride_qbs
        + (cur_kv_head * GROUP + offs_m % GROUP)[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    offs_n = tl.arange(0, BLOCK_N)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    split_span = ((cur_seq_len_prefix + num_splits - 1) // num_splits + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    lo = pid_split * split_span
    hi = tl.minimum(cur_seq_len_prefix, lo + split_span)

    for start_n in range(lo, hi, BLOCK_N):
        ... same as baseline stage1 ...
```
Note baseline used `for start_n in range(0, cur_seq_len_prefix, BLOCK_N)` with tl.multiple_of(start_n, BLOCK_N). With lo not multiple of BLOCK_N? lo = pid_split*split_span, split_span is multiple of BLOCK_N → lo is multiple of BLOCK_N. Good; add multiple_of.

Stage causal (only last split):
```
    if pid_split == num_splits - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M_T)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            mask_n = (start_n + offs_n) < cur_block_m_end
            mask_causual = tok_m[:, None] >= (start_n + offs_n[None, :])
            final_mask = mask_m[:, None] & mask_n[None, :] & mask_causual
            offs_k = ((cur_seq_extend_start_idx + start_n + offs_n[None,:]) * stride_kbs
                      + cur_kv_head*stride_kh + offs_d[:,None])
            k = tl.load(K_Extend + offs_k, mask=mask_n[None,:]&mask_d[:,None], other=0.0)
            qk = tl.dot(q, k, out_dtype=tl.float32) * sm_scale
            ...
```
Note baseline stage2 uses `tl.dot(q, k)` without .to — q dtype is q's dtype (bf16). Fine.

Then store:
```
    row = pid_tile * BLOCK_M + offs_m
    e_store = tl.where(e_max == float("-inf"), -1e30, e_max)
    tl.store(Ms + row * 2, e_store, mask=mask_m)
    tl.store(Ms + row * 2 + 1, deno, mask=mask_m)
    tl.store(Acc + row[:, None] * Lv + offs_dv[None, :], acc, mask=mask_m[:, None] & mask_dv[None, :])
```
Note: Acc stride Lv (contiguous [total_rows, Lv]). But if Lv > BLOCK_DV? BLOCK_DV=next_pow2(Lv) ≥ Lv so ok. If Lv not pow2, e.g., Lv=96 → BLOCK_DV=128, stride 96, masked. ok.

Merge kernel:
```
@triton.jit
def _merge_kernel(Acc, Ms, O_Extend, qo_indptr,
    num_m_tiles, num_splits, stride_obs, stride_oh,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_M_T: tl.constexpr, GROUP: tl.constexpr,
):
    pid_tile = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_seq = pid_tile // num_m_tiles
    cur_block_m = pid_tile % num_m_tiles
    q_start = tl.load(qo_indptr + cur_seq)
    seq_len = tl.load(qo_indptr + cur_seq+1) - q_start
    if cur_block_m * BLOCK_M_T >= seq_len: return
    offs_m = arange(BLOCK_M); offs_dv = arange(BLOCK_DV)
    tok = cur_block_m*BLOCK_M_T + offs_m // GROUP
    mask_m = tok < seq_len; mask_dv = offs_dv < Lv
    row = pid_tile*BLOCK_M + offs_m
    m = tl.full([BLOCK_M], -1e30, tl.float32)
    deno = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], tl.float32)
    for g in range(0, num_splits):
        mg = tl.load(Ms + row*2, mask=mask_m, other=-1e30)
        dg = tl.load(Ms + row*2+1, mask=mask_m, other=0.0)
        ag = tl.load(Acc + row[:,None]*Lv + offs_dv[None,:], mask=mask_m[:,None]&mask_dv[None,:], other=0.0)
        m_new = tl.maximum(m, mg)
        s_old = tl.exp(m - m_new)
        s_new = tl.exp(mg - m_new)
        acc = acc*s_old[:,None] + ag*s_new[:,None]
        deno = deno*s_old + dg*s_new
        m = m_new
    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    offs_o = ((q_start+tok)[:,None]*stride_obs + cur_head*stride_oh + offs_dv[None,:])
    tl.store(O_Extend+offs_o, (acc/deno_safe[:,None]).to(O_Extend.dtype.element_ty), mask=mask_m[:,None]&mask_dv[None,:])
```
o dtype: baseline stores acc/deno (fp32) into O_Extend which is bf16 → implicit conversion? Triton store auto-casts? Actually tl.store requires matching or it casts implicitly. Baseline does `(acc / deno_safe[:, None]).T` stored to bf16 pointer — Triton implicitly casts on store I believe. I'll add explicit .to() to be safe.

Hmm wait: rounding difference. Baseline: fp32 result cast to bf16 at store. Mine: same. But value differs by split arithmetic slightly. Tolerance covers.

Merge num_warps: BLOCK_M=64, BLOCK_DV=128 → 8192 fp32 = 32KB; num_warps=4 → 256 lanes(wave64) → 128B/thread ok. Use 4.

Grid merge: (batch_size*num_m_tiles, head_num).

Launcher fast path conditions: let's require
- Lq == Lv? not necessary. 
- `max_len_extend > 0`, batch_size >= 1.
- head_num % kv_group_num == 0 (given).
- Choose BLOCK_M_T = max(1, 64 // kv_group_num) if kv_group_num <= 64 else fallback... if kv_group_num > 64 → BLOCK_M_T=1 → rows 64, fine actually. But Q head stride indexing with offs_m//GROUP fine.
- Also require kv_group_num such that BLOCK_M = GROUP*BLOCK_M_T ≤ 64 → rows = 64 when GROUP ≤ 64 and 64%GROUP==0? Use BLOCK_M_T = max(1, 64 // kv_group_num) and rows = GROUP*BLOCK_M_T which is ≤64. Good.

Also fallback to original kernel when: kv_indices dtype? no. Let's also require that q/k/v/o are contiguous-ish? strides passed anyway.

Additional: require num_splits reasonable and that kernel compiled. Also we should keep original path when batch... no.

One more: Lq could be huge (e.g., 4096) → BLOCK_DMODEL=4096, rows 64 → q tile 64×4096 too big; baseline has same issue. Fallback if BLOCK_DMODEL > 256 or BLOCK_DV > 256.

num_splits heuristic: base = batch_size * num_m_tiles * head_num; num_splits = max(1, min(  (2*96 + base -1)//base , 32 ))? For base=8 → 24; base=16 → 12; base=64 → 4 (rounding 192/64=3). Use ceil(192/base) capped [1,32]. But if prefix is tiny (e.g., prefix=8, num_splits=24) → split_span = ceil to BLOCK_N → each split 64, most empty; wasted but small.

Hmm, if history empty (prefix 0) and Lq=16 → base=8, splits=24, all splits empty except last → wasteful launches but tiny work. Fine.

Let's cap num_splits by prefix length unknown... acceptable.

Now also num_warps: use 4, num_stages=1 (safe on LDS). Maybe num_stages=2 for the split kernel with BLOCK_N=64 rows=64: LDS = q16 + 2*(16+16)=80KB > 64KB. So keep num_stages=1. Hmm, prefetch would help a lot. Could use BLOCK_N=32 with stages=2: q16 + 2*(8+8)=48KB ok. But that changes compute efficiency. Keep stages=1 first, test; then try.

Actually many splits (128-256 CTAs) gives good latency hiding already via parallelism. Good.

Let me write the launcher diff.

```python
    BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )

    use_split = (
        max_len_extend > 0
        and BLOCK_DMODEL <= 256
        and BLOCK_DV <= 256
        and kv_group_num <= 64
    )
    if use_split:
        BLOCK_M_T = max(1, 64 // kv_group_num)
        ROWS = BLOCK_M_T * kv_group_num
        num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M_T)
        base_ctas = batch_size * num_m_tiles * head_num
        num_splits = max(1, min(32, -(-192 // base_ctas)))
        total_rows = batch_size * num_m_tiles * ROWS
        acc_buf = torch.empty((total_rows, Lv), dtype=torch.float32, device=q_extend.device)
        ms_buf = torch.empty((total_rows, 2), dtype=torch.float32, device=q_extend.device)
        _fwd_kernel_split[(num_splits, batch_size * num_m_tiles, head_num)](...)
        _merge_kernel[(batch_size * num_m_tiles, head_num)](...)
        return
```
Wait — must the launch code be inside extend_attention_fwd? yes.

Also note grid axis order: (splits, tiles, heads) — heads on z (max 65535, fine), tiles on y (65535 limit; batch*tiles could exceed for big batches but fallback? keep, unlikely).

Hmm careful: `torch.empty` allowed.

Let me finalize the code text carefully, keeping SEARCH blocks exact.

SEARCH block 1 (insert kernels): I'll anchor on:

```
def extend_attention_fwd(
    q_extend,
    k_extend,
```
and prepend new kernels.

SEARCH block 2: the launcher part from `BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (` through the end of file? That's long. Better: anchor minimal unique lines.

Replace:
```
    compact_q_tiles = _compact_extend_q_tiles_per_head(
```
with the split-path block + then that line... but I need to return before original path. So insert the split path (which ends with `return`) right before `compact_q_tiles = ...`. That works: SEARCH the line `    compact_q_tiles = _compact_extend_q_tiles_per_head(` (unique) and prepend.

But careful: BLOCK_DMODEL etc. computed above — yes it's above that line. Good.

Now write the kernels fully. Let me be careful with types: lo/hi are int32 scalars from tl ops; `range(lo, hi, BLOCK_N)` works with triton.

Also `tl.multiple_of(lo, BLOCK_N)`? lo is multiple; skip to avoid errors.

Potential issue: `hi = tl.minimum(cur_seq_len_prefix, lo + split_span)` — cur_seq_len_prefix is int32 loaded; fine.

In baseline stage1 the loop is over prefix with kv_indices gather. Keep.

Also need `offs_kv_loc.to(tl.int64)`.

Let me write it out.

For the causal part in split kernel, baseline stage2 does `qk = tl.dot(q, k, out_dtype=tl.float32)` then `qk *= sm_scale`. Keep.

Now writing final answer with two SEARCH/REPLACE blocks and 2 sentences. Keep it compact to avoid truncation — the code is long though. Let me minimize comments.

One concern: register pressure with rows=64, D=128: acc 64×128 fp32 = 32KB per CTA, same as baseline. Good.

Write now.

Also merge kernel needs qo_indptr only. And O dtype cast.

Double-check merge row indexing matches kernel A: row = pid_tile*BLOCK_M + offs_m, and total_rows = batch*num_m_tiles*ROWS where ROWS=BLOCK_M. ✓.

Edge: Lv might be 0? no.

Edge: head_num for merge grid uses query heads ✓.

Edge: what if kv_group_num*BLOCK_M_T > 64 because GROUP>64? We fallback when kv_group_num>64.

Let me write.