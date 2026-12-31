We need to produce a working change. The complexity of previous attempts led to failures. Let's think about a simpler, safe approach that gives real speedup.

Current kernel: grid = (batch_size=1, head_num=32, cdiv(max_len_extend, 64)). For 16 new tokens → 32 CTAs. For 256 → 128 CTAs. Work per CTA: scan 32768 prefix tokens. That's heavy: 32768*128*2 bytes *2 (K+V) = 16.8 MB per KV head... wait per CTA reads 32768 KV tokens × 128 dim × 2 bytes = 8.4 MB for K, plus 8.4 MB for V = 16.8MB. With 32 heads grouped into 8 kv heads, 4 query heads share the same KV. Currently each of the 4 query heads re-reads the same KV → 4x redundancy. Total unique KV = 32768 × 8 heads × 128 × 2 × 2 = 134 MB. At 794 GB/s that's 169 µs minimum. Redundant reads: 4× = 67 GB... no, 134MB × 4 = 537 MB → 676 µs.

Also with only 32 CTAs on 96 CUs, we're massively underutilizing. Each CTA does 32768/BLOCK_N iterations. Big issue.

Best fix: split the prefix across CTAs (flash-decoding) so we get parallelism, and pack the 4 query heads sharing a KV head into the M dimension to reduce KV traffic 4x.

But previous attempts at that failed at correctness/compile. Let me think about the simplest reliable approach.

Alternative simple big win: keep grid over (batch, head, m-tile) but pack heads: grid = (batch_size, kv_head_num, m_tiles) and M dimension = ROWS = kv_group_num * BLOCK_M. Hmm, that complicates the causal part because different heads in the group have the same causal mask (same query positions), so it's fine! Since q rows for head h and head h' at the same query position have the same causal mask. So packing M = kv_group_num * BLOCK_M where row index r → head_in_group = r // BLOCK_M, query offset = r % BLOCK_M. All rows share the same mask_m/mask_causal. That works and reduces KV traffic by 4x. Grid becomes 1*8*1 = 8 CTAs for 16 tokens. Worse parallelism! Need splits.

So combine both: M packing (4x less KV traffic) + prefix split (parallelism). With 8 kv heads × S splits. Target ~96-192 CTAs → S = 16 or 24.

Given the fragility, maybe I should do this incrementally. But we only have this one reply per round. Hmm, the instruction says only submit changes now. Let's aim for a correct, moderate approach.

Let me reconsider: what gives most gain with least risk?

Option A: Only reduce redundant KV reads by packing heads into M, keeping one CTA per (kv_head, m_tile). CTAs = 8 for 16 tokens. That's terrible occupancy — 8 CTAs on 96 CUs. Each CTA scans 32768 KV. Time = 134MB/794GB/s but only 8 CUs can pull... Actually a single CTA can't saturate memory bandwidth. Bad.

Option B: Split prefix into S chunks. Each CTA handles (kv_head, split) with M = BLOCK_M query rows (or packed heads). Partial results written to scratch; merge kernel.

Grid = batch * kv_head_num * S. For 16 tokens: 8 * S. Want ~96-192 → S=12..24. Each CTA scans 32768/S ≈ 1365..2730 tokens with M=16 rows (BLOCK_M=16, kv_group packed=4 → M=64). Hmm M=64 with BLOCK_N=64: dot 64x128x64. Fine.

Actually let's be careful: with M = kv_group_num*BLOCK_M = 4*16 = 64, KV traffic per CTA = 32768/S * 128 * 2 * 2. Total across grid = 8 kv heads * S * (32768/S)*128*2*2 = 8*32768*512 = 134MB. Good, that's the minimum, independent of S. So S just controls parallelism.

Time ideal = 134MB / 794GB/s = 169 µs. Currently: 537MB/794 = 676 µs but also limited by 32 CTAs... probably it's bandwidth-limited per CTA. Actual current time unknown. Let's estimate: with 32 CTAs each reading 16.8MB = 537MB total, at whatever rate. If we get to 134MB and full occupancy → ~4x speedup. Plus merge kernel overhead (writing partials: S * 8 * 16 rows... small).

But also the causal/extend part: each split CTA must also handle the "new tokens before it" part. Standard flash-decoding approach: the last split handles the causal triangular part. Simpler: have splits handle prefix only, and separately handle the extend causal part... but then we'd need combine of extend partial with prefix partials.

Alternative cleaner design: treat the whole KV as concatenation conceptually? The extend part is separate memory. Hmm.

Simpler: keep the causal (stage 2) work in split s=0? No — causal work is small (up to 256 tokens). Actually let's do: each split s handles a chunk of the prefix, AND split 0 also handles the full causal part (all ≤256 new tokens, that's 4 iterations of BLOCK_N=64 for 256 tokens... per CTA). Wait but the causal part must be computed with the same M rows. Yes, split 0 additionally loops over the extend region 0..cur_block_m_end. That adds a bit of imbalance but it's tiny compared to 32768/S chunks. Good — no extra kernel, no extra memory.

Hmm but with BLOCK_M=16 and 256 new tokens, there are 16 m-tiles → grid dim for m tiles = 16, times kv_head 8 times S splits. That's too many? 16*8*S. With S=8 → 1024 CTAs. Each CTA scans 32768/8=4096 prefix tokens, and total KV traffic = 16 m-tiles × 8 kv heads × 4096 × 512 bytes = 268MB. Hmm that's the redundancy from m-tiles: unavoidable, each m-tile re-reads prefix. Wait no! With M packed = kv_group*BLOCK_M, m-tiles: for 256 new tokens and BLOCK_M=16, we need 16 m-tiles, each covering 16 query positions × 4 heads = 64 rows. Each m-tile reads the entire prefix → 16× redundancy on KV. That's bad!

So for 256 new tokens, we want BLOCK_M larger to reduce number of m-tiles. With BLOCK_M=64: 4 m-tiles → 4× KV redundancy. Hmm. But original with BLOCK_M=64 and head_num grid: 4 m-tiles × 32 heads = 128 CTAs, KV traffic = 4 m-tiles × 32 heads × 32768 × 512 = 2.1 GB. Yeah.

So the packing gives 4x and m-tile count is the same as original. Total traffic with packing = 4 × 8 × 32768 × 512 = 537 MB for the 256 case. Hmm, same as the 16-token case currently.

Hmm wait. Let me recompute more carefully. Unique KV bytes per kv head = 32768 tokens × 128 dim × 2 B × 2 (K,V) = 16.78 MB. Times 8 kv heads = 134 MB.

Case 256 new tokens, BLOCK_M=64 → 4 m-tiles. Packing heads into M: each m-tile covers 64 query rows × 4 heads = 256 rows. M=256 is too big for registers (256×128 fp32 acc = way too much).

Alternative: don't pack heads; instead let the M dim be queries and BLOCK_M=64, grid = 4 m-tiles × 8 kv heads... but then heads not packed means only 1 of 4 query heads computed. No.

OK so key tension: acc is [M, BLOCK_DV] fp32 = M×128 floats. With 4 warps (256 threads... actually RDNA wavefront 64, num_warps=4 → 256 lanes?), register budget: 256 KB VGPR per CU? RDNA3 has 512 VGPRs per lane × 64 lanes... per SIMD 64 lanes × 512 × 4B = 128 KB. Per WGP 2 CUs = 256KB. Per CTA on one CU: 128KB. So M×128×4 bytes ≤ ~64KB for acc (leaving room). M=128 → 64KB. Hmm, M=128 with 8 warps (512 lanes) → 128 regs/lane just for acc. That's ok-ish.

Original: BLOCK_M=64, D=128 → acc 64×128×4 = 32KB. Plus q tile 64×128×2=16KB. num_warps=4 = 256 lanes → acc uses 32 regs/lane... wait 64×128 floats / 256 lanes = 32 floats/lane = 32 regs. Fine. Actually that's small. We could go bigger.

Hmm, with num_warps=4 and BLOCK_M=64, each lane handles 32 acc values. Registers are plentiful. Let's consider M=128 (packing 4 heads × 32 queries, or 2 heads × 64). 

Let me think about the total-work-optimal tiling for case 256:
- Need to cover 256 queries × 32 heads.
- KV traffic = (number of distinct M-groups) × per-group prefix scan.
- Each program's M rows = combination of (query positions × heads). All rows in a program must share the same kv_head (else different K). Rows can span multiple query positions and heads within a group.
- Total KV traffic = (#programs whose kv_head=h, summed) × 16.78MB... no: KV traffic = sum over programs of (prefix tokens scanned) × 512 B. Program scanning full prefix costs 16.78MB.

Number of programs per kv head = (256×4 rows) / M. With M=64: 16 programs/kv head → 16×134/8 = 268 MB. With M=128: 8 programs → 134 MB. With M=256: 4 → 67MB (below unique minimum? no, unique minimum is 134MB total = 16.78MB per kv head; 4 programs/kv head × 16.78 = 67MB < 134MB?? That's wrong.)

Let me redo: 8 kv heads × 16.78 MB = 134 MB total unique. Per kv head: 32768 × 128 × 2 × 2 = 16.78 MB. Right. Number of programs per kv head = (256 queries × 4 heads)/M. For M=128 → 8 programs, each scanning 16.78MB → 134MB per kv head → 1073 MB total. Hmm I conflated.

OK so: total KV traffic = 8 × (programs per kv head) × 16.78 MB.
- M=64: 16 programs/head → 8×16×16.78 = 2147 MB → 2.7 ms. 
- M=128: 8 → 1073 MB → 1.35ms.
- M=256: 4 → 537 MB → 0.68ms.

Original: BLOCK_M=64, grid (1, 32 heads, 4 m-tiles) = 128 programs, each scanning 32768×128×2×2 = 16.78MB → 2147 MB → 2.7ms. So original for case 256 is ~2.7ms bandwidth bound (if it achieves peak). Hmm, that seems slow but plausible.

For case 16 new tokens: original grid (1,32,1) = 32 programs × 16.78MB = 537 MB → 0.68ms. But only 32 CTAs on 96 CUs → each CTA can't achieve full bandwidth. Likely much worse, maybe 3-4x off peak → ~2ms+.

For case 64: grid (1,32,1)=32 programs, 537MB → 0.68ms ideal.

So the biggest win is case 16 (and 64) where parallelism is low. And reducing traffic via head packing helps all.

Best combined: pack heads into M AND split prefix. With prefix splitting, KV traffic doesn't increase (splits partition prefix), but parallelism increases. So:
- Case 16: M = 4 heads × 16 queries = 64. Programs = 8 kv heads × S splits. Traffic = 134 MB regardless of S. → 169 µs ideal, 4x better than 0.68ms, and huge gain if original was parallelism-limited.
- Case 64: BLOCK_M=64 → M = 4×64=256 too big. Use BLOCK_M=16, 4 m-tiles, M=64: traffic = 4×134 = 537MB. Or BLOCK_M=64 with M=... hmm we want M large to reduce traffic. With 64 queries × 4 heads = 256 rows total, M=128 → 2 programs per kv head → 268MB. But M=128 requires 128 queries×4 heads... no: M=128 rows = 32 queries × 4 heads, giving 2 m-tiles for 64 queries → traffic 268MB. M=128 acc = 64KB. Feasible with num_warps=8? 128×128/512 lanes = 32 regs. OK.

Hmm, but this is getting complicated. Let me simplify: use M = 128 always, where rows = kv_group_num(4) × BLOCK_M_Q, with BLOCK_M_Q = 32. So M = 128 rows = 32 query positions × 4 heads.

- Case 16: 1 m-tile, M=128 but only 64 rows valid (16 queries × 4 heads). Waste 50%. Traffic = 134MB. Programs = 8 × S.
- Case 64: 2 m-tiles. Traffic = 268 MB → 338µs.
- Case 256: 8 m-tiles → 1073 MB → 1.35 ms.

Compare with original: 537MB, 537MB, 2147MB. So we get 4x less traffic in all cases. Plus better parallelism. That's a solid 2-4x.

Can we do better on 256? Use M=256 with num_warps=8: acc 256×128 fp32 = 128KB, /512 lanes = 64 regs/lane for acc alone. Plus q 256×128 bf16 = 64KB = 32 regs. Plus K tile. Might spill. Risky.

Alternatively for 256: BLOCK_M_Q=64, M=256... Let's not.

Actually, another thought: we could reduce traffic below the m-tile redundancy using a different strategy, but let's not over-engineer.

Hmm, but wait — is the kernel actually bandwidth bound? 2147MB at 794GB/s = 2.7ms. The reported metric is speedup vs original. If original achieves only e.g. 300GB/s effective due to 32 CTAs, then case 16 original ≈ 1.8ms.

Let's also consider: is K loading coalesced? The K load is `[D, N]` with offs_d[:, None] and offs_kv_loc[None, :] — i.e., contiguous in d along... no: the array index varies with offs_d as the row (stride 1 in memory since K is [slots, heads, dim], d is contiguous). In the expression offs_buf_k = offs_kv_loc[None,:]*stride_kbs + head*stride_kh + offs_d[:,None], the resulting tensor is [D, N]; the fastest-varying index in memory is d which is the *first* (row) index. So consecutive lanes... Triton will figure out layout. Reading a [128, 64] tile where memory-contiguous dim is dim0: each column of 128 contiguous elements (256 bytes) from a slot. That's fine — 256-byte contiguous chunks. Coalescing OK-ish. The previous round 1 tried transposing K load and got slower (0.81x). Interesting — so keep K load as is.

Actually round 1 result 0.81x means it was slower. So the [D,N] load is already fine.

Now, the big design decision. Given 8 rounds of failures with flash-decoding, maybe I should do something more conservative but still effective. But without prefix splitting, case 16 has only 8 programs (8 kv heads) → terrible. Unless... we split along M? For case 16 we have only 16 queries.

Hmm, alternatively: keep grid over heads (32 CTAs, no packing, no split) — same as original for case 16. No gain.

We need splitting for parallelism. Let's think about whether we can avoid the scratch memory + merge kernel complexity... No, flash-decoding needs it.

Alternative to reduce risk: implement split-prefix with the *existing* kernel structure by adding a third grid dimension and a merge kernel. Let me write it carefully.

Design:

Kernel 1 `_fwd_split_kernel`: computes partial results for a chunk of the prefix (and for split==0 also the causal extend part).
Outputs to scratch:
- `mid`: [num_programs_total? ] Let's index by (m_tile_global, kv_head, split). Use a flat layout.

Let me define:
- ROWS: M dimension size = tl.constexpr, e.g. 128.
- BLOCK_M: query positions per tile = ROWS // kv_group_num... but kv_group_num is runtime. Hmm, we need it as constexpr for arange. Let's make ROW_Q = 32 constexpr and ROWS = ROW_Q * KV_GROUP constexpr where KV_GROUP is passed as constexpr (we only take this path when kv_group_num is known-good, e.g. power of 2? Actually we can pass kv_group_num as a constexpr int, Triton will specialize. That's fine — it's a Python int constant at compile time. But it causes recompilation per distinct value, which is fine.)

Hmm, but rule says no autotune/heuristics; passing constexpr from launch code is allowed.

Simpler: make the row mapping: row r → q_local = r % ROW_Q, head_in_group = r // ROW_Q. Wait better to have q_local major? Doesn't matter. Let's use: r → (head_in_group = r // ROW_Q, q = r % ROW_Q). Then offs_m for causal mask = (m_tile*ROW_Q + q).

Masking: mask_m = (m_tile*ROW_Q + offs_m_q) < cur_seq_len_extend, applied on all rows of the group.

Grid: (num_m_tiles * num_splits? , kv_head_num) or 3D. Let's do grid = (kv_head_num, num_m_tiles, num_splits) → program_id(0)=kv_head, (1)=m_tile, (2)=split. But m_tiles depends on max_len_extend which we have on host. Good, host computes.

Hmm, but for the compact case (batch>1 with varying lengths) we might have wasted tiles. Let's only take the new path when batch_size == 1? The benchmark is batch_size=1. Other shapes must still be correct but can fall back to the original kernel (1.00x, no penalty). That's a big simplification! Rule 4: "不想管的形状可以交给原来的内核，那种形状算 1.00 倍，不扣分."

So: use the fast path only when batch_size == 1 and other conditions; otherwise use original kernel. 

But careful: 90 correctness test cases include many shapes; those not on the fast path use original kernel = correct. Only the fast path shapes must be verified. That reduces risk a lot. But the test cases "3 种头数、15 种边角形状" — presumably including batch=1 cases with various lengths. We should make the fast path condition broad enough to be used but safe.

Let me set the fast path condition:
- custom_mask None, is_causal (already checked)
- Lq == Lv (head dim same) — actually BLOCK_DMODEL == BLOCK_DV. Let's require Lq == Lv == 128? Better: Lq == Lv and both powers of two? Just require Lq == Lv and Lq in {16,32,64,128,256}? Let's require Lq == Lv and Lq is power of 2 and <= 256. Actually simpler: Lq == Lv and triton.next_power_of_2(Lq) == Lq and Lq <= 256.
- k_scale == v_scale? No, scales are separate; we handle both. In split kernel, stage1 uses k_scale and v_scale; final merge: acc has v_scale factor, qk has k_scale. That's fine, keep as is. Actually careful: deno computed with qk including k_scale; acc scaled by v_scale. Merging: partial m (e_max) and deno, acc. Standard merge works regardless of scales since it's just max/sum rescaling. Yes.
- prefix length > 0? If prefix empty, the split kernel just does causal. Could handle but let's require prefix>0 for split path? Actually if prefix is 0 we can still run the split kernel with split 0 doing everything and others returning empty partials (deno=0, m=-1e30). Then merge handles. But simpler: if prefix == 0, use original kernel. Fine.
- max_len_extend small? Let's just handle generally.

Now num_splits: choose so total programs ≈ target. total_programs = kv_head_num * num_m_tiles * num_splits. Want ≥ ~96*2 = 192? Or at least 96. Let's compute:
- num_m_tiles = cdiv(max_len_extend, ROW_Q) with ROW_Q=32.
- base = kv_head_num * num_m_tiles.
- num_splits = clamp(ceil(TARGET / base), 1, max_splits) where max_splits limited by prefix length: each split should have ≥ BLOCK_N tokens, e.g. max_splits = cdiv(prefix_len, 256)? Let's set split chunk size: prefix_len / num_splits should be a multiple of BLOCK_N=64 and ≥ 64.

Let's target num_splits such that base*num_splits >= 192, and cap num_splits at, say, 64, and also cap so chunk ≥ 512 tokens.

Case 16: ROW_Q=32 → num_m_tiles=1, kv_head=8, base=8. Want 192 → splits=24. chunk = 32768/24 = 1365 → not multiple of 64. We'll compute boundaries on device: split s covers [s*chunk, min((s+1)*chunk, prefix_len)) where chunk = cdiv(prefix_len, num_splits) rounded up to multiple of BLOCK_N. Fine.

Hmm, but with splits=24, each program does 1365/64 = 21 iterations. Fine.

Case 64: num_m_tiles = 2, base=16, splits=12 → 192. chunk=2731.
Case 256: num_m_tiles=8, base=64, splits=3 → 192. chunk=10923.

Traffic: case 256: 64 programs... wait no. Traffic = num_m_tiles × kv_head × prefix_bytes = 8 × 8 × 16.78MB = 1073MB. Hmm, with splits it's the same total since splits partition.

Hmm, for case 256 maybe we want larger ROW_Q to reduce traffic. Let's consider ROW_Q as a tunable: ROW_Q = 32 → M = 4*32 = 128. For case 256, 8 m-tiles. If ROW_Q=64 → M=256, 4 m-tiles, 537MB but big register pressure.

Alternatively for case 256, don't split at all (base=64 programs is decent, close to 96). Traffic 1073MB → 1.35ms. Original: 2147MB → 2.7ms. So 2x. Good enough.

Let's now think: is there a smarter reduction? What if we don't split the prefix but split... no.

Actually here's a thought: for case 16, ideal traffic is 134MB = 169µs. Original probably ~1-2ms. So maybe 6-10x on that case. Great.

Let me now decide ROW_Q. With kv_group_num=4 and ROW_Q=32 → M=128, acc = 128×128 fp32 = 64KB. num_warps=4 (256 lanes) → 64 regs/lane for acc. Plus q (128×128 bf16 = 32KB → 32 regs), plus p... p is [128, BLOCK_N] fp32 = 128×64×4=32KB → 32 regs. Total ~128+ regs/lane. RDNA3 has 256 VGPRs max per lane? Actually gfx1100: 512 architectural VGPRs? No — GCN/RDNA has 256 VGPRs per lane (some 256). RDNA3 supports up to 512? Let me be safe: use num_warps=8 (512 lanes) for M=128: acc = 32 regs, q=16, p=16. Comfortable.

But num_warps=8 with only 8*24=192 CTAs... each CTA on its own CU. 192 CTAs / 96 CUs = 2 per CU. With 8 warps each, that's 16 warps per CU (RDNA3 CU supports 32 wavefronts? WGP has 2 CUs each with 2 SIMDs ×... ). Occupancy fine.

Hmm, but shared memory: with num_stages=2, K tile [128, 64] bf16 = 16KB, V tile [64,128] = 16KB, ×2 stages = 64KB, plus q maybe in registers. Limit 65536. Tight. Let's use num_stages=1 or 2 and check. Original used num_stages=1. Since each program now only does ~21 iterations, latency hiding matters less; but pipelining helps. Let's try num_stages=2 and see if LDS overflows; the user said 体检 will tell. Risky. Let's keep num_stages=1 initially? Hmm, that loses perf.

Actually let's reconsider: Triton on RDNA uses LDS for the dot operands staging. With BLOCK_N=64, K tile 128×64 bf16 = 16KB, V 64×128 = 16KB. num_stages=2 → 64KB. Exactly at the limit. Might overflow. Use num_stages=1 to be safe? Or reduce BLOCK_N to 32 → tiles 8KB each → stages=2 = 32KB. Hmm, smaller BLOCK_N means more loop iterations and less efficient dot.

Let me just use num_stages=1 for safety in this first attempt, then tune. Actually we have limited rounds... Let me think about what matters most: getting a correct fast version. I'll go num_stages=2 but... risk of failing 体检 (LDS overflow) → wasted round. Choose num_stages=1? The original works with num_stages=1. Since we now have plenty of parallelism, software pipelining is less critical. I'll use num_stages=1.

Hmm, actually wait. Let me reconsider the whole thing once more for simplicity. 

Alternative much simpler approach that avoids scratch memory entirely: since we can't change the output semantics, we must combine. No way around a second kernel.

OK. Let me now write the code carefully.

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    M_Out, O_Extend,
    Lq: tl.constexpr, Lv: tl.constexpr,
    ROW_Q: tl.constexpr, ROWS: tl.constexpr,
    KV_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
):
    cur_kv_head = tl.program_id(0)
    cur_m_tile = tl.program_id(1)
    split = tl.program_id(2)
    num_splits = tl.num_programs(2)

    cur_seq = 0
    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    cur_block_m_start = cur_m_tile * ROW_Q
    if cur_block_m_start >= cur_seq_len_extend:
        return   # hmm, must still not write; merge kernel must handle missing partials
```

Problem: if a program returns without writing partials, merge kernel must know. Better: merge kernel loops over num_splits and checks a validity flag, or we always write partials (with deno=0 for empty). Simplest: always write, using masked store, and for programs that return early write deno=0, m=-inf. But early `return` skips writes. Instead of `return`, use a flag.

Cleaner: make merge kernel compute valid = (deno != 0) ... but a legitimately empty split has deno 0 and m = -inf, which merge handles by skipping. And uninitialized memory would be garbage. So we need all splits to write. Let's avoid early return: replace `if cur_block_m_start >= cur_seq_len_extend: return` with masking. Since grid m_tiles = cdiv(max_len_extend, ROW_Q) and for batch=1 max_len_extend == cur_seq_len_extend exactly (max_len_extend should equal the extend length for batch 1). So cur_block_m_start < cur_seq_len_extend always. Good, no early return needed. But to be safe, mask_m handles out-of-range rows (they contribute nothing and produce garbage output rows that we must not store). We store O only for valid rows. And partials for invalid rows: we do store them (garbage-ish but deno=0 → merge produces 0 and we don't store to O). Actually storing garbage partials is fine since merge won't write those rows to O. But NaN risk: if q=0 rows and all masked, qk = -inf → row_max_fixed = -1e20, p = exp(-inf - (-1e20))... qk is -inf, n_e_max=-1e20, qk - n_e_max = -inf → exp = 0. deno=0. acc=0. Then 0/0 → we guard with no_kv. OK fine. But we should avoid NaN in partials: acc/deno not computed in split kernel, we store raw acc, deno, m. m = -1e20 (finite), deno=0. Merge: max over splits, weight exp(m_i - M)... with m_i = -1e20 and M finite, exp(-1e20 - M) = 0. Fine. If all splits are -1e20 → M = -1e20, weights all 1, deno total 0 → guard.

Let's use -1e30 sentinel? exp(-1e30 - (-1e30)) = exp(0)=1. Hmm with all-empty it gives deno=0 → guarded. Use float("-inf")? exp(-inf - -inf) = nan. So finite sentinel is better. Use -3.0e38? That's near fp32 max; exp(x - M) where x=-3e38, M=-3e38 → 0-0=0 → exp=1, fine, but if another split has m=5, then exp(-3e38-5)=0. OK. Let's use -1e30 (safe, matches previous round's choice).

Hmm, careful: re_scale = tl.exp(e_max - n_e_max) with e_max initial -1e30? Original uses -inf and where(row_max==-inf, -1e20, ...). Let me initialize e_max = -1e30 and row_max_fixed = where(row_max == -inf, -1e30, row_max). Then re_scale = exp(-1e30 - n_e_max): if n_e_max = -1e30, exp(0)=1 → deno = deno*1 + 0 = 0. Fine. If n_e_max = 5, exp(-1e30) = 0 → acc*0. Good, no NaN.

Now merge kernel:

```python
@triton.jit
def _merge_split_kernel(
    AccBuf, DenoBuf, MBuf, O_Extend, qo_indptr,
    stride_obs, stride_oh,
    num_splits,
    ROW_Q: tl.constexpr, ROWS: tl.constexpr, KV_GROUP: tl.constexpr,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr,
    stride_acc_?, ...
):
```

Layout of scratch: I'll use a flat index. Let's define pid = ((kv_head * num_m_tiles) + m_tile) * num_splits + split. Scratch shapes: Acc [P, ROWS, BLOCK_DV] fp32, Deno [P, ROWS] fp32, Mbuf [P, ROWS] fp32 where P = kv_head*num_m_tiles*num_splits.

Actually we only need one m_tile per program (the merge is per row). So merge kernel grid = (num_m_tiles * ROW_Q, kv_head?) Hmm. Let's make merge kernel: grid = (num_m_tiles, kv_head_num), each program handles ROW_Q queries × KV_GROUP heads × BLOCK_DV outputs. Rows = ROWS. Same shape as split kernel's rows. It loads partials for all splits and combines, then writes O.

Merge program: rows r = head_in_group*ROW_Q + q_local. Output offset for row r: query index = m_tile*ROW_Q + q_local, head = kv_head*KV_GROUP + head_in_group. 
offs_o = (q_idx)[:,None]*stride_obs + (cur_kv_head*KV_GROUP + head_in_group)[None,:]*stride_oh + offs_dv[None,:]

That's a 2D broadcast: q_idx [ROWS], head [ROWS] → fine: (q_idx[:,None]*stride_obs + head[:,None]*stride_oh + offs_dv[None,:]).

Merge loads: for each split, acc [ROWS, BLOCK_DV] fp32, deno [ROWS], m [ROWS]. Loop over splits. 

M_total = max over splits of m. Then for each split: w = exp(m_s - M_total); deno_tot += deno_s * w; acc_tot += acc_s * w. Then out = acc_tot / deno_tot (guard deno==0 → 1).

Note: acc in the split kernel already includes v_scale. Fine.

Memory for scratch: P * ROWS * (BLOCK_DV+2) * 4 bytes. For case 16: P = 8*1*24=192, ROWS=128, BLOCK_DV=128 → 192*128*130*4 = 12.8 MB. Fine, allocated with torch.empty each call (allowed). Actually allocation overhead per call... torch caching allocator, ~fast. Hmm, but it's called per forward step. Acceptable.

Alternatively reduce: only store BLOCK_DV floats + 2. Yes that's what I have.

Wait, there's a subtlety: is v_scale applied? In original stage 1: `acc = acc * re_scale[:, None] + dot * v_scale`. And stage 2 no v_scale. In split kernel, split 0 does both stages. Other splits only prefix. The v_scale must be applied consistently — since we multiply acc by v_scale in prefix and add unscaled in causal within the same accumulator, that's the original semantics. Merging: all partials carry their own v_scale already applied. Correct.

But careful about correctness tolerance: the merge introduces an extra rescaling step. Should be fine.

Now, ROWS must be constexpr power of 2 for tl.arange. ROWS = ROW_Q * KV_GROUP. Choose ROW_Q=32, KV_GROUP from tensor shape (4) → ROWS=128. If KV_GROUP is not a power of 2 (e.g., 3? not possible since head_num divisible by kv_head_num... could be 1,2,3,4,...). ROW_Q*KV_GROUP is a power of 2 only if both are. We require KV_GROUP to be a power of 2 for this path (or just require ROW_Q*KV_GROUP is power of two). Let's require: kv_group_num is a power of 2 and kv_group_num <= 8. Then choose ROW_Q = max(1, 128 // kv_group_num) → for kv_group=4, ROW_Q=32; kv_group=1, ROW_Q=128; kv_group=2, ROW_Q=64; kv_group=8, ROW_Q=16.

Hmm, for kv_group=1 (MHA), ROW_Q=128 → case 16 new tokens: 1 m-tile, ROWS=128 with only 16 valid rows → 8x waste. Better: ROW_Q = min(chosen, next_pow2(max_len_extend)). Let's set ROW_Q adaptively: ROW_Q = next_pow2(ceil(max_len_extend / num_m_tiles_target))... Getting complex.

Let me simplify: target ROWS ≈ 128 and ROW_Q = next_pow2(max_len_extend) capped at 128//kv_group... Hmm.

Actually, let's parameterize: choose ROW_Q such that ROWS = ROW_Q * kv_group is between 64 and 128, and ROW_Q ≤ next_pow2(max_len_extend).

- max_len_extend=16, kv_group=4: next_pow2(16)=16 → ROW_Q=16, ROWS=64. m_tiles=1. base = 8. Traffic = 134MB. 
- max_len_extend=64, kv_group=4: ROW_Q=32 → ROWS=128, m_tiles=2. Or ROW_Q=64→ROWS=256 (too big). So ROW_Q=32, m_tiles=2, traffic 268MB.
- max_len_extend=256: ROW_Q=32, m_tiles=8, traffic 1073MB. Or ROW_Q=64/ROWS=256: 4 tiles, 537MB. Let's allow ROWS up to 256 when it reduces traffic? Register pressure risk. Let's keep ROWS ≤ 128 for safety.

Hmm for case 256, 1073MB → 1.35ms vs original 2147MB → 2.7ms: 2x. And case 16: 134MB. 

Actually hold on, is the original really achieving bandwidth? Let me reconsider — maybe the original is compute bound. FLOPs for case 256: 2 (QK) + 2 (PV) × 256 queries × 32 heads × 32768+ ~ ... ≈ 4 * 256*32*33000*128 = 1.37 TFLOP... wait: 4*128*32*33024*256 = 4*128*32*8.45M... let me compute: 256*32 = 8192 query-heads; each does 33024 keys × 128 dim × 2 (QK) × 2 flops = 33024*128*4 = 16.9 MFLOP; times 8192 = 138 GFLOP. Plus causal part. W7900 bf16 ~ 122 TFLOPS (with 2x FP16 = 122? W7900 is ~62 TFLOP FP16 dense?). Say 100 TFLOPS → 1.4 ms. Hmm! So compute and memory are comparable. Triton might reach 50% → 2.7ms. Interesting, both estimates ~2.7ms.

For case 16: FLOPs = 16*32*32768*128*4 = 8.6 GFLOP → 0.09ms at 100TFLOPS. Memory 537MB → 0.68ms. Memory bound. And with only 32 CTAs, likely much worse.

Hmm so for case 16, packing heads doesn't reduce FLOPs (same total work) but reduces memory traffic 4x... wait no. Packing heads into M: total FLOPs unchanged. Traffic: original 32 programs × 16.78MB = 537MB; packed 8 programs × 16.78MB = 134MB. Yes 4x less. Good.

And for case 256: traffic 2147→1073 (2x less with ROW_Q=32 vs original BLOCK_M=64? original: 4 m-tiles × 32 heads = 128 programs × 16.78 = 2147MB. Packed: 8 m-tiles × 8 kv_heads = 64 programs × 16.78 = 1073MB). Yes 2x.

Hmm, with ROW_Q=64, ROWS=256: 4 m-tiles × 8 = 32 programs × 16.78 = 537MB, 4x less. Tempting but registers.

Let me estimate registers for ROWS=256, BLOCK_DV=128, BLOCK_N=64, num_warps=8 (512 lanes):
- acc: 256×128 fp32 = 32768 floats / 512 = 64 regs
- q: 256×128 bf16 = 32768 halves /512 = 32 regs (as 16-bit packed: 16 regs)
- p: 256×64 fp32 = 16384/512 = 32 regs
- Total ~112 + addressing. Probably OK with 8 warps? RDNA3 max 256 VGPRs per lane... Actually gfx10+ has 256 VGPRs? Let me recall: RDNA2/3 support up to 256 VGPRs per thread? I believe the limit is 256 for GCN9+/RDNA... Hmm, actually there's "Arch VGPR = 108 on RDNA2 wave32"? No that's something else. Let's not risk. I'll use ROWS ≤ 128.

Alternatively use num_warps=4 with ROWS=128: acc 128×128/256 = 64 regs, q 32, p 32 → ~130+. Also risky. num_warps=8 is safer.

Hmm, but with num_warps=8 and BLOCK_N=64, the dot [128,128]x[128,64]: fine.

Let me pick: ROWS = 128 (i.e., ROW_Q = 128//kv_group), num_warps=8, num_stages=1. But for max_len_extend=16 with kv_group=4, ROW_Q=32 > 16: ROWS=128 with only 64 valid rows → half wasted compute (FLOPs doubled: 8.6→17 GFLOP, still tiny). And traffic still 134MB (1 program per kv head scans full prefix). Actually wasted rows don't cost memory. So it's fine! Simpler: fixed ROW_Q = 128 // kv_group... but if max_len_extend=16 we could use ROW_Q=16, ROWS=64, less register pressure, maybe more CTAs per CU. Minor. Let's adapt: ROW_Q = min(128 // kv_group, max(1, next_pow2(max_len_extend)))... but then ROWS = ROW_Q*kv_group and m_tiles = cdiv(max_len_extend, ROW_Q).

Hmm, but if ROW_Q < 128//kv_group we get smaller ROWS = fewer regs, better occupancy. For case 16: ROW_Q=16, ROWS=64. num_warps=4. m_tiles=1. Good.
For case 64: ROW_Q = min(32, 64) = 32, ROWS=128, m_tiles=2.
For case 256: ROW_Q=32, ROWS=128, m_tiles=8.

num_warps: choose 4 if ROWS<=64 else 8.

Now splits: num_splits = clamp(ceil(TARGET_CTAS / base), 1, ...) where base = kv_head * m_tiles, TARGET = 192.
- case16: base=8 → splits=24 → 192 CTAs.
- case64: base=16 → splits=12 → 192.
- case256: base=64 → splits=3 → 192.

Also cap splits so each split has at least, say, 8 BLOCK_N chunks (512 tokens): max_splits = max(1, prefix_len // 512). For 32768 → 64. Fine.

Also: split 0 additionally handles the causal extend part. Imbalance: split 0 does chunk + full causal (≤256 tokens = 4 iterations). Minor.

Wait, actually there's an issue: the causal part for m_tile covers keys 0..(m_tile+1)*ROW_Q. For m_tile=7 (case 256), that's 256 keys. Fine.

Now also need: what if num_splits == 1? Then we could skip the scratch entirely and write O directly. Let's add a constexpr WRITE_DIRECT to avoid the merge when splits==1. Optional optimization; adds complexity. Let's include it via a flag `DO_MERGE: tl.constexpr` — if false, store to O directly. Hmm, more code paths = more bug risk. But splits==1 happens for long max_len_extend with many m-tiles. Given base≥192 rarely... base = kv_head*m_tiles; for kv_head=8, m_tiles≥24 → max_len_extend ≥ 768. Possible in tests. Let's include the direct-write path; it's a small addition (same code, different store).

Actually simpler: always use scratch+merge, even when splits==1. Cost: extra kernel launch + memory traffic for partials (P*ROWS*130*4). For case 256: P=64*1*1=64 → 64*128*130*4 = 4.3MB write + read. Negligible vs 1073MB. And merge kernel: 64 programs. OK, always use merge. Simpler and safer.

Hmm but for correctness with 90 test cases: many will have small prefix. If prefix_len is 0 → fall back to original kernel. Good.

Now let's also double check: `tl.num_programs(2)` for num_splits — available in Triton. Yes.

Let me now handle the kv_indices dtype: convert to int64 as original.

Now write the code.

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    Acc, Deno, Mx,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    stride_pbs, stride_phs,   # scratch strides: Acc [P, ROWS, BLOCK_DV] etc.
    Lq: tl.constexpr, Lv: tl.constexpr,
    ROW_Q: tl.constexpr, ROWS: tl.constexpr, KV_GROUP: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
):
```

Let me just pass Acc, Deno, Mx as separate tensors with contiguous layout and compute indices manually:
- Acc: P * ROWS * BLOCK_DV, offset = ((pid * ROWS) + rows) * BLOCK_DV + d
- Deno/Mx: pid * ROWS + rows
where pid = (cur_kv_head * num_m_tiles + cur_m_tile) * num_splits + split. num_m_tiles = tl.num_programs(1).

Good, no extra strides needed.

Body:

```
    cur_kv_head = tl.program_id(0)
    cur_m_tile = tl.program_id(1)
    split = tl.program_id(2)
    num_splits = tl.num_programs(2)
    num_m_tiles = tl.num_programs(1)

    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr + 1) - q_start
    kv_start = tl.load(kv_indptr)
    seq_len_prefix = tl.load(kv_indptr + 1) - kv_start

    pid = (cur_kv_head * num_m_tiles + cur_m_tile) * num_splits + split

    offs_r = tl.arange(0, ROWS)
    offs_hg = offs_r // ROW_Q      # head within group
    offs_q = offs_r % ROW_Q        # query position within tile
    q_idx = cur_m_tile * ROW_Q + offs_q
    mask_q = q_idx < seq_len_extend
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    cur_head = cur_kv_head * KV_GROUP + offs_hg
    offs_qptr = ((q_start + q_idx) * stride_qbs)[:, None] + (cur_head * stride_qh)[None, :] ... 
```
Hmm shapes: q_idx is [ROWS], cur_head is [ROWS], offs_d is [D]. offs_q = q_idx[:,None]*stride_qbs + cur_head[:,None]*stride_qh + offs_d[None,:] → [ROWS, D]. Good.

```
    q = tl.load(Q_Extend + offs_q, mask=mask_q[:, None] & mask_d[None, :], other=0.0)
```

Then prefix loop over the split's range:
```
    chunk = (seq_len_prefix + num_splits - 1) // num_splits
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, seq_len_prefix)
```
If lo >= hi, skip loop; write deno=0, mx=-1e30, acc=0.

Loop:
```
    acc = tl.zeros([ROWS, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([ROWS], dtype=tl.float32)
    e_max = tl.zeros([ROWS], dtype=tl.float32) - 1e30
    offs_n = tl.arange(0, BLOCK_N)
    for start_n in range(lo, hi, BLOCK_N):
        mask_n = (start_n + offs_n) < hi
        ...
```
Note: since hi ≤ seq_len_prefix and chunk multiple of BLOCK_N, mask_n only matters for the last chunk. `start_n` type: lo is int64? tl.load returns int32 (kv_indptr is int32 probably). chunk computed from int32s. Let's cast: lo = (split * chunk).to(tl.int64)? Keep int32 to avoid the earlier type-conflict bug — the issue before was reusing variable name with different types. Use distinct names.

Actually careful: `range(lo, hi, BLOCK_N)` with lo/hi as tensors (scalars). Triton supports range with scalar tensor bounds. Yes.

Let me use int32 throughout: `lo = split * chunk`, `hi = tl.minimum(lo + chunk, seq_len_prefix)`. split is program_id → int32. Fine.

Hmm, `for start_n in range(lo, hi, BLOCK_N)` where lo is a runtime scalar — Triton allows.

K load:
```
        offs_kv_loc = tl.load(kv_indices + kv_start + start_n + offs_n, mask=mask_n, other=0).to(tl.int64)
        offs_buf_k = offs_kv_loc[None, :] * stride_buf_kbs + cur_kv_head * stride_buf_kh + offs_d[:, None]
        k = tl.load(K_Buffer + offs_buf_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)
        qk = tl.dot(q.to(k.dtype), k)
        qk *= sm_scale * k_scale
        qk = tl.where(mask_q[:, None] & mask_n[None, :], qk, float("-inf"))
        row_max = tl.max(qk, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e30, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)
        offs_buf_v = offs_kv_loc[:, None] * stride_buf_vbs + cur_kv_head * stride_buf_vh + offs_dv[None, :]
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot * v_scale
        e_max = n_e_max
```

Careful: rows where mask_q is false: qk all -inf → row_max=-inf → fixed -1e30, p=exp(-inf - (-1e30)) = exp(-inf)=0. Good. But wait: `qk - n_e_max[:, None]` where qk=-inf and n_e_max=-1e30 → -inf. exp(-inf) = 0. Good, no NaN.

Hmm but for a row where mask_q is true but the split range is empty (lo>=hi), we skip the loop and store deno=0, e_max=-1e30, acc=0. Merge handles.

Then causal part, only for split == 0:
```
    if split == 0:
        cur_block_m_end = tl.minimum(seq_len_extend, (cur_m_tile + 1) * ROW_Q)
        for start_c in range(0, cur_block_m_end, BLOCK_N):
            ...
```
Here the causal loop needs the same online softmax state, and must come after or before prefix? Order matters for numerical equivalence but both are fine mathematically. Let's do causal first? Actually the original does prefix then causal. Keep same order (prefix then causal) — but if the split range is empty we still need the causal loop for split 0. Fine, sequential code handles it.

Wait, but there's an issue: `if split == 0:` with a loop inside, and `acc` defined outside — Triton handles conditional loops with accumulator updates? Variables modified inside an if-block need to be defined before; Triton supports this via SSA/phi. Yes, it works (if the condition is a scalar runtime value, Triton generates a branch and the variables become... hmm, actually Triton requires that variables assigned inside an if are also defined before, which they are). Should be OK.

Actually there's risk. Alternative: make the causal part a separate always-executed loop with `start_c` range that is empty when split != 0:
```
    if split == 0:
        end_c = tl.minimum(seq_len_extend, (cur_m_tile+1)*ROW_Q)
    else:
        end_c = 0
```
Triton: `end_c = tl.where(split == 0, ..., 0)` — split is scalar. Use arithmetic: `is_first = (split == 0).to(tl.int32)`, `end_c = is_first * tl.minimum(...)`. Then loop `for start_c in range(0, end_c, BLOCK_N)` — always a loop construct, empty when end_c=0. This avoids the if-with-loop. Cleaner. Let's do that.

Causal body similar but reading K_Extend/V_Extend, no scales.

Then store partials:
```
    offs_p = pid * ROWS + offs_r
    tl.store(Acc + offs_p[:, None] * BLOCK_DV + offs_dv[None, :], acc, mask=mask_q[:,None] & mask_dv[None,:])
```
Hmm — if we mask the store, invalid rows keep garbage in scratch, but merge won't read them into O (merge masks stores to O by mask_q). But merge reads garbage for those rows → could be NaN/Inf → but it only affects acc_tot for those rows, and we don't store them. However NaN in intermediate could... no, it's row-local. Fine. But safer: store unmasked (full tile) so no garbage. acc is finite always? acc could be 0*... it's finite. deno finite. e_max finite (-1e30 or real). Let's store unmasked to avoid uninitialized memory reads. Rule 5 says "不许用没写过的内存" — so unmasked store is better. Store full [ROWS, BLOCK_DV] and [ROWS].

Acc size: P*ROWS*BLOCK_DV floats. For case 16: P=192, ROWS=64, DV=128 → 1.57M floats = 6.3MB. OK.

Merge kernel:

```python
@triton.jit
def _merge_split_kernel(
    Acc, Deno, Mx, O_Extend, qo_indptr,
    stride_obs, stride_oh,
    ROW_Q: tl.constexpr, ROWS: tl.constexpr, KV_GROUP: tl.constexpr,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr,
):
    cur_kv_head = tl.program_id(0)
    cur_m_tile = tl.program_id(1)
    num_splits = tl.num_programs(2)
    num_m_tiles = tl.num_programs(1)
    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr + 1) - q_start

    offs_r = tl.arange(0, ROWS)
    offs_hg = offs_r // ROW_Q
    q_idx = cur_m_tile * ROW_Q + offs_r % ROW_Q
    mask_q = q_idx < seq_len_extend
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv

    base = cur_kv_head * num_m_tiles + cur_m_tile
    idx = (base * num_splits) * ROWS + offs_r   # split 0

    m_tot = tl.full([ROWS], -1e30, tl.float32)  # hmm, actually we need two passes or online
```
Online merge in one loop:
```
    m_run = tl.zeros([ROWS], tl.float32) - 1e30
    d_run = tl.zeros([ROWS], tl.float32)
    a_run = tl.zeros([ROWS, BLOCK_DV], tl.float32)
    for s in range(0, num_splits):
        base_idx = (base * num_splits + s) * ROWS
        ms = tl.load(Mx + base_idx + offs_r)
        ds = tl.load(Deno + base_idx + offs_r)
        new_m = tl.maximum(ms, m_run)
        w_s = tl.exp(ms - new_m)
        w_r = tl.exp(m_run - new_m)
        d_run = d_run * w_r + ds * w_s
        a_run = a_run * w_r[:, None] + tl.load(Acc + (base_idx + offs_r[:, None]) * BLOCK_DV + offs_dv[None, :]) * w_s[:, None]
        m_run = new_m
```
Initialize m_run = -1e30 so w_r = exp(-1e30 - new_m) = 0 first iteration. Good. But if ms = -1e30 too, new_m=-1e30, w_s=exp(0)=1, w_r=exp(0)=1 → d_run = 0*1 + 0*1 = 0. fine.

Then:
```
    no_kv = d_run == 0.0
    d_safe = tl.where(no_kv, 1.0, d_run)
    out = a_run / d_safe[:, None]
    cur_head = cur_kv_head * KV_GROUP + offs_r // ROW_Q
    offs_o = (q_start + q_idx)[:, None] * stride_obs + cur_head[:, None] * stride_oh + offs_dv[None, :]
    tl.store(O_Extend + offs_o, out, mask=mask_q[:, None] & mask_dv[:, None]... 
```
mask = mask_q[:,None] & mask_dv[None,:].

Note out for masked rows might be NaN but not stored. Fine.

Hmm: `out` might be inf/nan but store masked. OK.

Now the launch code. Conditions for fast path:
```
use_split = (
    batch_size == 1
    and kv_group_num >= 1
    and (kv_group_num & (kv_group_num - 1)) == 0
    and kv_group_num * ROW_Q_TARGET... 
    and Lq == Lv
    and Lq in (16,32,64,128,256)  # power of 2
    and Lv <= BLOCK_DV
    and seq_len_prefix > 0
)
```
We need seq_len_prefix on host: kv_indptr is a GPU tensor; we'd need .item() → sync. Hmm! That's a device sync. Is that allowed? It's slow (breaks async). The original code avoids syncs. But we need prefix length to decide splits... Actually no! We can decide num_splits without knowing prefix length: choose based on base and a heuristic; if prefix is short, splits produce empty ranges and merge handles it. The cost is wasted CTAs but correctness holds.

But we do need to know if prefix is 0 to decide... we could just not special-case it: if prefix is 0, all splits have empty ranges except... split 0 does causal. Then merge combines: split0 has real values, others -1e30. Correct! Great, so no sync needed at all.

But: `kv_indices` may be empty; loads masked. Fine.

So condition doesn't need prefix length. 

Now what about `max_len_extend`? Given on host. And num_m_tiles = cdiv(max_len_extend, ROW_Q). For batch=1, max_len_extend should equal the extend length. If max_len_extend is bigger (e.g., padding?), then some m_tiles are out of range → mask_q false → partials garbage-but-written, merge masks. Fine.

Hmm, but grid m_tiles from max_len_extend: if max_len_extend is None or 0? For batch 1 it should be set. Let's guard: if max_len_extend is None or <= 0 → fallback.

num_splits choice: base = kv_head_num * num_m_tiles. TARGET = 192? Let's think: 96 CUs. With ROWS=128 and num_warps=8, one CTA per CU probably fine; 192 gives 2 waves. Let's use TARGET=192, and also cap num_splits ≤ 64 and ≥1.

Actually maybe better to make the target a bit higher to hide the merge? Let's use 192.

Hmm, one more consideration: is it better to have more splits (more parallelism, more merge work) or fewer? With 8 kv heads and m_tiles=1, base=8; 192/8 = 24 splits. Each split scans 1365 tokens = 21 iterations of BLOCK_N=64. Launch overhead of merge is tiny. OK.

Also, note kv_head_num might be small (e.g., 1 for MHA with 32 heads? then kv_group=32). Let's not worry.

Let's also handle: what if head_num is such that kv_group_num is not power of 2 → fallback.

Let me now also double-check the `q.to(k.dtype)` in the original: original stage 1 uses `tl.dot(q.to(k.dtype), k)` (k from buffer, bf16), stage 2 uses `tl.dot(q, k)` where q is bf16 already. In our version both q and k are bf16 (or whatever dtype). Keep `q.to(k.dtype)` for prefix, and for causal `q.to(k.dtype)` too (equivalent since q.dtype==k.dtype normally). Actually original stage2 passes q directly. If Lq dtype differs from k_extend dtype... they're the same tensor dtype presumably. I'll use `q.to(k.dtype)` in both for safety — wait, that changes stage 2 semantics if dtypes differ. Original: tl.dot(q, k) with q bf16 and k bf16. If they were different it'd error. So using q.to(k.dtype) is equivalent. Fine.

Hmm, but "结果不许变差" — using q.to(k.dtype) when already same dtype is a no-op. OK.

Now about `acc * v_scale` vs original: in prefix stage original does `acc = acc * re_scale[:,None] + dot * v_scale`. Same.

Now, one concern: the causal loop in split 0 processes keys 0..(m_tile+1)*ROW_Q, which includes keys from *other* m_tiles' query rows — that's correct, causal means all previous tokens.

Let's double check the causal mask: query index q_idx (absolute within extend), key index j, need j <= q_idx. mask_causal = q_idx[:,None] >= (start_c + offs_n)[None,:]. And mask_q, mask_n. Good.

Also keys j must be < seq_len_extend: mask_n = (start_c+offs_n) < cur_block_m_end where cur_block_m_end = min(seq_len_extend, (m_tile+1)*ROW_Q). Good.

Now: does the causal loop need to run for every m_tile in split 0? Yes, each m_tile's program runs its own causal part. Good.

Now register/LDS estimate for the 体检: I'll state numbers.

One more: `tl.dot(q.to(k.dtype), k)` where q is [ROWS, BLOCK_DMODEL] = [128,128] and k is [

Considering the limited time by the user, I have to give the solution based on the thinking directly now.