We need to fix two compile errors:

1. In `_fwd_kernel_split`, the loop variable `start_n` in the first loop is int32 (from `range(lo, hi, BLOCK_N)` where lo/hi are int64? Actually lo = pid_split * span; span computed from cur_seq_len_prefix which is int32? cur_seq_len_prefix = load(kv_indptr...) - ... These loads presumably int64 or int32? The error: "initial value for `start_n` is of type int32[], but the then block redefines it as int64[]". The second loop (inside if pid_split == num_splits-1) uses `range(0, cur_block_m_end, BLOCK_N)` — cur_block_m_end is int64 maybe (because tl.minimum with int64?). Hmm. Actually the issue: first loop's start_n becomes int32, second loop inside `if` redefines as int64 because cur_block_m_end is int64 (cur_seq_len_extend from loads might be int64 if qo_indptr is int64... but in the test it's probably int32). Wait error says initial value int32, then block redefines int64. So the second loop is int64: cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m+1)*BLOCK_M_T). Hmm both loops are within the same function; if the first loop's start_n is int32 and the second is int64, the types come from the range args. Actually `range(0, X, BLOCK_N)` yields int32 unless X is int64. cur_block_m_end involves cur_seq_len_extend loaded from qo_indptr (int32 probably) — hmm.

Simplest fix: rename the second loop variable to `start_c` (different name). That fixes error 1.

2. `tl.arange(0, BLOCK_M)` where BLOCK_M = ROWS = BLOCK_M_T * kv_group_num must be a power of 2. For 24x4 case: kv_group_num = 6, BLOCK_M_T = max(1, 64//6)=10, ROWS=60 → not power of 2. Fix: require ROWS power of 2, or pad ROWS up to next power of 2. Simplest: only use split path when kv_group_num is a power of two (24x4 → group 6, falls back to original kernel → 1.00 for that case, no penalty). But we want speed on the 3 benchmark cases (32 heads, 8 kv → group 4, power of 2 ✓).

Actually better: pad ROWS to next power of 2 and mask. But simpler: restrict to powers of two. The rules say shapes we don't care about can fall back to original kernel (1.00x, no penalty). The 90 correctness cases include 3 head configurations — unknown. Safer: pad ROWS to next power of 2 to keep coverage? That complicates indexing: row = pid_tile*BLOCK_M + offs_m with ROWS actual... Let me just do power-of-2 gating for now, plus fallback. Actually to be safe with correctness across head configs, we could handle non-power-of-2 group by padding: BLOCK_M = next_pow2(ROWS), tok_m = cur_block_m*BLOCK_M_T + offs_m // GROUP works, head_m = ... % GROUP; mask_m = tok_m < seq_len. Rows beyond ROWS map to duplicated rows (offs_m//GROUP >= BLOCK_M_T) → tok_m beyond block, masked out by tok_m < seq_len... but if seq_len bigger than block end, offs_m up to BLOCK_M-1 gives tok_m = BLOCK_M//GROUP which may be within seq_len and head_m = offs_m%GROUP < GROUP, duplicating a valid (tok, head) pair → writes duplicate rows in Acc at row = pid_tile*BLOCK_M+offs_m which is beyond total_rows allocated. Need row mask: offs_m < ROWS. So add mask `row_valid = offs_m < ROWS`. But total_rows computed with padded BLOCK_M then. Hmm, doable but more risk. Let's do the simpler: pad with mask.

Actually simpler and robust: allocate acc_buf/ms_buf with padded BLOCK_M rows: total_rows = num_tiles * BLOCK_M (padded). Then no out-of-bounds, and rows beyond just wasted. And correctness: duplicate rows computed but never read by merge (merge also uses padded and masks with mask_m plus offs_m < ROWS? merge reads Acc rows for same padded rows, computes garbage for invalid, stores with mask_m only — invalid rows map to tok_m//GROUP which could be < seq_len and duplicate a valid output row → race writing same value? Both duplicates compute same value (same tok, same head) so identical value written — benign but duplicate store of same value is fine. Actually wait, valid row (tok_m, head_m) with offs_m = k, and invalid row offs_m' = k + something with same offs_m'//GROUP and offs_m'%GROUP — same GROUP mapping means offs_m'%GROUP == offs_m%GROUP → same head, same tok → identical computed values. So benign.

But also `row` collisions between tiles? row = pid_tile*BLOCK_M + offs_m; with padded BLOCK_M per tile and total_rows = num_tiles*BLOCK_M, no collisions.

OK let's do that: BLOCK_M_P = next_power_of_2(ROWS). Keep it simple.

Hmm but also need kv_group_num=1 case: BLOCK_M_T=64, ROWS=64 fine.

Now also the main question: is this approach actually going to be faster? The prior rounds never measured. The baseline is 0.81x in round 1 (a regression). Now round 6 failed health check. We have up to 10 rounds; this is round 7 presumably. Let's focus: fix compile errors minimally, then get measured.

Key performance consideration: 32K history, bf16, 32 q heads, 8 kv heads, head dim 128, new tokens 16/64/256.

Memory traffic: K buffer per request: 32768 tokens × 8 heads × 128 dim × 2 bytes = 67 MB for K, same for V → 134 MB total read. At 794 GB/s → ~170 µs. Original kernel: grid = (batch=1, head_num=32, cdiv(256,64)=4) → for Lq=16: cdiv(16,64)=1 → grid 32 CTAs. Each CTA reads K/V for its kv head: 32768×128×2×2 = 16.8 MB. Total 32 × 16.8MB = 537 MB logical, but KV heads shared among 4 q heads → L2 caching could reduce. W7900 has large L2? gfx1100 has... I think 8MB? Actually RDNA3 W7900 Infinity Cache maybe. Hmm.

Anyway with 32 CTAs on 96 CUs, only 1/3 of the GPU used → ~3x potential speedup from parallelism. The split approach: split prefix into num_splits chunks. For Lq=16: BLOCK_M_T = 64//4 = 16, ROWS=64, num_m_tiles = cdiv(16,16)=1, num_tiles=1, base_ctas = 1*32=32, num_splits = max(1,min(32, ceil(192/32)=6)) = 6. Grid = 6*1*32 = 192 CTAs. Each CTA handles ~5462 tokens of prefix for one q head (but 16 rows = 4 tokens × 4 heads). KV read: each CTA reads its chunk of K/V for its kv head: 5462×128×2×2 = 2.8 MB; total = 192 × 2.8MB = 537 MB logical again, but now the 6 splits × 4 q heads share the same kv head chunk → 4x redundancy in L1/L2 hopefully.

Hmm, logical traffic 537MB vs achievable memory bandwidth 794GB/s → 676 µs if no cache reuse. Original also 537 MB logical. The benefit of splitting is occupancy: 192 CTAs vs 32. But bandwidth is the same unless L2 catches the redundancy. Since 4 q heads in a group read the same K chunk, and they run concurrently in different CTAs, L2 (RDNA3 W7900: I believe 8MB L2? Actually gfx1100 has 4MB? hmm) might catch. Each chunk 2.8MB×... For 6 splits concurrently 6 chunks × (K+V) per kv head... 8 kv heads × 2.8MB = 22MB working set at once — exceeds L2. Hmm.

Better: pack the kv_group into the M dimension (already done) so each CTA reads the KV once for 4 q heads → logical traffic reduced 4x: 537/4 = 134 MB → ~170 µs floor. Yes! That's exactly what the packing does: BLOCK_M=64 rows = 16 tokens × 4 heads (BLOCK_M_T=16 tokens × GROUP=4). So each CTA reads K/V chunk once for all 4 heads in the group. With grid (num_splits=6, num_tiles=1, head_num=32) — wait, grid third dim is head_num=32, and cur_kv_head = cur_head // GROUP. So 32 CTAs per split, 4 CTAs per kv head each reading the SAME chunk redundantly! That defeats the packing. We should set grid third dim to kv_head_num = head_num // GROUP = 8, and have the kernel handle all GROUP heads via rows. Then per split: 8 CTAs each reading a distinct chunk once → total logical = 8 kv heads × 32768 × 128 × 2 × 2 = 134 MB.

But then CTA count = 6 splits × 1 tile × 8 = 48 CTAs. Hmm, less than 96. Increase splits: target 96-192 CTAs. num_splits = ceil(96/ (num_tiles*kv_head_num))... For Lq=16: num_tiles=1, kv_head_num=8 → 8 base → num_splits = 12 → 96 CTAs. Or 24 splits → 192.

Also, the M dim rows = BLOCK_M_T*GROUP = 16*4 = 64 rows, dot shapes [64,128]×[128,64]. Fine.

For Lq=64: BLOCK_M_T=64//4=16, num_m_tiles=cdiv(64,16)=4, base=4*8=32, splits=... 96/32=3 → 3 splits → 96 CTAs. Each split reads ~10923 tokens. Fine.

For Lq=256: num_m_tiles=16, base=128 → splits=1 → 128 CTAs. Each CTA reads full 32K prefix for one kv head chunk → 8 kv heads × 16.8MB = 134MB but each of 16 m-tiles per kv head reads the whole prefix... wait no: m-tile t reads prefix (all 32768) plus its causal part of the extend. So each kv head's K/V read 16 times → 8×16×16.8MB = 2.1 GB logical. L2 reuse across m-tiles of same kv head: they're in different CTAs, potentially concurrent. Hmm. With BLOCK_M larger (e.g., 64 tokens × group 4 = 256 rows) we'd halve. But registers.

Alternatively for the non-split path with larger BLOCK_M... The original with BLOCK_M=64 tokens per CTA and 32 heads grid: Lq=256 → 4 m-tiles × 32 heads = 128 CTAs, each reading the full prefix for its head: 32 × 16.8MB = 537MB logical; with grouping not applied → 4x redundancy across q heads of same kv head. If we pack heads into M (BLOCK_M=64 tokens means rows=64 = 16 tokens × 4 heads → more m tiles...).

Hmm, there's a tension. Let's think about what's optimal for Lq=256, prefix 32768: total minimal traffic 134 MB → 170 µs. FLOPs: 2 × 2 (QK and PV) × 32 heads × 256 tokens × 33024 kv × 128 = 2*2*32*256*33024*128 ≈ 1.39e11 = 139 GFLOP. W7900 bf16 ~ 122 TFLOPS (W7900 is ~61 TFLOPS FP16 with FP32 accum? Actually W7900: 61.3 TFLOPS FP16 dense? something like that). At 60 TFLOPS → 2.3 ms. Oh! So it's compute bound, not memory bound. Hmm, that changes everything.

Let me recompute: 2 flops per MAC. QK: 32 heads × 256 × 33024 × 128 × 2 = 32*256=8192; 8192*33024=2.7e8; ×128 = 3.46e10; ×2 = 6.9e10 = 69 GFLOP. PV same → total 138 GFLOP. W7900 peak FP16 (with FP32 accumulate) — RDNA3 WC: 61.3 TFLOPS? The W7900 has 96 CUs... hmm the prompt says 48 WGP × 2 CUs = 96 CUs. Hmm, actually RDNA3 W770/W780/W7900 use 80/96 CUs. FP16 packed 2x: each CU does 256 FLOP/clk (128 MACs)? At 2.0 GHz × 96 × 512 = 98 TFLOPS? Let's say roughly 60-120 TFLOPS. So 138 GFLOP → 1.2-2.3 ms. Memory 134 MB → 0.17ms. So heavily compute bound for Lq=256.

For Lq=16: FLOPs = 2*32*16*32784*128*2 ≈ 8.6 GFLOP → ~0.1 ms at 90 TFLOPS; memory 134MB → 0.17ms. Roughly balanced.

For Lq=64: 34 GFLOP → 0.4ms; memory 134MB.

So the main win is using the tensor cores efficiently and full occupancy. Baseline kernel with 32 CTAs on 96 CUs → only 1/3 utilization for the Lq=16 case (grid 1 m-tile × 32 heads). That's the big win: split to fill the GPU. For Lq=64: grid = 1 × 32 = 32 CTAs (cdiv(64,64)=1). Also underfilled. For Lq=256: 4×32=128 CTAs → over 96, ok-ish (1.33 waves, poor).

So the split approach makes sense for Lq=16 and 64. For 256, maybe reduce redundancy: with head-packing, CTA rows = 16 tokens × 4 heads, num_m_tiles = 16, kv heads 8 → 128 CTAs, each reading full prefix → 8×16 = 128 CTA-chunk reads = 16x the unique 134MB = 2.1GB → 2.7ms memory-bound. Worse than compute. Hmm, but L2 may catch since 4 CTAs... no, each m-tile reads the whole prefix at different times.

Alternative for Lq=256: use bigger BLOCK_M so fewer m-tiles: BLOCK_M_T=64 tokens → rows=256? Register pressure: acc [256,128] f32 = way too much. Actually with 4 warps... acc 256×128 floats = 128KB of registers. No.

Standard approach: BLOCK_M=64 tokens, one q head per CTA (grid 32 heads × 4 tiles = 128 CTAs), each reads prefix once → logical 537MB → 0.68ms memory, compute 138 GFLOP → but each CTA does 32 heads... per CTA FLOPs = 64 tokens×33024×128×2×2 = 1.08 GFLOP; 128 CTAs → 138 GFLOP. With 128 CTAs on 96 CUs, ~1.33 waves. Time ≈ compute/96CU rate.

Hmm honestly, hard to predict. The key improvement over baseline: reduce the 4x KV re-read from q heads sharing kv head? That reduces logical traffic 537→134MB, which for Lq=16 (memory bound-ish) matters a lot if L2 doesn't catch it.

Actually does L2 catch it in the baseline? Grid order: program_id(0)=cur_seq(batch), (1)=cur_head, (2)=block_m. CTAs launched in order: head varies. 4 consecutive heads share kv head. With 96 CUs, up to 96 CTAs resident simultaneously (1 CTA per CU probably given resources? Actually with LDS 48KB+ maybe 1 per CU). For Lq=16 grid = 32 CTAs total, all resident, all 32 heads reading concurrently. Each kv head's K/V chunk (16.8MB per kv head for full prefix) read by 4 CTAs simultaneously at roughly same rate → L2 could serve 3 of the 4. W7900 L2 is... I'm not sure; RDNA3 client has 4-8MB L2? gfx1100 might have larger. If L2 catches, baseline is fine on memory and the only issue is 32 CTAs → 1/3 occupancy for Lq=16/64.

Given uncertainty, the safest big win: increase parallelism (split) + head packing to reduce redundant traffic. Both.

Now, given the complexity and that I can't test, I should write carefully. Let me design the final version cleanly.

Design:

Path A (fast path) conditions: Lq == Lv, BLOCK_DMODEL ≤ 256 (128 typical), bf16/fp16, is_causal, kv_group_num ≥ 1, prefix length > 0, and something about occupancy. Let's require: batch_size small? No, general.

Actually let's make the split kernel handle everything with grid = (num_splits, num_tiles, kv_head_num) where num_tiles = batch_size * num_m_tiles? The current code uses pid_tile // num_m_tiles = cur_seq, so num_tiles = batch*num_m_tiles. Fine, but compact for ragged... keep simple.

Rows packing: BLOCK_M_T tokens per tile, ROWS = BLOCK_M_T * GROUP, BLOCK_M = next_pow2(ROWS) for arange. If GROUP is power of 2 and BLOCK_M_T power of 2 → ROWS power of 2. For non-power-of-2 GROUP, pad.

Let me simplify: require ROWS to be power of two → choose BLOCK_M_T = max(1, min(BLOCK_M, ROWS_TARGET // GROUP)) and if GROUP not power of 2, fall back to original kernel. Cases in the correctness suite: 3 head configs. Unknown which. Risk: fallback → 1.00 for that config but correctness still holds (original kernel is correct). That's acceptable per rules ("不想管的形状可以交给原来的内核"). But wait — the 90 test cases: 3 head counts × 30 shapes? If one head config is e.g. 16 heads/2 kv (group 8, power of 2 ✓) fine.

Let me just support arbitrary GROUP with padding to be safe-ish? Padding costs masking and extra rows. Let me do: BLOCK_M = next_power_of_2(BLOCK_M_T * GROUP), and pass ROWS separately, mask rows with `offs_m < ROWS`. Then allocate acc/ms with total_rows = num_tiles * BLOCK_M. Merge kernel likewise. That handles all GROUP. Extra compute when padding (e.g., GROUP=6, BLOCK_M_T=10 → ROWS=60 → BLOCK_M=64, 6% waste). Fine.

Hmm but careful: for padded rows, tok_m = offs_m // GROUP could exceed the tile's token range and even seq_len; masked by mask_m (tok_m < seq_len) — but if not masked (tok_m < seq_len) it computes a duplicate of a valid row → same value → benign duplicate store. And rows within BLOCK_M are allocated, no OOB. Good. Actually also need to ensure duplicate rows don't write different values — they're identical computations (same q, same K/V, same causal mask since tok_m equal). Yes identical.

Wait but is the merge also duplicate? Merge writes to o at (q_start+tok_m) — duplicates write identical values. OK.

Now num_splits: choose so total CTAs ≈ 96..192 and each split has enough work. base_ctas = num_tiles * kv_head_num. num_splits = clamp(ceil(TARGET/base_ctas), 1, 32) where TARGET ~ 96 or 192. Also cap split length: don't split below some min (e.g., each split ≥ 512 tokens?) to limit merge overhead. Merge cost: num_tiles × heads... merge reads num_splits × rows × Lv floats. For Lq=256: rows total = 16 tiles × 64 = 1024 rows... wait num_tiles = batch * num_m_tiles = 16, ROWS=64, total rows=1024, × Lv(128) × 4 bytes × num_splits(1) = 512KB. Fine.

Also the causal part is only done by the last split, adding imbalance. Fine.

Now precision: same algorithm as baseline (online softmax), just different accumulation split. Error should be comparable or better. Rule 5: RMSE ≤ 1.2× original, max error ≤ 1 ULP more. Splitting changes summation order but should be fine (it's fp32 accum, bf16 p). Hmm, p.to(bf16) for PV dot — same as baseline. Should be OK.

Now the second compile error fix: rename loop var in causal loop.

Also `span` computation: span = ceil(prefix/num_splits) rounded up to BLOCK_N multiple.

Let me also double check `tl.dot` requires dims ≥16: BLOCK_M=64 ok, BLOCK_N=64, BLOCK_DMODEL=128.

Performance tuning knobs: BLOCK_N. With rows=64 and D=128: K tile [128, 64] bf16 = 16KB, V tile [64,128] = 16KB. num_stages=2 → 32KB + Q (64×128×2=16KB) = 48KB... Triton may keep Q in registers. LDS limit 64KB. num_stages=2 should be OK. Maybe BLOCK_N=128 with num_stages=1: K,V 32KB each = 64KB → too much with Q. Keep BLOCK_N=64, num_stages=2.

Actually, one important thing: the K load is `[D, N]` transposed gather (offs_kv_loc[None,:]*stride + offs_d[:,None]) — strided gather across slots; each row d is a gather over N slots with stride_buf_kbs (8*128=1024 elements). That's a non-coalesced-ish load but each element within a row is 2 bytes at stride 2048 bytes → terrible coalescing! Wait: for fixed d, varying n → addresses differ by 1024 elements = 2KB. Each thread loads 2 bytes with 2KB stride → 32 separate transactions. That's horrifically inefficient... unless Triton reorders. Hmm, but the layout of the tile [D, N]: Triton will assign threads along the contiguous dimension. The tile is indexed [d, n] with pointer = n*stride_kbs + d. Memory contiguity is along d. Triton's coalescing analysis: it uses the "order" from the load's strides? Triton determines contiguity from the pointer expression's known alignment/contiguity — it analyzes the axis with stride 1 (offs_d[:, None] has stride 1 along axis 0). So the layout will be chosen such that axis 0 (d) is the fastest-varying across threads → coalesced. Triton does do this analysis for loads (it computes contiguity per dimension). Yes, Triton's `AxisInfo` computes per-dimension contiguity, and coalescing pass picks order based on that. So loading [D, N] with contiguous D should be coalesced along D. Good — that's why the original writes it transposed.

But then `tl.dot(q, k)` with k being [D,N] needs k in a specific layout for MMA; on RDNA3 wfma/cvt layouts... Triton handles with shared memory or shuffles. The dot's operand B needs k-dim (D) ... For MFMA/WFMA, operand layouts matter. Triton will insert a convert_layout possibly through LDS.

Round 1 tried changing to [N,D] + tl.trans and got 0.81x — worse. So keep as is.

Alternatively load K as [N, D] and use tl.dot(q, tl.trans(k)) — that was round 1, slower. Keep the transposed load.

Another consideration: `offs_kv_loc.to(tl.int64)` — 64-bit index arithmetic is expensive on GPU. Could use int32 when buffer is small? The comment says slots can exceed int32 range. We can decide in launch code: if k_buffer.shape[0] * stride < 2^31 use int32... but the kernel does `.to(tl.int64)` unconditionally. Could make it a constexpr flag. Index math in 64-bit: for a [128,64] tile that's 8192 64-bit mults per iteration... that's significant but probably not dominant. Let's add a constexpr `IDX64` flag? Hmm, we can compute in launch: need_int64 = k_buffer.stride(0) * k_buffer.shape[0] >= 2**31. Actually the multiplication offs_kv_loc * stride_buf_kbs: max value = slots*stride. Use int32 if < 2^31. That's a legit optimization but adds risk. Given we're likely compute bound, maybe skip. But index arithmetic per loop iteration on 128×64 tile: the offs_buf_k computation is [128,64] int64 = lots of registers (8192 × 8 bytes / threads...). Actually with 4 warps=128 threads, 8192 elements/128 threads = 64 int64 per thread = 128 registers! That's huge — likely register spilling! Hmm, that's a real concern. With num_warps=8 → 32 elements/thread.

Better: compute base offsets as int64 vector of length N ([BLOCK_N] int64 = 64 values), then broadcast add to [D, N] via int32? Triton doesn't allow mixing easily but: offs = base64[None,:] + (offs_d[:,None] * 1).to(int64)... same problem, the add produces [128,64] int64 anyway.

Alternative: keep pointer arithmetic in int64 but only compute once outside loop? The kv locations change each iteration.

Hmm. Real trick: use tl.load with a scalar base? We can compute `K_Buffer + offs_kv_loc * stride` as a pointer tensor [BLOCK_N] of int64 offsets, then add offs_d[:,None] (int32) — pointer + int32 broadcast → pointer tensor [D,N] (64-bit pointers, 8192 × 8B / threads). Triton represents pointer tensors as i64 anyway. So it's inherent.

The baseline has the same issue and presumably works OK. Since we're comparing to the baseline, keep the same structure.

Given uncertainty, let me focus changes on: (a) fix compile errors, (b) grid third dim = kv_head_num (removes 4x redundant KV traffic), (c) tune num_splits to fill 96 CUs, (d) BLOCK_N/num_stages.

Wait, but careful: with grid z = kv_head_num, the number of CTAs drops 4x, so we need more splits. Fine.

But there's a subtlety with head packing and the causal part: rows within a tile have tok_m = tile_start + offs_m//GROUP; the causal mask uses tok_m — correct.

Q load: offs_q = tok_m * stride_qbs + head_m*stride_qh + d. head_m = cur_kv_head*GROUP + offs_m%GROUP. Fine.

Now the Lq=256 case: num_m_tiles = cdiv(256, 16) = 16, kv_head_num=8 → base=128 CTAs, num_splits=1 → 128 CTAs each reading the full 32K prefix for its kv head → total logical = 8 kv heads × 16 tiles × 16.8MB = 2.1GB → 2.7 ms. That's bad vs baseline (537MB logical → 0.68ms memory but compute 138GFLOP...). Hmm wait, baseline for Lq=256: BLOCK_M=64 tokens, 4 tiles × 32 heads = 128 CTAs, each reads full prefix for its own head: 32 heads × 4 tiles × 16.8MB = 2.1GB too! Same. Because each CTA reads its head's K/V fully regardless. Oh right — the redundancy factor is (num m-tiles) × head_num. With packing, it's num_m_tiles × kv_head_num, i.e., 4x less. Wait I need to recount.

Packed: each CTA covers BLOCK_M_T=16 tokens × GROUP=4 heads for one kv head. m-tiles = 256/16 = 16. Each m-tile CTA reads the full prefix of its kv head: 16.8MB (K+V). Total = 16 tiles × 8 kv heads × 16.8MB = 2.1GB. Baseline: BLOCK_M=64 tokens per CTA, 32 heads → 4 tiles × 32 heads = 128 CTAs × 16.8MB = 2.1GB. Same! Because packing with BLOCK_M_T=16 means more tiles.

Hmm right, total KV traffic = num_tiles × head_num(or kv_head with packing) × prefix bytes. To reduce, increase BLOCK_M (tokens per tile). With packing, rows = BLOCK_M_T × GROUP; for a fixed row budget R (e.g., 64 or 128), BLOCK_M_T = R/GROUP, tiles = Lq/BLOCK_M_T = Lq*GROUP/R, traffic = Lq*GROUP/R × kv_head_num × prefix = Lq*head_num/R × prefix. So traffic ∝ head_num/R. Baseline R=64 (64 tokens, 1 head) → traffic = Lq*32/64 = 128 × 16.8MB for Lq=256... let me recompute: Lq*head_num/R = 256*32/64 = 128 units × 16.8MB = 2.1GB. Yes.

If we use R=128 (BLOCK_M=128 rows): either 128 tokens × 1 head (baseline style, BLOCK_M=128) or 32 tokens × 4 heads → traffic halves to 1.07GB. But L2 reuse: CTAs of the same kv head at different tiles read the same data; if scheduled concurrently, L2 hits. With 128 CTAs and 96 CUs, most are concurrent → L2 could catch a lot. Hard to say.

Actually, a much better strategy for large Lq: process the m-tiles in a "flash-decoding-like" way? No — the real fix for large Lq is to increase arithmetic intensity per CTA, i.e., bigger BLOCK_M, or rely on L2.

Alternatively, split along prefix and have each CTA handle ALL m-tiles for a subset of the prefix? No, that increases traffic.

Hmm, what about L2? W7900: RDNA3 gfx1100 has... I recall gfx1100 (Navi32) has 4MB L2? Actually Navi31 has 8MB? RDNA3 clients have 4MB (Navi32) / 8MB (Navi31). Plus "Infinity Cache" on W7900? W7900 is professional; I believe it has 8MB? Not certain. Anyway 4-8MB vs 16.8MB per head prefix → partial.

Practical: for Lq=256, keep BLOCK_M=64 tokens per CTA but with head packing rows=64 → BLOCK_M_T=16 → 16 tiles × 8 = 128 CTAs. Traffic 2.1GB logical but with L2 hits among concurrent CTAs of the same kv head (8 kv heads × 16 tiles = 128 CTAs, all concurrent-ish; per kv head 16 tiles reading the same 16.8MB stream → if they progress in lockstep, L2 serves 15/16 → effective 134MB). Plausible actually! CTAs of the same kv head start together and read at the same rate. That's the classic behavior. So packing gives good L2 behavior.

OK. I'll go with the design and let measurement decide.

One more: for Lq=16, prefix 32768: with packing rows=64, BLOCK_M_T=16 → 1 tile, kv_head 8 → 8 CTAs, need splits to fill: num_splits = 96/8 = 12 (or more). Each CTA reads 32768/12 × 128 × 2 × 2 = 1.4MB. Total = 96 CTAs × 1.4MB = 134MB → 170µs memory. Compute: rows=64 but only 16 tokens × 4 heads; FLOPs = 138GFLOP/16 (for Lq=16: 138*16/256 = 8.6 GFLOP) → 0.1ms at 90TF. But wait: with packing, each CTA computes 64 rows (16 tokens × 4 heads) — correct, no waste. Total FLOPs 8.6 GFLOP spread over 96 CTAs. Good.

Hmm, but actually is the dot efficient? BLOCK_M=64, N=64, K=128 per iteration; 32768/12/64 ≈ 43 iterations. Fine.

Also, for Lq=16, could use BLOCK_M_T=16, but maybe better BLOCK_M=64 rows... it's fine.

Now what about num_warps? For a [64,128]x[128,64] dot, 4 warps on RDNA3 (wfma 16x16x16 or 32x32): 4 warps handle 64×64 output = 1024 elements/warp... fine. Maybe 8 warps better for the loads. Let's keep 4 (baseline) and maybe try later.

Let me now write the code.

Changes:
1. In `_fwd_kernel_split`: rename causal loop variable, fix arange power-of-2 via padded BLOCK_M with ROWS mask.
2. Launch code: grid (num_splits, num_tiles, kv_head_num), compute num_splits accordingly, allocate buffers with padded rows.

Let me write the new `_fwd_kernel_split` fully (replace whole function) and `_merge_kernel`, and the launch block.

Kernel split signature: add ROWS constexpr.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer, Acc, Ms,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_m_tiles, num_splits,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_M_T: tl.constexpr, BLOCK_N: tl.constexpr,
    GROUP: tl.constexpr, ROWS: tl.constexpr,
):
```

Body: offs_m = tl.arange(0, BLOCK_M); row_ok = offs_m < ROWS; tok_m = cur_block_m*BLOCK_M_T + offs_m // GROUP; head_m = cur_kv_head*GROUP + offs_m % GROUP; mask_m = row_ok & (tok_m < seq_len).

Loops: first loop `for start_n in range(lo, hi, BLOCK_N)`, causal loop `for start_c in range(0, cur_block_m_end, BLOCK_N)`.

Also `lo`/`hi` types: `range(lo, hi, BLOCK_N)` where lo is int64 scalar → start_n int64. Then `tl.multiple_of(start_n, BLOCK_N)`. Different loops with different names → fine.

Hmm, careful: is the type mismatch because `lo` derived from `span` which uses cur_seq_len_prefix (int32 from loads?) times num_splits (int32) → int32, and `cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m+1)*BLOCK_M_T)` → int32 too? Then why int64? Unless qo_indptr is int64 in the test (default torch int64 for indptr? The test may pass int64). kv_indptr int64 → cur_seq_len_prefix int64 → lo int64 → start_n int64 in first loop... but error says initial int32, then-block int64. Hmm, "initial value for start_n is of type int32[]": the first loop is `for start_n in range(lo, hi, BLOCK_N)`. If lo were int64 it'd be int64. Unless... Triton's range with int64 args yields int32? Hmm.

Wait maybe the issue is reversed: the second loop's `cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M_T)`. cur_seq_len_extend is int64 (from int64 indptr), cur_block_m = pid_tile % num_m_tiles int32, BLOCK_M_T constexpr int → product int32; tl.minimum(int64, int32) → int64. So second loop start_n int64. And the first: lo = pid_split*span, span = ((cur_seq_len_prefix + num_splits - 1)//num_splits + BLOCK_N-1)//BLOCK_N*BLOCK_N → int64 → lo int64, hi = tl.minimum(prefix, lo+span) int64 → first loop int64 too?? Then no mismatch. But error says initial int32. So maybe indptr is int32 in the test, making cur_seq_len_prefix int32 → first loop int32; then cur_block_m_end = tl.minimum(cur_seq_len_extend(int32), int32) → int32... hmm still int32.

Unless `tl.multiple_of` in the first loop changes it? No.

Maybe `lo = pid_split * span`: pid_split is program_id → int32. If span is int32, lo int32. hi int32. Then in the `if pid_split == num_splits - 1:` block, start_n = range(0, cur_block_m_end, BLOCK_N) → int32...

Whatever the exact cause, renaming the variable definitively fixes it. I'll rename to `start_c`.

Also potential issue: variables defined in the `if` block used later? No.

Now the merge kernel: rows padded; row = pid_tile*BLOCK_M + offs_m; mask_m = (offs_m < ROWS) & (tok_m < seq_len). Also add ROWS constexpr.

Launch code:

```python
    use_split = (
        max_len_extend > 0
        and BLOCK_DMODEL <= 256
        and BLOCK_DV <= 256
        and 1 <= kv_group_num <= 64
        and Lq == Lv   # maybe not needed
    )
```
Keep as before plus conditions. Also require the dtype to be supported (bf16/fp16) — original kernel handles fp32 too via dot with k.dtype; tl.dot with fp32 inputs is fine (uses FMA?). Eh, keep.

BLOCK_M_T: choose so ROWS ≈ 64 (or 128?). ROWS = BLOCK_M_T * GROUP, want ROWS to be 64 typically, BLOCK_M_T power of 2 ≥ 1.

Let me pick: target rows 64. BLOCK_M_T = max(1, 64 // GROUP) rounded to power of two: for GROUP=4 → 16 ✓; GROUP=1 → 64; GROUP=8 → 8; GROUP=6 → 64//6=10 → round down to 8 → ROWS=48 → BLOCK_M=64 (padding 25% waste). Hmm, for GROUP=6 that wastes. Alternatively BLOCK_M_T=16 → ROWS=96 → BLOCK_M=128, waste 33%. Use 8 → 48/64 = 75% efficiency. Either way padding. Fine.

Actually maybe simpler: choose ROWS_TARGET = 64 and BLOCK_M_T = max(1, prev_power_of_2(64//GROUP)) ... let's write:

```python
bt = max(1, 64 // kv_group_num)
BLOCK_M_T = triton.next_power_of_2(bt) if bt & (bt-1) else bt
```
Hmm 64//GROUP for GROUP=3 → 21 → next_pow2 = 32 → ROWS=96 → BLOCK_M=128. waste. Use triton.next_power_of_2? For 21 → 32. Meh. Fine, rare shape.

But also cap BLOCK_M_T by max_len_extend to avoid empty tiles? num_m_tiles = cdiv(max_len_extend, BLOCK_M_T); tiles beyond seq len return early. Fine.

Also for Lq=16 with GROUP=1: BLOCK_M_T=64 > Lq → 1 tile, 63 rows wasted. Should cap BLOCK_M_T ≤ next_pow2(max_len_extend). Let's set BLOCK_M_T = min(BLOCK_M_T, triton.next_power_of_2(max_len_extend)). For Lq=16, GROUP=1: BLOCK_M_T=16, ROWS=16. Good (dot needs M≥16 ✓).

num_splits: base = num_tiles * kv_head_num; want total ≥ 96 (say TARGET=128?) and each split at least, say, 1024 tokens? Let's do:

```python
num_splits = max(1, min(32, (96 + base - 1) // base))
# 也限制每个 split 不要太短
num_splits = min(num_splits, max(1, cur_prefix_min // 2048))?? 
```
We don't have per-request prefix on CPU... we have kv_indptr but not guaranteed on CPU. Could pass? Simpler: use max_len_extend and skip the min-length rule; but for tiny prefixes (e.g., 100 tokens) splitting into 12 gives mostly-empty splits — merge overhead small anyway. It's fine correctness-wise. But maybe wasteful. We only take the fast path when the prefix is large? Let's require, for the split path, that total work is big: use_split only if ... we don't know prefix lengths in launch (kv_indptr may be on GPU). max_len_extend is known. Hmm. The benchmark has 32K prefix. For small prefixes the split path with 12 splits → 96 CTAs each doing ~nothing, plus merge. Overhead maybe similar. Let's just cap num_splits so that span ≥ 512 tokens using a rough estimate? We can't know prefix.

Alternative: pass kv_indptr and let... no, grid must be decided on host.

Compromise: cap num_splits at min(32, ...) and also require base CTAs... I'll add a guard: only use the split path if `max_len_extend >= 32` maybe? Not related.

Let's just do it: num_splits = clamp(ceil(128/base), 1, 32). For tiny cases with small prefix, still correct, slight overhead. Acceptable? Rules say other shapes must be correct, not necessarily fast. But "结果不许变差" refers to numerical results. Speed on other shapes doesn't matter (only 3 benchmark cells scored). OK.

Hmm, but risk: for shapes in the 90 correctness cases, we just need correctness. Fine.

Now buffer sizes: total_rows = num_tiles * BLOCK_M (padded). acc_buf (total_rows, Lv) fp32; for Lq=256, GROUP=4, BLOCK_M_T=16: num_tiles=16, BLOCK_M=64 → 1024 rows × 128 × 4B = 512KB. Fine.

Merge grid: (num_tiles, head_num) with each CTA handling ROWS rows for one head? Wait, the merge must be per q head. The split kernel writes Acc indexed by row = pid_tile*BLOCK_M + offs_m, where rows encode (token, head-in-group). But the split kernel's grid z is kv_head now, and rows cover GROUP heads. The merge kernel grid should be (num_tiles, kv_head_num) too, covering the same rows and writing to head_m = cur_kv_head*GROUP + offs_m%GROUP. Good — that also merges work.

So merge: cur_head no longer a separate grid dim; use cur_kv_head = program_id(1), head_m vector.

Let me rewrite merge:

```python
@triton.jit
def _merge_kernel(Acc, Ms, O_Extend, qo_indptr, num_m_tiles, num_splits,
                  stride_obs, stride_oh, Lv, BLOCK_DV, BLOCK_M, BLOCK_M_T, GROUP, ROWS):
    pid_tile = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    cur_seq = pid_tile // num_m_tiles
    cur_block_m = pid_tile % num_m_tiles
    q_start = tl.load(qo_indptr + cur_seq)
    seq_len = tl.load(qo_indptr + cur_seq + 1) - q_start
    if cur_block_m * BLOCK_M_T >= seq_len:
        return
    offs_m = tl.arange(0, BLOCK_M)
    offs_dv = tl.arange(0, BLOCK_DV)
    tok_m = cur_block_m * BLOCK_M_T + offs_m // GROUP
    mask_m = (offs_m < ROWS) & (tok_m < seq_len)
    mask_dv = offs_dv < Lv
    row = pid_tile * BLOCK_M + offs_m
    ...
    offs_o = (q_start + tok_m[:,None])*stride_obs + (cur_kv_head*GROUP + offs_m%GROUP)[:,None]*stride_oh + offs_dv[None,:]
```

Note: BLOCK_DV must be power of 2 for arange — Lv=128 ok; if Lv not power of 2, BLOCK_DV = next_power_of_2(Lv) already from block sizes function. Good.

Now, one more consideration: should the split path handle the "prefix empty" case (cur_seq_len_prefix = 0)? Yes: loops do nothing, e_max stays -inf → stored as -1e30, deno=0; merge handles. And causal-only rows work.

Edge: num_splits could be such that lo > prefix for all splits except last; those store m=-1e30, deno=0 → merge: m_run starts -1e30, s_old=exp(0)=1 for acc*1 + 0. Fine. But careful: if all splits give -1e30 and deno 0 → no_kv → output 0/1 = 0. Matches baseline behavior (deno==0 → 0). But baseline for a fully-masked row... in causal attention every row has at least itself, so deno>0. Fine.

Potential numerical difference: exp(m_run - m_new) with m_run=-1e30 → exp(-huge)=0. Fine, no NaN. In merge, if mg=-1e30 and m_run=-1e30: m_new=-1e30, s_old=exp(0)=1, s_new=1, acc=acc*1+ag*1 = 0, deno=0. Fine.

Now precision: max error 1 ULP more than original. The split changes the order of accumulation of the PV dot in fp32 → tiny differences. Should be within tolerance (they said 1.2x RMSE and +1 ULP max). Risky but probably fine.

Let me now also reconsider `num_stages=2` and BLOCK_N. Shared memory: with num_stages=2, K and V tiles double-buffered: (128*64 + 64*128)*2 bytes * 2 stages = 64KB → over the 64KB limit (plus Q). Hmm! That might exceed. LDS limit 65536. K tile [BLOCK_DMODEL=128, BLOCK_N=64] bf16 = 16KB; V tile [64,128] = 16KB; per stage 32KB; 2 stages = 64KB → exactly at limit, likely fails with Q also staged. So keep num_stages=1? The baseline uses num_stages=1. Hmm, but Triton on AMD may not use LDS for all. Risky — I'd rather set num_stages=1 to be safe (round 3 mentioned the LDS budget concern). Actually round 2 said num_stages=2 planned. Since health check reports LDS, maybe try 2 and see. But a compile failure costs a round. Let's be conservative: num_stages=1 for the split kernel? Prefetching helps hide memory latency though. Given we're filling the GPU with many CTAs, latency hiding via occupancy.

Hmm, but with num_warps=4 and 1 CTA/CU, occupancy is low. Let's think: registers. acc [64,128] f32 = 8192 floats / 128 threads = 64 regs/thread. Plus q [64,128] bf16... q kept in registers as dot operand A: 64*128*2B/128 threads = 128B = 32 regs. Plus index tensors. Probably ~150-200 regs → could fit 1-2 CTAs per CU? VGPR limit 512 (per thread? AMD: 256 VGPRs per SIMD, 4 SIMDs per CU... actually each thread can use up to 256 VGPRs). With 256 threads... hmm.

Let's use num_warps=4 (as baseline). Actually maybe 8 warps for BLOCK_M=64? With 8 warps, acc per thread halves to 32 regs. Triton handles splitting the M dim across warps. Might improve. Uncertain — start with 4.

Given limited rounds, let me produce this version, fix compile errors, and see the health check + measurement.

Additionally, should I keep the old non-packed split (grid z=head_num)? No, replace.

One more thought on whether the packed version is actually faster than baseline for Lq=256. Baseline: 128 CTAs (4 tiles × 32 heads), BLOCK_M=64 tokens. Packed: 128 CTAs (16 tiles × 8 kv heads), rows=64 (16 tokens × 4 heads). Per CTA work: baseline reads 33K KV tokens × 128 dim; packed same. Compute per CTA: baseline 64 tokens×33K×128×2×2; packed 64 rows × 33K × ... same MACs. So per-CTA identical! Only difference: number of CTAs is the same (128) and KV traffic pattern: baseline 32 heads × 4 tiles reads (each kv head's data read by 4 q-heads × 4 tiles = 16 CTAs); packed: each kv head read by 16 tiles too. Same! Hmm, so for Lq=256 no gain except... wait baseline tiles: BLOCK_M=64 tokens → 4 tiles. Packed: BLOCK_M_T=16 tokens → 16 tiles. Both give 128 CTAs but the packed one reads each KV byte 16 times vs baseline 16 times (4 tiles × 4 heads). Identical. No gain for Lq=256!

Unless we increase rows: packed with BLOCK_M_T=64 (rows=256) → 4 tiles × 8 = 32 CTAs, each reading full prefix → 4×8×16.8MB=537MB, 4x less traffic but only 32 CTAs. Register pressure: acc [256,128] fp32 = 32768 floats. With 8 warps (256 threads) = 128 regs/thread just for acc. Too much probably. With BLOCK_M=128 (BLOCK_M_T=32, rows=128): acc 128×128 f32 = 16384/256 threads = 64 regs. 8 tiles × 8 kv = 64 CTAs. Traffic halved vs baseline. Hmm, that could be a win for Lq=256 if memory bound; but we computed it's compute bound (~138 GFLOP → >1ms) so traffic 2.1GB→0.68ms... wait 2.1GB/794GB/s = 2.6ms which exceeds compute time 1.4ms. So it IS memory bound unless L2 helps. Halving traffic to 1.07GB → 1.35ms ≈ compute. So bigger tiles help for Lq=256.

But L2 may already absorb. Ugh, can't know. Let me pick a middle: rows=128 (BLOCK_M_T = 128//GROUP, capped by next_pow2(max_len_extend)), num_warps=8? For Lq=16: BLOCK_M_T = min(32, 16) = 16 → rows=64, tiles=1, 8 CTAs, splits=12 → 96 CTAs. Good. For Lq=64: BLOCK_M_T=min(32,64)=32 → rows=128, tiles=2, kv 8 → 16 base → splits=6 → 96 CTAs. Traffic: 2 tiles × 8 kv × 16.8MB = 268MB (vs baseline 537MB) → better. For Lq=256: BLOCK_M_T=32 → 8 tiles × 8 = 64 base → splits=2 → 128 CTAs; traffic 8×8×16.8 = 1.07GB (half of baseline). Good.

But rows=128 with num_warps=4 → acc 128×128 f32 = 16384/128 threads = 128 regs/thread + others → spill risk. Use num_warps=8 for rows=128. Let's parametrize num_warps by rows: rows<=64 → 4, else 8.

Hmm, but 8 warps with BLOCK_M=128, BLOCK_N=64: the dot 128×64 output over 8 warps → each warp 16x64? On RDNA3 wfma 32x32x16 or 16x16x16. Fine.

Risk of spills → health check will tell.

Alternatively keep rows=64 and num_warps=4 for safety, accept less traffic optimization. The health check reports register spilling, so I can iterate.

Let me go with adaptive: ROWS_TARGET = 128 if max_len_extend >= 32 else 64? Let's simplify: ROWS_TARGET = 128; BLOCK_M_T = min(ROWS_TARGET // GROUP rounded to pow2, next_pow2(max_len_extend)); ROWS = BLOCK_M_T*GROUP; BLOCK_M = next_pow2(ROWS). num_warps = 8 if BLOCK_M >= 128 else 4.

Hmm for GROUP=1, Lq=16: BLOCK_M_T = min(128→ pow2 128, 16) = 16, ROWS=16, BLOCK_M=16. dot [16,128]x[128,64] — M=16 ok.

For GROUP=8, Lq=16: 128//8=16 → capped by 16 → BLOCK_M_T=16, ROWS=128. tiles=1, kv=4 → 4 base → splits up to 24.

OK.

Now BLOCK_N: 64. With rows=128, K tile [128,64], V [64,128]. LDS with num_stages=1: 32KB + Q (128×128×2 = 32KB) if Q staged = 64KB → borderline. Q is loaded once outside the loop; Triton usually keeps A operand in registers for the dot but on AMD it may go through LDS. Hmm, round 3's expectation mentioned Q 32KB + K/V 32KB = 64KB. Risky. Use BLOCK_N=32? That halves K/V LDS to 16KB, total 48KB. But more loop iterations and smaller dots.

Alternatively reduce rows to 64: Q 16KB + K/V 32KB = 48KB with BLOCK_N=64. Safer.

Decision: ROWS_TARGET=64, BLOCK_N=64, num_warps=4, num_stages=1 for the first attempt (safe LDS), then iterate on perf after seeing the health check + timing. Given 4 rounds left maybe (round 7 of 10). Hmm, rounds: 6 used, 4 left. Tight. Let me try to be a bit more aggressive but safe.

Let me go with ROWS_TARGET=64 first (safe), get it measured, then adjust.

Actually — wait. Think about whether the split path even helps for Lq=16 vs baseline. Baseline: 32 CTAs, each 64 rows... for Lq=16, BLOCK_M=64 but only 16 valid rows → 3/4 of the dot work wasted (masked rows still computed!). Actually the baseline computes tl.dot on [64,128] q (masked zeros) — wasted FLOPs. Packed: rows=64 = 16 tokens × 4 heads all valid. So packed does 4x less wasted work and 4x more CTAs (via splits). Big win expected for Lq=16.

For Lq=64: baseline 1 tile × 32 heads = 32 CTAs, all 64 rows valid. Packed: 1 tile (BLOCK_M_T=16... wait ROWS_TARGET=64, GROUP=4 → BLOCK_M_T=16) → 4 tiles × 8 kv heads = 32 base CTAs, plus splits to 96+. Traffic same as baseline (4 tiles × 8 kv = 32 CTA-reads of full prefix = same as 32 heads). With splits=3 → 96 CTAs, traffic 3x more logically (each split reads 1/3, total still 1 full pass per (tile, kvhead) → same total! Because splits partition the prefix). Right: splitting doesn't increase traffic, just parallelism. Good: 96 CTAs vs 32 → ~3x speedup potential.

For Lq=256: base = 16 tiles × 8 = 128 CTAs ≥ 96, splits=1. Traffic = 128 reads of the full prefix... wait no: with splits=1, each CTA reads the whole prefix for its kv head: traffic = 16 tiles × 8 kvheads × 16.8MB = 2.1GB. Baseline = 4 tiles × 32 heads × 16.8MB = 2.1GB. Same. Hmm. With ROWS_TARGET=128 we'd halve. But L2 likely helps both equally.

Alternatively for Lq=256 use splits>1? No, that doesn't reduce traffic either.

To reduce traffic for large Lq we need bigger BLOCK_M. Since Lq=256 is 1/3 of the geometric mean, and it's likely memory bound at 2.1GB→2.6ms... Let's estimate baseline time: 2.6ms if purely memory bound (no L2 reuse) — with L2 reuse maybe 1.4ms.

I think ROWS_TARGET=128 with num_warps=8 is worth trying for the 256 case. But LDS: rows=128, Q tile [128,128] bf16 = 32KB; K [128,64]=16KB; V[64,128]=16KB → 64KB exactly → likely exceeds limit → compile fail or spill. Use BLOCK_N=32: K/V 8KB each → 48KB total. Or keep Q out of LDS.

Hmm. Given the health check will report LDS usage, and a failure costs a round, let me choose ROWS_TARGET=64 + BLOCK_N=64 + num_warps=4 + num_stages=1: LDS ≈ 16(Q)+16(K)+16(V) = 48KB < 64KB. Safe.

Then if measurement shows Lq=256 as the laggard, next round increase rows for large Lq.

Actually, I could make ROWS_TARGET depend on max_len_extend: if max_len_extend >= 128 use 128 rows (with BLOCK_N=32 to fit LDS?) — complexity. Let's do a simple version now: ROWS_TARGET=64.

Hmm, but there's another lever for Lq=256: BLOCK_N bigger doesn't change traffic.

OK writing code now.

Also: should I keep `use_split` gating requiring `max_len_extend >= 16`? tl.dot needs M≥16; BLOCK_M ≥ 16 always? If GROUP=1 and Lq=8 → BLOCK_M_T = min(64, next_pow2(8)=8) = 8 → ROWS=8 → BLOCK_M=8 → dot fails. Guard: BLOCK_M = max(16, next_pow2(ROWS)) and fall back if GROUP... Let's require: BLOCK_M >= 16, else use original kernel. Simplest: in use_split condition, add `triton.next_power_of_2(max(16, ...)) ...`. Let me compute BLOCK_M_T etc. before the condition and check.

Let me write the launch code:

```python
    # ---- flash-decoding 路径：把同一 KV 头的 GROUP 个查询头打包进 M 维，
    #      前缀按 split 切块，CTA 数吃满 96 个 CU ----
    use_split = (
        max_len_extend > 0
        and Lq == Lv
        and BLOCK_DMODEL <= 256
        and BLOCK_DV <= 256
        and 1 <= kv_group_num <= 64
        and q_extend.dtype in (torch.bfloat16, torch.float16)
    )
    BLOCK_M_T = 1
    if use_split:
        bt = max(1, 64 // kv_group_num)
        if bt & (bt - 1):
            bt = 1 << (bt.bit_length() - 1)  # 向下取 2 的幂
        BLOCK_M_T = min(bt, triton.next_power_of_2(max_len_extend))
        ROWS = BLOCK_M_T * kv_group_num
        BLOCK_M_S = max(16, triton.next_power_of_2(ROWS))
        if BLOCK_M_S != triton.next_power_of_2(ROWS):  # ROWS < 16
            ...
```

Hmm getting messy. ROWS ≥ 16? If GROUP=1 and max_len_extend=8 → BLOCK_M_T=8, ROWS=8 → BLOCK_M = max(16, 8)=16 with padding (mask offs_m<ROWS). That works fine since we have the ROWS mask. But BLOCK_M=16 with BLOCK_M_T=8 → tok_m = offs_m//8 up to 1 → masked. Good, no need for special case. So BLOCK_M_S = max(16, next_pow2(ROWS)).

num_splits: base = batch_size * cdiv(max_len_extend, BLOCK_M_T) * kv_head_num; num_splits = max(1, min(32, ceil(96/base))). Also ensure splits don't exceed prefix blocks — we don't know prefix; extra empty splits are fine but wasteful. Add: if we knew min prefix... skip.

Hmm, one risk: for shapes with tiny prefix and max_len_extend large, num_splits=32 → 32x CTAs mostly idle → slow but correct.

Let me limit num_splits by a host-side estimate using extend_seq_lens? Not available for prefix. OK, accept.

Actually we could pass `kv_indptr` and do the split-count decision... no, grid is host-side.

Fine.

Buffer alloc: total_rows = batch_size * num_m_tiles * BLOCK_M_S.

Now write everything. Also note `Acc + row*Lv` uses Lv as stride — acc_buf is (total_rows, Lv) contiguous so stride = Lv ✓.

Let me write the final code blocks.

Block 1: replace `_fwd_kernel_split` entirely (from `@triton.jit\ndef _fwd_kernel_split(` to the end of that function) — that's a big SEARCH block; the instructions say SEARCH lines must match exactly and appear once. Replacing the whole function is a large block but fine. Alternatively do targeted small edits:

Edit A: add ROWS constexpr to signature:
```
    BLOCK_M: tl.constexpr, BLOCK_M_T: tl.constexpr, BLOCK_N: tl.constexpr,
    GROUP: tl.constexpr,
):
```
→ add ROWS. This text appears once (in split kernel). ✓

Edit B: 
```
    offs_m = tl.arange(0, BLOCK_M)
    tok_m = cur_block_m * BLOCK_M_T + offs_m // GROUP
    head_m = cur_kv_head * GROUP + offs_m % GROUP
    mask_m = tok_m < cur_seq_len_extend
```
→ add row_ok. ✓ (unique)

Edit C: rename causal loop var:
```
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_block_m_end
```
This is unique to the split kernel (the other loops use cur_seq_len_prefix or cur_block_m_end... in _fwd_kernel stage 2: `for start_n in range(0, cur_block_m_end, BLOCK_N):` followed by `start_n = tl.multiple_of(...)`, `mask_n = (start_n + offs_n) < cur_block_m_end` — identical! So not unique. Need more context: include the preceding line `if pid_split == num_splits - 1:`. That makes it unique.

So Edit C SEARCH:
```
    if pid_split == num_splits - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M_T)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_block_m_end
```
and within we need to rename all uses of start_n in that loop: lines with final_mask, offs_k, offs_v. Let me include the whole causal loop body in the SEARCH block. It's ~30 lines. Fine.

Similarly merge kernel edits.

And the launch code block.

Let me write them.

Edit for split kernel causal loop (full body):

```
    if pid_split == num_splits - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur

Considering the limited time by the user, I have to give the solution based on the thinking directly now.