We need to improve this Triton kernel for RDNA3. Key observations:

The workload: batch_size=1, heads=32, head_dim=128, history 32768, new tokens 16/64/256. Grid is (1, 32, cdiv(Lq, 64)) = 32 or 128 workgroups. On a GPU with 96 CUs, 32 workgroups is heavy under-utilization. Main bottleneck: only 32 workgroups for 32768-token prefix scan → massive memory-bandwidth under-utilization (43 GB/s vs 794 GB/s possible).

Fix: split the KV prefix into chunks and do a parallel reduction (split-K / flash-decoding style) over the prefix, then combine partial results (acc, deno, e_max). That gives more workgroups. Alternatively use a two-kernel approach: kernel 1 computes partial attention over chunks of the prefix, writing partial outputs; kernel 2 reduces.

Constraint: launch code can only call things defined in the original file or my own; torch.empty etc allowed. So I can allocate partial buffers with torch.empty and launch two kernels.

Design: For each (head, m-tile, prefix-chunk), compute partial (acc, m_i, l_i). Then combine. But the causal part (new tokens) must be added too. Simplest: do the causal stage entirely in the reduction kernel? No — the reduction kernel would need to redo the causal attention which is small (≤256 tokens) but would be repeated per... Actually better: have the split kernel compute only over prefix chunks, plus one designated "chunk" also handles the causal part. Then combine kernel merges.

Let me think about grid: heads=32, m-tiles=1 (for Lq≤64), split count = say 16 or 32. 32 heads × 16 splits = 512 workgroups. Good for 96 CUs.

Memory traffic: reading K and V once total = 32768 × 8 kv heads × 128 dim × 2 bytes × 2 (K and V) = 32768*8*128*2*2 = 134 MB... wait per head? K_Buffer layout [slots, kv_heads, dim]. Each of 32 query heads reads its kv head's data: with kv_group_num=4, 4 query heads share a KV head. But each workgroup reads independently, so total reads = 32 heads × 32768 tokens × 128 × 2 bytes × 2 (K,V) = 32*32768*128*2*2 = 536 MB. At 794 GB/s → 0.68 ms. Original 3.1 ms → could get ~4.5x. Hmm but with kv_group sharing, L2 cache could help; 32 heads × ... Actually distinct data is 134 MB, doesn't fit L2 (RDNA3 W7900 has ~4MB Infinity Cache? Actually CDNA... RDNA3 has 6MB? whatever). So 536 MB reads is what we pay. Target maybe 1.0-1.2 ms → ~3x speedup.

Alternatively, process 4 query heads per workgroup (grouped) to reuse KV loads 4x: then reads = 134 MB. But register pressure. Hmm, that's a bigger win potentially. But let's start with split-K.

Actually let's think more carefully. With splitting into chunks of, say, 2048 tokens, each workgroup does 2048 tokens × dot(64×128 @ 128×64). Fine.

Combination: partial outputs in fp32: [num_tiles_total, heads, splits, 128] + m/l. Allocate with torch.empty. Combine kernel: grid (tiles_total, heads), each loads splits × 128 floats and reduces. For Lq=256, tiles=4, heads=32, splits=32: 4*32*32*128*4 bytes = 2 MB. Fine.

But complexity: the kernel currently handles both prefix loop and causal loop with shared online softmax. Simplest approach: 

Kernel A (`_fwd_kernel_split`): computes attention over a slice of the prefix [chunk_start, chunk_end) only, with the causal stage included in the "last" chunk program? Hmm, causal part must be merged too. Options:

Option 1: Kernel A handles only prefix chunk. Kernel B (combine) additionally does the causal stage itself and merges. But kernel B would need to load Q, K_extend, V_extend for causal — that's per (tile, head), done once per tile-head, which is fine: 32-128 workgroups doing small causal compute (≤256 tokens). That's cheap. And it merges partials.

That's clean: Kernel B does causal attention for its tile+head, then merges with the prefix partials via online softmax rescaling. 

Kernel A: for each (m-tile, head, chunk): load q (64×128), loop over prefix chunk BLOCK_N=64, accumulate. Write out acc_unnormalized? Store (acc, e_max, deno) — standard flash split. Store partial acc as fp32.

Actually we could normalize within chunk and store (acc/deno, deno, e_max)... simpler to store acc (unnormalized), deno, e_max, and combine: global_m = max(e_max_i); sum = deno_i * exp(e_max_i - global_m); out = sum_i acc_i*exp(...) / sum.

Edge: chunk with no valid tokens → e_max=-inf, deno=0. Handle: use -1e20 or mask. Store e_max = -inf → exp(-inf - global) = 0, fine as long as global is finite. If all chunks -inf (empty history) then global = -inf; use the causal part's max instead; if causal also empty... but each row attends at least to itself (causal includes self), so deno > 0 always for valid rows. Good — but careful: rows with mask_m false (invalid) — we mask stores.

Actually careful: e_max initialized to -inf and row_max_fixed = -1e20 when all -inf. So stored e_max may be -1e20 not -inf. exp(-1e20 - global) = 0. fine.

Now sizing: how to choose split count. Rule 4: other shapes must still be correct; shapes we can't handle fall back to original kernel (1.00x, no penalty). So keep original path as fallback and add fast path for conditions.

Let's design the fast path condition: Lq is a power of 2? Not necessary — mask_d handles. Conditions: k_scale==1.0? The original applies k_scale to prefix scores and v_scale to prefix acc. We can keep passing scales. Fine, keep general.

Let me define:
- BLOCK_M: choose based on Lq. For Lq=16, BLOCK_M=64 wastes 3/4 of the dot. Better BLOCK_M = min(64, next_pow2(Lq))? For Lq=16, BLOCK_M=16 → dot 16×128 @ 128×64 works on RDNA3 (mfma m16n16k16 ok). That reduces redundant compute. But compute isn't the bottleneck; still, smaller BLOCK_M means more m-tiles → more parallelism? For Lq=16 with BLOCK_M=16, 1 tile. Parallelism comes from splits anyway.

Hmm, but with BLOCK_M=16, K/V loads are 4x more redundant across tiles? No — 1 tile either way for Lq=16. With BLOCK_M=64 and Lq=16, the dot is 64×... computing garbage rows. Loads same. So BLOCK_M=16 is strictly better for Lq=16 (less compute, same memory). Actually with BLOCK_M=64 vs 16 the memory loads of K/V are identical (one tile covers all). Compute: dot(q 64×128, k 128×64) = wasted. Use BLOCK_M = min(64, next_pow2(Lq)) → for Lq=16 → 16, Lq=64 → 64, Lq=256 → 64 (4 tiles).

Hmm but for Lq=256, 4 tiles × 32 heads × splits. With splits=8, 1024 workgroups. Each reads the prefix → 4x redundant reads of K/V! That's bad: total = 4 tiles × 32 heads × 134MB/... wait per-tile full prefix read = 32 heads... let me compute: prefix read per (tile, head) = 32768 × 128 × 2 bytes × 2 = 16.8 MB. Times 32 heads × 4 tiles = 2.1 GB → 2.7 ms. That's worse than the original 4.146 ms? No, comparable. Hmm.

For Lq=256 the original gets 32 GB/s... wait it says 32 GB/s for 256 which reads K/V 4 times (once per m-tile): 4×536MB=2.1GB in 4.146ms = 518 GB/s?? That doesn't match "折合每秒 32 GB". Their reported metric: "把历史的 K、V 各读一遍，折合每秒 43 GB" — for the 16 case: K+V read once = 32768×8×128×2×2 = 134 MB... in 3.118 ms = 43 GB/s. Yes! So they measure per unique data (8 kv heads), not counting head-group redundancy. So for 256: 4 tiles → 4×134MB = 536 MB in 4.146 ms = 129 GB/s, but they said 32 GB... hmm. 134MB/4.146ms = 32 GB/s. So they count K,V read once regardless. OK whatever.

So actual memory traffic with grouping: if we exploit kv_group_num=4 (each program handles all 4 query heads of a kv group), traffic drops to 134 MB per tile-set. That's the big win: 536→134 MB.

But then parallelism: 8 kv heads × tiles × splits. For Lq=16: 8 × 1 × splits. With splits=16 → 128 workgroups. Good. For Lq=256: 8 × 4 tiles = 32 × splits... but tiles read the same K/V → 4x traffic again unless we loop over tiles inside. Hmm, we could make BLOCK_M cover all of Lq up to 256? BLOCK_M=256 × BLOCK_DMODEL=128 q tile = 32768 floats... registers. Not feasible; original already spills 106 registers.

Alternative for Lq=256: keep BLOCK_M=64, 4 tiles, accept 4x traffic but split-K gives parallelism. 4 tiles × 8 kv groups × splits=4 = 128 workgroups, traffic 4×134=536MB → 0.7ms at peak; realistically maybe 1.3ms → 3.2x.

Alternatively for the m-tile dimension: process multiple m-tiles in one program reusing K/V loads — that's essentially BLOCK_M=256 with the qk accumulator 256×64 fp32 = 16384 floats = too much for 1 program? With 4 warps = 256 lanes... RDNA3 wavefront 32/64. Hmm, register file per CU is 512 VGPR × 64 lanes... Per workgroup with 4 wave64? Let's not.

Let's think about what gives best geometric mean. Cases: 16, 64, 256.

Simplest robust plan: implement split-K with grouping? Grouping adds complexity: q load for 4 heads → tile shape [4*BLOCK_M, D]? Trick used in some kernels: since kv_group heads share K/V, treat q as [BLOCK_M * group, D] rows — but then causal masking per row: row = m*group + g? Actually the causal mask depends only on m. If we arrange q rows as (head_in_group, m) or (m, head), we can do a single dot with the same K. That's a nice trick: BLOCK_MQ = BLOCK_M * kv_group_num rows. For kv_group=4, BLOCK_M=16 → 64 rows. Loads of K/V shared.

But then causal masking with Lq=16: only 16 m positions → rows 64. Fine.

Hmm, complexity grows. Let me consider simpler: keep per-query-head programs (no grouping), just split-K. Expected traffic 536 MB (for Lq≤64, 1 tile) → at say 500 GB/s achieved = 1.07 ms → 2.9x for the 16 and 64 cases. For 256: 2.1 GB → 4.3ms, no gain. Hmm, 256 needs better.

With grouping (4 heads): traffic 134 MB for 16/64 → 0.27 ms at 500GB/s → 11x?! But wait, then compute per program 4x more but still fine. Realistically maybe 0.5 ms → 6x. And 256: 4 tiles × 134 = 536 MB → 1.07 ms → ~3.9x.

Grouping seems very valuable. But is the load actually the bottleneck? Original achieves 43 GB/s with only 32 workgroups; per workgroup reads 16.8 MB in 3.1 ms = 5.4 GB/s per workgroup. That's low — it's latency bound (num_stages=1, no prefetch). With more workgroups and better pipelining we should approach bandwidth.

Let me be pragmatic: this is a text-response task; I need to produce a modified kernel. I can't actually run. So I should write something plausibly fast and correct, and explain. Risk of correctness bugs is high. Let me design carefully but keep it manageable.

Plan v1 (this round): two-kernel split-K (flash-decoding style), per-query-head, BLOCK_M = min(64, pow2(Lq)), splits chosen so total workgroups ≈ 4×96... plus combine kernel that also does the causal stage.

Hmm, but wait: instead of a separate combine kernel doing causal, I could have kernel A also handle the causal stage in the last chunk program (the program whose chunk covers the end). But the causal stage's tiles depend on m-tile; each m-tile has its own causal region. The chunk that covers the last prefix chunk could also do the causal part. Then combine kernel is a pure reduction (no Q/K/V extend loads). That's simpler and cheaper? Both fine. Actually putting causal in kernel A's last chunk means that workgroup does more work → load imbalance. Combine kernel doing causal is balanced-ish and simple. But combine kernel then needs Q, K_Extend, V_Extend — code duplication of the causal loop. Eh, it's ~20 lines. Alternatively: run the causal stage into partial slot as well? I.e., kernel A with chunk index = num_chunks does the causal stage, writing partial for that "chunk". Then combine is uniform. But grid becomes uneven; extra launch dim of size num_chunks+1 where last does causal. That's neat: chunk id s in [0, S); if s == S-1 ... hmm, but chunk S-1 also handles a prefix slice.

Cleaner: grid dim = S+1 where program with s < S handles prefix chunk s, program s == S handles the causal stage (and it's cheap). Combine kernel merges S+1 partials. Load imbalance: causal work is small relative. For Lq=256, causal per tile = 256 tokens vs prefix chunk 32768/S. If S=8, chunk=4096 → causal is 1/16 of it. Fine.

Actually careful: for a m-tile, the causal loop goes from 0 to (tile+1)*BLOCK_M, and only rows in that tile participate causally... rows before the tile see nothing from causal. Right.

I'll go with S+1.

Now the combine kernel: for each (tile, head) [and batch], load partial acc [S+1, BLOCK_DV] fp32, e_max [S+1], deno [S+1]. Compute global max over m_i (finite), weights, output. Grid = (tiles_total_padded, heads) with batch? Batch handling: with batch_size possibly >1, grid = (batch, tiles, heads) or compact. Let's keep grid = (batch_size, num_tiles_max, head_num) for the combine, and for kernel A grid = (batch_size, num_tiles_max, head_num * S)? Hmm. Let's define grids:

Kernel A grid: (batch_size * num_m_tiles, head_num, S+1)? Triton grid dims max: dim0 large. Use grid = (batch_size, num_m_tiles, head_num*(S+1))? Order matters for locality but fine. Let me use program_id(0)=batch/seq? Let's mimic: grid = (batch_size, num_tiles, head_num * (S+1)) — dim2 limited? Triton grid dims up to 2^31 for dim0, 65535 for others. head_num*(S+1) small. OK.

Actually for locality maybe (num_tiles*batch, head_num, S+1). Whatever.

Buffers: partial_acc: shape [batch, num_tiles, head_num, S+1, BLOCK_DV] fp32. partial_ml: [batch, num_tiles, head_num, S+1, 2] fp32. Allocate with torch.empty. Size for Lq=256, S=8: 1*4*32*9*128*4 = 590 KB. Fine.

Wait — but rule 3 says only torch.empty etc. in launch code. Yes allowed.

Also must be careful: the partial buffers are per-call allocated; that's allowed.

Split selection: choose S = number of prefix chunks. Want total workgroups ≈ several × 96 CUs. total = batch * tiles * heads * (S+1). Also each chunk should be at least a few BLOCK_N to amortize, and chunk size a multiple of BLOCK_N.

Let prefix_len = cur_seq_len_prefix (per request, but batches vary...). For simplicity require uniform: use max prefix length. Since all three benchmark cases have batch_size=1, and other shapes fall back... but rule 4 says other shapes must be correct — falling back to original kernel is allowed (1.00x, no penalty). So I'll add a fast path gated on conditions, else original kernel. But better to make the fast path general (batch>1 works with per-request prefix lengths and masking). Let's just handle general batch with masking: chunk covers [s*CHUNK, (s+1)*CHUNK) ∩ [0, prefix_len). Programs beyond prefix do nothing but still write partials with e_max=-inf... they'd write e_max=-1e20? We can write zeros/-inf and deno=0, and combine handles. Or just early-return without writing — but then combine reads garbage. So must write. Use torch.empty → must initialize all entries. So each program writes its partial even if empty (e_max=-inf, deno=0, acc=0). Fine.

Hmm — but "不许有 NaN": exp(-inf - (-inf)) = NaN if global is -inf. Global m from causal stage: rows attend to self so at least one finite. But for invalid rows (mask_m false), global stays -inf → exp gives NaN → but store masked. NaN in masked lanes is fine (not stored) but could it propagate? We compute per-row; masked rows produce NaN, stored masked out. OK. But to be safe use row_max_fixed = -1e20 trick in combine too: global = max over partials and causal e_max, then global = where(global==-inf, -1e20, global)? Actually if all -inf, deno=0 → no_kv → output 0. Let's clamp: gmax = max(...); then use tl.where(gmax == -inf, -1e20, gmax)? Then exp(-inf - (-1e20)) = 0 → sum=0 → no_kv → output 0. Good, avoids NaN.

Hmm, actually simpler: in kernel A store e_max always as finite via the -1e20 clamp? No: if I clamp -inf to -1e20 and combine takes max, weights exp(-1e20 - gmax) = 0 when gmax finite. If all are -1e20 (empty prefix) and causal has finite m, fine. If causal also -1e20 (impossible for valid rows), deno=0 → output 0. Never NaN. Let's do that: store e_max clamped to -1e20 min. Actually careful: a chunk with some valid tokens has row_max finite; row_max_fixed clamps only when row_max==-inf. Good. Then in combine, weights = exp(m_i - gmax) where gmax ≥ -1e20; exp of very negative = 0. No NaN. 

Now BLOCK_N and num_stages. To improve memory throughput we want software pipelining: num_stages=2 or 3 with BLOCK_N=64, D=128: K tile 64×128 bf16 = 16KB, V same → 32KB per stage. Shared limit 65536. num_stages=2 → 64KB, too tight with q also. Hmm, q is loaded to registers not shared (Triton may put in shared for dot). Original uses 16384 bytes with BLOCK_M=64,BLOCK_N=64,D=128, num_stages=1. 

Let's keep BLOCK_N=64, num_stages=1 but rely on many workgroups for latency hiding (96 CUs × multiple waves). With 4 warps per workgroup and 96 CUs, we can have many workgroups resident. Actually occupancy limited by registers (106 spills currently!). Register spills are bad. Let's reduce BLOCK_M to 16 for small Lq which reduces register pressure a lot? The accumulator is BLOCK_M × BLOCK_DV = 64×128 fp32 = 8192 floats / (4 warps × 32 lanes) = 64 regs/lane just for acc. Plus q 64×128 bf16 = 32 regs. That's the spill cause. With BLOCK_M=16: acc = 16×128/128 lanes = 16 regs. Much better.

So for Lq=16: BLOCK_M=16, BLOCK_DV=128, acc 16 regs, q 8 regs. Nice. num_warps=4 (128 lanes) or 2? With 16 rows and BLOCK_N=64... The dot 16×128 @ 128×64: with wave64? Triton on RDNA3 uses wave64 for matrix ops (mfma m16n16k16 with wave64? Actually AMD wave64 mode). Let's use num_warps=4.

Hmm, we can't test, so let's be moderate.

Let me now decide the split count formula:

For each case, target workgroups ≈ 96 × 2 = 192 to 96 × 4.
- Lq=16: tiles=1 (BLOCK_M=16), heads=32 → 32 base. S+1 = 8 → 256. chunk = 4096.
- Lq=64: same → 256.
- Lq=256: tiles=4 → 128 base; S+1=4 → 512; chunk=8192.

Hmm, for 256 maybe better: increase tiles? Traffic scales with tiles. Let's set S = clamp(target_workgroups / base, 1, prefix//BLOCK_N). Let target = 192 or 256. Let's compute S = max(1, min(prefix_len // BLOCK_N, ceil(TARGET/base)))? With TARGET=256:
- Lq=16: base=32 → S=8 → 288 wgs (with causal slot, 32*9=288). chunk = ceil(32768/8)=4096.
- Lq=256: base=128 → S=2 → 384 wgs, chunk=16384.

Hmm for 256, 536MB traffic / (say 400 GB/s) = 1.34 ms → 3.1x. For 16: 134MB/400 = 0.34ms + overhead → maybe 0.5ms → 6x. Geomean ~ (6*6*3.1)^(1/3) ≈ 4.7. 

But is 400 GB/s achievable with 288 workgroups each reading 16.8/8=2.1 MB? Each workgroup with num_stages=1 does: load K tile (16KB) → dot → load V → dot, serialized. Latency per iteration maybe ~1-2 µs? Hmm. 4096/64 = 64 iterations per workgroup. If each iteration takes ~200ns latency-bound → 12.8 µs... no way, that's way too slow. Let's compute: 64 iterations × 32KB = 2MB per workgroup. 288 workgroups × 2MB = 576MB? Wait that's wrong: 288 workgroups... let me recount. Per (head, tile, chunk) workgroup reads chunk_len × 128 × 2 bytes × 2 (K,V) = 4096×128×2×2 = 2.1 MB. Number of such = 32 heads × 9 slots (8 chunks + 1 causal) → 8 real chunks × 32 = 256 workgroups × 2.1MB = 537 MB. Hmm! I earlier said 134 MB but that counted unique data (8 kv heads). With 32 query heads each reading its kv head's slice, traffic is 4× the unique = 537 MB. Right — L2/Infinity cache won't help much since different query heads run at different times... though actually with 4 query heads per kv group scheduled, maybe some cache hits.

So without grouping, min time = 537MB/794GB/s = 0.68 ms. Best speedup for Lq=16 ≈ 3.118/0.68 = 4.6x if we hit peak. Realistically 60% → 1.1ms → 2.8x.

With grouping (kv_group_num=4), traffic = 134 MB → 0.17 ms at peak. Then compute becomes relevant: flops = 2 × 2 (QK,PV) × Lq × prefix × heads × dim = for Lq=16: 4*16*32768*32*128 = 8.6 GFLOP... wait: 2*2*16*32768*32*128 = 2*2=4; 4*16*32768 = 2.1M; ×32 heads ×128 = 8.6 GFLOP. W7900 bf16 dense ~ 300 TFLOPS? Actually W7900 ~ 61 TFLOP FP16 with FP32 accum? W7900: 122 TFLOPS FP16 (2x FP32?)... Let's say ~150 TFLOPS achievable-ish 50% → 75 → 0.11ms. So grouping gives ~0.3ms → 10x. Big.

But grouping is significantly more complex. Hmm. Given 10 rounds and we're at "original" speed, maybe do it stepwise: Round 1: split-K without grouping. Round 2: add grouping.

Given the answer format (one SEARCH/REPLACE block set per round), let me do Round 1 = split-K (flash-decoding) with two kernels. Then iterate.

Actually, maybe I can do grouping fairly easily using the "rows = BLOCK_M * kv_group_num" trick. Let's think:

Q layout: [tokens, heads, dim], stride_qh = head stride. For a kv group g (kv head index h_kv), query heads h = h_kv*G + j, j in [0,G). We want a q tile of shape [BLOCK_M*G, D] where row r = m*G + j maps to token (start + m) and head (h_kv*G + j). Offsets: token_offset = (start + cur_block_m*BLOCK_M + m) * stride_qbs + (h_kv*G + j)*stride_qh. With r = m*G+j: m = r//G, j = r%G. That's a division per row but fine (computed once, small). Load mask: m < Lq_tile.

Then causal mask depends on m = r//G.

K/V loads identical.

acc: [BLOCK_M*G, BLOCK_DV].

For Lq=16, G=4 → 64 rows, BLOCK_N=64: same shapes as original but with shared K/V → 4x fewer workgroups needed but each 4x... wait no: workgroups = 8 kv heads × tiles × splits. Each does 4x the compute of one query-head program. Total compute same, total memory 4x less. 

Register pressure: acc 64×128 fp32 = 8192 /128 lanes = 64 regs. Spills likely. Could use BLOCK_M=8 for Lq=16 → 32 rows. Hmm, BLOCK_M=8 with BLOCK_N=64: dot 32×128@128×64.

Honestly without testing, risky. Let me still go stepwise: Round 1 split-K plain. That alone should give a decent speedup (maybe 2-3x). Then Round 2 add grouping.

Actually, wait. Let me reconsider: maybe simpler big win without splitting: just increase parallelism by having each workgroup handle a subset... no, splitting is the only way to use more CUs given 32 heads.

Alternatively: grid over (head, chunk) where each program handles the FULL m-tile... yes that's what split-K is.

OK let me write the code.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    Partial_Acc, Partial_ML,   # [tiles_total? ...]
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    ... strides ...,
    batch_size,
    Lq, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N,
    NUM_SPLITS: tl.constexpr,
    DO_CAUSAL: tl.constexpr,   # whether this program handles causal
):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    split_id = tl.program_id(2)
    ...
```

Hmm I need head and split. Let's set grid = (batch_size, num_tiles * head_num, NUM_SPLITS + 1). Then program_id(1) → cur_head = pid1 % head_num? or // tiles. Let's do: cur_block_m = pid1 // head_num; cur_head = pid1 % head_num. Hmm need head_num as runtime arg. Fine.

Actually let's keep grid dims: (num_tiles, batch_size, head_num*(S+1))? I'll do: grid = (batch_size, num_m_tiles, head_num * (S+1)); pid0=batch(seq), pid1=tile, pid2 = head*(S+1) + split. Then split_id = pid2 % (S+1), cur_head = pid2 // (S+1). S+1 constexpr. Good, avoids runtime division by head_num.

Wait, but batch and tiles ordering: original grid axis0 = batch. Keep.

Partial buffer layout: index by ((cur_seq * num_tiles + cur_block_m) * head_num + cur_head) * (S+1) + split, then dim. Let PAD_ML stride 2. Need num_tiles and head_num as runtime args. Let's just pass num_m_tiles as a runtime int and head_num too. Or flatten: pass "PART_TILE_STRIDE" etc. Simplest: compute offsets with num_tiles (runtime) and head_num (runtime).

partial_acc shape: torch.empty((batch_size*num_tiles*head_num*(S+1), BLOCK_DV)) fp32? Actually BLOCK_DV must be constexpr-known for store shape; buffer last dim = BLOCK_DV (Lv padded). Let's allocate [total, BLOCK_DV].

Hmm, allocating BLOCK_DV = next_pow2(Lv) may waste if Lv=96 → 128. Fine.

partial_ml: torch.empty((total, 2)).

Combine kernel:
grid = (batch_size, num_tiles, head_num). Each program:
- loads q tile, does causal loop (BLOCK_M rows), gets acc_c, deno_c, e_max_c (fp32, e_max as running max).
- loads partial for splits 0..S-1: loop s in range(NUM_SPLITS): m_s, l_s, acc_s.
  Vectorized: offs_s = tl.arange(0, BLOCK_S) where BLOCK_S = next_pow2(S), mask offs_s < S; load ml [BLOCK_S, 2] and acc [BLOCK_S, BLOCK_DV] → 2D load. Then gmax = max over s and causal e_max; weights...

Let me do it vectorized with BLOCK_S. acc partials [BLOCK_S, BLOCK_DV] load = S×128 floats. For S=8: 1024 floats. Fine.

gmax = maximum(causal_e_max, tl.max(m_all, 1))  → [BLOCK_S] then max → [BLOCK_M]? Careful shapes: causal e_max is [BLOCK_M] (rows). partial m is [BLOCK_S] shared across rows (since split doesn't depend on row). Wait — e_max per row per split: row_max within the chunk differs per row! Yes! e_max is per (row, split). So partial_ml must be [BLOCK_M] per split too. Ugh, that's more memory: BLOCK_M × S values. Fine, small (64×8).

So partial_ml layout: [total_rows? ...]. Let's index: partial_ml[((cur_seq*num_tiles + tile)*head_num + head)*(S+1)*BLOCK_M + split*BLOCK_M + row]. Size = batch*tiles*heads*(S+1)*BLOCK_M floats ×2. For Lq=256: 1*4*32*9*64*2*4B = 590KB. OK.

Alternatively store ml as [.., (S+1)*BLOCK_M, 2]. Let's just use two separate tensors ml_max and ml_sum, each [.., (S+1), BLOCK_M]. Or one tensor with stride. I'll use one tensor P_ML with shape [total, 2, S1, BLOCK_M]? Simpler: allocate P_ML = torch.empty((total*2, S1*BLOCK_M)) hmm.

Let me define: P_ML shape [total, 2, SPLITS1 * BLOCK_M] where index = ((row_base*2 + which) * (SPLITS1*BLOCK_M)) + split*BLOCK_M + row_offset. And P_ACC shape [total, SPLITS1*BLOCK_M? ...] wait acc is per row too!

Hold on. acc per (row, split, dim). But each program handles BLOCK_M rows... For a given split, rows in the tile are the same BLOCK_M rows. So P_ACC[base, split, row, dim] — that's [total, S1, BLOCK_M, BLOCK_DV] floats = for Lq=256: 1*4*32*9*64*128*4B = 37.7 MB! Too big. Hmm. That's 37MB of writes+reads = 75MB traffic → 0.1ms at peak, acceptable-ish but allocation is heavy and it hurts.

Hmm wait, but do we need per-row acc for every split? Yes, in flash-decoding each split produces its own partial output for all rows. That's the standard cost. With BLOCK_M=64, S=8, heads=32, tiles=4: 4*32*9*64*128*4 = 37.7MB. The K/V read is 537MB, so 75MB extra ~ 14% overhead. Acceptable but not great. Reducing BLOCK_M to 16 for Lq=16 helps: 1*1*32*9*16*128*4 = 2.4MB. Good. For Lq=256, BLOCK_M=64 gives 37MB. Could use BLOCK_M=32 → tiles=8 → 75MB. Worse. Keep 64.

Alternatively, normalize per split: store acc/deno (weighted average) plus m and l. Same size. Doesn't help.

Alternative approach avoiding partial-output memory: two-pass? No.

OK, accept. For Lq=256: 37.7MB write + read. Traffic total 537+75 = 612MB → 0.77ms at peak. Original 4.146 → up to 5x.

Hmm, alternatively for the 256 case, we could reduce redundant prefix reads across m-tiles by grouping heads... later.

Actually wait. Let me reconsider: is there a smarter option for Lq=256 — process all 4 m-tiles in one program with BLOCK_M=256? acc = 256×128 fp32 = 32768 floats/128 lanes = 256 regs/lane. Too much. With 8 warps (256 lanes) = 128 regs/lane just acc, plus q (256×128 bf16 = 64 regs). Likely spills. Not now.

Let me now write the actual code.

```python
@triton.jit
def _extend_split_fwd_kernel(
    Q_Extend, K_Extend, V_Extend, O_Extend,
    K_Buffer, V_Buffer,
    P_Acc, P_ML,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_obs, stride_oh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_m_tiles, head_num,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SPLITS1: tl.constexpr,   # number of split slots including the causal one
):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    pid2 = tl.program_id(2)
    split_id = pid2 % SPLITS1
    cur_head = pid2 // SPLITS1
    cur_kv_head = cur_head // kv_group_num

    seq_q_start = tl.load(qo_indptr + cur_seq)
    seq_q_len = tl.load(qo_indptr + cur_seq + 1) - seq_q_start
    seq_kv_start = tl.load(kv_indptr + cur_seq)
    seq_kv_len = tl.load(kv_indptr + cur_seq + 1) - seq_kv_start

    if cur_block_m * BLOCK_M >= seq_q_len:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < seq_q_len
    mask_d = offs_d < Lq

    offs_q = ((seq_q_start + cur_block_m*BLOCK_M + offs_m[:,None]) * stride_qbs
              + cur_head*stride_qh + offs_d[None,:])
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:,None] & mask_d[None,:], other=0.0)

    base = ((cur_seq * num_m_tiles + cur_block_m) * head_num + cur_head)
    # partial slot offset
    ml_off = base * (2 * SPLITS1 * BLOCK_M)
    acc_off = base * (SPLITS1 * BLOCK_M * BLOCK_DV)

    e_max = tl.zeros([BLOCK_M], tl.float32) - float("inf")
    deno = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], tl.float32)

    offs_n = tl.arange(0, BLOCK_N)

    if split_id < SPLITS1 - 1:
        # prefix chunk
        chunk = (seq_kv_len + SPLITS1 - 1) // SPLITS1   # ceil
        # round chunk up to multiple of BLOCK_N for aligned loads
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        start = split_id * chunk
        end = tl.minimum(start + chunk, seq_kv_len)
        for start_n in range(start, end, BLOCK_N):
            ...
    else:
        # causal
        ...
```

Hmm: dynamic loop bounds `range(start, end, BLOCK_N)` — Triton supports dynamic range with runtime values. Yes.

Note `tl.multiple_of(start_n, BLOCK_N)` — with dynamic start, start is multiple of BLOCK_N since chunk is rounded. Good, but I'll keep the hint.

Wait, there's a subtlety: rounding chunk up to BLOCK_N multiple might make some splits empty when seq_kv_len is small; fine (they write zeros/-inf).

But also: if seq_kv_len is 0, chunk = 0 → start=0, end=0 → loop doesn't run → writes -inf/0. Good.

Now the store:
```
    tl.store(P_Acc + acc_off + split_id*(BLOCK_M*BLOCK_DV) + offs_m[:,None]*BLOCK_DV + offs_dv[None,:], acc, mask=mask_m[:,None] & mask_dv[None,:])
```
But for masked-out rows we store garbage from empty torch.empty — combine masks them anyway (mask_m). But rule 5: "不许读到没写过的内存" — reading uninitialized memory with a mask... The load in combine uses mask so no actual read. Fine. But to be safe, store without mask on rows (mask only on d)? Storing full BLOCK_M rows is fine since buffer is sized for it and we always write. Actually the `if cur_block_m * BLOCK_M >= seq_q_len: return` skips writing — but those tiles are also never read in combine (combine returns early too). Hmm, combine grid includes those tiles; it will return early as well. OK consistent.

Let's just store with mask_m (rows) and mask_dv (d). Combine loads with same mask. Fine — masked loads don't touch memory.

Hmm, but P_ML store: shape [BLOCK_M] per (base, which, split). Let me store:
```
    ml_base = base * (2*SPLITS1*BLOCK_M) + split_id*BLOCK_M + offs_m
    tl.store(P_ML + ml_base, e_max)
    tl.store(P_ML + ml_base + SPLITS1*BLOCK_M, deno)
```

Combine kernel:

```python
@triton.jit
def _extend_reduce_kernel(
    Q_Extend, K_Extend, V_Extend, O_Extend,
    P_Acc, P_ML,
    qo_indptr,
    sm_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_obs, stride_oh,
    num_m_tiles, head_num,
    Lq, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, SPLITS1, BLOCK_S,
):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    cur_head = tl.program_id(2)
    ...
    if cur_block_m*BLOCK_M >= seq_q_len: return
    # causal part
    ... same as stage 2 of original ...
    # then merge splits
    offs_s = tl.arange(0, BLOCK_S)
    mask_s = offs_s < SPLITS1 - 1
    base = ...
    ml = tl.load(P_ML + base*(2*SPLITS1*BLOCK_M) + offs_s[:,None]*BLOCK_M + offs_m[None,:], mask=mask_s[:,None] & mask_m[None,:], other=-inf)  # [BLOCK_S, BLOCK_M]
    ml2 = same + SPLITS1*BLOCK_M, other=0.0
    gmax = tl.maximum(tl.max(ml,0), e_max)   # [BLOCK_M]
    gmax = tl.maximum(gmax, -1e20)
    w = tl.exp(ml - gmax[None,:]) * mask? -> exp(-inf - finite) = 0 good
    l = tl.sum(ml2 * w, 0)
    accs = tl.load(P_Acc + base*(SPLITS1*BLOCK_M*BLOCK_DV) + offs_s[:,None,None]... )
```
Loading acc as [BLOCK_S, BLOCK_M, BLOCK_DV] 3D — Triton supports 3D. Size BLOCK_S×BLOCK_M×BLOCK_DV = 8×64×128 = 65536 floats = too many registers! 512 KB. No good.

Better: loop over splits sequentially in the combine kernel:
```
    for s in range(0, SPLITS1-1):
        m_s = tl.load(P_ML + ... + s*BLOCK_M + offs_m)   # [BLOCK_M]
        l_s = tl.load(...)
        a_s = tl.load(P_Acc + ... + s*BLOCK_M*BLOCK_DV + offs_m[:,None]*BLOCK_DV + offs_dv[None,:])  # [BLOCK_M, BLOCK_DV]
        # online merge into (e_max, deno, acc)
```
Two-pass? We need gmax before weighting. Options: use online softmax merge (running max) — standard:
```
        n_e = tl.maximum(e_max, m_s)
        re = tl.exp(e_max - n_e); rs = tl.exp(m_s - n_e)
        deno = deno*re + l_s*rs
        acc = acc*re[:,None] + a_s*rs[:,None]
        e_max = n_e
```
Starting from the causal part's (e_max, deno, acc). That's clean and avoids 3D. Register: acc [BLOCK_M, BLOCK_DV] + a_s [BLOCK_M, BLOCK_DV] = 2×64 regs = 128. Hmm spills for BLOCK_M=64. Could reduce by normalizing... but fine, spills in a light kernel are OK-ish.

Alternatively, first compute global max by a quick loop over m_s only (cheap: SPLITS1 loads of [BLOCK_M]), then a second loop loading acc and doing weighted sum with a single accumulator. That's 2 passes over P_ML (tiny) and 1 pass over P_Acc with only one acc register set. Better. Let's do that:

```
    gmax = e_max  # from causal
    for s in range(0, SPLITS1-1):
        m_s = tl.load(...)
        gmax = tl.maximum(gmax, m_s)
    gmax = tl.maximum(gmax, -1e20)
    deno = deno_c  # causal deno, but need rescale: causal e_max -> gmax
    acc = acc_c * tl.exp(e_max_c - gmax)[:,None]
    deno = deno_c * tl.exp(e_max_c - gmax)
    for s in range(0, SPLITS1-1):
        m_s = tl.load(...)  # reload, cheap
        l_s = tl.load(...)
        w = tl.exp(m_s - gmax)
        deno += l_s * w
        a_s = tl.load(P_Acc ...)
        acc += a_s * w[:,None]
```
Reload m_s: we could store the split maxima into registers... can't index dynamically. Just reload (L2 cached).

Hmm, but careful about -inf: m_s stored as -inf for empty splits. exp(-inf - gmax) = 0. Good since gmax ≥ -1e20 finite. But if gmax itself is -1e20 (all empty) then exp(-inf - (-1e20)) = exp(-inf) = 0. Good.

Now, the causal part in the reduce kernel duplicates stage 2. Fine.

Alternatively simpler: put causal into slot SPLITS1-1 in the split kernel (as I planned) and make the reduce kernel a pure merge. Then reduce kernel is much simpler and doesn't need Q/K/V extend. And the partial acc for the causal slot is written by the split kernel. That avoids duplicating causal code and avoids register pressure in reduce.

Cost: extra write+read of the causal partial ([BLOCK_M, BLOCK_DV] fp32 per tile/head) — small compared to prefix partials (1/S of them). Actually it adds 1/S to the partial traffic. With S=8 → 12% more. Meh, but code simplicity is worth it. Also load imbalance: the causal slot program finishes fast.

Hmm, but actually there's a subtlety: with SPLITS1 = S+1 slots and chunk = ceil(kv_len/S) rounded to BLOCK_N, the number of chunks might be < S for small kv_len (rounded up). E.g. kv_len=100, S=8, BLOCK_N=64: chunk = ceil(100/8)=13 → round to 64 → chunk=64. Then split 1 covers [64,100), splits 2..7 empty. Fine, correctness holds.

Let me make chunk = ceil(ceil(kv_len/S) / BLOCK_N) * BLOCK_N. Good.

So the reduce kernel handles slots 0..S (all SPLITS1 slots), all produced by kernel A. Nice and uniform.

Let me write reduce:

```python
@triton.jit
def _extend_reduce_kernel(P_Acc, P_ML, O_Extend, qo_indptr,
    stride_obs, stride_oh, num_m_tiles, head_num,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr, BLOCK_M: tl.constexpr, SPLITS1: tl.constexpr):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    cur_head = tl.program_id(2)
    seq_q_start = tl.load(qo_indptr + cur_seq)
    seq_q_len = tl.load(qo_indptr+cur_seq+1) - seq_q_start
    if cur_block_m*BLOCK_M >= seq_q_len: return
    offs_m = tl.arange(0,BLOCK_M); offs_dv=tl.arange(0,BLOCK_DV)
    mask_m = ...; mask_dv = offs_dv < Lv
    base = ((cur_seq*num_m_tiles + cur_block_m)*head_num + cur_head)
    # pass 1: global max
    gmax = tl.zeros([BLOCK_M], tl.float32) - float("inf")
    for s in range(0, SPLITS1):
        m_s = tl.load(P_ML + base*(2*SPLITS1*BLOCK_M) + s*BLOCK_M + offs_m, mask=mask_m, other=-inf)
        gmax = tl.maximum(gmax, m_s)
    gmax = tl.maximum(gmax, -1e20)   # avoid -inf-inf
    deno = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, BLOCK_DV], tl.float32)
    for s in range(0, SPLITS1):
        m_s = tl.load(...)
        l_s = tl.load(... + SPLITS1*BLOCK_M ...)
        w = tl.exp(m_s - gmax)
        deno += l_s * w
        a_s = tl.load(P_Acc + base*(SPLITS1*BLOCK_M*BLOCK_DV) + s*(BLOCK_M*BLOCK_DV) + offs_m[:,None]*BLOCK_DV + offs_dv[None,:], mask=mask_m[:,None]&mask_dv[None,:], other=0.0)
        acc += a_s * w[:,None]
    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    tl.store(O_Extend + ((seq_q_start + cur_block_m*BLOCK_M + offs_m[:,None])*stride_obs + cur_head*stride_oh + offs_dv[None,:]), (acc/deno_safe[:,None]).to(O_Extend.dtype.element_ty), mask=mask_m[:,None]&mask_dv[None,:])
```

Note the original stores `(acc/deno_safe[:,None]).T` with transposed offsets — weird, they store transposed layout?? Look: 

```
offs_o = (... + offs_m[:,None])*stride_obs + cur_head*stride_oh + offs_dv[None,:]
tl.store(O_Extend + offs_o.T, (acc/deno).T, mask=...)
```
Storing the transposed value at the transposed offset — that's identical to storing value at offset. It's a no-op transpose (probably to make the store contiguous in the original layout). Actually `O + offs_o.T` with value `.T` — element (i,j) of offs_o.T is offs_o(j,i) and value (i,j) is value(j,i). So it stores value[j,i] at address offs_o[j,i]. Same as direct. OK it's a no-op; I'll write it directly.

Also note: original o dtype is bf16 presumably; acc/deno is fp32 → tl.store auto-casts to pointer dtype. I'll cast explicitly.

Now, w = exp(m_s - gmax): if m_s = -inf and gmax finite → 0. l_s = 0 too. Fine.

Now kernel A: I need to handle the causal slot. Let me write:

```
    if split_id < SPLITS1 - 1:
        <prefix loop>
    else:
        <causal loop>
```
Both write partials.

Now register pressure in kernel A: prefix branch and causal branch each have their own acc? Triton will allocate max. Both use the same acc variable. Since it's an if/else on a runtime value, both branches are compiled; acc defined before. OK.

Actually with `if split_id < SPLITS1-1:` being a runtime condition, Triton handles it (both sides compiled). Fine.

Now sizing decisions in the launcher:

```python
def _get_split_config(Lq, Lv, prefix_len, head_num, kv_group_num, target_wgs=...):
```

Let me write in extend_attention_fwd:

```python
    BLOCK_DMODEL = triton.next_power_of_2(Lq)
    BLOCK_DV = triton.next_power_of_2(Lv)
    BLOCK_M = min(64, triton.next_power_of_2(Lq))  # maybe 32/16
    BLOCK_N = 64
    num_warps = 4
```

Hmm, for Lq=16, BLOCK_M=16: is a 16×128 @ 128×64 dot OK on Triton/AMD? min M for tl.dot is 16. Yes.

num_m_tiles = cdiv(max_len_extend, BLOCK_M).

Split count: 
```
    max_prefix = kv_indptr[-1] - kv_indptr[0]? 
```
Actually per-request prefix lengths vary; use max over requests. We have kv_indptr tensor on GPU; reading it to CPU requires .tolist() (a torch op, not in the allowed list... "启动代码里能调用的，只有原文件里出现过的、你自己定义的，和 torch.empty、zeros、full、arange、tensor 这类建张量的"). Hmm, the original uses extend_seq_lens_cpu for compaction. So there's a CPU-side list available for seq lens but not for kv lens. kv_indptr is a GPU tensor presumably. Using .cpu() might be disallowed/slow. Let's use a conservative bound: max possible prefix = number of kv_indices elements? kv_indices.shape[0] is total prefix tokens across the batch. Per-request prefix ≤ that. Hmm, chunk sizing based on total is wrong for batch>1.

Simplest: use `max_len_extend` and batch_size only, and choose SPLITS based on total work: base_wgs = batch_size * num_m_tiles * head_num. We need prefix length to size chunks. Use a heuristic: assume prefix ~ total_kv_tokens / batch_size (kv_indices.numel() // batch_size). That's exact if uniform. Since chunk boundaries are computed inside the kernel from the actual seq_kv_len (using SPLITS1-1 fixed), correctness doesn't depend on the estimate; only performance. 

So: SPLITS = clamp(ceil(target / base_wgs), 1, cap) where cap = something like max(1, (total_kv//batch//BLOCK_N)) to avoid tiny chunks. Let's set target = 96*4 = 384? Let's think:

Case Lq=16: BLOCK_M=16 → tiles=1, base=32. SPLITS = ceil(384/32)=12 → SPLITS1=13, chunk = ceil(32768/12)=2731→2752 (43 iters). wgs = 32*13=416. Hmm.

Actually more workgroups isn't always better; we want enough to saturate: 96 CUs, each workgroup 4 warps → 4 warps/CU is low occupancy. With ~2-4 workgroups per CU we get 8-16 warps. Let's target base_wgs*(SPLITS1) ≈ 96*4 = 384 → SPLITS1 ≈ 12.

But also consider: more splits = more partial traffic and more kernel-A launch overhead... small.

Case Lq=256: BLOCK_M=64, tiles=4, base=128 → SPLITS1=3 → SPLITS=2, chunk=16384. wgs=384. Partial traffic = 128*3*64*128*4 = 12.6MB. Fine.

Hmm, for Lq=256, prefix traffic 537MB dominates.

Now let me also reconsider BLOCK_M for Lq=16: with BLOCK_M=16, acc is 16×128. And BLOCK_N=64. The dot: [16,128]@[128,64] and [16,64]@[64,128]. On wave64 mfma m16n16k16, that's fine.

Actually maybe better for small Lq: BLOCK_N=128 to reduce loop iterations? K tile 128×128 bf16 = 32KB shared, ×2 stages... keep 64.

Let me now think about num_stages. Original uses num_stages=1 with 16KB shared. With BLOCK_M=16, BLOCK_N=64, D=128: q tile 16×128 bf16 = 4KB; k 64×128=16KB; v 16KB. num_stages=2 → ~40KB, under 65536. Pipelining could help a lot for latency hiding. But the loop body has two dots and a softmax; Triton's pipeliner on AMD... The original chose num_stages=1 with waves_per_eu=1, kpack=2, matrix_instr_nonkdim=16. Changing num_stages might improve. I'll set num_stages=2 for the split kernel? Risk: shared memory overflow → compile error, which I'd catch in the "体检" step. Let me be moderate: keep num_stages=1 for round 1 (safe), and try 2 later. Hmm, but with only latency hiding from many workgroups, we might be fine.

Actually, with 416 workgroups on 96 CUs, ~4.3 workgroups per CU, 4 warps each = 17 warps per CU (of 64 max wave slots? RDNA3 CU has up to 32 waves... but with 4 waves per workgroup and VGPR usage high). Should be enough to hide some latency.

Hmm, wait. Important: RDNA3 Triton with num_warps=4 → uses wave64? Triton on AMD typically uses wave64 for matrix_instr. 4 warps × 64 lanes = 256 lanes.

Let me reconsider the register spills: 106 VGPR spills in the original. With BLOCK_M=16 the acc is 4x smaller → likely no spills. Good.

Now, another important consideration: the `if cur_block_m * BLOCK_M >= seq_q_len: return` early return. Fine.

One more: when SPLITS1 == 1 (small prefix or big base), the split kernel + reduce is pure overhead. Should we fall back to the original single kernel when SPLITS==1? Yes: if computed SPLITS == 1, use the original path. Good idea.

Also fallback conditions: only use fast path when Lq == Lv? Not needed. Let's gate: use fast path if batch_size <= some and BLOCK_DMODEL <= 256 and Lv <= 256 (to bound shared mem)? Original handles arbitrary via next_power_of_2. Keep the same gating as original for D. Let's just always try the fast path when SPLITS>1 and BLOCK_DMODEL/BLOCK_DV ≤ 256? Actually original had no such cap and works. I'll add fast path unconditionally when SPLITS>1 (kernel is generic).

Wait, one thing: the fast path writes partials with BLOCK_DV = next_pow2(Lv), and Lv might not be pow2 → mask_dv handles.

Also dtype: P_Acc fp32.

Let me now also double check the causal branch code in kernel A: it uses K_Extend/V_Extend with cur_seq_extend_start_idx. Same as original stage 2. And applies qk *= sm_scale (no k_scale). Yes.

And the prefix branch applies k_scale to qk and v_scale to acc (as original). Keep exactly to preserve numerics.

Numerics: The result differs slightly from original (different summation order) but must be within 1.2x RMSE of fp64 reference — online softmax with fp32 accumulate is fine, actually usually better.

Careful about one numerical detail: original computes `acc = acc * re_scale[:,None] + dot * v_scale`. In my split version, I apply v_scale per chunk then combine — same thing (linear). Fine.

Now: is `tl.exp` on -inf - finite = -inf → exp = 0? Yes, exp(-inf)=0. But if m_s = -inf and gmax = -inf... we clamp gmax ≥ -1e20 so gmax finite. But m_s could be -inf and gmax = -1e20 → -inf - (-1e20) = -inf → 0. Good. And e_max stored in the kernel: I store the raw e_max which could be -inf (initialized). Let me clamp at store: `e_max_st = tl.maximum(e_max, -1e20)`? Hmm but if a row has real max -1e20... only in degenerate cases. Actually row_max_fixed = -1e20 when the chunk is all-masked for that row; then n_e_max = max(-1e20, e_max). So e_max ≥ -1e20 after the first iteration if any iteration ran... no: if the loop never runs (empty chunk), e_max stays -inf. And in the causal branch, rows entirely masked? Every valid row attends to itself, so at least one finite value → e_max finite. But if Lq rows beyond seq_q_len (masked), e_max = -inf.

So I'll store `tl.where(tl.math.isinf(e_max), -1e20, e_max)`? Simpler: `e_st = tl.maximum(e_max, -1e20)`. Hmm, -1e20 vs real values: if a real row_max is like -1e20... impossible with sane data (scores are bounded). Actually qk could be -1e20 only from row_max_fixed. Fine. Use tl.maximum(e_max, -1e20).

Wait but there's an issue: if e_max = -1e20 for a chunk and deno=0, then w=exp(-1e20 - gmax)=0 → contributes nothing. Good.

Now let me write the whole thing.

Also need to keep the original `_fwd_kernel` for fallback. Yes keep it.

Let me write the code.

```python
@triton.jit
def _extend_split_kernel(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    P_Acc, P_ML,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    num_m_tiles, head_num,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    pid2 = tl.program_id(2)
    split_id = pid2 % SPLITS1
    cur_head = pid2 // SPLITS1
    cur_kv_head = cur_head // kv_group_num

    seq_q_start = tl.load(qo_indptr + cur_seq)
    seq_q_len = tl.load(qo_indptr + cur_seq + 1) - seq_q_start
    seq_kv_start = tl.load(kv_indptr + cur_seq)
    seq_kv_len = tl.load(kv_indptr + cur_seq + 1) - seq_kv_start

    if cur_block_m * BLOCK_M >= seq_q_len:
        return

    base = (cur_seq * num_m_tiles + cur_block_m) * head_num + cur_head
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < seq_q_len
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    if split_id < SPLITS1 - 1:
        offs_q = ((seq_q_start + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
                  + cur_head * stride_qh + offs_d[None, :])
        q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        offs_n = tl.arange(0, BLOCK_N)
        chunk = (seq_kv_len + SPLITS1 - 1) // SPLITS1
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        lo = split_id * chunk
        hi = tl.minimum(lo + chunk, seq_kv_len)
        for start_n in range(lo, hi, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < hi   # actually < seq_kv_len; hi<=seq_kv_len so same
            ...
```
Careful: mask_n should be (start_n+offs_n) < seq_kv_len. Using hi works since hi = min(lo+chunk, seq_kv_len) and within the loop start_n < hi so start_n+BLOCK_N could exceed hi → need mask < hi which equals... if hi == lo+chunk < seq_kv_len, then the loop's last iteration start_n ≤ hi-1 and start_n+offs_n < hi correctly masks the chunk boundary. And seq_kv_len ≥ hi. So mask_n = (start_n+offs_n) < hi is correct (equivalent within range). Use `< hi`. Hmm, but if hi = seq_kv_len, same. OK use hi.

Actually careful: `tl.multiple_of(start_n, BLOCK_N)` — the hint requires start_n be a multiple; lo is a multiple of BLOCK

Considering the limited time by the user, I have to give the solution based on the thinking directly now.