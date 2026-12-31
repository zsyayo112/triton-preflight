We need to improve the kernel. Let me think about the problem.

Setup: single request, bf16, 32 query heads, 8 KV heads, head dim 128, prefix 32768 tokens, new tokens 16/64/256. Grid currently: batch=1, heads=32, ceil(new/BLOCK_M=64) blocks => 32 workgroups for 16/64, 128 for 256.

The kernel is memory bound reading K and V buffers (each 32768 × 8 heads × 128 dim × 2 bytes = 67 MB per K/V; reading each K/V once... but each of 32 heads with kv_group=4 reads its kv head. Actually per kv head, 4 query heads each read the same K/V => 4x redundancy unless grouped. Original: 43 GB/s effective over 3.1ms... Let's compute: K+V total = 2 × 32768 × 8 × 128 × 2 bytes = 134 MB. Read once per query head that maps... each of 32 programs reads 32768×128×2×2 = 16.8 MB (K and V for one kv head) => 32 × 16.8MB = 537 MB / 3.1ms = 173 GB/s. Hmm they said 43 GB. Whatever — the point: with only 32 workgroups on 96 CUs, utilization is low and bandwidth is far below 794 GB/s.

Key optimization opportunities:

1. **Flash-decoding style split-K over the prefix**: split the 32768 prefix into chunks, each program computes partial attention, then combine. That increases parallelism: 32 heads × splits. For new tokens 16/64, grid is only 32 blocks; with 4-8 splits we'd get 128-256 workgroups. But we need a combine kernel and extra memory for partial outputs and LSE. That's allowed (we can allocate tensors with torch.empty). This is the classic decode optimization.

2. **Reduce register spilling**: 106 VGPR spills reported. BLOCK_M=64, BLOCK_N=64, BLOCK_DMODEL=128, BLOCK_DV=128 with 4 warps. q is 64×128 fp... loaded bf16. acc is 64×128 fp32 = 8192 floats / (4 warps × 64 lanes) = 32 registers... hmm 64×128 = 8192 elements over 256 threads = 32 regs. Plus k 128×64 etc. Actually reducing BLOCK_N or using different config could reduce spills.

3. **For the 16/256 token cases**, note the dominant cost is the prefix loop. 

Actually the biggest win: memory bandwidth. Reading 537 MB at 794 GB/s takes 0.68 ms. Currently 3.1 ms for 16/64 tokens. So there's ~4.5x headroom if we can saturate bandwidth. But wait — with kv_group_num=4, each kv head's K/V is read by 4 different programs (different query heads). Could we instead process all 4 query heads of a group in one program? That would reduce memory traffic 4x: total 134 MB. At 794 GB/s = 0.17 ms. But then q per program would be 4 heads × BLOCK_M... that increases register pressure. Alternative: split-KV across programs to use all 96 CUs.

Hmm, but let's think about what limits the current kernel. 32 workgroups on 96 CUs: only 32 CUs busy (each WG = 4 warps; CU can hold multiple). Each workgroup reads 16.8 MB sequentially. Bandwidth per CU limited... 32 CUs pulling 537 MB in 3.1 ms = 173 GB/s. Single CU can typically pull maybe ~10-20 GB/s. So yes we're CU-limited.

With 256 tokens: 128 workgroups, 4.146 ms — 128 WGs × 16.8MB = 2.15 GB / 4.146 ms = 518 GB/s. Better but still under 794.

Strategy: Flash-decoding split along prefix. For new=16 or 64 tokens (1 block of M), split prefix into e.g. 8 chunks of 4096. Grid = 1 × 32 × 8 = 256 workgroups, then a combine kernel. Each workgroup reads 2.1 MB. That gives ~2.7x parallelism.

Also handle the causal part (new tokens) — the causal part is small relative to 32768, so we can assign it to one of the splits (e.g., the last split handles the triangular new-token part plus its prefix chunk), or handle it separately in the combine... Simplest: split the whole KV into chunks: chunk i covers prefix range, and the last chunk also covers the extend causal part. Or: keep the extend-causal computation in split 0 (or a dedicated extra split). Then combine.

Alternatively simpler approach: keep one kernel but group heads. Hmm.

Let me think about combine cost: partial outputs per split: for each query token (up to 256), each head (32), dim 128: fp32 = 256×32×128×4 = 4 MB, plus LSE. Combine kernel: 256×32 rows... small. Fine.

But is the added complexity worth it? Expected speedup: 3.1 ms -> maybe 0.9-1.2 ms => ~3x. Also for 256 tokens: currently 128 WGs; splitting into 4 chunks gives 512 WGs; traffic unchanged 2.15 GB, at near 794 GB/s => 2.7 ms... hmm only 1.5x. Unless we reduce traffic via head grouping.

**Head grouping**: process G=kv_group_num query heads per program, sharing K/V loads. For new=256: instead of 4 programs per (m-block, kv-head) each reading 16.8MB, one program reads once. Traffic drops from 2.15 GB to 537 MB. But then q tile is [BLOCK_M, G*128]? No — better: keep q tile [G, BLOCK_M?, ...]... Actually we can reshape: treat the 4 query heads as extra M dimension. Q layout: [total_tokens, head, dim], stride per token = 32×128. For fixed kv head group g, the 4 query heads are contiguous in memory: heads 4g..4g+3, each 128 dims => 512 contiguous values per token. So we can view Q as [tokens, 4×128] and load a tile of BLOCK_M tokens × 512? That's too wide for one dot.

Alternative: BLOCK_M tokens × per-head... Actually attention is per-head independent; to batch heads we'd do a block-diagonal... no.

Simpler: within one program, loop over the 4 query heads? That re-reads K/V unless we cache in registers/shared... can't cache 32768×128.

Alternative: interleave — treat "M dimension" as tokens but process 2 heads at once with q tile [2*BLOCK_M, 128] where rows alternate heads? The dot q@k^T works per row independently — rows of different heads all dot against same K! Yes! QK^T: each row of Q (a token-head vector) dots with all K columns. So we can stack multiple heads' rows into the M dimension, since the causal mask depends only on token index. And P@V similarly: each row's softmax weights dot with V. So stacking [head0 tokens; head1 tokens; ...] into a bigger M tile works perfectly, with mask depending on row's token position.

So: q tile = [BLOCK_M * G, 128] where G heads share K/V. With G=4 and BLOCK_M=16, tile is 64×128 — same size as now! And K/V loaded once for 4 heads. Traffic reduced 4x.

For the causal/extend part: mask depends on token index of each row: row r corresponds to head r//BLOCK_M? Or interleaved r % ... Let's define rows as token-major: row = m*G + g? Then offs token = block_start + row//G, head = g. Loading Q: Q_Extend + token*stride_qbs + head*stride_qh + d. We can compute per-row offsets easily.

But actually for the 16/64 token cases, M=64 already covers all tokens in one block with mask; the bottleneck is prefix reads. Head grouping reduces prefix reads by 4x: 537 MB total instead of 2.15... wait for new=16: currently 32 WGs each read 16.8 MB = 537 MB total. With G=4 grouping: 8 groups × 1 m-block = 8 WGs each reading 16.8 MB = 134 MB total. But only 8 WGs! Worse parallelism. So combine head grouping with split-KV: 8 groups × 8 splits = 64 WGs, each reads 2.1 MB, total traffic 134 MB. At 794 GB/s => 0.17 ms, plus overhead. That's potentially ~10x+. But with 64 WGs on 96 CUs, bandwidth maybe 60% => ~0.3 ms => 10x speedup. 

Hmm, but register pressure: q tile 64×128 bf16, same as current BLOCK_M=64. acc 64×128 fp32. Same as now (which spills 106 regs). Current config: BLOCK_M=64, BLOCK_N=64, D=128, 4 warps, spills 106. We might tune: BLOCK_M=32 with G=4 => 128 rows... hmm.

Let me think about total design more carefully, given constraints (must also handle other shapes correctly, fallback to original kernel for shapes we don't want to handle).

Given effort constraints, maybe simpler: keep kernel structure, add split-KV (flash decoding) with a combine kernel, and optionally head grouping. Let me consider expected gains and risk.

Simplest high-value change: **split-KV only**, no head grouping.

For new=16/64: 32 heads × S splits. With S=6 (32768/6≈5462... use BLOCK sizes): grid 192 WGs. Traffic 537 MB at say 500 GB/s => 1.07 ms vs 3.1 => ~2.9x. Hmm, but per-WG work: each WG reads 16.8/6=2.8 MB. 192 WGs across 96 CUs = 2 waves. Bandwidth maybe 400-600 GB/s. Speedup ~2.5-3x.

With head grouping (G=4) + splits: traffic 134 MB; grid 8×S. With S=12: 96 WGs, each 1.4 MB. Time ~ 134MB/600GB/s = 0.22 ms + combine overhead. ~10x. But combine kernel for 64 tokens × 32 heads... small.

Also there's the extend (causal) part: for new=256, extend part has 256 tokens per head; work: 256×256×128×2 flops... tiny compared to prefix 256×32768. Fine to fold into one split.

Let me now think about whether to write a new kernel or modify. I think writing a new specialized path for the common case and falling back otherwise.

Design of the fast path:

Conditions: batch_size == 1? Actually multi-request should also work but keep simple: fast path requires kv_group_num == 4? Or generally G = kv_group_num, and we set BLOCK_M such that BLOCK_M_eff = G * something. Hmm, but the row stacking requires care with masks.

Let me reconsider: maybe simpler and safer — **don't do head grouping; do split-KV with tuned block sizes and reduce spills**. Expected ~2.5-3x geomean. That's decent. But the task says "结果不许变差" and maximize. We have up to 10 rounds but each round I only get feedback... Actually as the assistant I need to produce the edit now; the harness will test. Let me aim for a strong but robust change.

Let me think again about the row-stacking head grouping — it's actually not that hard.

Kernel plan (fast path, single kernel + combine):

Phase A kernel `_fwd_kernel_split`: grid = (num_splits_total?, head_groups). Each program handles one (group g, split s). It computes over its KV chunk: partial acc [ROWS, 128] fp32 and m_i (row max), deno. Writes partial O to workspace [splits, tokens, heads, 128] fp32 and LSE or m+deno.

Phase B kernel: combine over splits: for each token, head: read splits' partials, combine with max/deno. Output bf16.

Handling the causal extend part: assign it to... Let's make splits cover prefix only in units, plus one extra "extend split" per group that processes the triangular new tokens. Simpler: total KV length for the sequence = prefix_len + new_len (extend tokens are at positions prefix_len + i causally). We can unify: define the KV sequence as: positions 0..prefix_len-1 map to kv_indices (buffer), positions prefix_len..prefix_len+new_len-1 map to K_Extend/V_Extend at rows cur_seq_extend_start_idx + (pos - prefix_len). But loading from two different tensors with gather... The buffer loads use kv_indices gather anyway (non-contiguous). We could handle extend part as a separate tail loop within the same program, like the original two-stage loop. Assign the extend stage to the LAST split (split s == num_splits-1)? But the last split also has its prefix chunk. Alternatively make num_splits cover prefix only, and add one extra program per group for the extend part. Grid = head_groups × (num_prefix_splits + 1)? With the causal structure, extend part for new=256 is BLOCK_M=64 → 4 m-blocks... hmm, if we stack heads the m dimension is tokens; for new=256 tokens with G=4 → rows=1024, too big. We'd tile M as well.

This is getting complicated. Let me reconsider: maybe handle grouping differently — instead of stacking heads in M, note that for small new_len (16, 64), the M dimension per head is small; stacking G heads gives BLOCK_M*G rows. For new=256, we'd have multiple M tiles anyway.

Alternative simpler approach to reduce traffic without row stacking: since kv_group_num=4 and heads=32, the redundancy factor is 4. But is bandwidth really the limit at 256 tokens? 518 GB/s already. Splitting to more WGs could get to ~700. Head grouping cuts traffic 4x, giving bigger wins.

Hmm, let me think about the actual measured numbers: "把历史的 K、V 各读一遍，折合每秒 43 GB" — they claim effective bandwidth 43 GB/s?? 537MB/3.1ms = 173 GB/s. Unless they count unique bytes: 134 MB / 3.1 ms = 43 GB/s. Yes, they count unique traffic (K,V read once each). So actual DRAM traffic might be 134 MB if L2 caches the redundant reads across the 4 heads! L2 on W7900 is 8 MB? Actually RDNA3... W7900 has 8MB Infinite Cache? No—Radeon PRO W7900 has 8MB... Hmm, gfx1100 has no huge cache; but L2 might be ~4-8MB. K for one kv head = 32768×128×2 = 8.4 MB. If the 4 heads' programs run concurrently and interleave... unlikely to hit cache well since each streams 16.8 MB. Actually if the 4 programs sharing a kv head execute in lockstep reading the same K/V, L2 could serve 3 of them. GPU scheduler: WGs launched in order; grid (1, 32, 1): program_id(1)=head. 32 WGs on 96 CUs all start simultaneously. The 4 heads sharing kv-head h are heads 4h..4h+3, likely co-resident. They'd roughly progress in lockstep, reading the same K/V chunks → L2 hits for 3 of 4. So effective DRAM traffic ≈ 134 MB, i.e., 43 GB/s effective. That means DRAM is NOT the bottleneck at all; we're limited by compute/per-CU throughput or register spills!

Interesting. 3.1 ms for 32 WGs each doing 32768/64 = 512 iterations of [64×128]@[128×64] dot + [64×64]@[64×128] dot. Flops per iteration: 2×64×64×128×2 = 2.1 MFLOP... per WG total: 512 × 2 × (2×64×64×128) = 512×2×1.048M = 1.07 GFLOP. 32 WGs → 34.4 GFLOP in 3.1 ms = 11 TFLOPS. W7900 bf16 peak ~ 77 TFLOPS (or 61?). So ~15% of peak. With only 32 of 96 CUs busy (each WG 4 warps = 1/4 of CU's 16? RDNA3 CU has 4 SIMD... wavefront64; Triton "warps" on AMD = wavefronts? num_warps=4 → 4 wavefronts of 64). A CU can host many wavefronts. With 1 WG per CU and num_stages=1, latency-bound.

So the main win is **more parallelism** (more workgroups), and **reducing register spills** (106 spills is a lot).

Also num_stages=1 means no pipelining of loads → memory latency exposed. Increasing num_stages could help a lot for the streaming loop. But shared memory: currently 16 KB (probably for k/v staging? with num_stages=1... hmm 16KB might be the q staging or dot operands). With num_stages=2, shared usage doubles maybe. Limit 64 KB.

Let me reconsider: the fundamental issue for new=16/64: 32 WGs only. Split-KV is the clear fix: flash-decoding. Split prefix into S chunks; more WGs; also allows num_stages pipelining within smaller chunks.

Given they report "溢出 106 个寄存器" (register spilling), reducing BLOCK_M to 32 with G... hmm. Let's consider BLOCK_M=64, BLOCK_N=32? Or keep 64×64 but num_warps=8? More warps per WG = more parallelism per WG but same total.

Let me just design the split-KV version:

**New kernel `_fwd_kernel_decode_split`** for the prefix part, generic:

- grid = (batch? , head_num, num_splits) — but we need per-request variable prefix lengths. Keep batch loop like original but with splits. For simplicity: fast path only when batch_size == 1? The tests use 1 request, but correctness for other shapes must hold — we can fall back to original kernel for batch>1. Actually rule 4: "不想管的形状可以交给原来的内核". Good — fallback allowed. But batch>1 with prefix... eh, fallback is fine.

Actually, let's make the split kernel handle batch too: grid = (batch_size, head_num, num_splits), where num_splits is a max over requests (cdiv(max_prefix, split_size)). Each program: if its chunk start >= prefix_len, return early (writes nothing, combine handles). Combine kernel must know valid splits. With LSE = -inf handling, fine.

Simplify: choose SPLIT = fixed number such that each split has ~SPLIT_TOKENS. num_splits = cdiv(max_prefix_len, SPLIT_TOKENS). For prefix 32768: with SPLIT_TOKENS=4096 → 8 splits → grid (1,32,8)=256 WGs. Each WG: 4096/64=64 iterations. Good parallelism.

Even more splits: 2048 → 16 splits → 512 WGs, 32 iters each. Overhead of combine grows: partial buffer [S, tokens, heads, 128] fp32 = 16×256×32×128×4 = 67 MB for 256 tokens. Combine reads that = 67MB → 0.08ms. Hmm, for 16 tokens: 16×16×32×128×4=4.2MB, fine.

Maybe SPLIT_TOKENS=4096 is good balance; or choose num_splits ≈ target_wgs. Let's think: total WGs = heads × splits (batch 1). Want ≥ ~96-192. heads=32 → splits 6-12 for 32768. Let's set target chunk = 4096 tokens → 8 splits → 256 WGs.

For new=256 case: prefix 32768, 4 m-blocks × 32 heads = 128 WGs currently, 4.146 ms. With splits: each m-block program's prefix loop splits into 8 → 1024 WGs, each small. Traffic: K/V read per (m-block, head): still 4 m-blocks × 32 heads × 16.8 MB... wait no. Each (m-block, head, split) reads only its chunk of K/V: 16.8/8 = 2.1 MB. Total = 128 × 8 × 2.1 MB = 2.15 GB same as before (each m-block still reads whole prefix). L2 might help across m-blocks. DRAM traffic ~134MB if cached; but with 1024 WGs streaming, cache reuse across m-blocks unlikely. So 2.15 GB at ~700 GB/s = 3 ms. Not better! Hmm, but current is 4.146 ms at effective 32GB/s(unique)/518GB/s(actual)... wait I computed 518 GB/s actual for 256 case. Let me recompute: they said 32 GB/s → unique 134MB... no: "折合每秒 32 GB" with 128 WGs: if counting unique (134 MB) / 4.146 ms = 32 GB/s. Actual read traffic = 128 WGs × 16.8 MB = 2.15 GB / 4.146 ms = 518 GB/s. So at 256 tokens we're at 65% of peak bandwidth already. Splitting more won't help much unless we cut traffic (head grouping) or improve L2 reuse.

Hmm wait, but why is 16-token case only 173 GB/s actual (537MB/3.1ms)? Because only 32 WGs. With splits → 256 WGs → could reach ~500-700 GB/s → 537MB/0.8ms = 0.77ms + overhead → ~3-4x speedup. 

For 256 case: head grouping is the lever (4x less traffic). With G=4 grouping: 4 m-blocks... rows = 4 heads × 64 tokens = 256 rows per WG? That's big. Alternative BLOCK_M=16 per head, G=4 → 64 rows. m-blocks = 256/16 = 16 per group, × 8 groups = 128 WGs, each reads full prefix 16.8 MB → 2.15 GB. No good — need splits too. With splits S=8: 1024 WGs × 2.1 MB = 2.15 GB. Same traffic! Because splitting M doesn't reduce K/V reads per split... total = (M tiles) × (heads/groups) × full K/V. Grouping reduces by 4x only if M-tile rows stay same... Let me recount: without grouping, m-blocks per head = 256/64 = 4; WGs reading prefix = 4 m-blocks × 32 heads = 128 → traffic = 128 × 16.8 MB = 2.15 GB. With grouping G=4 and BLOCK_M=64 tokens → rows 256, m-blocks = 4, groups = 8 → 32 WGs reading prefix → 537 MB. But rows=256 per WG: q tile 256×128 bf16 = 64KB registers... too much. acc 256×128 fp32 = 128KB. Too big.

So for 256 tokens, trade-off: grouping reduces traffic but M must be re-tiled. rows_total = 4 heads × 256 tokens = 1024 rows per group. With 64-row tiles → 16 tiles × 8 groups = 128 WGs × 16.8 MB = 2.15 GB. Ugh — same. The traffic is (total rows / rows_per_tile... ) no wait: traffic = number of WGs × prefix bytes. WGs = (total_query_rows / rows_per_tile) where total rows = tokens×heads. Without grouping: tokens×heads / 64 = 256×32/64 = 128. With grouping rows_per_tile=64 (16 tokens × 4 heads): 256×32/64 = 128. Same! Grouping only helps if rows_per_tile grows (i.e., we can afford bigger M tile). The win from grouping at fixed tile size: none for traffic; grouping helps when per-head M is small (16 tokens: without grouping tile 64 rows mostly masked; with grouping 4 heads × 16 tokens = 64 rows fully used).

OK so real levers:
- For 16/64 tokens: increase parallelism via split-KV (flash decoding). Traffic 537 MB (or less with L2 reuse), target ~0.6-0.8 ms → 4-5x.
- For 256 tokens: bandwidth-bound at 518 GB/s; improve to ~750 GB/s → ~1.4x; or reduce traffic via L2-friendly scheduling. Alternatively reduce traffic: note that with 32 heads and 8 kv heads, unique K/V is 134 MB; if we could make the 4 heads of a group share... they're in different WGs. Could assign one WG to process 4 heads with M tiled: e.g., tile = 4 heads × 16 tokens = 64 rows; for 256 tokens → 16 tiles/group × 8 groups = 128 WGs, each reads full prefix → same 2.15 GB. The only way to cut traffic: one WG handles ALL tokens of a group (256 tokens × 4 heads = 1024 rows) — impossible registers. OR two-level: split-KV with... no.

Alternatively use L2 better: order WGs so that the 4 heads sharing a kv-head run concurrently and in lockstep. With grid (m, head) and 128 WGs on 96 CUs, heads 4h..4h+3 for same m are adjacent in pid... The scheduling order on AMD: linearized. If grid = (batch, head, m) currently: pid order m fastest? Grid dims (x,y,z) with x=batch... current grid for non-compact: (batch_size, head_num, m_blocks) → x fastest. For 256 tokens: x=1,y=32,z=4. Order: heads vary faster than m? Linearization: id = x + y*X + z*X*Y. So all 32 heads for m=0 first, then m=1... 96 CUs get WGs 0..95 = m=0 (32 heads) + m=1 (32) + m=2 (32). The 4 heads of a group are adjacent → co-resident → good L2 sharing already, apparently achieving 518 GB/s (vs 173 at low occupancy). So 256 case is near BW limit-ish. Slight gains from more occupancy: 128 WGs / 96 CUs → uneven (some CUs 2 WGs). Fine.

Could we reduce traffic below unique 134 MB? No. So 256 case floor ≈ 134MB/794GB/s = 0.17 ms if perfect L2 sharing... but L2 sharing requires the 4 group-mates to read the same K/V chunk at the same time. With 8.4MB per K tensor per kv head and 4 tensors... L2 is maybe 8MB on W7900? Hmm, if L2 = 8 MB, K chunk + V chunk streaming: each WG streams K (8.4MB total) then V. If 4 WGs in lockstep, L2 hit rate 75% → DRAM 537MB... 

Honestly, let me just do split-KV and tune; expected big wins on 16/64, modest on 256. Geomean maybe (4×4×1.4)^(1/3) ≈ 2.3x.

Can we do better for 256? What about reducing spills and increasing num_stages for pipelining? The 256 case is 4.146ms; the prefix work dominates (256 tokens × 32768 prefix × 32 heads). Compute: 2×2×256×32768×128×32 = 137 GFLOP? Let me compute: QK^T: 2 × M×N×D per head = 2×256×32768×128 = 2.15 GFLOP; ×32 heads = 68.7 GFLOP; PV same = 137 GFLOP total. At 60 TFLOPS bf16 → 2.3 ms. Oh! So 256 case is also compute-bound-ish: 4.146 ms vs 2.3 ms compute floor at peak... RDNA3 bf16 via dot (wgmma? no, RDNA3 uses v_dot... matrix cores) — W7900 peak bf16 ~ 77 TFLOPS? Then 1.8ms. Current 11 TFLOPS effective (34.4GFLOP/3.1ms for 16-token case; for 256: 137/4.146 = 33 TFLOPS). Hmm 33 TFLOPS with 128 WGs. Scaling to 96 CUs fully → maybe 50 TFLOPS → 2.7ms. 

To reduce spills (106 VGPR spills!) — that hurts compute a lot. Config BLOCK_M=64,BLOCK_N=64,D=128,num_warps=4: registers needed: q 64×128 bf16 = 8192×2B... in registers as bf16 packed? Triton holds in VGPR 32-bit each unless packed. acc 64×128 fp32 = 8192 regs / 256 threads = 32. q another 32 (bf16x2 packed = 16). k tile 128×64... dot operands go through shared? On AMD, tl.dot uses... with num_stages=1 and no async, operands may be in registers or shared. Shared mem 16KB = q (64×128×2=16KB)! So q is staged in shared. 

Try num_warps=8 with same tile: acc 8192/512 = 16 regs/thread. Less spill. But wavefront count... Triton on AMD: num_warps=8 → 8 wavefronts. Might help. Or BLOCK_M=64, BLOCK_N=128? More compute per load.

Given the complexity, my plan for this round:

1. Add a split-KV (flash-decoding) path used when prefix is long and there's enough parallelism deficit: grid = (batch, head, num_splits) + combine kernel. Keep original kernel for small prefix / other shapes.

Actually, simpler unified approach: modify the existing kernel to support an extra "split" dimension over the prefix, plus a combine kernel. When num_splits==1, could skip combine... but the partial-write + combine overhead for the 256 case might hurt. Let's use split path only when beneficial: e.g., when batch_size==1 (or small) and heads × m_blocks < 96*2 and prefix_len >= threshold. For 256 tokens: m_blocks=4, heads=32 → 128 WGs ≥ threshold → keep original (maybe tuned). For 16/64: 32 WGs → split by 8 → 256.

Let me define: target_splits = clamp(ceil(TARGET_WG / (batch*head*m_blocks)), 1, ...). TARGET_WG ~ 192? For 32 WGs → 6 splits... use 8 splits of 4096. Let's just pick split_size = 4096 tokens, num_splits = cdiv(prefix, 4096) capped... For 32768 → 8. grid 256.

Hmm, but also for the 16-token case each WG does 4096 tokens: q tile 64 rows (16 valid), 64 iterations of 64×64... fine.

Combine kernel: for each (token, head): read S partials: acc fp32 [tokens, heads, 128] × S, plus m_i (row max) [tokens, heads] × S, deno... Standard flash combine: out = sum_s exp(m_s - M) * acc_s / sum_s exp(m_s - M)*deno_s. Store m_s and deno_s (or lse). Partial buffers: allocate with torch.empty. Sizes: S × tokens × heads × 128 fp32. For 256 tokens, S=8: 8×256×32×128×4 = 33.5 MB. Fine.

But wait: for the split path with 256 tokens we might not use it. For 16/64 tokens it's cheap.

Now, which splits handle the causal extend part? Option: assign extend stage to the last split (s = S-1) in addition to its prefix chunk. But prefix chunk sizes vary; the last split's chunk = [start, prefix_len). Then it also does the triangular extend loop. Fine — slight load imbalance, negligible.

But careful: rows where deno could be 0 only if no KV at all (prefix 0 and ... extend always has at least self). Fine.

Implementation detail: I'll write a new kernel `_fwd_kernel_split` that takes same args plus num_splits, split_size, and output buffers for partial O (fp32), and m/deno accumulators; plus a combine kernel. The split kernel is basically the original with the prefix loop bounded to [chunk_start, chunk_end) and skipping the extend loop unless last split.

Also the split kernel should write acc (unnormalized) and deno and m... For combine: we need per-row max m_s and denominator d_s (sum of exp) and acc_s = sum exp(qk - m_s) v. Then combined: M = max_s m_s; out = Σ acc_s e^{m_s-M} / Σ d_s e^{m_s-M}.

Store: partial_o [S, M_total? , heads, 128] — index by global token row: cur_seq_extend_start_idx + token. Layout [total_q_tokens, heads, 128] per split → allocate [S, total_tokens, heads, 128] fp32. And partial_ml [S, total_tokens, heads] fp32 (store m and d separately or lse = m + log d). Use lse: combine: out = Σ exp(lse_s - LSE) * ... hmm need acc normalized or not. Let's store normalized? acc_s / d_s normalized + lse_s. Then combined out = Σ w_s * out_s where w_s = exp(lse_s - max_lse), and denominator Σ w_s. Since out_s = Σ p v / d_s, and weight exp(lse_s - M) = exp(m_s - M) d_s: Σ_s exp(m_s-M) d_s * (acc_s/d_s) = Σ exp(m_s-M) acc_s. ✓. And normalizer Σ_s exp(m_s - M) d_s = Σ exp(lse_s - M). ✓. So store normalized acc_s (fp32) and lse_s. For empty chunks (no valid kv in chunk), set lse = -inf and acc = 0. Combine handles: if all -inf → deno 0 → output... For a query row, at least the extend part (self-attention includes itself) is non-empty, so last split always has valid. Good, but masked rows (m beyond seq len) don't store anyway.

Edge: rows in chunk with no valid kv → lse=-inf; exp(-inf - M) = 0 fine, but if M = -inf (all splits -inf) → NaN. Only possible if a row has no kv at all — impossible since causal includes self. But if prefix empty and... extend always ≥1 token. OK.

Combine kernel grid: (total_tokens_blocks?, heads). Each program handles BLOCK_M rows × 1 head? Read S×BLOCK_M×128. Small. Let's do grid (cdiv(total_tokens, BLOCK_M_C), heads), each computes for its rows: loop over splits, load lse [BLOCK_M], running max, rescale. S up to maybe 32. Fine.

Actually simpler: since S is small, do it in one program per (row-block, head): 
- m = -inf vector; acc = 0; 
- first pass to find max? Or online: for s: load lse_s, acc_s; new_m = max(m, lse_s); w_old = exp(m-new_m); w_new = exp(lse_s - new_m); acc = acc*w_old + acc_s*w_new; m = new_m. Then out = acc / exp(m - ... )? Careful: normalized acc_s with lse. out_final = Σ_s exp(lse_s - M) acc_s / Σ_s exp(lse_s - M). Online: track M and num = Σ exp(lse_s - M) (scalar per row), den = Σ exp(lse_s-M) acc_s. Then out = den/num.

Store bf16 to o_extend.

Now: where to put extend-causal part? I said last split. But there's subtlety: the last split's prefix chunk may be short; also for correctness with k_scale/v_scale scaling: the partial acc must include scale factors consistently. In stage1 acc = acc*re_scale + dot*v_scale; stage2 adds dot (no v_scale)?? Wait original: stage 1 (prefix) multiplies dot by v_scale, stage 2 (extend) doesn't. That looks like a bug in the original?? Let me re-read.

Original stage 1: `dot = tl.dot(p.to(v.dtype), v); acc = acc * re_scale[:, None] + dot * v_scale`. Stage 2: `acc = acc * re_scale[:, None] + dot`. Hmm — inconsistent! But note p already includes... no, p is exp(qk - max), and qk for prefix includes k_scale. So prefix contributions get v_scale, extend don't. Unless v_scale is always 1.0 in tests. The reference presumably applies k_scale to K and v_scale to V. If v_scale ≠ 1, original is wrong?? But "结果不许变差" relative to original... The original file is what we must match in accuracy (RMSE ≤ 1.2× original). If original has this quirk and tests use v_scale=1, doesn't matter. I'll keep consistent behavior... Actually for safety, keep same semantics as original: prefix scaled by v_scale, extend not. Hmm, but that seems like an intentional trimming? Whatever — in my split kernel, prefix part with v_scale, extend part without, matching original exactly. Since k_scale/v_scale likely 1.0 in benchmarks, no accuracy issue.

Wait, actually also note stage 1 qk uses q (bf16, unscaled) dot k, then *= sm_scale*k_scale; stage 2 qk = dot(q,k) * sm_scale. Same as original. Fine.

Now register pressure: the split kernel is same shape as original (BLOCK_M=64, BLOCK_N=64) plus writing partials. Spills 106 → maybe tune num_warps=8? Let me think: with 4 warps (256 threads), acc 64×128 fp32 → 32 regs/thread; q in shared; k/v tiles 64×128 bf16 → dot operands... spills 106 means we exceed 256? Actually VGPR limit per thread on RDNA3: 256 (or 512?). Triton reports spills. Increasing num_warps to 8 halves per-thread registers. But more wavefronts per WG — with 256 WGs of 8 wavefronts = 2048 wavefronts on 96 CUs (each CU 4×... hmm RDNA3 CU = 4 SIMDs, each wavefront64; Triton "num_warps" on AMD maps to wavefronts? In Triton AMD backend, num_warps = wavefront size 64? Actually Triton uses warpSize=64 on AMD? No — Triton AMD backend sets warp size 64? I recall Triton uses num_warps with warpSize=64 for AMD (wave64). So num_warps=4 → 4 wavefronts.

Given limited ability to iterate (harness tests for me), I'll make a solid change and also tune modestly.

Alternative bigger idea: **persistent kernel / better pipelining with num_stages=2**. The prefix loop streaming loads with num_stages=1 exposes latency. Shared mem 16KB now (q). num_stages=2 → k/v staged: extra 2×(64×128×2)=32KB → total 48KB < 64KB. Might fit and help a lot. But spills... 

Let me not overreach. Round 1 plan:

1. Add split-KV path + combine kernel, used when `batch_size` small and parallelism low and prefix long. Specifically condition: use split when `prefix_max >= 2048` and `batch_size * head_num * m_blocks < 96` ... hmm but also we want it for 256-token case? 128 WGs already ≥ 96. Let's set threshold: use split if total_wgs = batch*heads*cdiv(max_len,BM) < 96 (i.e., can't fill GPU). For 16/64: 32 < 96 → split. For 256: 128 ≥ 96 → original path. Hmm but 256 could still benefit from splits to reduce spills? Not traffic. Keep original for 256.

Wait, but actually for 256 tokens maybe splits help via better load balance: 128 WGs over 96 CUs → 32 CUs do 2 WGs → makespan 2x single-WG time... Actually if each WG ~ same duration, 128 WGs on 96 CUs: 2 waves for 32 CUs. Time ≈ 2 × t_WG vs 128/96=1.33 ideal. Splitting into smaller chunks: e.g., 2 splits → 256 WGs → better balance (96×2=192, 64 do 3)... marginal. Could try splits=3 → 384... Let's also apply splits when wgs not multiple-friendly? Keep simple.

Hmm, wait. Actually let me reconsider the 256 case more: 4.146 ms. If compute-bound at ~33 TFLOPS and spills limit... Reducing spills could give big win there too. Options: BLOCK_M=64→ keep; BLOCK_N=64; try num_warps=8. Or BLOCK_N=32 (less k/v regs per iter, more iterations). Hard to know without testing. The harness will test my submission; I can iterate across rounds (10 rounds). So round 1: implement split path; see results. Then tune.

Actually, I realize I should double check how the harness measures: "两个内核在同一张卡上轮流跑" — baseline vs mine. "编译不算在内". OK.

Also note: allocation of workspace buffers inside extend_attention_fwd with torch.empty — allowed. But allocation per call adds overhead (~tens of µs?) — torch caching allocator, fine.

Now write the code.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    Out_Partial,      # [S, total_q, H, D] fp32
    Out_LSE,          # [S, total_q, H] fp32
    num_splits,       # runtime
    split_size,       # runtime? make constexpr maybe
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    # m-blocks for this seq:
    num_m_blocks = (cur_seq_len_extend + BLOCK_M - 1) // BLOCK_M
    # grid z dimension = num_splits * max_m_blocks? 
```

Hmm, grid: for batch=1 fast path, grid = (1, head, S). But m_blocks may be >1 (256 tokens → 4). If split path used only when m_blocks small... For generality let grid z = S * m_blocks_max? Then each program decodes (split, m_block). But compact... Let's keep fast path for batch_size==1 only? Rule 4 says other shapes can fall back. But 256-token case has 1 request too — we might want split there later. For now: fast path requires batch_size == 1. Grid = (head_num, num_splits, m_blocks)? Triton grid up to 3 dims: (x=head, y=num_splits, z=m_blocks). Program: cur_head = pid(0), split_id = pid(1), cur_block_m = pid(2). seq = 0.

Actually let me allow batch too via grid (batch, heads, S*... ) — no, keep batch=1 fast path, fallback otherwise. Simpler and safe.

Wait, but "历史可以是空的" — prefix 0: then split path with S computed from prefix... if prefix==0, S=1, split kernel does only extend part (assigned to last split = split 0). Works, or just use original. Let's require prefix_len >= split threshold.

Let me now also double-check `num_splits` computation: split_size = 4096 (constexpr? runtime arg fine). S = cdiv(prefix_len, split_size). For 32768 → 8. Each split s covers prefix [s*split_size, min((s+1)*split_size, prefix)).

Extend part: assigned to split S-1. But if S-1's chunk... fine.

Kernel body (adapted from original):

```python
    prefix_start = split_id * split_size
    prefix_end = tl.minimum(prefix_start + split_size, cur_seq_len_prefix)

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = ((cur_seq_extend_start_idx + cur_block_m*BLOCK_M + offs_m[:,None]) * stride_qbs
              + cur_head*stride_qh + offs_d[None,:])
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:,None] & mask_d[None,:], other=0.0)

    acc = zeros; deno = zeros; e_max = -inf

    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        ... same as original stage 1 but with start_n offset and mask_n = (start_n+offs_n) < prefix_end
    ...
```

Wait `range(prefix_start, prefix_end, BLOCK_N)` with runtime bounds — fine. `tl.multiple_of(start_n, BLOCK_N)` — prefix_start is multiple of split_size (4096, multiple of 64) so ok; keep multiple_of.

Stage 2 (extend causal) only if split_id == num_splits - 1:

```python
    if split_id == num_splits - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m+1)*BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            ... stage 2 as original
```

Store partial: 
```python
    # normalized
    no_kv = deno == 0
    deno_safe = where(no_kv, 1, deno)
    o_acc = acc / deno_safe[:, None]
    lse = where(no_kv, -inf, e_max + log(deno))
```
Hmm lse = e_max + log(deno). e_max is the running max of qk (scaled). Fine.

Store to Out_Partial + split_id * stride_ps + (row)*... layout [S, total_q, H, Dv]: offset = split_id * (total_q*H*Dv)... pass strides. Simpler: Out_Partial shape [S, total_tokens, H, D]. strides: stride_po_s = total*H*D, etc. Pass as args or compute from shapes: pass total_tokens? Use strides from tensor: o_partial.stride(0..3).

Only store rows with mask_m. For rows not stored, combine must not read them — combine only processes rows < total tokens per seq... For batch=1, rows = cur_seq_len_extend. Combine grid covers cdiv(len, BLOCK_C) — only valid rows. Good.

But careful: rows within [len, m_block_end) masked out on store; combine doesn't read them. Good.

Combine kernel:

```python
@triton.jit
def _combine_split_kernel(
    Out_Partial, Out_LSE, O_Extend,
    stride_ps, stride_pts, stride_pth,
    stride_ls, stride_lts, stride_lth,
    stride_obs, stride_oh,
    num_splits,
    seq_len,          # runtime: number of query tokens
    H: tl.constexpr? no, pass head via pid
    BLOCK_DV: tl.constexpr, BLOCK_C: tl.constexpr,
):
    pid_c = tl.program_id(0)
    cur_head = tl.program_id(1)
    offs_c = pid_c*BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < seq_len
    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv?? 
```

Need Lv for masking dim; pass Lv constexpr. acc [BLOCK_C, BLOCK_DV] fp32; m [BLOCK_C].

Loop s in range(num_splits): load lse_s = load(Out_LSE + s*stride_ls + offs_c*stride_lts + cur_head*stride_lth, mask=mask_c, other=-inf); load acc_s = load(partial..., mask=mask_c[:,None]&mask_d[None,:], other=0). new_m = max(m, lse_s); scale_old = exp(m - new_m) (if m=-inf and new_m=-inf → exp(nan)? -inf - -inf = nan!). Handle: use where. Initialize m = -inf; first iteration: scale_old = exp(-inf - new_m). If new_m finite → exp(-inf)=0 ok. If new_m also -inf (chunk empty and m=-inf): nan. Guard: new_m_safe = where(new_m == -inf, 0, new_m)? But then exp(m - new_m_safe) with m=-inf → 0. And exp(lse_s - new_m_safe) with lse_s=-inf → 0. And acc stays 0. Use fixed: replace -inf with 0 for the subtraction but track actual... Since final out = den/num, if all lse -inf then num=0 → set out 0 via no_kv guard (shouldn't happen). Let me do:

```python
    m = tl.full([BLOCK_C], -inf, fp32)
    num = zeros; den = zeros [BLOCK_C, BLOCK_DV]
    for s in range(num_splits):
        lse_s = load(..., other=-inf)
        acc_s = load(...)
        new_m = tl.maximum(m, lse_s)
        new_m = tl.where(new_m == float("-inf"), 0.0, new_m)
        w_old = tl.exp(m - new_m)   # m=-inf → 0; ok since new_m finite now
        w_new = tl.exp(lse_s - new_m)  # -inf → 0
        num = num * w_old + w_new
        den = den * w_old[:, None] + acc_s * w_new[:, None]
        m = new_m
    out = den / tl.where(num == 0, 1, num)[:, None]
    store O_Extend bf16 with mask
```

Wait m tracks the guarded new_m, but w_old = exp(m - new_m) uses guarded values consistently. Since guarded value differs from true m only when both -inf (all so far -inf), and in that case acc/num are 0 anyway. Consistent enough.

Accuracy: matches flash combining; fine.

dtype store: O_Extend dtype bf16; `out.to(O_Extend.dtype.element_ty)`.

Now the launcher:

```python
    use_split = (...)
```

Conditions for split path (fast path):
- batch_size == 1
- k_scale/v_scale? any (handle)
- custom_mask None, causal (already enforced)
- Lq == Lv? BLOCK_DMODEL == BLOCK_DV = 128 typically; general: keep BLOCK_DMODEL=next_pow2(Lq), BLOCK_DV=next_pow2(Lv) as original.
- prefix_len (= kv_indptr[1]-kv_indptr[0]) — need CPU value; kv_indptr is a GPU tensor presumably. Reading it costs a sync! Hmm. kv_indptr on GPU; `.item()` sync ~ maybe 10-50 µs. The benchmark calls per new token; sync might be acceptable but could hurt. Alternatively compute num_splits from max_len_extend? No relation. Hmm.

Actually the original launcher uses max_len_extend (passed as arg, CPU int) and extend_seq_lens_cpu (CPU list). kv lengths not given on CPU. We need prefix length to compute splits. Options: use a fixed S based on... we don't know prefix on CPU without sync. Could pass num_splits as a GPU-computed...? Grid must be known at launch.

Alternative: launch grid with a fixed generous number of splits S_MAX and let each program check if its chunk is empty (start >= prefix_len → return without storing, and set lse=-inf... but then combine reads uninitialized partial!). Handle: if empty chunk, program stores lse=-inf and acc=0? It could just store lse=-inf (and skip acc store; combine loads acc with mask... it loads acc regardless; uninitialized memory read → could be NaN/Inf → 0*NaN = NaN! Must zero or mask. We can store zeros for acc too, or in combine mask by lse != -inf... loading with mask requires knowing; do `acc_s = tl.load(..., mask=(lse_s != -inf)[:,None] & ..., other=0)`. That works: mask depends on loaded lse. Fine.

But S_MAX fixed: choose S_MAX = 8? If prefix is huge (e.g., 128K), 8 splits of 16K each — still fine (just less parallelism). If prefix small (100), 8 splits → 7 empty → wasted launches but cheap (each program returns after... well it still loads q and writes -inf). Overhead small.

But better: do the sync? In real SGLang, kv_indptr is CPU-side too usually... Here signature gives qo_indptr, kv_indptr as tensors. The test harness — unknown device. To be safe avoid sync? A sync per call could cost ~20-100 µs; kernel is ~1-3 ms, so ~1-3% — acceptable but annoying for 16-token case (target maybe 0.7ms). Hmm, 100µs on 700µs = 14%. Risky.

Avoid sync: use fixed S_MAX=8? For prefix 32768: split 4096 each, 256 WGs. Good. For other prefix lengths, splits = 8 chunks of prefix/8 — but chunk size must be computed in-kernel from prefix_len: split_size = cdiv(prefix_len, S)? If we fix num_splits=S and compute split_size = cdiv(prefix_len, S) in kernel (per program), chunks are balanced. Empty chunks only when prefix_len < ... never (cdiv ensures last chunk may be smaller but start < len unless prefix_len... if prefix_len=0, all empty). Fine.

So: num_splits fixed = 8 (tunable), split_size = cdiv(prefix_len, num_splits) computed in kernel. Grid = (heads, num_splits, m_blocks). For 16/64 tokens: (32, 8, 1) = 256 WGs. For 256: (32,8,4)=1024 WGs — too many? Each does 4096 prefix tokens... wait for 256 tokens m_blocks=4 and splits 8: each WG reads 4096 tokens of K/V = 2.1MB, total traffic 1024×2.1 = 2.15GB same. Might be fine or slightly better/worse. We can decide per-case: use split only when m_blocks*heads < threshold? Let me set condition: use split path when `head_num * cdiv(max_len_extend, BLOCK_M) < 96` → 16/64 cases (32) yes; 256 case (128) no. Hmm, but maybe 256 also benefits... we can test in later rounds by flipping threshold.

Wait, actually also consider: with split path for 256 tokens, the combine overhead: partial buffer 8×256×32×128×4 = 33.5MB write + read = 67MB extra traffic → +0.08ms at 794GB/s. Not huge. And better wave quantization. Uncertain — keep threshold at 96 for now, maybe try 256-case split in a later round.

Hmm, wait — actually, should I also reduce the m_blocks redundancy? For 16 tokens, BLOCK_M=64 but only 16 valid rows → 75% of compute wasted (dot on masked rows). BLOCK_M=16 would be better for 16 tokens! dot needs M≥16 for tensor cores. BLOCK_M=16, grid m_blocks=1, rows=16. Compute per WG: 16×... The dot [16,128]@[128,64] — fine. This reduces compute 4x for the 16-token case. But is compute the bottleneck? Earlier estimate: 11 TFLOPS effective, low. With splits, 256 WGs... Let's set BLOCK_M adaptively: BLOCK_M = min(64, next_pow2(max_len_extend))? For 16 → 16; 64 → 64; 256 → 64. Hmm but BLOCK_M=16 with num_warps=4: tile 16×64 dot... utilization of matrix core lower but fine.

Actually for the 16-token case, maybe even better: since only 16 tokens, use BLOCK_M=16, BLOCK_N=128? Less loop overhead. Eh, keep 64.

Let me also reconsider num_warps and stages for the split kernel. Original: num_warps=4, num_stages=1, spills 106. With BLOCK_M=16: q 16×128, acc 16×128 → way fewer regs, no spills. For 64-token: same as original config.

I could add num_stages=2 for pipelining. Shared mem: original 16KB (q staged?). With num_stages=2, K/V prefetch doubles: k tile 64×128×2 = 16KB, v 16KB → +32KB → 48KB total, under 64KB. Might help hide latency. But risk: spills/compile issues. I'll try num_stages=2 in the split kernel? Hmm, uncertain. Let me keep num_stages=1 for round 1 to isolate the split effect... Actually the instruction says each round I get feedback and can iterate up to 10 rounds. Let me make round 1 = split path with conservative settings, then tune.

Actually, let me think about what gives the most: the 16/64 case at 3.1ms → split to 256 WGs. Each WG: 4096 tokens / 64 = 64 iterations. Latency per iteration dominated by loading k (64×128×2=16KB) + v (16KB) from DRAM: 32KB per iter; 64 iters = 2MB per WG. 256 WGs × 2MB = 537MB total. At ~600 GB/s → 0.9 ms. Plus compute. Hmm, that's only 3.5x. With L2 sharing among the 4 group heads (if co-resident), DRAM traffic 134MB → 0.2ms, but then we're compute/latency bound. Compute per WG: 64 iters × (2×64×64×128×2 flops... with BLOCK_M=16: 2×16×64×128×2 = 0.52 MFLOP/iter) ×64 = 33.5 MFLOP per WG × 256 = 8.6 GFLOP → at 30 TFLOPS → 0.29 ms. OK.

To go faster: fewer splits with bigger chunks? No — more parallelism better. Or head-grouping to cut L2 pressure... Let's not overthink; ship split path.

One more consideration: the combine kernel launch + workspace alloc. Also `torch.empty` for partial [S, total_tokens, heads, D] fp32. For 16 tokens: 8×16×32×128×4 = 2MB. Fine.

Now, code structure. I'll add:

1. `_fwd_kernel_split` (new @triton.jit).
2. `_combine_split_kernel` (new @triton.jit).
3. Modify `extend_attention_fwd` to branch.

Also need to handle: `k_scale`/`v_scale` passed as floats? They're scalars (1.0). Fine.

Let me write the split kernel carefully, mirroring original.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    Out_Partial,
    Out_LSE,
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
    stride_pos,
    stride_pot,
    stride_poh,
    stride_lse_s,
    stride_lse_t,
    stride_lse_h,
    prefix_len_total?  no
    num_splits,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_head = tl.program_id(0)
    split_id = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_seq = 0
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return
```

Wait — if we return without storing, combine reads garbage lse. Since grid z = cdiv(max_len_extend, BLOCK_M) and batch=1, all blocks valid except none (max_len_extend == len for batch 1). Actually max_len_extend is the max extend len = len for batch 1. So no empty blocks. But safe: still store lse=-inf before return? For batch=1 it's exact. Keep the early return but ensure combine only reads stored rows (it does, rows < seq_len). Blocks beyond seq len don't exist. OK.

Split bounds:
```python
    split_size = (cur_seq_len_prefix + num_splits - 1) // num_splits
    prefix_start = split_id * split_size
    prefix_end = tl.minimum(prefix_start + split_size, cur_seq_len_prefix)
```

If prefix_start >= cur_seq_len_prefix → empty: store lse=-inf, acc zeros, return. (Can happen if prefix small... e.g., prefix=10, splits=8 → split_size=2, chunks: 0-2,...,14-10; all non-empty except none. prefix=0 → all empty.)

Main loops as before. Store:

```python
    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    out_acc = acc / deno_safe[:, None]
    lse = tl.where(no_kv, float("-inf"), e_max + tl.log(deno_safe))
    offs_o = (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_pot \
             + cur_head * stride_poh + offs_dv[None, :]
    base = split_id * stride_pos
    tl.store(Out_Partial + base + offs_o, out_acc, mask=mask_m[:, None] & mask_dv[None, :])
    tl.store(Out_LSE + split_id * stride_lse_s + (cur_seq_extend_start_idx + cur_block_m*BLOCK_M + offs_m) * stride_lse_t + cur_head * stride_lse_h, lse, mask=mask_m)
```

Note original stored transposed (offs_o.T) — why? `tl.store(O_Extend + offs_o.T, (...).T, mask=...)`. Odd; probably for coalescing? offs_o is [BLOCK_M, BLOCK_DV]; storing .T means... they build offsets transposed and value transposed — that's equivalent to storing normally? offs_o.T has shape [BLOCK_DV, BLOCK_M], value .T same shape — it's just a transpose of both, which is identity

Considering the limited time by the user, I have to give the solution based on the thinking directly now.