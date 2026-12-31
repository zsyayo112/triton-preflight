We need to go back to the round-3 version (2.48x) and improve from there. Let me analyze the current best version (round 3) and find optimization opportunities.

Round 3 results: 3.50 / 3.45 / 1.26 → geometric mean 2.48x.

The bottleneck analysis: For new=16 and new=64, speedup is ~3.5x. For new=256, only 1.26x.

Current structure: `_extend_split_kernel` splits the history into SPLITS chunks, each program handles one chunk of history for one (seq, block_m, head). The causal part (new tokens among themselves) is handled by split_id == SPLITS1-1.

Key issues to consider:

1. **GQA head sharing**: 32 query heads share 8 KV heads (kv_group_num=4). Each query head program re-reads the same K/V from the buffer. This causes 4x redundant bandwidth for reading K/V. In round 4, they tried folding G heads into M dimension but that caused register spills and was slower overall (especially for new=256 at 0.70x).

Wait, but the round 5 (which used the GQA-merged kernel) actually got 3.68x for new=16, better than round 3's 3.50x. But it was slower for 64 and 256. Hmm.

Let me think about what limits each case:

- New=16: prefix=32768, 1 m-tile (BLOCK_M=64 ≥ 16), 32 heads. Grid: (1, 1, 32*SPLITS1). With target_wgs=384: base_wgs = 1*1*32 = 32, splits = min(max_useful, ceil(384/32)=12) = 12. max_useful = 32768/64 = 512. So SPLITS1 = 13. Grid = 1*1*32*13 = 416 workgroups. Each reads 32768/12 ≈ 2731 tokens of K/V → but padded to BLOCK_N=64 multiples: chunk = ceil(ceil(32768/12)/64)*64 = ceil(2731/64)=43 → 43*64=2752. 12 chunks * 2752 = 33024 ≥ 32768. OK.

  Bandwidth: K+V per token per kv head = 2*128*2 bytes = 512 bytes. Total unique = 32768 * 8 * 512 = 134 MB. Read 4x (once per query head) = 537 MB. At 794 GB/s → 0.68 ms. Measured 0.850 ms → 0.85ms gives 632 GB/s of... wait, "把历史的 K、V 各读一遍，折合每秒 158 GB" — they compute as if reading once: 134MB/0.85ms = 158 GB/s. So actual bandwidth utilization is 4x = 632 GB/s, which is 80% of peak. So new=16 is nearly bandwidth-bound already with 4x redundancy!

  If we eliminate the 4x redundancy (GQA folding), we could get down to ~0.68ms → 4.6x. Round 5 achieved 0.850ms for new=16 — same as round 3 (3.68x vs 3.50x — actually slightly better). Hmm interesting, round 5's new=16 was 3.68x with the GQA kernel.

- New=64: prefix=32768, 1 m-tile, grid = 1*1*32*13=416. Round 5 measured 1.609ms with 416 workgroups (1×4×104). Hmm wait, round 5 had different grid. Round 3 for new=64: 3.45x → 3.130/3.45 = 0.907 ms.

  For new=64 with BLOCK_M=64: 1 m-tile. Same as new=16 basically, plus causal part over 64 tokens. 0.907ms vs 0.850ms for new=16. Similar.

- New=256: 4 m-tiles of 64. base_wgs = 1*4*32 = 128. splits = min(512, ceil(384/128)=3) = 3. SPLITS1=4. Grid = 1*4*32*4 = 512 workgroups. Each program: 1/3 of prefix ≈ 10923 tokens padded to 64 → 10944. Plus the causal part for the last m-tile does up to 256 tokens.

  Why only 1.26x (4.113/1.26 = 3.26 ms)? Bandwidth: unique K/V = 134 MB, but 4x redundancy from GQA + each m-tile re-reads the whole prefix! With 4 m-tiles, total K/V reads = 4 (heads) * 4 (m-tiles) * 134 MB = 2.1 GB. At 794 GB/s → 2.7 ms. Plus causal. Measured 3.26 ms → 650 GB/s effective. So again bandwidth-bound with redundancy.

  Key insight: For new=256, the M-tiling causes each m-tile to re-read the entire prefix. If BLOCK_M were 256 (one tile), K/V would be read 4x (once per query head) instead of 16x. But BLOCK_M=256 with BLOCK_DV=128 acc → 256*128 fp32 accumulators = 128KB registers... too much? Per workgroup with 4 warps = 128 threads, 256*128*4 bytes = 131072 bytes / 128 threads = 1024 bytes/thread = 256 registers. Too much. With 8 warps = 256 threads → 128 regs/thread just for acc. Plus q (256*128 bf16 = 64KB → 64 regs... hmm.

  Alternative: fold GQA heads into M. For new=256: M dim = 256 tokens * 4 heads = 1024 rows... even worse.

  Alternative: increase BLOCK_M to 128: 2 m-tiles → 8x redundancy instead of 16x. acc = 128*128 fp32 = 64KB = 16384 regs per workgroup... with 4 warps (128 threads) = 128 regs/thread for acc alone. Plus q tile 128*128 bf16. Likely spills.

  Hmm, wait — but actually, is the redundancy really 4x per m-tile? Each (m-tile, head) program reads the full prefix K/V for its kv head. There are head_num/kv_group_num = 8 kv heads, 4 query heads each. Total reads: num_m_tiles * head_num * prefix_kvcache_bytes = 4*32*... = unique 134MB * 4 * 4 = 2.1GB. Yes.

  To reduce: (a) larger BLOCK_M (fewer m-tiles), (b) GQA folding (fewer passes over K/V), (c) split-KV more (doesn't reduce traffic, just parallelism — but with 512 workgroups already ≥ 96 CUs... actually 512 workgroups on 96 CUs with 4 warps each... each CU can hold multiple workgroups. Occupancy might be limited by registers/shared memory).

Let me reconsider: maybe the real issue for new=256 is not bandwidth but something else. 512 workgroups, each doing ~10944/64 = 171 iterations of BLOCK_N=64. Each iteration: load K (64x128 bf16 = 16KB), V (16KB), 2 dots of 64x64x128... Compute: per workgroup per iter: QK^T = 64*64*128*2 = 1M FLOP... wait 64x128 @ 128x64 = 64*64*128 MACs = 524288 MACs = 1.05 MFLOP; PV similar. Total per iter ~2.1 MFLOP, 171 iters = 359 MFLOP per workgroup, 512 workgroups = 184 GFLOP. RDNA3 W7900 bf16: ~307 TFLOPS (dense, with 2x fp16 accumulate... actually W7900 is ~299 TFLOPS fp16 with fp32 acc? Let me think: 96 CU * 2 CU/WGP... each CU does 128 fp16 FMA/cycle? RDNA3: 128 FP16 operations per cycle per CU (i.e., 64 FMA). At ~2.1 GHz: 96 * 128 * 2.1e9 = 25.8 TFLOPS?? No wait. RDNA3 CU: 4 SIMD32... each SIMD has 16 fp16 FMA units? Actually RDNA3 has dual-issue... W7900 peak fp16 = 299 TFLOPS (with sparsity?) Hmm. Non-sparsity fp16 for W7900: 149.4 TFLOPS? Let me compute: 96 CUs * 2.105 GHz * 128 FMA*2 = ... 96*128 = 12288 lanes * 2 (fp16x2 packing) * 2.105e9 * 2 flops = 103 TFLOPS. Roughly 100 TFLOPS. So 184 GFLOP / 100 TFLOPS = 1.84 ms compute-bound minimum?? That's huge. Hmm, but wait — that doesn't match; round 3 got 3.26 ms for new=256.

Hmm wait, let me recompute FLOPs. Attention FLOPs = 2 * 2 * n_tokens * n_ctx * head_dim * heads (QK and PV, each 2*N*M*K). For new=256: 256 tokens * 33024 ctx * 128 dim * 32 heads * 2 (QK+PV) * 2 = 2*2*256*33024*128*32 = let me compute: 256*33024 = 8.45M; *128 = 1.082G; *32 = 34.6G; *4 = 138 GFLOP. At ~100 TFLOPS → 1.38 ms. Hmm so compute is also significant. But with bf16→fp32 acc on RDNA3 via mfma, peak might be lower.

Actually wait, but the original kernel (round 0) took 4.113 ms for new=256. The theoretical minimum from bandwidth (unique reads 134MB) is 0.17 ms; from compute ~1.4 ms. Hmm, so compute-bound? But then why did round 5's GQA folding help new=16 (3.68 vs 3.50)?

Hmm, wait. Let me recompute compute for new=16: 16*32768*128*32*4 = 8.6 GFLOP → 0.086 ms at 100 TFLOPS. Bandwidth 4x redundant = 0.68 ms. So bandwidth-bound. Round 5 GQA-folded: unique reads 134MB → 0.17 ms min, measured 0.850 ms — same as round 3?! That suggests round 5's kernel wasn't actually achieving the bandwidth win, probably due to register spills (156 VGPR spills!) hurting it.

OK here's the thing: round 5's GQA kernel had 156 VGPR spills and still matched round 3 on new=16. If we can fix the spills, new=16 could go much faster.

But the task says: "过了但没更快，就从到现在最快的那一版重新改" — round 5 passed but wasn't faster, so we should go back to the fastest version (round 3) and modify from there.

Wait, actually, let me re-read: "最多 10 轮。过了但没更快，就从到现在最快的那一版重新改". Round 5 passed checks but got 1.71x < 2.48x. So we return to round 3's version (the current file shown is round 3's? Let me check — the current file shown IS labeled "到现在最快的，第 3 轮，2.48 倍". Yes, the current file is round 3's version.)

So we need to improve from round 3's 2.48x. The weak spot is new=256 at 1.26x.

Let me think about what's limiting new=256 in round 3's version:
- Grid: (1, 4, 32*4) = 512 workgroups.
- Each workgroup: 4 warps, BLOCK_M=64, BLOCK_N=64, BLOCK_DMODEL=128, BLOCK_DV=128.
- Registers: acc 64x128 fp32 = 8192 values / 128 threads = 64 regs; q 64x128 bf16 = 4096 values... held as fp16x2 = 2048 regs /128 = 16 regs; k tile 128x64 bf16 = 8192 / 256 (loaded as fp16x2 pairs)... hmm. Shared memory 16KB suggests k or v staged.

Actually with num_stages=1, no pipelining. Each iteration: load K (16KB) → dot → load V (16KB) → dot. The loads are serialized with compute unless the compiler software-pipelines. With num_stages=1, there's no double buffering. On RDNA3, latency hiding relies on occupancy: multiple workgroups per CU. 512 workgroups / 96 CUs ≈ 5.3 per CU. If each uses 16KB shared memory, 64KB limit → 4 workgroups per CU max (4*16=64KB). Hmm, and registers: if ~128-160 regs/thread * 128 threads = 16-20K regs per workgroup; 96 CUs... each CU has 512 architectural VGPRs? RDNA3: 512 VGPRs per SIMD? Actually per CU (2 SIMD32 for wave32)... RDNA3 uses wave32. Each SIMD has 512 VGPRs? Hmm, RDNA3: 512 architectural VGPRs per wave? No...

Let me not go too deep. Key optimization opportunities:

1. **Increase BLOCK_M for long sequences**: For new=256, using BLOCK_M=128 would halve the number of m-tiles → halve K/V re-reads (from 16x to 8x redundancy) and halve workgroup count but double work per workgroup. Register pressure: acc 128x128 fp32 = 16384/128 threads = 128 regs just for acc. With 8 warps (256 threads): 64 regs/thread for acc. That's feasible. But q also 128x128 bf16 = 16KB → 32 regs/thread fp16x2... plus k/v tiles. Might spill.

   Alternatively keep BLOCK_M=64 but use BLOCK_N=128 to reduce loop iterations and improve load efficiency. K tile 128x128 bf16 = 32KB shared... with num_stages=1 that's 32KB for K + V loaded directly? Hmm.

2. **GQA folding done right**: fold 4 query heads into the M dimension. For new=256 with BLOCK_M=64: R = 256*4 = 1024 rows → too big. Round 5 tried this and it was slow for 256 (0.70x). The problem: with GQA folding, the causal mask is per-token, and folding heads into M means each program handles 4 heads' rows for a tile of tokens; the K/V read once per (kv_head, m_tile, split) instead of once per (query_head, m_tile, split). For new=256: grid m-tiles = 4, kv heads = 8, splits... base_wgs = 1*4*8 = 32 → splits = min(512, 12) = 12 → 384 workgroups. Each reads 32768/12 ≈ 2731 tokens. Total K/V traffic = 8 kv_heads * 4 m_tiles * 32768 * 512 bytes = 537 MB — wait that's the same as before! Because GQA folding reduces head redundancy (4x) but m-tile redundancy remains (4x): total = 8*4 passes over 134MB/... hmm.

   Let me recompute: unique KV = 32768 tokens * 8 kv_heads * 128 dim * 2 bytes * 2 (K,V) = 32768*8*128*2*2 = 134 MB. Round 3 for new=256: passes = num_m_tiles(4) * query_heads(32) / kv... no wait. Each program (m_tile, q_head, split) reads its chunk of K/V for kv_head = q_head//4. Number of programs reading a given (kv_head, chunk) = num_m_tiles * 4 (query heads per group) = 16. So traffic = 16 * 134 MB = 2.1 GB.

   Round 5 GQA-folded: program (m_tile, kv_head, split) with R = BLOCK_M_tokens * 4 heads rows. Passes = num_m_tiles * kv_heads... no: for a given kv_head and chunk, programs reading it = num_m_tiles (4) * 1 = 4. Traffic = 4 * 134 MB = 537 MB. 4x less! But measured 5.915 ms — way slower. Why? Register spills (156 VGPRs spilled) and the causal mask complexity. With R = 64*4 = 256 rows per program... acc = 256x128 fp32 = 32768 values / 128 threads = 256 regs/thread. Massive spill. That's why it was slow.

   To make GQA folding work for new=256, we'd need BLOCK_M_tokens = 16, R = 64 rows. Then m_tiles = 16, passes = 16 * 1 = 16 per chunk... same as round 3. No win. The fundamental tension: GQA folding trades head-redundancy for token-tiling granularity.

   Actually the right way to think: total K/V traffic = (number of m-tiles) * (number of query heads) * unique_KV, UNLESS we fold heads. If we fold G=4 heads: traffic = num_m_tiles * kv_heads... no wait: = num_m_tiles * (head_num / G) * G? Hmm let me redo.

   Without folding: for each query head h (32), for each m-tile (4), the program reads prefix KV of kv_head(h). Sum over h: each kv head read by 4 query heads * 4 m-tiles = 16 times. Total = 16 * 134 MB = 2.1 GB.

   With folding G heads per program: program covers (m_tile, kv_head). Rows = tokens_in_tile * G. For correctness with causal mask over tokens, a tile of 64 tokens * 4 heads = 256 rows. m_tiles = 256/64 = 4. Each kv head read by 4 m-tiles = 4 times. Total = 4 * 134 MB = 537 MB. 4x reduction! The cost: acc is 256x128.

   The register problem is the acc size. But wait — we could split the D dimension? Or use smaller BLOCK_M_tokens with more m-tiles? If BLOCK_M_tokens = 32, R = 128 rows, m_tiles = 8, traffic = 8 * 134 = 1.07 GB. acc = 128x128 fp32 = 128 regs/thread with 4 warps. Hmm.

   Alternatively: don't fold, but increase BLOCK_M to 128 or 256 for new=256. BLOCK_M=128: m_tiles=2, traffic = 2*4*134 = 1.07 GB. acc = 128x128. BLOCK_M=256: m_tiles=1, traffic = 537 MB, acc = 256x128 fp32 = 256 regs/thread (4 warps) — too much; 8 warps → 128 regs/thread for acc + q 256x128 bf16 (64 regs as packed)... likely ~200+ regs total, might fit in 256? RDNA3 max 256 VGPRs? Hmm, risky.

   Actually, what about splitting D? No, D=128 is small.

   Alternative: **two-level approach**: keep BLOCK_M=64 but have each program process multiple m-tiles sequentially, reusing... no, each m-tile needs the full prefix anyway; the K/V loads are the same across m-tiles! If one program handles ALL m-tiles for a (head, split) — i.e., loop over m-tiles inside — then K/V chunk is loaded once and reused across m-tiles. But acc for all m-tiles must be kept: 256 tokens * 128 dim fp32 = same register problem.

   Hmm, but wait: we could restructure: for each KV chunk, loop over m-tiles, and for each m-tile do the online softmax update. The acc per m-tile is 64x128. If we keep acc for all 4 m-tiles: 256x128 fp32. Same problem.

   OK so the fundamental limit: to reduce K/V traffic below 16x for new=256, we need bigger effective M per program, which costs registers.

   BUT: is new=256 actually bandwidth-bound at 2.1 GB? 2.1 GB / 794 GB/s = 2.65 ms. Measured 3.26 ms. Compute: 138 GFLOP... let me recompute more carefully. QK: for each (m_tile, n_tile): 64*64*128 MACs. Number of (m,n) pairs per head: 4 * (32768/64 + causal) ≈ 4 * 512 = 2048 (roughly; splits don't change total). Per head: 2048 * 64*64*128 * 2 flops = 2048 * 1.048M = 2.15 GFLOP. PV: same size: another 2.15. Per head 4.3 GFLOP * 32 heads = 137 GFLOP. At what rate? If mfma with fp32 acc on RDNA3 runs at half rate (fp16→fp32)... W7900: 640 CUs? No. Let me look up: W7900 has 96 CU, boost ~2.5 GHz? gfx1100: each CU = 2 WGPs, each WGP has 2 SIMD128? RDNA3 CU: 128 unified shaders (4 SIMD32). FP16 packed: 2 per lane per clock → 256 FLOP/cycle/CU (FMA=2 flops... let me just say 128 fp16 FMA/cycle/CU = 256 FLOP/cycle). At 2.1 GHz * 96 CU: 256*2.1e9*96 = 51.6 TFLOPS. Hmm, that gives 137/51.6 = 2.66 ms. With fp32 acc maybe half: 103 → 5.2ms?? That can't be right since measured is 3.26 ms.

   Hmm, actually RDNA3 mfma fp16 with fp32 acc: I believe W7900 spec sheet says 299.1 TFLOPS (FP16, with sparsity) → ~149.5 dense. 137 GFLOP / 149.5 TFLOPS = 0.92 ms. OK so compute isn't the limit; bandwidth with 16x redundancy is: 2.65 ms min, measured 3.26 ms (81% efficiency). 

   So for new=256, reducing redundancy is THE win. GQA folding with BLOCK_M_tokens=64 → R=256 is too many registers. What about folding 2 heads (G=2)? R=128, traffic = 8x unique = 1.07 GB → 1.35 ms min. acc 128x128 fp32 = 128 regs/thread @ 4 warps. Plus q 128x128 bf16 = 16KB → as fp16 packed 64 regs... wait 128*128 = 16384 bf16 values, packed 2/reg = 8192 regs / 128 threads = 64 regs. Total ~200 regs + k/v/p tiles. Likely spills at 4 warps. With 8 warps (256 threads): acc 64 regs, q 32 regs, ~100-130 total. Feasible!

   But wait, round 5's failure at new=256 (0.70x) was WITH full G=4 folding and spills. If we do G=2 folding with 8 warps and no spills, we'd get ~1.07 GB traffic → maybe 1.5-1.8 ms → 2.3-2.7x for that cell. Geometric mean would jump.

   Hmm, but this is getting complicated. Let me think about simpler wins first.

3. **Simpler: tune BLOCK_M/BLOCK_N per shape.** For new=256, BLOCK_M=128 with 8 warps: acc 128x128 → 64 regs/thread, q 128x128 bf16 → 32 regs/thread packed. m_tiles=2, traffic = 2*4*134 = 1.07 GB → ~1.35 ms min. Same as G=2 folding but simpler! And for new=16/64, BLOCK_M=64 stays (1 tile anyway).

   Wait, but with BLOCK_M=128 and new=256: base_wgs = 1*2*32 = 64, splits = min(512, ceil(384/64)=6) = 6 → grid = 1*2*32*7 = 448 workgroups. Each handles 32768/6 ≈ 5461 tokens → padded 5504. Traffic: each (m_tile, head) pair reads full prefix once total across splits: 2 m_tiles * 32 heads * 134 MB = 8.6 GB?? No wait — 134 MB is for ALL 8 kv heads. Per kv head: 32768*128*2*2 = 16.8 MB. Each program reads its chunk: 5504 tokens * 128 * 2 * 2 = 2.8 MB. Total programs = 2*32*7 = 448, but each chunk read by... for a given (kv_head, chunk), programs = m_tiles(2) * 4 heads = 8. Total = 8 * 134 MB = 1.07 GB. Yes.

   So BLOCK_M=128 for new=256 → 1.07 GB → ~1.4 ms + causal + reduce → maybe 1.6-1.8 ms → 2.3-2.6x on that cell. 

   But will BLOCK_M=128 with 8 warps spill? acc 128x128 fp32: with 8 warps = 256 threads, each thread holds 128*128/256 = 64 fp32 = 64 regs. q: 128x128 bf16 = 16384 elems / 256 threads = 64 bf16 = 32 packed regs. k tile: BLOCK_N x 128... loaded per iteration, 64x128 bf16 = 8192 elems / 256 = 32 bf16 = 16 packed regs (transient). p: 128x64 fp32 = 8192/256 = 32 regs (transient). v: 64x128 bf16 → 16 regs. Plus indices, masks. Steady state ~64+32 = 96 + transients ~50 = ~150 regs. Should fit under 256. 

   Shared memory: with num_stages=1, Triton might stage k through shared memory for the dot (transposed load). 16KB currently. With BLOCK_M=128, q tile 128x128 bf16 = 32KB might go to shared? Currently 16KB shared with BLOCK_M=64 — that's exactly the k tile (64x128 bf16 = 16KB). Hmm, or v. Anyway 65KB limit, we have room.

   Actually wait — why is shared memory 16KB? For tl.dot with k loaded transposed (offs_d[:, None] indexing → k is [BLOCK_DMODEL, BLOCK_N]), Triton on AMD may stage through LDS. 64x128 bf16 = 16KB. With BLOCK_M=128, if q is staged: 32KB. Still OK.

4. **Also consider BLOCK_N=128 for fewer iterations**: k tile 128x128 bf16 = 32KB shared. Might reduce loop overhead. But register for p: 64x128 fp32 = 8192... similar. Eh, keep 64.

5. **num_stages / pipelining**: Currently num_stages=1. On RDNA3, Triton's software pipelining with num_stages=2 would double-buffer K/V loads through shared memory: 2*16KB = 32KB, still fine. This could hide load latency and boost bandwidth utilization. But it increases shared memory and possibly registers. Worth trying. Actually the current 0.85ms for new=16 at 632 GB/s (4x redundant = 80% peak) suggests loads are already well-utilized. For new=256, 2.1GB/3.26ms = 644 GB/s = 81% peak. Also decent. So pipelining might not add much; reducing traffic is the win.

6. **The causal part for split_id = SPLITS1-1**: For new=256, the last m-tile's causal work is 256 tokens; with BLOCK_N=64, 4 iterations. Small. But note: the causal program (split_id = SPLITS1-1) also loads q and does the triangle. Fine.

   Hmm wait, actually there's an important subtlety: for m-tile 0 (tokens 0-63), causal part is only 64 tokens; for m-tile 3, 256 tokens. These are tiny compared to 5461-token history chunks. Fine.

7. **Reduce kernel**: grid (batch, m_tiles, heads) = 1*2*32 = 64 workgroups for new=256 with BLOCK_M=128. Each reads SPLITS1=7 partials of 128x128 fp32 = 7*64KB = 448KB... total reduce traffic = 64 * 448KB = 28 MB. Negligible. But wait — p_acc allocation: batch * num_m_tiles * head_num * SPLITS1 * BLOCK_M * BLOCK_DV * 4 bytes = 1*2*32*7*128*128*4 = 29 MB. Allocation time? torch.empty is cheap (caching allocator), and "编译不算在内" but allocation happens each call... The benchmark measures kernel time presumably including launch. torch.empty of 29MB from caching allocator ~ microseconds. OK.

   Actually hold on, for new=16/64: p_acc = 1*1*32*13*64*128*4 = 13.6 MB. Fine.

8. **What about new=16 and 64 — can they go faster?** Currently 3.50x and 3.45x → 0.89ms and 0.91ms. Traffic 4x redundant = 537 MB → 0.68 ms min at peak. We're at ~80% of peak. To do better, reduce redundancy: GQA folding for new=16: R = 16*4 = 64 rows = BLOCK_M! So fold G=4 heads with BLOCK_M_tokens=16 → R=64. m_tiles=1, traffic = 1 * 134 MB = 134 MB → 0.17 ms min!! That's 5x less traffic. Round 5 did exactly this (392 workgroups = 1*1*... hmm 392? grid 1×1×392: 8 kv heads * 49 splits? or 32 heads... whatever) and got 0.850ms — same as round 3. Why no better? 156 VGPR spills! R=64, acc 64x128 fp32 = 64 regs/thread @ 4 warps... that shouldn't spill. Unless the GQA kernel had BLOCK_M_tokens=64 → R=256 for new=16? No wait, new=16 → next_pow2... if BLOCK_M=min(64, next_pow2(16))=16, R=16*4=64. Hmm, but the grid was 1×1×392. 392 = 8 kv_heads * 49 splits. So they folded and split 49 ways?? base_wgs = 1*1*8 = 8, splits = min(512, 384/8=48) = 48 → 49. Each program: 32768/48 ≈ 683 tokens → padded 704. 8 programs per... traffic = 134 MB unique (each kv head read once). 134MB/0.85ms = 158 GB/s — way below peak! So it was NOT bandwidth-bound; it was compute/occupancy/spill bound. 392 workgroups, each ~11 iterations of BLOCK_N=64. Hmm, 392 workgroups on 96 CUs = 4 per CU. With spills, slow.

   Wait, that's odd — 0.85ms for 134MB is only 158 GB/s. Something else limited it. Register spills (156!) would do it. Also maybe the causal-mask-in-M-dimension logic added overhead.

   Hmm OK. So for new=16, round 3 is at 80% of bandwidth peak with 4x redundancy. GQA folding could theoretically give 5x, but round 5's attempt gave 1x due to spills. Fixing spills is hard without seeing the kernel.

Let me focus on the biggest, most reliable win: **new=256 cell is at 1.26x; BLOCK_M=128 (with num_warps=8) should roughly halve its traffic → potentially 2.2-2.6x**. Geometric mean: (3.50 * 3.45 * 2.4)^(1/3) ≈ (29)^(1/3) ≈ 3.07. That's a solid improvement from 2.48.

Even better: also try BLOCK_M=256 for new=256? acc 256x128 fp32 with 8 warps = 128 regs/thread for acc alone + q 256x128 bf16 = 64 packed regs → ~200+. Likely spills. Risky. BLOCK_M=128 is safer.

But wait — I should double check the round-3 numbers per cell: "3.50 / 3.45 / 1.26" for new 16/64/256. Geometric mean = (3.50*3.45*1.26)^(1/3) = (15.21)^(1/3) = 2.48. ✓.

If new=256 goes to ~2.5x: (3.5*3.45*2.5)^(1/3) = (30.2)^(1/3) = 3.11.

Can we also improve new=16/64? They're at 80% bandwidth peak with 4x redundancy. Options:
- GQA folding done without spills. For new=16: R=64 (16 tokens * 4 heads), BLOCK_M=64 effectively. For new=64: R = 64*4 = 256 → too big; would need BLOCK_M_tokens=16 → 4 m-tiles → traffic = 4*134 = 537MB, same as now. No win for new=64 via folding unless BLOCK_M=64 tokens with R=256 (spills).

  Hmm wait, for new=64: currently 1 m-tile of 64, 32 heads, 4x redundant = 537 MB, 0.91ms → 68% peak... wait 537MB/0.91ms = 590 GB/s = 74% peak. Folding with R=256 spills. Folding with BLOCK_M_tokens=32, R=128: 2 m-tiles, traffic = 2*134 = 268 MB → 0.34ms min. acc 128x128 @ 8 warps = 64 regs. Feasible! But new code complexity.

  Alternatively for new=64: just accept ~3.45x.

Let me think about what gives the best geometric mean improvement with least risk:

Plan A: BLOCK_M=128, num_warps=8 when max_len_extend >= 128 (or when Lq large). Keep everything else. Expected: new=256 → ~2.3-2.6x, others unchanged. Geo mean ~3.0-3.1.

Plan B: A + GQA folding for small Lq. More complex, riskier.

Actually, wait. Let me reconsider the whole approach. Is there a smarter way to handle the GQA redundancy without folding? 

**Idea: process multiple query heads per program by looping over heads inside, reusing K/V tiles in registers/shared memory.** For a (m_tile, kv_head, split) program: load K/V chunk once, loop over the 4 query heads, doing QK and PV for each. But acc for 4 heads must persist across the KV loop... unless we restructure: outer loop over KV chunks, inner loop over heads, keeping 4 accs of 64x128 = 256x128 total. Same register cost as folding. No.

Alternatively: outer loop over heads, inner over KV — then K/V re-read per head (from L2?). W7900 has 6MB... no, RDNA3 W7900: Infinity Cache 128MB! Oh wait, W7900 has 128 MB Infinity Cache. Hmm! If K/V fits in 128MB... unique KV = 134 MB for the whole benchmark. Close to 128MB. The 4x redundant reads might partially hit in infinity cache! But measured 632 GB/s effective (4x158) suggests they're NOT hitting cache much, or the cache isn't helping because 134MB > 128MB and access pattern streams.

Hmm interesting. Actually with 4 query heads sharing a KV head reading the same chunk concurrently (if scheduled together), they'd hit L2/infinity cache. The grid ordering: program_id(2) = pid2, split_id = pid2 % SPLITS1, cur_head = pid2 // SPLITS1. So consecutive pid2 = same head, different splits. The 4 heads sharing a kv head are SPLITS1 apart in pid2. They'd be scheduled roughly concurrently (512 workgroups, 96 CUs, ~5 waves). So head h and h+1... heads sharing kv head: h, h+1, h+2, h+3 (consecutive heads share kv head since kv_group_num=4 and heads are grouped: head 0-3 → kv 0). So heads 0,1,2,3 are pid2 = 0*13..3*13+12. Workgroups 0-51 dispatch roughly in order... they'd read the same chunks at roughly the same time → cache hits possible. But measured bandwidth suggests limited benefit. Whatever.

Let me also reconsider: maybe the biggest lever for ALL cells is reducing the 4x GQA redundancy via folding, but doing it register-carefully. Round 5 failed due to spills. The spills came from... I don't have round 5's kernel code. The description says "把共享同一个 KV 头的 G 个查询头折叠进 M 维（一行 = (token, head)，因果掩码按 token...". With BLOCK_M=64 tokens and G=4 → R=256 rows → acc 256x128 fp32 = 128KB → definitely spills (156 VGPRs spilled confirms).

If instead we fold with R=64 always: BLOCK_M_tokens = max(1, 64//G) = 16 for G=4. For new=16: 1 m-tile, traffic 134MB. For new=64: 4 m-tiles, traffic 537MB (same as now). For new=256: 16 m-tiles, traffic 2.1GB (same as now!). So R=64 folding only helps new=16. Meh.

The cleanest big win remains BLOCK_M scaling for new=256. Let me also think: should BLOCK_M depend on Lq? For Lq=16: BLOCK_M=16 (current: min(64, next_pow2(16))=16). Wait, current code: BLOCK_M = min(64, triton.next_power_of_2(Lq)). For Lq=16 → 16. For Lq=64 → 64. For Lq=256 → 64.

Hmm wait, for new=16, BLOCK_M=16, so m_tiles=1, and the dot is 16x128 @ 128x64 → M=16, fine for MMA. For new=64, BLOCK_M=64.

So proposal: in `_split_launch_config`, choose BLOCK_M based on Lq: if Lq >= 128, use BLOCK_M=128 (with num_warps=8); else keep 64. Actually more precisely: BLOCK_M = min(128, next_pow2(Lq)) but cap registers... For Lq=256: BLOCK_M=128 → 2 m-tiles. For Lq=512: BLOCK_M=128 → 4 m-tiles (vs 8 before). Hmm, but BLOCK_DMODEL could be up to 256 (guard). Register pressure scales with BLOCK_M * BLOCK_DV.

Let me define: BLOCK_M = 64 normally; if Lq >= 128 (i.e., BLOCK_DMODEL... no, Lq is head dim!). Wait, Lq is the head dimension (q_extend.shape[-1]), not the number of new tokens! Let me recheck.

`Lq, Lv = q_extend.shape[-1], v_extend.shape[-1]` — head dims! And max_len_extend is the new token count. BLOCK_DMODEL = next_pow2(Lq) = 128 for head dim 128. BLOCK_M = min(64, next_pow2(Lq))?? That's min(64, 128) = 64. Oh I see, BLOCK_M is capped by head dim power-of-2?? That's weird — BLOCK_M is the M tile (tokens), why cap by Lq? Probably a quirk: `min(64, triton.next_power_of_2(Lq))` — for head dim 128, next_pow2=128, min→64. For head dim 64: next_pow2=64, min→64. For head dim 32: →32. Weird but OK, it's just ensuring BLOCK_M ≥ ... whatever. For our benchmark Lq=128 → BLOCK_M=64 always.

And num_m_tiles = cdiv(max_len_extend, BLOCK_M): new=16→1, new=64→1, new=256→4.

OK so my plan: for the split kernel, when max_len_extend is large (say ≥ 128), use BLOCK_M=128 and num_warps=8. This halves/quarters the m-tiles for new=256 (2 tiles instead of 4), cutting K/V traffic 2x.

Wait, new=256 with BLOCK_M=128: 2 m-tiles. Traffic = 2 m-tiles * 4 heads-per-kv * 134MB = 1.07GB vs 2.1GB. 2x reduction. Time from 3.26ms → ~1.7-1.9ms (if bandwidth stays 80% peak) → 4.113/1.8 ≈ 2.3x. 

Could go further: BLOCK_M=256, 1 m-tile, traffic 537MB → ~0.9ms + overheads → maybe 4x. But registers: acc 256x128 fp32 @ 8 warps (256 threads) = 128 regs/thread; q 256x128 bf16 = 64 packed regs; ~200+ total with transients → likely spills (max 256 VGPR... actually RDNA3 allows up to 256? architectural limit 512? Triton would spill). Risky. Also shared memory for q staging: 256x128 bf16 = 64KB < 65536? 65536 bytes exactly! Borderline. Hmm, 64KB for q + k tile... might exceed. Skip BLOCK_M=256 for now; maybe try 128 first, then experiment.

Actually, wait. Let me reconsider GQA folding once more, because it has 4x traffic reduction potential for ALL cells if done with R=64 and appropriate m-tiling... no, as computed, R=64 folding only helps Lq=16.

Hmm, what about a hybrid: fold G heads AND use BLOCK_M=128 for new=256? R = 128*4 = 512 rows. No way.

What about folding G=2 (pairs of heads)? R = 128 tokens * 2 = 256. No.

OK, BLOCK_M=128 it is, for large max_len_extend. But hold on — what about the case where max_len_extend=256 but we also want new=16/64 unchanged: they use BLOCK_M=64 (16→16, 64→64). Fine.

Now, num_warps: currently 4 for the split kernel. For BLOCK_M=128, use 8. The kernel launch currently hardcodes num_warps=4 in the launch. I need to plumb num_warps through. `_split_launch_config` returns (BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits). I can add num_warps to the return, or compute in launch. Let me add it.

Also num_stages: keep 1. Maybe try 2 later.

Wait, actually, let me reconsider whether BLOCK_M=128 will actually help or whether the bottleneck for new=256 is something else. Let me recompute round 3's new=256 numbers:

- Grid: (1, 4, 32*4=128) = 512 workgroups. SPLITS1=4, so 3 history splits + 1 causal. splits = min(max_useful=512, ceil(384/128)=3) = 3. ✓.
- Each history program: chunk = ceil(ceil(32768/3)/64)*64 = ceil(10923/64)=171 → 171*64 = 10944. 3*10944 = 32832 ≥ 32768 ✓. ~171 iterations.
- Work per program: 171 iters * (load 16KB K + 16KB V + 2 dots 64x64x128). 
- Total K/V traffic: 4 m-tiles * 32 heads * 32768 tokens * 128 dim * 2 B * 2 (K,V) = 4*32*32768*512 = 2.147 GB. At 794 GB/s → 2.70 ms. Measured total 3.26 ms (4.113/1.26). So ~83% bandwidth efficiency. Compute overlaps.

With BLOCK_M=128: traffic 1.07 GB → 1.35 ms min. If efficiency holds ~83% → 1.63 ms + causal + reduce + launch overheads → say 1.8-2.0 ms → speedup 4.113/1.9 ≈ 2.17x. Geo mean (3.5*3.45*2.17)^(1/3) = (26.2)^(1/3) = 2.97. 

Hmm, but wait: with BLOCK_M=128, base_wgs = 1*2*32 = 64, splits = ceil(384/64) = 6 → SPLITS1=7, grid = 1*2*32*7 = 448 workgroups. Each history program: chunk = ceil(ceil(32768/6)/64)*64 = ceil(5462/64)=86 → 86*64 = 5504. ~86 iterations. More parallelism, same traffic. Good.

But register pressure with BLOCK_M=128, 8 warps: let me estimate more carefully.
- acc: 128x128 fp32 = 16384 elems / 256 threads = 64 regs.
- q: 128x128 bf16 = 16384 / 256 = 64 bf16 = 32 packed regs.
- Per iteration: k tile 64x128 bf16 (loaded transposed as 128x64): 8192/256 = 32 bf16 = 16 packed regs. qk: 128x64 fp32 = 8192/256 = 32 regs. p: same 32 (converted to bf16: 16 packed). v: 64x128 bf16 = 16 packed regs.
- Steady: acc 64 + q 32 = 96. Transient peak: qk/p/v ~ 32+32+16 = 80 → total ~176 + addressing/masks ~20 = ~196. Under 256? Maybe. RDNA3 per-thread VGPR limit is 256 (architectural 512 shared among waves?). Actually gfx1100: 512 VGPRs per... hmm, max 256 per thread I think. Triton will tell us in 体检. If it spills, we can reduce BLOCK_N to 32 for the 128 case, or use num_warps=8 with BLOCK_M=128... or accept mild spills.

Alternatively BLOCK_M=128 with num_warps=4 (128 threads): acc = 128 regs, q = 64 packed → 192 + transients → definite spill. So 8 warps needed.

Hmm, wait, but there's another consideration: with 8 warps and BLOCK_M=128, BLOCK_N=64: the dot 128x128 @ 128x64 across 8 warps (wave32): each wave handles 16 rows? Fine.

Also shared memory: Triton on AMD stages dot operands in LDS. q (128x128 bf16 = 32KB) might be staged once; k (128x64 = 16KB) per iter; with num_stages=1 no double buffer. Total maybe 48KB < 64KB. OK.

Let me also think about whether to bump BLOCK_N for the large case to reduce iteration count and improve K load efficiency. K load is transposed (gather along kv_indices, strided by stride_buf_kbs). Each column is a token's 128-dim vector (256 bytes contiguous). 64 columns → 64 * 256B = 16KB per load, in 256B chunks — decent coalescing. BLOCK_N=128 → 32KB, fewer iterations, same traffic. Might help slightly. But keep 64 for safety; maybe test later.

Now, second thought on new=16/64: can BLOCK_M=128 help there? new=16: BLOCK_M=128 > 16 → 1 m-tile, but the dot M=128 with only 16 valid rows — wasteful compute (8x waste) but bandwidth same. Actually mask_m handles it; compute waste might slow it. Keep BLOCK_M=64 for small Lq... but actually for new=16, current BLOCK_M=16. Hmm, wait: BLOCK_M = min(64, next_pow2(Lq)) = min(64,128) = 64 for Lq=128?! Wait, Lq=128 (head dim), next_pow2(128)=128, min(64,128)=64. So BLOCK_M=64 even for new=16! Then m_tiles = cdiv(16,64) = 1. The dot is 64x128 with 48 masked rows. Hmm, so for new=16, BLOCK_M=64 already, wasting 4x compute on masked rows. But it's bandwidth-bound anyway (0.85ms vs 0.68ms min), so the wasted compute hides under memory. OK.

Wait, I misread earlier. BLOCK_M = min(64, next_power_of_2(Lq)) where Lq is head dim = 128 → BLOCK_M = 64 always for our benchmark. num_m_tiles: new=16→1, 64→1, 256→4. Yes.

So for new=16: 1 m-tile, 32 heads, splits=ceil(384/32)=12 → SPLITS1=13, grid=416. Traffic 4x134=537MB → 0.68ms min, measured 0.85ms (round 3: 3.50x → 3.126/3.5 = 0.893ms; hmm the round-5 measurement said 0.850ms for round-5 kernel; round-3 was 0.893ms). ~76% peak.

Can we do better for new=16/64? The 4x GQA redundancy is the issue. GQA folding with R=64: for new=16, BLOCK_M_tokens=16, R=64. 1 m-tile. Traffic = 134MB → 0.17ms min. Even at 50% efficiency → 0.34ms → 9x! But round 5 tried and got 0.85ms due to spills. The spills likely came from the kernel structure (maybe they kept BLOCK_M=64 tokens → R=256). If I write it with R=64...

Hmm, but this is a big change and risky. Let me think about the cost-benefit. Current geo mean 2.48. 

Option A (BLOCK_M=128 for Lq=256): → ~2.97. 
Option B (A + GQA fold for new=16): new=16 could go 0.89 → 0.4ms → 7.8x?? Geo mean (7.8*3.45*2.17)^(1/3) = (58.4)^(1/3) = 3.88. Big if it works, but round 5's failure suggests difficulty.

Actually, wait. Let me reconsider. For new=16, why is round 3 at only 76% of peak? 416 workgroups, each ~43 iterations (chunk 2752/64). Load latency hiding via occupancy: 416/96 ≈ 4.3 workgroups/CU. Shared memory 16KB each → 4/CU max (64KB). Registers? If ~128 regs/thread * 128 threads = 16K regs... per CU (2 SIMD... wave32, each SIMD 512 VGPRs?) hmm. Anyway ~4 waves/CU * 4 warps = 16 warps/CU. RDNA3 CU has 2 SIMD32, each can hold... max waves per SIMD ~8? So 16 warps/CU is decent occupancy.

The inefficiency might be from the transposed K gather: kv_indices are scattered slots, so K loads are 256B-contiguous chunks at scattered addresses. 256B = 2 cache lines (128B). Fine. V loads: offs_kv_loc[:, None] * stride + offs_dv — each row is 128 contiguous bf16 = 256B. Also fine.

Hmm, 76% is okay. The bigger fish is new=256.

Let me also reconsider: is there redundancy in the causal part or reduce kernel? No, tiny.

Another idea for new=256: **increase splits more** — currently splits=3 → 448... wait with BLOCK_M=128, base_wgs=64, splits=6. Already more parallel. Traffic is the limit, not parallelism.

Another idea: **avoid re-reading K/V across m-tiles by having one program do all m-tiles for a head with acc in... no, registers.**

What about **splitting D (BLOCK_DV)**? No.

What about using **smaller BLOCK_DMODEL tiles**? No, D=128 fixed.

OK let me also think about the **num_warps for the existing BLOCK_M=64 cases**. Currently 4. Traffic-bound at ~76-83%. More warps won't reduce traffic. Software pipelining (num_stages=2) might push toward 90% peak: new=16: 0.89 → 0.75ms → 4.17x. Modest. And risks shared memory (2 stages * 16KB = 32KB, fine) and registers. Could try.

Actually, hmm, wait. Let me reconsider the GQA redundancy issue more cleverly. The 4 query heads sharing a KV head each launch separate programs that read the same K/V chunk. If instead ONE program handled all 4 heads for a token-tile, reading K/V once... that's GQA folding. The register issue is acc = R x 128 where R = tokens*4.

BUT: what if we fold heads into the N dimension instead? No, N is KV tokens.

What if we keep BLOCK_M=64 tokens and fold G=4 → R=256, but split the D dimension of acc across... no.

Alternatively: **two-pass over heads within a program, sharing K/V via shared memory**? Load K tile to shared (16KB), then for each of 4 heads: dot(q_h, k_shared) → but q_h for 4 heads = 4*64x128 = 32KB registers... and 4 accs = 4*64x128 fp32 = 128KB. No.

The register wall is fundamental: to reuse K/V across G heads, you need G accumulators live (or re-read K/V per head). Unless... you process heads sequentially over the WHOLE chunk: for head in 4 heads: for chunk in splits: ... but then K/V re-read per head (4x) — same as now, unless K/V chunk stays in cache. Which brings back infinity cache.

Hmm, actually here's a thought: W7900 has 128MB Infinity Cache. Unique KV = 134MB. If we could get the 4 redundant reads to hit in infinity cache... The access pattern: all 416 workgroups stream through their chunks. Workgroups for the same chunk (4 heads * same split) are pid2 = h*13 + split for h in 0..3 (for kv head 0)... they're 13 apart. Dispatch order on AMD: workgroups dispatched in linear id order roughly. With 416 workgroups and ~96*4 = 384 concurrent, most are resident simultaneously. The 4 heads reading the same chunk would be at the same loop iteration roughly → temporal locality → infinity cache hits! But measured 76% of DRAM peak with 4x traffic → if cache were helping, effective DRAM traffic would be less and time shorter. Since time = traffic/0.76peak, it seems NO cache benefit. Maybe because each workgroup's chunk is 2752 tokens * 512B = 1.4MB, and 4 heads * 12 splits * 8 kv heads = 384 chunks * 1.4MB = 537MB total working set streaming through 128MB cache — by the time head h+1 reads chunk c, head h may have evicted it. Eviction depends on scheduling. Hard to control.

OK, I'll stop theorizing and go with concrete changes:

**Change 1: BLOCK_M=128 + num_warps=8 when max_len_extend >= 128** (in `_split_launch_config`). This targets new=256 (and any Lq... wait max_len_extend is new tokens; for our benchmark Lq=256 new tokens). Actually condition should be on max_len_extend (M dimension), not Lq (head dim). For max_len_extend=256: BLOCK_M=128 → 2 tiles. For 16/64: keep 64.

Hmm wait, but should I also consider BLOCK_M=128 when max_len_extend=64? No — 64→1 tile already, BLOCK_M=64 is fine (smaller acc, less waste).

What about max_len_extend=128? BLOCK_M=128 → 1 tile vs 2 tiles with 64. Traffic halves. Good. So condition: max_len_extend >= 128 → BLOCK_M=128. But also ensure BLOCK_M doesn't exceed... it's fine.

Actually, more generally: choose BLOCK_M to minimize (num_m_tiles) while keeping acc registers manageable: BLOCK_M = 128 if max_len_extend > 64 else 64 (and ≥16). Let me write: 

```python
BLOCK_M = 128 if max_len_extend >= 128 else min(64, triton.next_power_of_2(Lq))
num_warps = 8 if BLOCK_M == 128 else 4
```

Wait, but there's the existing quirk `min(64, next_power_of_2(Lq))` for BLOCK_M. For Lq < 64 (small head dim), BLOCK_M < 64. Keep that for the small path. For the 128 path, require BLOCK_DMODEL ≤ 256 (already guarded) — register estimate: acc 128*256 fp32... if BLOCK_DV=256, acc = 128 regs/thread @ 8 warps + q 128x256 bf16 = 64 packed → 192 + transients → spill! So gate BLOCK_M=128 on BLOCK_DV ≤ 128 too. For our benchmark BLOCK_DV=128. Fine. Let me add that guard: use BLOCK_M=128 only if BLOCK_DMODEL ≤ 128 and BLOCK_DV ≤ 128 and max_len_extend ≥ 128. Else fallback.

Hmm, actually also num_warps is currently returned... no, `_split_launch_config` returns 5 values and the launch hardcodes num_warps=4. I'll change the return to include num_warps, or compute separately. Cleanest: return (BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits, num_warps).

Also the reduce kernel uses num_warps=4 hardcoded; for BLOCK_M=128, BLOCK_DV=128: reduce loads SPLITS1 * 128x128 fp32 tiles; 4 warps fine (it's elementwise-ish). Keep 4. Actually with BLOCK_M=128 the reduce does more work per program; 4 warps OK. Could bump to 8 for symmetry but not needed. Hmm, actually the reduce kernel's acc is 128x128 fp32 = 64 regs/thread @ 4 warps (128 threads)... 16384/128 = 128 regs! Plus a_s tile 128 regs... wait no, it loads a_s and accumulates: acc += a_s * w — acc 128 regs + a_s transient 128 regs = 256 → spill risk at 4 warps! Let me bump reduce num_warps to 8 when BLOCK_M=128. Or just always... for BLOCK_M=64: acc 64x128 = 8192/128 = 64 regs @ 4 warps, fine. So: reduce num_warps = 8 if BLOCK_M == 128 else 4.

Hmm, actually, let me reconsider — maybe simpler to keep reduce at 4 warps but it might spill for BLOCK_M=128. The reduce is a small fraction of time though. But spills could make it slow. Let me just set it to 8 for BLOCK_M=128.

**Change 2 (maybe): num_stages=2 for the split kernel** to pipeline K/V loads. This could improve bandwidth utilization for all cells. Risk: shared memory 2*16KB = 32KB (fine), registers up. Let me consider doing this in a later round after seeing Change 1 results. Actually, the instructions

Considering the limited time by the user, I have to give the solution based on the thinking directly now.