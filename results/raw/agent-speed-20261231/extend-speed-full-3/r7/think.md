The 256 case goes through _fwd_kernel with 128 workgroups, achieving only 32 GB/s — clearly terrible. Wait, 32 GB/s for 32768 history tokens... let's compute. Per query head: reads K and V for 32768 prefix tokens... but the prefix is shared across kv heads (8 kv heads, 32 query heads → kv_group_num=4). So each of 4 query heads in the group reads the same KV. Total KV read = 32 q heads × 32768 × 128 × 2 bytes × 2(K,V) = 32*32768*128*2*2 = 536 MB. At 32 GB/s that's 16 ms... hmm but measured 4.148 ms. Let's recompute: 32768*128*2 bytes = 8.4 MB per K per head; K+V = 16.8MB; times 32 heads = 537 MB; /4.148ms = 129 GB/s. Hmm they said 32GB/s — maybe they count unique bytes: 32768*128*2*2*8 kv heads = 134 MB /4.148 = 32 GB/s. Right, they count distinct bytes.

In the split case: 96 workgroups, 1.266 ms, 134MB → 106 GB/s. Still far from 794 GB/s. So there's a lot of headroom.

Key issue: the 256 case only gets 128 workgroups with BLOCK_M=64 (4 m blocks × 32 heads). That's 128 workgroups over 96 CUs → ~1.33 waves, poor. Also register spilling 106.

Why is _fwd_kernel so slow at 256? Each workgroup does prefix loop of 32768/64 = 512 iterations of BLOCK_N=64. Total work: 128 workgroups × 512 iters. Each iteration: dot(64x128,128x64) + dot(64x64,64x128). Hmm.

The split path with 3 splits gives 96 workgroups and gets 2.46x. For 256 tokens, we could also use the split path: head_num * m_blocks = 32*4 = 128 ≥ 96, so it doesn't trigger. We should lower the threshold, or better: use split-KV whenever beneficial. With 128 workgroups already > 96 CUs, splitting adds partial-write overhead but... Actually the real problem may be that with only 128 workgroups and BLOCK_M=64, each workgroup is doing a long sequential loop → poor latency hiding, and register spilling.

Better idea: for 256 case use BLOCK_M=64 but split the prefix into, e.g., 2-4 splits to get 256-512 workgroups. Or reduce BLOCK_M to 32 → 8 m blocks × 32 heads = 256 workgroups. But smaller BLOCK_M means more redundant KV reads (each m block re-reads the whole prefix). With BLOCK_M=64 vs 32: 2x more KV traffic. Since we're at 32-106 GB/s (memory not the bottleneck), parallelism matters more.

Actually let's think about the fundamental limit. Work: for the benchmark, 32768 prefix, causal. FLOPs: per query token, attend to ~32768 keys avg → 32 heads × 32768 × 128 × 2 × 2 (QK and PV) × 2 flops = 32*32768*128*2*2*2 = 1.07 GFLOP... let me: QK^T: 32768*128*2 = 8.4 MFLOP per head per query token; PV same. So 16.8 MFLOP per head-token; ×32 heads ×256 query tokens = 137 GFLOP. W7900 bf16 ≈ 122 TFLOPS dense (non-doubled: 92 CUs... actually W7900 is 122 TFLOPS). Hmm at 122 TFLOPS that's 1.1 ms. Hmm, so 4.148 ms is ~3.7x off peak. For 16 tokens: 8.6 GFLOP → 0.07ms at peak; memory bound: 134MB at 794 GB/s = 0.17 ms. We get 1.266 ms. So 7x off memory bound.

Big opportunity. The KV gather: kv_indices are shuffled, so K reads are strided: each row of 128 elements × 2 bytes = 256 bytes contiguous. That's fine for coalescing (256B = 2 sectors×... fine). But the K is loaded transposed: offs_d[:, None] with offs_kv_loc[None,:] — the contiguous dimension is offs_d which is the row dim (dim 0). So the load is K[d, n] layout where memory is contiguous along d. In Triton that means... the tile is [BLOCK_DMODEL, BLOCK_N] with stride 1 along dim 0. That's a transposed load — should still be ok but the shared memory layout / global coalescing: threads assigned... Triton handles it.

Main lever: reduce redundant KV traffic by having each workgroup handle all 4 query heads sharing a KV head? That would reduce KV reads 4x but they're already at 32-106 GB/s not bandwidth-bound.

Alternative: increase BLOCK_N to 128 or 256 to get longer, better pipelined loops. And use num_stages=2/3 for software pipelining to hide gather latency. Currently num_stages=1! That's likely the big killer — no prefetch. With num_stages=1 and register spill 218, we're latency-bound.

But rounds 2/3 tried num_stages=2 and failed on compile / correctness. Hmm, the health check failed. Let me be careful.

Actually the reason for spilling: BLOCK_DMODEL=128, BLOCK_M=64, BLOCK_N=64, num_warps=4. acc is 64×128 fp32 = 8192 floats / 128 threads = 64 regs per thread just for acc. Plus q 64×128 bf16 = 8192 halfs = 4096 regs... q in registers as bf16 packed = 32 regs. Plus k tile 128×64. Way over 256 regs. So spilling 218. Increasing BLOCK_M would be worse; num_warps=8 would halve per-thread regs.

Let me try: num_warps=8 for the main kernel. acc: 64×128/256 threads = 32 regs. That should remove most spill. But matrix instruction efficiency with 8 warps on 64x64 tiles... fine.

Hmm but I can't test. I only get feedback per round. Let me make a careful set of changes with the best expected value.

Priorities:
1. Get the 256 case onto a faster path. It currently gets 1.00x, dragging geomean. If I get it to ~2x, geomean goes to ~2.2.
2. Speed up the 16/64 case further.

For the 256 case: currently _fwd_kernel, 128 workgroups, num_stages=1, num_warps=4, spill 106. Options:
- num_warps=8 → less spill, better occupancy? Still 128 workgroups.
- Use split path with split_count=2 → 256 workgroups.

Actually why is _fwd_kernel so slow relative to _fwd_split? _fwd_split: 96 workgroups, 3 splits, each does ~171 prefix iterations for the 32768/3/64 = 170. Plus causal. Time 1.266ms → per workgroup-iteration ≈ 1.266ms/171 = 7.4 µs?? no: all 96 run concurrently (96 CUs). So 171 iterations take 1.266 ms → 7.4 µs per iteration?! That's insanely slow. Each iteration is 64×64×128 ×2 dots = 2.1 MFLOP. 7.4µs → 0.28 TFLOPS per CU... no wait, per workgroup. With 1 workgroup per CU, total = 96 × 2.1MFLOP/7.4µs... hmm, that gives 27 TFLOPS. Hmm, actually W7900 peak 122 TFLOPS but per-CU with 1 wavegroup of 4 warps... Each CU has 2 CUs? "48 WGP, each 2 计算单元, 共 96". So 96 CUs. One workgroup of 4 warps per CU uses 4/8 warps... a CU (WC/dual-issue) can hold up to 8 warps... Anyway.

Memory: 134 MB/1.266ms = 106 GB/s. Way below 794. So we're compute/latency bound.

The bottleneck likely: only 4 warps per workgroup and 1 workgroup per CU → 4 warps out of possible 8... Actually RDNA3 CU has 4 SIMD, each with... AMD CU: 4 SIMD16 units (in RDNA3 wave32, each SIMD processes...). Occupancy: 1 workgroup of 4 warps = 1 warp per SIMD. That's low — latency hiding relies on instruction-level parallelism. With num_stages=1 there's no prefetch of the next K/V, so each iteration stalls on global load latency (~hundreds of cycles).

So: num_stages=2 with BLOCK_N=64 would double K/V smem: 128*64*2*2 (K,V) = 32KB, times stages... limit 64KB. Might fit at 2 stages = 32KB. Plus q. Might be fine.

But round 3 said num_stages=2 failed correctness? No — round 3 "停在对错" was a compile error in causal loop variable naming, which was fixed in round 5. So num_stages=2 hasn't really been tested on the split kernel in a passing round... Actually round 6's split kernel uses num_stages=1 and passed. Hmm.

Let me think about what's the highest-confidence improvement.

Idea: the biggest structural win — the KV gather. Each K row is 256 bytes contiguous, but 64 rows scattered. That's 64 separate 256B transactions — fine, 256B = 8 sectors of 32B, coalesced well. So bandwidth-wise fine.

Alternative structural win: process multiple query heads per workgroup (kv_group_num=4). Load K,V once, use for 4 query heads. This cuts KV traffic 4x AND cuts the number of... no, it reduces workgroups 4x (bad for parallelism) but each does 4x work. Not helpful unless bandwidth-bound.

Hmm, what limits us? Let's estimate more carefully for the split kernel case (16 tokens, BLOCK_M=64 mostly wasted, 1 m block, 32 heads, 3 splits = 96 workgroups). Each workgroup: prefix loop ~171 iterations. Per iteration:
- load kv_indices (64 int)
- load K tile 128×64 bf16 = 16KB
- dot: (64×128)×(128×64) → 64×64 output. In MFMA/wmma terms with matrix_instr_nonkdim=16, kpack=2: this is a 64x64x128 matmul = 1M MACs. On RDNA3, per CU: 128 fp16 MACs/cycle? W7900: 96 CU... 122 TFLOPS / 96 CU / 2.5GHz ≈ 254 FLOP/cycle/CU = 127 MAC/cycle. So 1M MAC / 127 = 8300 cycles for the two dots (QK 64×64×128 = 524K MAC, PV 64×64×128 = 524K → total 1.05M MAC) → ~8300 cycles per iteration! At 2.5 GHz that's 3.3 µs. And measured 7.4 µs/iteration. But wait — only 1 workgroup per CU uses only 1 of ... hmm, actually the peak assumes all SIMDs busy. A single wavegroup (4 warps, one per SIMD) can achieve full MFMA throughput if each SIMD issues back-to-back MFMA. With wave32 and SIMD32 on RDNA3, each SIMD has a 16-wide... RDNA3 wave32 mode: SIMD16 pairs. Hmm.

Anyway ~8300 cycles minimum vs measured ~18500 cycles (7.4µs at 2.5GHz). So we're at ~45% of peak compute. That's actually not bad for a gather-based attention! So the 16-token case at 1.266 ms is near compute-limited given BLOCK_M=64 with only 16 real rows.

AH — that's the key! For 16 tokens, BLOCK_M=64 means 48/64 rows wasted. Using BLOCK_M=16 would cut compute 4x. But then more m blocks... no, m_blocks=1 either way. With BLOCK_M=16, head*blocks = 32 workgroups, so split_count=3 → 96. Compute per workgroup drops 4x → potential ~0.32 ms! But BLOCK_M=16 with MFMA... tl.dot needs M≥16. 16 is allowed. Register pressure drops massively (acc 16×128 fp32 = 2048/128 threads=16 regs). No spill.

For 64 tokens: BLOCK_M=64 exactly, no waste. Could use BLOCK_M=32 → 2 m blocks × 32 heads = 64 workgroups, split=2 → 128 workgroups... but each does half the prefix work. Total compute same. Parallelism 128 vs 96 — slightly better load balance? Actually with 96 workgroups and 96 CUs, it's exactly 1 wave. Fine.

So: for 16 tokens use BLOCK_M=16. That's a big win potentially: 1.266 → maybe 0.5 ms → 6x.

Wait but is compute really the bound, or is it memory? With BLOCK_M=16, memory is unchanged (still read all KV once per m-block; 1 m-block either way). So we'd go from 1.266 to max(memory 0.17ms, compute 0.34ms)... ~0.4ms → 7x. Big.

Hmm, but wait: does BLOCK_M=64 with 16 rows actually cost 4x compute? The dot is over the full 64 rows regardless. Yes.

Let me also check: with BLOCK_M=16, tl.dot(q(16,128), k(128,64)) — Triton requires M multiple of 16 for MFMA; fine. matrix_instr_nonkdim=16... that param is for the M/N dim? matrix_instr_nonkdim controls the instruction shape. Fine.

Now for the 256 case: m_blocks = 4 with BLOCK_M=64, exactly. No waste. head*blocks=128 ≥96 so no split. 128 workgroups on 96 CUs → 1.33 waves → poor tail. Better: use split to get to... hmm, or BLOCK_M=32 → 8 blocks × 32 = 256 workgroups = 2.67 waves. Each does half the M rows but same prefix → total KV reads 2x, total compute same. With 256 workgroups and 96 CUs, waves = 2.67, tail waste = 0.33/2.67 = 12%. vs 128 workgroups: 1.33 waves, waste = 0.33/1.33=25%. Hmm.

Actually better: split_count=2 → 256 workgroups, each half the prefix. Compute total same, memory same (each m-block's prefix read split across 2 workgroups). That's ideal: 256 workgroups = 2.67 waves... still tail. Or split_count=3 → 384 = 4 waves exactly. 96*4=384. Nice. With split 3: 4*32*3 = 384 workgroups, each doing 32768/3/64=171 prefix iterations + causal. Total memory read same as before (each m-block reads prefix once, split among 3). Combine cost: total_q=256, tiny.

But careful: causal part is given to the last split only — load imbalance. With split_count=3 and causal work of 256 tokens (4 blocks of 64) → last split does extra ~4 iterations. Negligible.

So rule: choose split_count so that head_num*m_blocks*split_count is a multiple of 96 (or ≥96 and as close to a multiple as possible), and cap it.

Generalize the trigger: currently `head_num * m_blocks < 96`. Change to always split when batch==1 and prefix is long, choosing split_count = clamp(round to make waves good).

Let me define: progs = head_num * m_blocks. waves = ceil(progs/96). waste = 1 - progs/(waves*96). Choose split_count in 1..8 to minimize (ceil(progs*s/96)*96)/(progs*s)... i.e., minimize total slots. Actually total time ∝ waves_total = ceil(progs*s/96) × (work/s) = ceil(progs*s/96)/s. Minimize that.

For progs=128: s=1 → 2 (ceil(128/96)=2); s=2 → ceil(256/96)=3 /2 = 1.5; s=3 → 4/3=1.33; s=4 → ceil(512/96)=6/4=1.5; s=6→ceil(768/96)=8/6=1.33; s=7→ceil(896/96)=10/7=1.43. So s=3 or 6 gives 1.33. s=3 best (less overhead). → 128*3=384=4 waves exactly. 

For progs=32 (16 tokens): s=1 → 1; wait ceil(32/96)=1 → 1.0. Hmm! With BLOCK_M=64 and 16 tokens, progs=32, 1 wave. Splitting: s=2→ceil(64/96)=1/2=0.5; s=3→1/3=0.33; s=4→ceil(128/96)=2/4=0.5. So s=3 gives 0.33 → matches current 3 splits. s=3 is what the current code picks (cdiv(96,32)=3). Good.

For progs=64 (64 tokens, BLOCK_M=64): s=1→1; s=2→ceil(128/96)=2/2=1; s=3→ceil(192/96)=2/3=0.67; s=4→2/4=0.5; s=5→ceil(320/96)=4/5=0.8; s=6→6/6=1. So s=4 best → 256 workgroups, 2.67 waves, each doing 1/4 of prefix. Hmm but that assumes perfect. Currently s=3 (cdiv(96,64)=2? no: cdiv(96,64)=2). Wait current code: split_count = max(1, cdiv(96, head_num*m_blocks)) = cdiv(96,64)=2. But reported grid was 96 = 1×32×3. Hmm, for 64 tokens: m_blocks = cdiv(64,64)=1, progs=32, split=3. Yes! Because BLOCK_M=64 and 64 tokens → 1 m block. Right, for both 16 and 64 tokens m_blocks=1.

OK so with BLOCK_M=16 for Lq≤16: progs = 32*1 = 32, split=3.

Now also consider BLOCK_M=32 for 64 tokens: m_blocks=2, progs=64, and no wasted rows (64=2*32). Compute same as BLOCK_M=64. But causal masking waste: with BLOCK_M=64 the diagonal block does full 64×64 with causal — fine.

Real waste with BLOCK_M=64: none for 64 tokens. So compute is minimal. So why 1.284ms for 64 tokens vs 1.266 for 16? Same work. Yes both ~1.27ms.

So for the 64-token case, the win must come from either better MFMA utilization or... Let's reconsider: is it memory bound after all? 134 MB / 1.27ms = 106 GB/s. Not memory bound at peak, but the gather pattern: 64 scattered rows × 256B. Each row 256B = 8 × 32B sectors. With 4 warps loading a 128×64 tile transposed... The load of K as [BLOCK_DMODEL, BLOCK_N] with dim0 contiguous means consecutive threads along dim 0. Triton will vectorize. Should be ok.

Hmm, but maybe the real issue is that with only 3 splits and 96 workgroups each doing 171 iterations sequentially with num_stages=1, we stall on memory. Let's estimate memory latency: ~500-1000 cycles. Per iteration compute ~8300 cycles, so hiding one iteration's latency needs only prefetch depth 1. num_stages=1 means no prefetch → stall = latency each iteration = maybe 800 cycles out of 9100 → 9%. Not the main issue.

Then the main issue is MFMA throughput with only 4 warps. Hmm. Let's reconsider peak: W7900 bf16 with 2x packing... "matrix_instr_nonkdim=16, kpack=2" suggests using v_wmma/v_dot4 with fp16/bf16. W7900 spec: 122 TFLOPS fp16 (with FP16 accumulate?) Actually W7900: 625 AI TFLOPS? no. Let's say ~122 TFLOPS bf16. 96 CUs at 2.5GHz → 122e12/(96*2.5e9) = 508 FLOP/cycle/CU = 254 MAC/cycle/CU. With wave32 and RDNA3, each CU has 4 SIMD16 (dual-issue). A single wavegroup with 4 warps = 1 warp per SIMD. Each MFMA wave32 op on 16x16x... For 64x64x128 matmul: number of MFMA instructions: with v_dot_bf16 (16x16x16 per instruction?) Hmm.

Per instruction each SIMD does 16x16 output... Let's just say: 4 warps each issuing back-to-back MFMAs could saturate. 4 warps × 16x16 tiles... 

Measured 45% of "peak". Realistically achieving ~60-70% on AMD for attention is good. So compute-bound at ~45% — improving requires better instruction mix, not easy.

BUT: for the 16-token case, BLOCK_M=16 removes 4x waste → 4x. That's the clear win. Let me check: does the 16-token case really waste? m_blocks=1, BLOCK_M=64, cur_seq_len_extend=16. The dot computes 64 rows. Yes, 4x waste. Also the causal part.

So change 1: BLOCK_M for the split path should be min(64, next_pow2(max_len_extend)) — i.e., choose BLOCK_M based on actual extend length. But BLOCK_M is chosen in _get_block_sizes_for_extend_attention(Lq, Lv) which doesn't get max_len_extend. I can compute a separate BLOCK_M in extend_attention_fwd for the split path. Since split path only handles batch_size==1, I can use max_len_extend directly. But careful: rule says other shapes must be correct; the split path is only for batch==1 so using max_len_extend is safe.

Actually simpler: make the split path use BLOCK_M = min(64, next_power_of_2(max_len_extend)). For 16 → 16. For 64 → 64. For 256 → 64.

But hold on: with BLOCK_M=16 and 16 rows, tl.dot 16x128x64. MFMA 16x16x16: 4 in M? M=16 → 1 tile row. N=64 → 4. K=128 → 8. So 32 MFMAs for QK per warp-group... fine. acc = 16×128 fp32 = 2048 floats /128 threads = 16 regs. q = 16×128 bf16 = 8 regs. Much less pressure → no spill. 

Even better: BLOCK_M=16 lets us use more splits. progs=32, s: minimize ceil(32*s/96)/s. s=1:1, s=2:0.5, s=3:0.333, s=4:0.5, s=5:ceil(160/96)=2/5=0.4, s=6: 2/6=0.333, s=7: ceil(224/96)=3/7=0.43, s=8: ceil(256/96)=3/8=0.375. So s=3 or 6 → 0.333. s=6: 192 workgroups = 2 waves, each 1/6 prefix. Better latency hiding but 2 waves. Keep 3? With s=3, 96 workgroups=1 wave, each 171 iterations. That's the current config, 1.266ms. With BLOCK_M=16 we'd expect ~4x less compute... but wait, is it really 4x? The QK dot with M=64 vs 16: yes 4x fewer MACs. PV dot p(64×64)×v(64×128) vs (16×64)×(64×128): 4x fewer. So compute 4x less → but memory same. So time = max(mem, compute). If currently compute-bound at 1.27ms, new ≈ 0.32ms compute, memory 0.17ms → ~0.4ms → 7.8x. Even if partly memory-bound, big win.

Hmm, but wait. Is the 16-token case really compute bound? Let me check with the memory: 106 GB/s. If it were memory bound at some effective gather bandwidth... Let me instead reason from the 256 case: 4.148ms, 128 workgroups, BLOCK_M=64, m_blocks=4. Compute: each workgroup 512 prefix iterations + causal. Total MACs = 4 m_blocks × 32 heads × 32768 × 128 × 2 = ... per (head, m_block): 32768 keys × 128 dim × 2 (QK) = 8.4M MAC, ×2 for PV = 16.8M. ×32 heads ×4 blocks = 2.15 G MAC = 4.3 GFLOP. Hmm that's small. At 122 TFLOPS → 0.035 ms?! 

Wait that can't be right. Let me redo. 32768 × 128 = 4.19M elements. QK for one (head, m_block of 64 rows, all 32768 keys): 64×32768×128 MAC = 268M MAC. Oh I forgot the 64 rows. Right: per m_block per head: 268M MAC for QK, 268M for PV = 537M. × 32 heads × 4 m_blocks = 68.7 G MAC = 137 GFLOP. OK matches my earlier estimate. At 122 TFLOPS → 1.13 ms. Measured 4.148 → 27% of peak.

And 16-token case: BLOCK_M=64 with 16 real rows → same 137 GFLOP of computed (wasted) work! m_blocks=1, 32 heads, 32768 keys × 64 rows... yes identical compute. 1.266 ms → 108 TFLOPS?? Wait: with 3 splits, 96 workgroups each 171 iterations = 16416 iterations total, each 1.05M MAC = 17.2 G MAC = 34 GFLOP. Hmm that doesn't match.

Let me recount. 16 tokens: 1 m_block, 32 heads, prefix 32768, BLOCK_M=64 rows, BLOCK_N=64. Per (head): 32768×64×128 MAC for QK = 268M; PV: 64×64... PV is (BLOCK_M=64 × BLOCK_N=64) × (64×128) → per iteration 64×64×128 = 524K MAC; iterations = 512 → 268M. Total per head 537M; ×32 heads = 17.2 G MAC = 34.4 GFLOP. In 1.266 ms → 27 TFLOPS. That's only 22% of 122.

Hmm, and 256 case: 137 GFLOP in 4.148 ms → 33 TFLOPS. Consistent! Both ~30 TFLOPS. So the kernel achieves ~25% of peak regardless. And the split version achieves the same per-FLOP efficiency. So the only way to speed up the 16 case is to remove wasted FLOPs → BLOCK_M=16 gives 4x fewer FLOPs → ~8.6 GFLOP → at 30 TFLOPS = 0.29 ms → 10x speedup! Even at reduced efficiency.

And for 64 tokens: 64 real rows, no waste. 17.2G*4=... 64 tokens: m_blocks=1 (BLOCK_M=64), so per head 537M×... same as 16-token case: 34.4 GFLOP in 1.284ms = 27 TFLOPS. So 64 tokens is already "efficient" in the sense of no waste. To speed it up we need better efficiency, or... hmm.

Can we improve MFMA efficiency? Options: num_warps=8 (more warps to hide latency, but each workgroup then has 8 warps and only 1 workgroup per CU → 8 warps/CU which is max occupancy; might help latency hiding significantly). With BLOCK_M=64, num_warps=8: acc 64×128/256 = 32 regs/thread. Much less spill (currently 218 spilled!). Register spill of 218 vector regs is huge — that's memory traffic every iteration. That's very likely the reason for 25% efficiency!

So: num_warps=8 should massively reduce spilling. Let's estimate: with BLOCK_M=64, BLOCK_N=64, BLOCK_D=128, 4 warps=128 threads: q (64×128 bf16) = 8192 elems /128 = 64 bf16 = 32 regs; k tile 128×64 bf16 = 8192/128 = 32 regs (if in regs) — but k goes through smem; acc 64×128 f32 = 64 regs; p 64×64 f32 = 32 regs; v 64×128 → 32 regs. Total ~192+ plus addressing. Over 256 → spill.

With 8 warps: halve → ~96 regs. No spill. Should be a solid win.

But careful: on AMD, splitting a 64×128 acc across 8 warps... Triton handles. And MFMA shapes: matrix_instr_nonkdim=16 with 8 warps.

Risk: I can't test. But the spill number is reported by the health check, so I'll see it.

Let me do both changes in round 7:
1. BLOCK_M adaptive for the split path: min(64, next_pow2(max_len_extend)).
2. num_warps=8 for _fwd_split_kernel (and maybe _fwd_kernel).
3. Extend split path to the 256 case with split_count chosen to minimize ceil(progs*s/96)/s.

Actually careful with #3 for 256: progs=128, s=3 → 384 workgroups. Each does 32768/3/64 ≈ 171 iterations + causal. Total FLOPs unchanged, memory unchanged, but combine kernel reads/writes 256×32×128 fp32 ×3 splits = 12.6MB write + read. Minor. Expected: 4.148 → ~1.1ms if efficiency same and waves perfect. That'd be 3.8x. 

But hold on: with s=3 and 384 workgroups = 4 exact waves, but work per workgroup varies (last split also does causal). Fine.

Hmm, but is splitting really better than 128 workgroups/2 waves? 128 workgroups, 2 waves: wave1 = 96, wave2 = 32 → utilization 128/192 = 67%. With s=3: 384/384 = 100% utilization but each workgroup 1/3 work. Time = 4 waves × (512/3 iterations) = 682 iteration-times vs 2 × 512 = 1024. So 1.5x better. Yes.

Even s=6: 768 workgroups = 8 waves × 85.3 iter = 682. Same. s=3 less overhead.

So choose s minimizing ceil(progs*s/96)/s, tie-break smaller s. Also cap s so that each split has at least, say, 2 BLOCK_N blocks, and cap at 8.

Also need progs*... For general safety: only enable when cur_seq_len_prefix is large (say ≥ 4096) to avoid overhead for small shapes. And batch_size==1.

Now let me also consider the non-split fallback path (batch>1 etc.) — leave as is.

Let me now also reconsider: should _fwd_kernel (used for batch>1) get num_warps=8? It doesn't affect the benchmark (batch=1 always uses split now). Rule 4 says other shapes just need to be correct; 1.00x fine. Changing num_warps there risks nothing but no gain. Actually with 256 now going to split, _fwd_kernel is unused for the benchmark. Leave it.

Now write the code changes.

Change A: in extend_attention_fwd, replace the split-path trigger block.

Current:
```python
    # 单请求且并行度不足时，走 split-KV 路径；其余形状照走原内核
    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    if batch_size == 1 and m_blocks > 0 and head_num * m_blocks < 96:
        split_count = max(1, triton.cdiv(96, head_num * m_blocks))
        total_q = q_extend.shape[0]
```
New:
```python
    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    if batch_size == 1 and m_blocks > 0:
        block_m_split = min(BLOCK_M, triton.next_power_of_2(max_len_extend))
        m_blocks_s = triton.cdiv(max_len_extend, block_m_split)
        progs = head_num * m_blocks_s
        split_count = _pick_split_count(progs)
        if split_count > 1:
            ... use block_m_split
```
Wait but must ensure correctness: the split kernel uses BLOCK_M for both prefix and causal parts, and grid m_blocks must cover max_len_extend. Using a different BLOCK_M is fine since it's passed as constexpr.

Helper:
```python
def _pick_split_count(num_progs, max_split=8):
    best, best_cost = 1, float(num_progs)  # cost = waves (relative)
    for s in range(1, max_split + 1):
        waves = triton.cdiv(num_progs * s, 96)
        cost = waves / s
        if cost < best_cost - 1e-9:
            best, best_cost = s, cost
    return best
```
Careful with s=1: cost = ceil(progs/96)/1. For progs=32: cost=1.0; s=3 → 0.333 → chosen. For progs=128: s=1 cost=2, s=3 → 4/3=1.33 → chosen. For progs=256 (not our case): s=1 → 3; s=3→8/3=2.67; s=6→16/6=2.67; s=12 no. Fine.

For progs = 96: s=1 → 1; good.
For progs = 33..: fine.

But also should require prefix long enough. Let me check kv_indptr: for batch=1, prefix = kv_indptr[1]-kv_indptr[0]. We can't easily read GPU tensor on host... kv_indptr is a tensor. We could pass it... Actually there's no host copy. Hmm, we could use max_len_extend and... The prefix length isn't known on host. We could just always split when beneficial by work count. Overhead of splitting: combine kernel + partial writes. For short prefixes and large batch=1, splitting adds overhead. To be safe, add a condition on... we don't know prefix. We could compute it as kv_indices.shape[0] (total prefix across batch = kv_indices length) since batch_size==1. Yes! kv_indices.numel() = total prefix tokens for batch=1. 

So condition: kv_indices.numel() >= 2048 (say) and split_count > 1.

Hmm, also with small prefixes the split kernel's causal-only assignment to last split is fine.

Also: the o_partial allocation is (split_count, total_q, head_num, Lv) fp32 — for total_q large this is big but fine.

Now let me also double check correctness issue: in _fwd_split_kernel, the `if cur_block_m * BLOCK_M >= cur_seq_len_extend: return` — with early return, the partial buffers for that block are never written, but combine only reads t < total_q... and grid m_blocks covers exactly cdiv(max_len_extend, BLOCK_M) so no out-of-range. But careful: with BLOCK_M=16 and max_len_extend=16, m_blocks=1, all good. If max_len_extend=17 and BLOCK_M=16... block_m_split = min(64, next_pow2(17)=32) = 32 → m_blocks=1. Good.

Edge: max_len_extend could be 0? Then m_blocks=0, skip.

Now potential correctness issue: uninitialized o_partial read in combine. Combine reads for all splits s and all t<total_q. Every (t, split) is written by the split kernel as long as every m_block covering t is launched and doesn't early-return. t < total_q = cur_seq_len_extend (batch=1), and m_blocks = cdiv(max_len_extend, block_m_split) ≥ cdiv(total_q, block_m_split). Since max_len_extend ≥ total_q for batch=1... max_len_extend is max over requests = total_q for batch=1. So fine. Good — this was already the case before.

Now, num_warps for the split kernel. With BLOCK_M=16, register pressure is low, 4 warps fine. With BLOCK_M=64 (64/256-token cases), 8 warps helps. Let me set num_warps based on block_m_split: 8 if block_m_split >= 64 else 4.

Hmm, but risk: changing num_warps to 8 could change numerical results? No — the reduction order inside tl.dot may change with different warp partitioning, but results within tolerance. The rule says max error at most 1 ULP more than original. Risky but accumulation order... tl.dot splits K-dim? No, K is the full 128 within one instruction sequence; changing warps changes M/N partitioning, not K order. So the dot results are bit-identical typically. The softmax reductions (tl.sum, tl.max) across N=64 — those are within... with 8 warps, the 64-wide reduction may be split across warps differently → different summation order → tiny differences. Should be fine within 1 ULP? Sum of 64 fp32 exp values — reordering could give ~1 ulp differences. Probably acceptable.

Hmm, "最大误差最多多 1 个 ULP" — that's tight. But the current version already passes; changing warp count changes reduction order. Risk. But the previous rounds changed things too. Let me be moderately conservative: apply num_warps=8 only where it matters most and hope. Actually, let's think about whether it's needed.

For BLOCK_M=64, spill 218 regs. That's a lot. Let me estimate what happens: spilled loads/stores per iteration. acc is 64 regs/thread; if part of acc spills to memory and is reloaded every iteration (acc = acc*re_scale + dot), that's 64 stores + 64 loads per thread per iteration → 128 threads × 128 ops... that's huge, comparable to the MFMA count. This is likely THE bottleneck.

So yes, num_warps=8 for BLOCK_M=64 is important. And for the 256 case this alone could give ~1.5-2x, plus splitting.

Alternatively reduce BLOCK_M to 32 for the 64/256 cases: acc = 32×128/128 threads = 32 regs. m_blocks doubles → progs doubles. For 64 tokens: m_blocks=2, progs=64, s=2 → 128... Let's just let _pick_split_count handle it. But BLOCK_M=32 for 64 tokens means no wasted compute still (64=2*32). And KV memory reads double (2 m blocks each read full prefix) — 268 MB → at ~150 GB/s effective = 1.8ms. Hmm, that could hurt if memory becomes the limit. Better keep BLOCK_M=64 for 64 tokens.

OK. Decision: num_warps = 8 when block_m_split >= 64, else 4.

Also for BLOCK_M=16 case with 4 warps: acc 16 regs, q 8, k 32... k tile is 128×64 bf16 = 8192/128 threads = 32 regs. p 16×64 f32 = 8. Fine, no spill. Could even use num_warps=2? No, keep 4.

Hmm, actually for BLOCK_M=16, maybe BLOCK_N=128 would be better (fewer iterations, better MFMA N). Let's not overreach... Actually with BLOCK_M=16, BLOCK_N=64: QK dot is 16×64×128. N=64 fine. Keep.

But one concern: with BLOCK_M=16 and only 16 rows, memory per iteration is the same (K,V tiles full BLOCK_N×128), so arithmetic intensity halves again. 134MB at ... if we get to 0.3ms that's 447 GB/s. Hmm, might be memory-limited by the gather. Effective gather bandwidth for 256B chunks should be decent. Let's see what happens.

Maybe use BLOCK_N=128 for the BLOCK_M=16 case to halve loop overhead? Not now.

Let me write the diff.

I need to modify:
1. Add `_pick_split_count` helper (can put near _compact...).
2. Replace the split trigger + BLOCK_M choice + num_warps.
3. Pass BLOCK_M=block_m_split to the split kernel and grid.

Also `_get_block_sizes_for_extend_attention` stays for the main path.

Let me write it.

SEARCH block 1:
```python
    # 单请求且并行度不足时，走 split-KV 路径；其余形状照走原内核
    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    if batch_size == 1 and m_blocks > 0 and head_num * m_blocks < 96:
        split_count = max(1, triton.cdiv(96, head_num * m_blocks))
        total_q = q_extend.shape[0]
```
REPLACE:
```python
    # 单请求时走 split-KV 路径：按真实新长度定 BLOCK_M，再挑段数把波次填满
    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    if batch_size == 1 and m_blocks > 0:
        block_m_split = min(BLOCK_M, triton.next_power_of_2(max_len_extend))
        m_blocks_split = triton.cdiv(max_len_extend, block_m_split)
        split_count = _pick_split_count(head_num * m_blocks_split, kv_indices.numel())
        if split_count > 1:
            total_q = q_extend.shape[0]
```
Then the rest of the block body needs indentation +4... That's annoying for a SEARCH/REPLACE. Better to avoid re-indenting by using an inverted condition:

```python
    if batch_size == 1 and m_blocks > 0 and kv_indices.numel() >= 1024:
        block_m_split = ...
        m_blocks_split = ...
        split_count = _pick_split_count(...)
        if split_count == 1:
            raise ...  # no
```

Alternative: keep the body at same indent and just make the outer condition include everything:

```python
    block_m_split = min(BLOCK_M, triton.next_power_of_2(max_len_extend)) if batch_size == 1 else BLOCK_M
    m_blocks_split = triton.cdiv(max_len_extend, block_m_split)
    split_count = (
        _pick_split_count(head_num * m_blocks_split, kv_indices.numel())
        if batch_size == 1 else 1
    )
    if batch_size == 1 and m_blocks_split > 0 and split_count > 1:
        total_q = q_extend.shape[0]
```
This keeps the body unchanged except the grid line uses m_blocks_split and block_m_split. Good.

So SEARCH:
```
    # 单请求且并行度不足时，走 split-KV 路径；其余形状照走原内核
    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    if batch_size == 1 and m_blocks > 0 and head_num * m_blocks < 96:
        split_count = max(1, triton.cdiv(96, head_num * m_blocks))
        total_q = q_extend.shape[0]
```
REPLACE:
```
    # 单请求走 split-KV：BLOCK_M 按真实新长度取，段数按“波次×每段工作量”最小挑
    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    block_m_split = min(BLOCK_M, triton.next_power_of_2(max_len_extend)) if max_len_extend > 0 else BLOCK_M
    m_blocks_split = triton.cdiv(max_len_extend, block_m_split)
    split_count = (
        _pick_split_count(head_num * m_blocks_split, kv_indices.numel())
        if batch_size == 1
        else 1
    )
    if batch_size == 1 and m_blocks_split > 0 and split_count > 1:
        total_q = q_extend.shape[0]
```

Then the launch: `_fwd_split_kernel[(m_blocks, head_num, split_count)]` → `[(m_blocks_split, head_num, split_count)]`, and `BLOCK_M=BLOCK_M` → `BLOCK_M=block_m_split`, `num_warps=4` → `num_warps=(8 if block_m_split >= 64 else 4)`.

Careful: `BLOCK_M=BLOCK_M,` appears in both launches. Need unique context. The split launch has:
```
            SPLIT_COUNT=split_count,
            Lq=Lq,
            Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            num_warps=4,
```
Unique because of SPLIT_COUNT and num_warps=4 (the other uses num_warps=num_warps). Good.

Now also the kv_indices.numel() — kv_indices might be a 1-D tensor; numel works. If it's a list? In SGLang it's a tensor. The signature says kv_indices tensor. Use `int(kv_indices.numel())` guarded... I'll just use kv_indices.shape[0] maybe safer? Both tensors. Use `.numel()`.

Hmm, but what if kv_indices is an empty tensor for empty history — numel()=0 → split_count from _pick_split_count with prefix_len=0 returns 1 → falls back to _fwd_kernel. Good.

_pick_split_count with prefix_len guard:
```python
def _pick_split_count(num_progs, prefix_len, max_split=8):
    if prefix_len < 2048 or num_progs <= 0:
        return 1
    best, best_cost = 1, float(triton.cdiv(num_progs, 96))
    for s in range(2, max_split + 1):
        cost = triton.cdiv(num_progs * s, 96) / float(s)
        if cost < best_cost * 0.98:
            best, best_cost = s, cost
    return best
```
Note: the 0.98 factor avoids splitting for marginal gains (combine overhead).

Check 16 tokens with BLOCK_M=16: num_progs=32, best_cost initial = cdiv(32,96)=1. s=2: cdiv(64,96)=1/2=0.5 <0.98 → best=2. s=3: cdiv(96,96)=1/3=0.333 <0.49 → best=3. s=4: cdiv(128,96)=2/4=0.5, not < 0.326. s=5: 2/5=0.4 no. s=6: 2/6=0.333, not < 0.326 (0.3333 vs 0.3333*0.98=0.3267) → no. s=7: 3/7=0.428 no. s=8: 3/8=0.375 no. → 3. Good, same as before but with BLOCK_M=16.

64 tokens with BLOCK_M=64: num_progs=32 → 3 splits, BLOCK_M=64, num_warps=8.

256 tokens: BLOCK_M=64, m_blocks_split=4, num_progs=128. initial cost=cdiv(128,96)=2. s=2: cdiv(256,96)=3/2=1.5<1.96 → best=2. s=3: cdiv(384,96)=4/3=1.333<1.47 → best=3. s=4: cdiv(512,96)=6/4=1.5 no. s=5: 5/5=1.0 → wait cdiv(128*5,96)=cdiv(640,96)=7; 7/5=1.4, not <1.333*0.98=1.307. no. s=6: cdiv(768,96)=8/6=1.333 not < 1.307. no. s=7: cdiv(896,96)=10/7=1.43 no. s=8: cdiv(1024,96)=11/8=1.375 no. → 3. 

Now, o_partial size for 256: 3×256×32×128 fp32 = 12.6 MB. Combine grid = cdiv(256,16)×32 = 512 workgroups. Fine.

One more consideration: the combine kernel BLOCK_T=16, BLOCK_DV=128 → 16×128 fp32 acc = 2048/128 threads = 16 regs. Fine.

Now also should I bump num_stages for the split kernel? With num_warps=8 and spill gone, num_stages=2 would double smem: K tile 128×64×2B = 16KB, V 64×128×2B=16KB → 32KB per stage; 2 stages = 64KB = exactly the limit. Probably fails or reduces occupancy. Keep num_stages=1.

Hmm, wait. Does Triton actually stage K/V through shared memory for tl.dot? Yes, MMA operands come from VGPR after ldsmat... On AMD, tl.dot operands go through LDS. The reported smem 16,384 bytes for the split kernel — that's only 16KB, which is less than K(16KB)+V(16KB)=32KB. Interesting. Maybe it reuses. Anyway with num_stages=1 it's 16KB.

Let me also consider raising BLOCK_N to 128 for better efficiency... With BLOCK_M=16, BLOCK_N=64: each iteration QK = 16×64×128, PV = 16×64×128. Small dots. MFMA efficiency at M=16: an MFMA wave32 instruction computes 16×16×... For BLOCK_M=16, BLOCK_N=64: the QK output 16×64 → 4 MFMA tiles (16x16) each with K=128 → 8 k-steps. With 4 warps, Triton would partition N across warps: each warp does 16×16 output. OK, that's exactly 1 MFMA per warp per k-step → 8 MFMAs per warp. Fine.

PV: p(16×64) × v(64×128) → output 16×128, 8 tiles of 16×16, K=64 → 4 k-steps... partitioned across 4 warps: each warp 2 tiles × 4 k-steps = 8 MFMAs. Balanced. Good.

Alright, but there's a subtlety: with BLOCK_M=16, the exp/max over BLOCK_N=64 for only 16 rows — the element-wise softmax ops (exp on 16×64 = 1024 elements /128 threads = 8 per thread) vs before 64×64=32/thread. So softmax overhead also drops 4x. Good.

Actually hmm — one more thought. With BLOCK_M=16, is the kernel now memory bound at 134MB? Effective bandwidth needed for e.g. 0.4ms = 335 GB/s. Plausible for a gather of 256B rows? The K load pattern: offs_d[:,None] contiguous in d, offs_kv_loc[None,:] different rows. Tile is [128, 64]. Triton will assign... For coalescing, threads should vary along d. With 128 threads and tile 128×64, each thread gets 64 elements. Hmm, the layout might be poor. This is the "load k in transposed way" comment. An alternative: load K non-transposed [BLOCK_N, BLOCK_DMODEL] and use tl.trans, or use tl.dot with the K tile transposed via tl.dot(q, tl.trans(k)). AMD's MFMA can take transposed operands from LDS for free-ish. The current form loads with dim0=d contiguous which means the tile in registers/LDS is [d, n] — for the MMA we need K^T i.e., B operand [K=128, N=64] where consecutive d are the K dim. LDS access patterns for the B operand want... it's fine.

I'll not touch that.

Let me finalize. Also should I worry that `min(BLOCK_M, triton.next_power_of_2(max_len_extend))` for max_len_extend=1 gives BLOCK_M=1 → tl.dot with M=1 invalid! Need min 16. Use max(16, ...). BLOCK_DMODEL also could be < 16 for tiny head dims but that's the fallback... actually no, the split path is taken regardless of Lq. Let's guard: only use split path if Lq >= 16 and Lv >= 16 and BLOCK_DMODEL... The original code didn't guard. Hmm, existing code already had this risk (BLOCK_M=64 fixed). Now BLOCK_M could be 1. Let me use:

block_m_split = max(16, min(BLOCK_M, triton.next_power_of_2(max_len_extend)))

Good.

Write the answer.

Also need to add the helper function. SEARCH for the _compact... function's end? I'll insert _pick_split_count right before `@triton.jit\ndef _fwd_kernel(`. That string appears once. Let me use:

```
@triton.jit
def _fwd_kernel(
```
unique. Yes.

Final answer.