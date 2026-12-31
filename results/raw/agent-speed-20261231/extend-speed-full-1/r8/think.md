Let me understand the situation.

We have an attention prefill kernel for SGLang, targeting Radeon PRO W7900 (gfx1100, RDNA3), Triton 3.6.0. Test cases: 1 request, bf16, 32 query heads, 8 KV heads, head dim 128, history 32768 tokens, new tokens 16, 64, 256.

Goal: speedup over the original kernel, geomean of 3.

Previous rounds: round 3 achieved 2.48x (3.50/3.45/1.26) with split kernel (non-GQA). Round 5 got 2.38x... wait, let me re-read.

Round 3: 2.48倍（3.50 / 3.45 / 1.26）— split kernel with BLOCK_M=64, BLOCK_N=64, num_warps=4? That was the fastest at the time.

Round 4: GQA merged path attempt — failed correctness.
Round 5: 1.71倍 (3.68/1.95/0.70) — fix BLOCK_M... hmm, actually round 5 says 1.71 with the GQA? Let me re-read.

Round 4: "停在对错" — 4 cases failed. The GQA merge kernel was introduced.

Round 5: "1.71 倍（3.68 / 1.95 / 0.70）" — this says previous round's PassManager failure root cause was BLOCK_M=1... fixed with R>=16. Hmm, but round 5 reports a speed of 1.71, worse than round 3's 2.48.

Wait, actually re-reading: 第 5 轮：1.71 倍（3.68 / 1.95 / 0.70）。So round 5 passed all checks and got 1.71x — worse than round 3's 2.48. Hmm, but then 第 6 轮：2.38 倍（3.50 / 3.45 / 1.11）. Round 6 went back to the round-3 fastest version and increased BLOCK_M to 128 when new tokens ≥128... got 2.38 (3.50/3.45/1.11), slightly worse than round 3's 2.48 (3.50/3.45/1.26). Hmm wait, 1.11 < 1.26, so round 6 was actually worse in the third cell. Geomean round3=2.48, round6=2.38.

Round 7: went back to GQA approach (BLOCK_R etc.), but compile error: `tl.arange(0, BLOCK_R)` where BLOCK_R = BLOCK_M * G is not a power of 2. For 24x4x256: BLOCK_M... G=4, BLOCK_M chosen such that BLOCK_M*G=... 24 new tokens? Let's decode: "24x4x256:4096:64" — probably (new_tokens x heads x head_dim : history : ...)? Hmm, "32x8x128:32768:64" — 32 heads? Actually the test configs in the check are different: "24x4x256:4096:64" maybe means Lq x ... unclear. But the key: BLOCK_R = BLOCK_M * G not power of two because BLOCK_M can be e.g. 24? No — BLOCK_M = min(64, next_power_of_2(max_len_extend)). If max_len_extend = 24? Then next_power_of_2(24)=32, min(64,32)=32... hmm 32*4=128, that's power of 2.

Wait "24x4x256" — maybe new tokens=24? Hmm. Actually maybe the format is (batch? x head x head_dim : prefix : new_tokens)? "32x4x128:32768:64:4" in round 7 report... Actually earlier rounds mention "6 格" of correctness/sanity checks. The naming "24x4x256:4096:64" could be Lq=24? No, Lq is head dim... Actually maybe it's (head_dim x head_num x ...)? Hmm.

Let me think: "gfx1100 32x8x128:32768:64" — 32 query heads, 8 KV heads, 128 head dim, 32768 history, 64 new tokens? That matches the benchmark (bf16, 32 heads, 8 KV, 128 dim, 32768 history, new 16/64/256). So format: heads x kv_heads x head_dim : history : new_tokens. Then "24x4x256:4096:64" = 24 query heads, 4 KV heads, 256 head dim, 4096 history, 64 new tokens. G = 6. BLOCK_M = 64 → BLOCK_R = 384? Not power of 2! Wait but G=6: head_num=24, kv=4 → G=6. BLOCK_M=min(64,...)=64, BLOCK_M*G=384 >128 → BLOCK_M = max(16, 128//6=21) = 21? Wait BLOCK_M = max(16, 128 // G) = max(16, 21) = 21. But BLOCK_M should also be min(64, next_power_of_2(max_len_extend)) — with max_len_extend=64, next_power_of_2=64, min=64, then BLOCK_M*G=384>128 → BLOCK_M = max(16,128//6)=21 → 21*6=126 ≤256, OK. BLOCK_R=126, not power of two → arange fails.

And "28x4x128:4096:64": G=7, BLOCK_M*G... BLOCK_M = max(16, 128//7=18)=18 → R=126, not power of 2.

So the fix: BLOCK_R must be power of 2. Options:
1. Round BLOCK_M so that BLOCK_R is a power of 2: e.g., choose R = BLOCK_M * G rounded to power of 2, with BLOCK_M dividing... Actually R must be a power of 2 and G may not divide a power of 2 (G=6,7 not powers of 2). So we can't have R = BLOCK_M*G a power of 2 unless BLOCK_M is fractional.

Alternative: pad R to next power of 2 and mask. R_pad = next_power_of_2(BLOCK_M * G), rows with tok >= cur_seq_len_extend masked... but also head index: head = cur_kv_head*G + g_idx, g_idx up to BLOCK_M... wait g_idx = offs_r // BLOCK_M; if offs_r >= BLOCK_M*G, g_idx >= G → head out of range. We'd need to mask those rows entirely. mask_m currently only checks tok < cur_seq_len_extend. We could add mask_r = offs_r < BLOCK_M * G, and combine. For the q load: mask=mask_m & mask_d — need to also mask head: use (offs_r < BLOCK_M*G). For p_ml/p_acc stores with mask=mask_m — need mask_m & (offs_r < R_actual). For reduce kernel similarly. And causal mask uses tok which is fine for masked rows (tok within range anyway).

But padding R from 126 to 128 is cheap. BLOCK_M could be 21 → R=126 → pad to 128. Slight waste. Or choose BLOCK_M such that BLOCK_M*G ≤ some power of 2... simpler: keep BLOCK_M, compute R = BLOCK_M * G, R_pad = next_power_of_2(R), mask rows ≥ R.

But wait — the tl.dot M dimension: BLOCK_R=128 fine (≥16). If G large, e.g., G=8 → BLOCK_M=16 → R=128 power of two, fine. G=16? BLOCK_M = max(16, 128//16=8)=16 → R=256. Hmm, but BLOCK_M*G>128 → BLOCK_M=max(16, 128//G); if G≥16, 128//G ≤ 8, so BLOCK_M=16, R=16G ≥ 256. Fine, power of 2 if G power of 2. If G=12, BLOCK_M=16, R=192 → pad 256. OK.

Actually maybe simpler: only use GQA path when things work out; otherwise fall back to original kernel (1.00x, no penalty). The failing cases are "别的形状" sanity checks (24 heads, 4 kv heads → G=6). For the benchmark G=4 always. We could just require BLOCK_R power of 2 for the GQA path, else return None → fall back. But that loses potential speed for G=6 shapes... but those aren't benchmarked. Rule 4 says other shapes just need correctness, can fall back to original kernel with 1.00x. So simplest: in _split_launch_config, if G is not a power of 2... wait G=6, BLOCK_M=21... we need R=BLOCK_M*G power of two. If G not power of two, BLOCK_M*G power of two impossible (unless BLOCK_M fractional). So require G to be a power of two for the GQA path? G=4 benchmark OK. G=6, 7 fall back to... the original per-head path or the non-GQA split kernel?

Hmm, but wait — the non-GQA split kernel (_extend_split_kernel) from round 3 achieved 2.48x and handles any head config (it's per query head). The GQA path was supposed to help when new tokens ≥ some size. Round 3: 3.50/3.45/1.26 — the 256-new-token case only 1.26. Round 5 (GQA with R≥16): 3.68/1.95/0.70 — worse overall. Round 6: back to round-3 approach + BLOCK_M=128 for large: 3.50/3.45/1.11.

Wait, round 6's change (BLOCK_M=128, num_warps=8 for Lq≥128) made the 256 case worse (1.11 vs 1.26)? Odd. And round 7 went back to GQA. Hmm.

Let me reconsider. The history is confusing; the current file has both paths: GQA split kernel (used when _split_launch_config returns cfg) and the original _fwd_kernel fallback. The _extend_split_kernel/_extend_reduce_kernel (non-GQA) also exist but... are they called? Looking at extend_attention_fwd: split_cfg path uses _extend_split_gqa_kernel + _extend_reduce_gqa_kernel. The non-GQA split kernels are defined but never launched! So the current file's split path is only GQA.

Round 3's 2.48x version used the non-GQA split kernel presumably. Round 6's 2.38 also (BLOCK_M tweak).

So the task: make the benchmark cases faster. The benchmark: batch=1, head_num=32, kv_head=8 (G=4), head_dim=128, prefix=32768, new ∈ {16, 64, 256}.

Performance analysis: 
- Work: for each new token, attend to 32768 + (position) history tokens. Total K/V reads per query head: (32768 + new) * 128 * 2 bytes * 2 (K and V) ≈ 32768*128*2*2 = 16.8 MB per head per m_tile... Let's compute memory traffic.

For new tokens = 16: BLOCK_M=64 (original) → 1 m_tile. Per query head: reads prefix KV = 32768 * 128 * 2 * 2 = 16.8 MB. Plus q. 32 heads → 536 MB if no sharing. With GQA sharing (G=4), if we fold heads into M: per KV head program reads 16.8 MB once → 8 KV heads * 16.8 MB = 134 MB. At 794 GB/s → 169 µs. Without GQA sharing: 536 MB → 675 µs.

Actually wait — with the original kernel (round 0 baseline), grid = (batch, head_num, m_tiles) = 32 programs. Each reads the full prefix KV for its KV head: 4 query heads share the same KV head, so K/V read 4x redundantly (from DRAM unless cached). 7900 has 96MB... actually W7900 has 96 MB Infinity Cache? RDNA3 W7900: 96MB Infinity Cache I believe. Total KV per request: 32768 * 8 kv heads * 128 * 2 * 2 = 134 MB. Doesn't fit in 96MB cache. So redundant reads mostly hit DRAM.

Round 3 split kernel: grid = (1, m_tiles, 32*SPLITS). More parallelism. For new=16: m_tiles=1 (BLOCK_M=64), grid = 32*SPLITS programs. SPLITS computed: base_wgs = 1*1*8(kv_head)=8, target 384 → splits = min(max_useful=32768/64=512, ceil(384/8)=48) = 48. So 32*48=1536 programs... each handles 32768/48≈683 history tokens + causal. Programs = 1536, each reads ~683*128*2*2=350KB... total = 536MB (each query head reads its KV slice; 4 heads share → 4x redundant). 536MB/794GBps = 675µs? But round 3 got 3.5x on new=16 case. Hmm, so maybe the cache helps: with splits, programs processing the same kv_head slices... scheduling order: grid (batch, m_tile, pid2) with pid2 = head*SPLITS + split? Actually cur_head = pid2 // SPLITS1, split_id = pid2 % SPLITS1. Launch order on AMD: programs launched in order... consecutive pid2 = same head, different splits. Hmm.

Actually wait — maybe L2/Infinity cache does capture some reuse. 134MB working set per pass... Each program reads its own slice; the 4 heads with same KV head read the same slice but at different times (head-major ordering: head 0's splits, then head 1's splits...). Programs run ~concurrently; 1536 programs / 96 CUs... many waves. Not obvious.

Anyway, empirically round 3 got 3.5x/3.45x/1.26x. The 256 case: BLOCK_M=64 → 4 m_tiles × 32 heads = 128 programs... each program reads full prefix (for its head's kv) → 4 m_tiles redundancy → total = 32 heads * 4 tiles * 16.8MB = 2.1GB → 2.7ms. Baseline original kernel: same 2.1GB but only 128 programs... Hmm wait baseline grid = (1, 32, 4) = 128 programs, each reading 16.8MB = 2.1GB → 2.7ms at best. Baseline measured time = T. Round 3 got 1.26x on this case.

Why is round 3 only 1.26x on the 256 case? Because parallelism: 128 base programs... with splits: base_wgs = 1*4*8=32, splits = ceil(384/32)=12 → SPLITS1=13, grid = 1*4*32*13=1664 programs. Each reads ~2730 history tokens. Total traffic still 2.1GB (redundancy unchanged: 4 m_tiles × 4 heads sharing). So bandwidth-bound at ~2.7ms; baseline also 2.1GB... baseline 128 programs might not saturate bandwidth? Apparently baseline achieves close to it.

Key insight: the real win for the 256 case is eliminating redundancy: fold G=4 heads into M (GQA merge) AND/OR larger BLOCK_M. With BLOCK_M=128 and GQA fold: R=512? Too big. With BLOCK_M=64, G=4 → R=256 rows... hmm that's big for registers: acc 256×128 fp32 = 32K floats per program = way too much? 256*128*4 = 128KB registers — exceeds 256KB per CU? Each program (workgroup) can use up to 256KB... Actually VGPR per wavefront: 512 (max 256? RDNA3: 512 VGPRs per SIMD? per wavefront up to 256 architecturally... RDNA3 supports up to 256 VGPRs per wavefront? Actually GCN/RDNA: 256 VGPRs max per wavefront. 64KB per wavefront... hmm.

Let me think about what config would be good:

Case 256: m_tiles with BLOCK_M=64 → 4. With GQA fold R=256: each program holds acc[256,128] f32 = 128KB — too much for one workgroup? A workgroup of 8 warps (512 threads... on RDNA wavefront=64 threads, 8 warps=512 threads). Registers per wavefront: 256 VGPRs * 128 lanes * 4 bytes = 128KB per wavefront. 8 warps → 1MB register file? No wait — RDNA3 CU has 192KB... Actually each CU (SIMD pair) — WGP has 4 SIMDs... "48 WGP, each 2 CUs, 96 CUs". RDNA3 CU = 128KB... hmm, let me not go down this hole. Register pressure: acc[R, 128] f32 with R=256 → 32768 f32 = 128KB per workgroup. With 8 warps (512 lanes), that's 64 f32 per lane = 64 VGPRs just for acc. Plus q[256,128] bf16 = 64KB → 32 VGPRs... wait q is R×D = 256×128 bf16 = 32K elements... per lane 64 elements = 32 VGPRs (packed 2 per VGPR). Plus K tiles etc. Might fit in 256 VGPRs. Round 7's attempt: R controlled to 128 (BLOCK_M*G ≤ 128), num_warps=8.

The compile error is just that BLOCK_R isn't power of 2 for G=6,7 shapes. The sanity check includes 24x4x256 (G=6) and 28x4x128 (G=7) shapes. So fix: make BLOCK_R power of 2, or fall back for non-power-of-2 G.

Simplest robust fix: in `_split_launch_config`, only take the GQA path when `triton.next_power_of_2(G) == G`? No wait — G=4 benchmark fine; G=6: BLOCK_M*G... we need R=BLOCK_M*G power of 2. If G not power of two, impossible. So condition: use GQA split path only if G is a power of two AND BLOCK_M*G is power of two (automatic). Otherwise fall back to... the original `_fwd_kernel` (1.00x for those shapes, no penalty) — but wait, those shapes also appear in correctness tests which must pass, not be fast. Fallback to original kernel is correct. But could we still give them the non-GQA split kernel (round 3's 2.48x)? The non-GQA split kernels exist in the file. We could wire them in for non-GQA-power-of-2 cases... but they add complexity and the round-3 config was tuned. Hmm, but rule says results must not be worse than original — fallback to original gives exactly 1.00x for those shapes, no penalty. But careful: correctness 90 cases include these shapes; fallback original kernel is presumably correct (it's the SGLang original).

Actually wait — is the original `_fwd_kernel` correct for all those shapes? It's the trimmed SGLang kernel, yes.

But hold on — maybe better: pad R to next power of 2. R=126 → 128: only 1.6% waste, keeps GQA path for G=6/7 shapes. But then BLOCK_M=21 (not power of 2) — is that OK for tl.dot? BLOCK_M only affects offs_m arithmetic; tl.dot shapes: q is [R, D] = [128, 128] — power of 2 fine. p [R, BLOCK_N] = [128,64] fine. v [BLOCK_N, D] fine. R=128 fine. BLOCK_M itself isn't a tl.arange bound... wait offs_m isn't used in GQA kernel; offs_r is. tok = cur_block_m * BLOCK_M + m_idx where m_idx = offs_r % BLOCK_M — BLOCK_M=21 fine as scalar arithmetic. So R=128, BLOCK_M=21, G=6: R_actual = 126, pad rows 126,127 masked. Need mask_r.

Hmm, but there's a subtlety: `head = cur_kv_head * G + g_idx`; for g_idx ≥ G (rows 126-127 → g_idx = 21, hmm 126//21=6 ≥ G=6), head = kv_head*6+6 which may exceed head_num → OOB address in q load and o store! Must mask with mask_r. Currently masks only check tok < cur_seq_len_extend. For padded rows, tok = cur_block_m*BLOCK_M + (126 % 21=0)... tok=cur_block_m*21, could be < cur_seq_len_extend → not masked → loads OOB head. So must add mask_r = offs_r < BLOCK_M * G and AND it into mask_m everywhere (q load, p_ml store, p_acc store, o store in reduce kernel).

Alternatively: choose BLOCK_M such that BLOCK_M*G ≤ 128 and R = next_power_of_2(BLOCK_M*G)... but then BLOCK_M for dot tiling: rows beyond BLOCK_M*G masked; the tl.dot still operates on full 128 rows — fine.

Wait, actually simpler: define R = next_power_of_2(BLOCK_M * G) as the arange size, and BLOCK_R_actual = BLOCK_M * G for masking. Let me restructure:

- BLOCK_M chosen (e.g., 64 → but must divide nicely...). For G=4, BLOCK_M=32 → R=128 exact. For G=6: BLOCK_M=16 → R=96 → pad 128 (33% waste) or BLOCK_M=21 → R=126 → pad 128 (1.6% waste). Hmm, but BLOCK_M=21 with BLOCK_M*G=126... The current code: BLOCK_M = min(64, next_pow2(max_len)); if BLOCK_M*G > 128: BLOCK_M = max(16, 128//G). For G=6: 128//6=21 → BLOCK_M=21 → R=126 → pad to 128.

Hmm wait, but is it worth keeping GQA path for these odd shapes at all? They're not benchmarked; correctness only needs to pass. Falling back to original kernel is simpler and guaranteed correct (original SGLang). But there's risk: does the original kernel handle e.g. Lq=256 (head dim 256)? BLOCK_DMODEL=256, fine, it's SGLang original — yes.

But actually, wait. Let me reconsider the whole strategy. The score is geomean over 3 benchmark cells: new=16, 64, 256. Current best: round 3 = 2.48 (3.50/3.45/1.26) with the NON-GQA split kernel. The current file's active path is GQA split which got... round 5 was GQA: 1.71 (3.68/1.95/0.70)?? That's strange — round 5 GQA got 3.68 on new=16 but only 0.70 on new=256. Round 6 = round3 + BLOCK_M=128 tweak: 2.38 (3.50/3.45/1.11) — the BLOCK_M=128 change hurt the 256 case (1.26→1.11).

Hmm wait, actually I misread. Let me re-read round 6: "第 6 轮：2.38 倍（3.50 / 3.45 / 1.11）。你当时说：从第 3 轮最快版出发：新 token≥128 时把 BLOCK_M 提到 128、num_warps 提到 8，让 M 分块数减半..." So round 6 result: 3.50/3.45/1.11 — the 256 case got worse vs round 3's 1.26. So fastest overall is still round 3 (2.48).

Round 7 went back to GQA (the file currently has GQA path active), compile error on G=6,7 shapes.

So the mandate: "过了但没更快，就从到现在最快的那一版重新改" — round 6 passed (2.38) but slower than round 3 (2.48)? Actually round 6 passed all checks and got 2.38 < 2.48. Then round 7 tried GQA again and failed compile. Now I need to fix the compile error. But strategically, maybe I should think about what will actually be fastest.

Let me analyze the memory traffic and figure out the optimal design for the 3 benchmark cells.

Constants: bf16, Hq=32, Hkv=8, G=4, D=128, prefix Lp=32768, new tokens Lq_new ∈ {16, 64, 256}. Batch=1.

KV cache bytes per token: Hkv * D * 2 bytes * 2 (K+V) = 8*128*2*2 = 4096 B = 4KB per token. Prefix 32768 tokens → 134.2 MB per (request). 

New tokens K/V: negligible (≤ 256*4KB = 1MB).

Minimum DRAM traffic (each KV byte read once): 134 MB → 134e6/794e9 = 169 µs.

Baseline (original kernel): grid=(1,32,ceil(Lq_new/64)). For Lq_new=16: 1 m_tile → 32 programs. Each program reads its head's prefix slice: 32768 tokens * D*2*2 = 16.8 MB. Total logical = 536 MB, but 4 query heads share each KV head's slice. If perfectly cached, DRAM = 134MB. Programs: 32 total on 96 CUs — only 1/3 of CUs busy! Each program is long (32768/64 = 512 iterations of BLOCK_N=64). Per program: reads 16.8MB → if 32 programs run concurrently on 32 CUs, each CU pulls 16.8MB; DRAM bandwidth per CU limited... total demand 536MB but unique 134MB. With 96MB Infinity cache and 4-way sharing... The 4 heads sharing a KV head are at grid positions (seq=0, head=h, tile=0) — heads 0..3 share kv head 0. They launch near-simultaneously and progress through the prefix roughly in lockstep → the K/V tiles hit in cache after first reader. So DRAM traffic ≈ 134MB + some misses. Time ≈ max(bandwidth 169µs, per-program compute/latency). 

Round 3 split kernel for Lq_new=16: got 3.5x. Baseline time = T. Split: grid=(1,1,32*49)=1568 programs (SPLITS1=49, splits=48). Each program: 32768/48≈683 tokens ≈ 11 BLOCK_N iterations. Massive parallelism → saturates bandwidth. But logical traffic 536MB (no GQA sharing benefit)... unless cache catches it. Programs ordered: pid2 = cur_head*SPLITS1 + split_id? No: split_id = pid2 % SPLITS1, cur_head = pid2 // SPLITS1. So consecutive pid2: head 0 splits 0..48, head 1 splits 0..48... Launch order on AMD is linearized grid: x fastest. Grid=(1, 1, 1568): z-axis = pid2. So programs launch in pid2 order: all of head 0 (49 programs), then head 1... With 96 CUs, first ~96 programs = head 0 (49) + head 1 (47). Heads 0-3 share KV head 0. Head 0 split s and head 1 split s read the same KV slice. They're launched ~simultaneously (within first wave) → L2 catches. So effective DRAM ≈ 134MB + misses. Time ≈ 169µs+ → if baseline was ~600µs, 3.5x checks out.

For Lq_new=256: round 3 = 1.26x. m_tiles=4, base programs = 32*4=128, splits = ceil(384/128)=3 → SPLITS1=4, grid=(1,4,128)=512 programs. Each program: history chunk 32768/3≈10923 tokens (171 iters) or causal part. Logical traffic: each (head, m_tile) program reads the full prefix for its head → 32 heads × 4 tiles × 16.8MB = 2.1GB logical; unique 134MB; cache sharing: programs with same head different m_tiles: launched in pid2 order head-major... within a head, 4 m_tiles × 4 splits = 16 programs; they progress through the same prefix at different rates but overlapping windows... Actually with splits, program (head h, tile t, split s) reads prefix range [s*chunk, (s+1)*chunk). The 4 tiles of the same head read the same range simultaneously if co-scheduled → cache hits. But are they co-scheduled? Grid linearization: (x=1, y=num_m_tiles=4, z=128). Order: x fastest, then y, then z? Typically (x,y,z) → linear = x + y*gx + z*gx*gy. So consecutive: (t=0..3, z=0), then z=1... So head 0's 4 tiles for split 0 launch together → good cache locality. Hmm, so why only 1.26x?

Maybe it's not bandwidth-bound but compute/latency bound? Per program compute: QK^T: R×N×D×2 flops... total flops = 2 * sum over new tokens of (prefix+pos) * D * 2 (QK and PV) * Hq = for 256 new: 256 * ~32900 * 128 * 2 * 2 * 32 ≈ 256*32900*128*4*32 = 13.7 GFLOP... RDNA3 W7900 bf16: ~122 TFLOPS (with 2x packed... W7900 ~61 TFLOPS fp16? Actually W7900: 61.1 TFLOPS FP16? Let me not). If ~60 TFLOPS → 230µs. Hmm comparable to memory time.

Alternatively the issue: with only 512 programs and long inner loops, plus the reduce kernel, plus p_acc/p_ml traffic: p_acc size = batch*num_m_tiles*kv_head*SPLITS1*R*D*4 bytes = 1*4*32*4*64*128*4 = 16.8MB write + read. Small.

Hmm, why would round 3's 256 case be only 1.26x while 16/64 cases are 3.5x? Baseline for 256: grid=(1,32,4)=128 programs each reading 16.8MB (its head's full prefix; 4 tiles × same head read same data → cache). Logical 2.1GB, unique 134MB, but do the 4 tiles of a head progress in lockstep? They start together (launched consecutively) and do identical work → yes roughly. So baseline also ≈ 134-536MB... If baseline time T ≈ 134MB/794GBps ≈ 170µs+inefficiency. Round 3 = 1.26T. Hmm so baseline isn't that bad for 256; the split version can't beat it by much because both approach the same memory bound. The 1.26x comes from better latency hiding maybe.

Wait, but actually there's redundancy we can kill: GQA fold. With GQA fold + BLOCK_M=64: R=256 rows per program, grid = (1, 4 tiles, 8 kv_heads * SPLITS). Logical traffic: 8 kv_heads × 4 tiles × 16.8MB = 536MB (4x less than 2.1GB). Unique 134MB. If baseline already effectively reads ~unique 134MB thanks to cache, GQA fold doesn't help bandwidth; it helps by reducing program count... hmm, but it increases per-program register pressure.

Hold on. Let me reconsider: maybe baseline is NOT cache-efficient. The W7900 has 96MB Infinity Cache... but is it usable as coherent L2 for this? RDNA3 "Infinity Cache" is more like a last-level cache with some quirks. 134MB > 96MB anyway. For the 16-token case: unique 134MB streaming; 4 heads lockstep sharing → each tile read once from DRAM, 3 hits. If cache works, baseline ≈ 169µs. Round 3 got 3.5x → baseline ≈ 590µs? That suggests baseline is ~3.5x off the memory bound, i.e., not bandwidth-saturated (only 32 programs, each CUA...). 

Actually for Lq_new=16 baseline: 32 programs on 96 CUs. Each program: 512 iterations, each iteration loads K tile (64×128 bf16 = 16KB) + V tile 16KB, does 2 dots (64×64×128... QK: [64,128]×[128,64], PV: [64,64]×[64,128]). Per program 33.6MB total... 32 programs concurrently: each CU runs 1 program (or 2?). 32 programs / 96 CUs → 1/3 occupancy of CUs. Each program issues loads sequentially with num_stages=1 (no pipelining!) — latency-bound. With num_stages=1, each iteration: load K (wait), dot, load V (wait), dot. Memory latency ~ hundreds of ns; per iteration maybe 1-2µs?? 512 iters × ... Anyway, round 3's split with 1568 programs hides latency via parallelism → 3.5x.

For Lq_new=256 baseline: 128 programs — still ≤ 96? 128 > 96, 1.33 waves. Each program 512 iterations. Latency hiding still poor per program but more programs. Round 3: 512 programs, 1.26x. Hmm, only 1.26x — odd. Maybe for 256, round-3's split has an issue: SPLITS=3 → chunks of 10923 tokens; chunk alignment to BLOCK_N=64: 10944... fine. Causal slot: BLOCK_M=64 tiles → up to 256 tokens. Fine.

Wait, maybe for the 256 case the bottleneck is the reduce kernel + p_acc write/read? p_acc = 4 tiles × 32 heads × 4 splits × 64×128 f32 = 16.8MB, written then read: 33.6MB extra → 42µs. Not dominant.

Or maybe the 256-case baseline is already compute-bound-ish and both are near the same wall. Whatever — empirically, what's achievable? Round 5 GQA got 0.70 on 256 (worse than baseline!) — because R=256 with BLOCK_M=64,G=4... wait round 5 config: BLOCK_M*G>128 → BLOCK_M=max(16,128//4=32)=32 → R=128, BLOCK_M=32 → m_tiles=8. num_warps... round 5 had num_warps=8 if R>=128? R=128 → 8 warps. Grid=(1,8,8*SPLITS). SPLITS: base_wgs=1*8*8=64 → ceil(384/64)=6 → 7... each program: prefix 32768/6≈5461. Total programs = 8*8*7=448. Why 0.70x?? Register spills probably: R=128, D=128: acc 128×128 f32 = 64KB = 16K regs... per wavefront with 8 warps=512 lanes: 32 f32/lane = 32 VGPRs for acc; q 128×128 bf16 = 32KB → 16 VGPRs; K/V tiles... should fit in 256 VGPRs. Hmm, but round 7's compile report said "32x8x128:32768:64 要 32,768 字节" shared memory — that's fine.

Honestly, without being able to run, I should reason carefully and make a principled improvement, then let the harness tell me.

Let me reconsider the problem from scratch. Actually, let me reconsider what the best-known approach is for this shape on RDNA3 with Triton.

The dominant cost: streaming 134MB of KV (unique) per call. At 794 GB/s → 169µs floor. Baseline times unknown but round-3 3.5x on new=16 suggests baseline ≈ 600µs for new=16 (if round3 ≈ memory bound ~170-250µs... hmm 600/170=3.5 ✓). For new=64: similar 3.45x. For new=256: round3 1.26x → if round3 ≈ 2.1GB logical... no wait.

Hmm, let me recompute round-3 256-case logical traffic: BLOCK_M=64 → 4 m_tiles, 32 heads, each program reads its head's whole prefix: 32×4×16.8MB = 2.1GB logical. If cache dedups the 4 tiles and 4 heads → 134MB DRAM. Round 3 got 1.26x. If baseline were also 134MB-DRAM-bound, speedup would be ~1. So baseline must be reading ~536MB-2.1GB effectively (cache not deduping well), and round 3 also doesn't dedup... 

Actually, maybe the real story: for new=16, round-3 split has 1568 programs each reading a distinct slice; the 4 heads sharing a KV head read the same slice — but are they co-resident? Launch order head-major: head0's 49 splits then head1's 49... 96 CUs → ~2 heads' worth co-resident. Heads 0-3 share kv0: heads 0,1 co-resident → kv0 slice read by 2 heads simultaneously → 2x dedup. Heads 2,3 next wave — by then kv0 slice data may still be in cache (read recently) → more hits. Plausible dedup to near-unique.

For new=256: head-major order with (tile, split) — grid=(1, 4, 128): linear order = tile + 4*split? Linearization: idx = x + y*gx + z*gx*gy, gx=1, gy=4 → idx = y + 4z... wait gx*gy=4, so idx = x + 4*y + ... hmm x=0 always: idx = 4*cur_block_m + cur_block... no: idx = y*gx + z*gx*gy? Standard: linear = x + gx*(y + gy*z) = 0 + 1*(y + 4z). So consecutive idx: y varies fastest! y = cur_block_m (0..3), z = pid2 (head*SPLITS+split). So launch order: (tile0, z0), (tile1, z0), (tile2, z0), (tile3, z0), (tile0, z1), ... i.e., the 4 tiles of the same (head,split) are co-scheduled → they read the same prefix slice simultaneously → perfect dedup! So DRAM = unique ≈ 134MB... then why only 1.26x?

Unless... the dedup works for baseline too, and both are at ~memory bound, but round 3 has overhead (p_acc write+read, reduce kernel, tail effects). For 256: p_acc traffic = 16.8MB×2 = 33.6MB ≈ 25% overhead. Plus reduce kernel launch + its reads of p_acc/p_ml... ~40µs. If memory bound is 169µs and baseline achieves ~210µs, round3 at ~250µs → 0.84x?? But got 1.26x. Meh.

I clearly can't nail the exact performance model without measurements. Strategy: make the most principled optimizations, run the health check (compile), correctness, then speed test, and iterate based on feedback. I have up to 10 rounds; this is round 8 (rounds 1-7 done). Actually "最多 10 轮" — rounds 1-7 used, so 3 left.

Let me decide the best single change to try now.

Current file state: GQA split path active (broken compile for non-pow2 R), fallback original kernel. Round 3's non-GQA split kernels are in the file but unused. Fastest so far: round 3 = 2.48x using non-GQA split.

Options:
A) Fix GQA path minimally (pad R to pow2, add masks), keep everything else. Risk: GQA path might be slower than non-GQA split on some cells (round 5 showed 1.71 overall with older config). But round 5's config differed (R≥16 fix etc.). Current config: BLOCK_M=min(64,...), R=BLOCK_M*G capped ≤128 (BLOCK_M=32 for G=4 → R=128), splits target 384.

Hmm wait, for the benchmark G=4: BLOCK_M=min(64, pow2(new))... new=16 → BLOCK_M=16, R=64; new=64 → BLOCK_M=64, R capped: 64*4=256>128 → BLOCK_M=max(16,32)=32 → R=128, m_tiles=2; new=256 → BLOCK_M=32, R=128, m_tiles=8.

Wait, but for new=16: BLOCK_M=16, R=64, m_tiles=1. num_warps = 8 if R>=128 else 4 → 4 warps. Grid=(1,1,8*SPLITS1). SPLITS: base_wgs=1*1*8=8 → ceil(384/8)=48, max_useful=512 → 48. SPLITS1=49. Grid z = 8*49=392 programs. Each: 683 tokens history (11 iters) + causal 16 tokens. R=64 rows. Traffic: 8 kv_heads × 16.8MB = 134MB unique, and since heads folded, logical = unique = 134MB! No redundancy at all (for new≤... well m_tiles=1). 134MB → 169µs floor. 

For new=64: m_tiles=2 (BLOCK_M=32), logical = 2×134=268MB, but the 2 tiles co-scheduled → dedup → ~134-268MB. Hmm.

For new=256: m_tiles=8, logical 1.07GB, co-scheduled dedup → hopefully ~134-268MB.

Compare round 3 (non-GQA): new=16: 32 heads × 16.8 = 536MB logical, dedup → ~134MB; new=256: 2.1GB logical → dedup ~134MB. Same DRAM floor if dedup works. GQA fold reduces logical traffic 4x which reduces L2 pressure and increases per-program arithmetic intensity (better for compute-bound parts). 

The question is why round 5's GQA was slow on 256 (0.70x). Round 5 config was different: it had BLOCK_M≥16 fix... round 5: "给 R 加 16 的下限" — BLOCK_M = max(16, ...) with R≥16. For new=256: G=4, BLOCK_M*G>128 → BLOCK_M=max(16, 128//4=32)=32 → R=128. Same as now?? And round 5 got 3.68/1.95/0.70. Hmm, 1.95 on new=64 and 0.70 on new=256. That's terrible. Something else was wrong in round 5 — maybe num_warps=4 with R=128 (register spills), or the R≥16 fix introduced something. Round 7's current code has num_warps=8 if R>=128 else 4.

Actually wait, round 5's description: "上一轮的 PassManager 失败根因：新 token 数=1 时 BLOCK_M=1、G=4 → R=4，tl.dot 的 M 维小于 16" — that's for shapes with new=1 (sanity shapes), not benchmark. The benchmark numbers 3.68/1.95/0.70 are from the full GQA version at that time. Hmm, 0.70 on the 256 case is bad. Maybe because BLOCK_M=32, R=128, num_warps=? If round 5 used num_warps=4 for R=128 → massive spills. Current code uses 8 warps for R≥128. Round 7 (current) never got to run due to compile error.

OK here's my plan: fix the compile error properly (pow2 R with masking), keep num_warps=8 for R≥128, and also tune BLOCK_M/splits sensibly. But I'm worried about repeating round 5's poor 256 result.

Alternative plan: go back to round 3's proven non-GQA split (2.48x) and make targeted improvements for the 256 case. Round 6 tried BLOCK_M=128 → 1.11 (worse). Hmm.

What made round 3's 256 case only 1.26x? Let me think... Round 3 config: BLOCK_M=64, BLOCK_N=64, num_warps=4, splits via target 384. For new=256: base_wgs = 1*4*8 = 32 → splits = ceil(384/32) = 12 → SPLITS1=13. Grid = (1, 4, 32*13=416) = 1664 programs. Each history program: chunk = ceil(32768/12)=2731 → aligned to 64 → 2752 → 43 iters. Causal program (split 12): up to 256 tokens, 4 iters. Fine. p_acc: 1*4*32*13*64*128*4B = 54.5MB! Write + read = 109MB ≈ 137µs at 794GB/s. That's comparable to the 169µs KV floor! That's likely why 256 case is slow: the partial-sum traffic scales with num_m_tiles × SPLITS × head... wait round 3 non-GQA: p_acc per (head, tile, split): 64×128 f32 = 32KB. Total = 32 heads × 4 tiles × 13 splits × 32KB = 53MB. Yeah ~54MB. Plus p_ml small. So ~110MB extra traffic → ~140µs. That explains 1.26x: KV 134MB + p_acc 110MB ≈ 245MB+ → ~310µs vs baseline ~390µs? Meh.

GQA fold reduces p_acc by 4x? No — GQA fold: R=BLOCK_M*G rows, p_acc per (kv_head, tile, split) = R×D f32 = same total as heads×... GQA: kv_head_num=8 instead of 32 → p_acc = 8×m_tiles×SPLITS×R×128×4. R=128 vs 64: 8×2×?×128×128×4... for new=256, BLOCK_M=32, m_tiles=8: 8×8×SPLITS×128×128×4 = 8×8×S×64KB. With SPLITS: base_wgs = 1×8×8=64 → splits=ceil(384/64)=6 → SPLITS1=7 → p_acc = 8×8×7×64KB = 28.7MB. Better than 54MB but still significant. Reduce kernel reads it: another 28.7MB.

Alternatively: avoid the split/reduce entirely for large new tokens by increasing arithmetic intensity per program... The fundamental issue for 256: total work = 256 tokens × 33k keys × ... it's just more work; baseline does it with 128 programs; the memory floor is still 134MB (KV) if dedup works. Baseline 128 programs, num_stages=1: each program streams 16.8MB sequentially with poor latency hiding → maybe ~2-3x off floor. Round 3 gets 1.26x. GQA could get more if it reduces program count... no, GQA increases per-program work.

Hmm, what about num_stages? The kernels launch with num_stages=1. On RDNA3, Triton software pipelining with num_stages=2-3 could hide load latency dramatically. The original SGLang kernel uses num_stages... the file passes num_stages=1. Maybe trying num_stages=2/3 on the split kernel helps a lot? Shared memory: K tile 64×128×2B = 16KB, V tile 16KB → 32KB per stage. num_stages=2 → 64KB ≤ 65536 limit (just barely! 65536 = 64KB; 2 stages × 32KB = 64KB exactly, plus q... q is in registers). Hmm, "共享内存上限 65,536 字节" and current usage 32,768 for the R=128 config. num_stages=2 → ~64KB + barriers... might exceed. BLOCK_N=32 would halve tile size: K 32×128×2=8KB, V 8KB → 16KB/stage → 3 stages = 48KB. But BLOCK_N=32 dots less efficient.

Honestly, given limited rounds, the safest high-value move: fix the GQA compile error (pad R to pow2 + masks) AND set num_stages=2 maybe? No — one change at a time-ish, but rounds are precious (3 left). The harness will tell me compile/correctness/speed each round.

Actually, let me reconsider: maybe the cleanest is to make R always a power of two by construction: choose BLOCK_M = max(1, R_target // G) with R_target pow2, and require G | R_target... G=4, R=128 → BLOCK_M=32 ✓. G=6: R_target=128 → BLOCK_M=21.33 → use BLOCK_M=21, R_actual=126, R_pow2=128 with mask. So general: R_pow2 = next_pow2(BLOCK_M * G); arange over R_pow2; mask offs_r < BLOCK_M*G (call it mask_r); also head OOB prevention via mask_r in q load and o store.

Wait, but actually there's an even simpler approach for correctness on odd shapes: fall back to the original kernel when G is not a power of two. G=6,7 → fallback (1.00x, fine). G=4 benchmark → GQA path. This avoids all masking complexity and the OOB head issue... but wait, even with G=4 (pow2), is R=BLOCK_M*G always pow2? BLOCK_M=min(64, pow2) → pow2; then BLOCK_M=max(16, 128//G): for G=4 → 32 ✓ pow2. G=8 → 16 ✓. G=2 → 64 ✓. G=1 → 64... min(64,...)... BLOCK_M=64, R=64 ✓. G=16 → max(16, 8)=16 → R=256 ✓. G=32 → 16 → 512. So if G is pow2, R is pow2. 

But G=6 shapes would fall back to original kernel — that's allowed ("不想管的形状可以交给原来的内核，那种形状算 1.00 倍，不扣分"). The sanity/correctness tests just need correctness. This is the minimal fix: add `G & (G-1) != 0 → return None`... but wait, also need R ≥ 16 for tl.dot: R = BLOCK_M*G ≥ 16: BLOCK_M≥16 (from min... if new=1 → BLOCK_M=1 → R=4 <16!). Round 5 fixed with R≥16. Current code: BLOCK_M = min(64, next_power_of_2(max_len_extend)); if max_len_extend=1 → BLOCK_M=1 → R=4 → dot M=4 fails. So need: if BLOCK_M*G < 16: return None (fallback original handles small fine) OR bump BLOCK_M... bumping BLOCK_M beyond max_len_extend wastes; fallback is fine. Actually round 5's fix was R≥16 via BLOCK_M=max(16,...)? That would make BLOCK_M=16 for new=1 → R=64 with 60 masked rows — wasteful but works. Fallback original kernel is simpler and correct. But hmm — does the original kernel handle new=1 correctly? Yes (SGLang original). 

But wait — there's another subtlety with fallback: `_split_launch_config` returns None → falls to `_compact_extend_q_tiles_per_head` / original kernel. Fine.

However, falling back for G=6/7 means those correctness shapes run the original kernel — definitely correct. And benchmark G=4 runs GQA. 

But hold on — will the GQA path actually beat round 3's 2.48? Unknown. Round 5 (an earlier GQA variant) got 1.71. The current GQA differs (num_warps=8 for R≥128, splits target 384, BLOCK_N=64). Risky.

Alternative: hybrid — use GQA split path only when it's expected to win, else non-GQA split (round 3 proven), else original. That's more code but safest. But I can't easily predict which wins without measurement.

Let me think about what's theoretically best per cell and pick configs accordingly.

Cell new=16 (round3: 3.50x): GQA path: m_tiles=1 (BLOCK_M=16, R=64), grid=(1,1,8×49)=392 programs, each 11 iters. Logical=unique=134MB (zero redundancy!). p_acc: 1×1×8×49×64×128×4B = 12.8MB (vs non-GQA 51MB). This should be ≥ round 3. num_warps=4 (R=64<128). Shared mem: q? In Triton, tl.dot operands get staged... K tile 64×128×2=16KB, V 16KB → 32KB with num_stages=1. OK.

Cell new=64 (round3: 3.45x): GQA: BLOCK_M=32 (capped), R=128, m_tiles=2, base_wgs=1×2×8=16 → splits=ceil(384/16)=24 → SPLITS1=25, grid=(1,2,8×25)=400. Each history program: 32768/24≈1366 tokens, 22 iters. Logical=2×134=268MB, dedup via co-scheduling (tiles adjacent in launch order: idx = y + gy*z? grid=(1,2,200): linear = x + gx*(y + gy*z) = y + 2z... wait gx=1, gy=2: linear = 0 + 1*(y + 2*z) = y + 2z. Consecutive: (y=0,z=0),(y=1,z=0),(y=0,z=1)... so tiles 0,1 of z=0 co-resident → dedup ✓. p_acc: 1×2×8×25×128×128×4 = 26MB. Hmm vs non-GQA round3: m_tiles=1 (BLOCK_M=64), p_acc = 32×1×33×64×128×4... splits for round3 new=64: base_wgs=1×1×8=8 → 48 splits → 32×1×49×32KB = 50MB. GQA better.

Cell new=256 (round3: 1.26x): GQA: BLOCK_M=32, R=128, m_tiles=8, base_wgs=64 → splits=6 → SPLITS1=7, grid=(1,8,56)=448. History program: 32768/6≈5462 tokens, 86 iters. Causal program: split 6 → up to 256 tokens. Logical=8×134=1.07GB; dedup: tiles co-scheduled (8 consecutive per z) ✓ → DRAM ~134MB + L2 misses. p_acc: 1×8×8×7×128×128×4 = 29.4MB → +59MB r/w ≈ 74µs. Compute: flops = 2(QK+PV)×2×... total ≈ 2×2×D×Hq×Σ(prefix+pos) = 4×128×32×(256×32768 + 256×255/2) ≈ 4×128×32×8.42M = 138 GFLOP?? wait: Σ over queries of keys = 256×32768 + (0+1+...+255) = 8.39M + 32.6k ≈ 8.42M. QK flops = 2×D per (q,k) = 256 flops... per head: 8.42M × 256 × 2 (QK+PV) = 4.31 GFLOP... ×32 heads = 138 GFLOP. At ~60 TFLOPS bf16 (W7900 ~61 TFLOPS dense fp16? Actually W7900 FP16 ≈ 61.1 TFLOPS... with 2× packing maybe 122) → 138/60e3 s = 2.3ms?? That can't be right — that would make 256 case compute-bound at 2.3ms, way above the 169µs memory floor. Hmm wait, 138 GFLOP / 61 TFLOPS = 2.26 ms. But round 3 got 1.26x on this cell and the whole thing presumably runs in sub-ms... Let me recompute. 

Attention flops: 2 × Hq × Σ_q (keys seen) × D × 2 (two matmuls: QK^T is 2×D per pair, PV is 2×D per pair). Σ_q keys = 256 × 32768 + Σ_{i=0}^{255} i ≈ 8.39M. Per head: 8.39M × 2 × 128 × 2 = 4.3 GFLOP. ×32 = 137.6 GFLOP. Hmm. W7900 specs: FP16 ~61.1 TFLOPS (non-sparsity)... Actually I recall W7900: 61.1 TFLOPS FP16, 122.2 TFLOPS FP16 with sparsity... or is it 91? RX 7900 XTX: 61.1 TFLOPS fp16 (dual-issue 122?). If 61 TFLOPS → 2.26ms compute floor?! That contradicts 3.5x speedups on smaller cells... for new=16: flops = 16×32816×256×2×32 ≈ 8.6 GFLOP → 0.14ms at 61T; memory 134MB → 0.169ms. Comparable. Baseline 3.5x → if round3 ≈ 0.25ms, baseline ≈ 0.9ms. Plausible (baseline latency-bound).

For 256: compute floor 2.26ms?? Then baseline ≥ 2.26ms and round3 1.26x → 1.8ms?? That seems too fast vs compute floor... unless W7900 does >100 TFLOPS bf16. Hmm, RDNA3 WMMA (matrix_instr_nonkdim=16, kpack=2 — these are AMD-specific Triton options for bf16 wmma). W7900 peak bf16: I think ~122 TFLOPS (2× fp32). Actually RDNA3 CU: 4 SIMDs... W7900 has 96 CUs × 128 cores... bf16 via WMMA: each SIMD does 16×16×16... peak fp16/bf16 ≈ 2× fp32 rate. W7900 fp32 = 61.1 TFLOPS → bf16 ≈ 122 TFLOPS. Then 137.6 GFLOP → 1.13ms compute floor. Hmm, still large vs 169µs memory. So the 256 cell IS compute-bound-ish! That changes everything: for 256, we need max MMA utilization, not just bandwidth.

Wait, but then how did round 3 get 1.26x = maybe 1.3ms while floor is 1.13ms? That fits! Round 3 ≈ near compute floor, baseline ≈ 1.6ms. And GQA fold doesn't reduce flops — same 137.6 GFLOP. So for 256, best possible ≈ baseline×(baseline_time/1.13ms). If baseline=1.6ms → max 1.4x. Round 6's BLOCK_M=128 made it worse (1.11) — maybe due to register spills or worse MMA shapes.

Hmm wait, but actually is bf16 dot on RDNA3 via Triton efficient? matrix_instr_nonkdim=16, kpack=2 suggests wmma 16×16×16... utilization depends on tile shapes. R=128, N=64, D=128: QK dot [128,128]×[128,64]... M=128,N=64,K=128 — good MMA shape. PV dot [128,64]×[64,128]: M=128,N=128,K=64 — good.

So for the 256 cell, the win comes from keeping MMAs busy: enough warps, no spills, num_stages≥2 for latency hiding maybe. Round 3 with num_warps=4, R=64: QK [64,128]×[128,64], PV [64,64]×[64,128]. Fine shapes.

Given uncertainty, maybe the biggest lever for 256 is num_stages (pipelining) — hiding the K/V load latency behind MMAs. With num_stages=1, each iteration waits for loads. Triton on AMD... num_stages>1 enables async copy pipelining (buffer load in shared mem). Current shared usage 32KB; num_stages=2 → 64KB — right at the limit ("还剩 32,768" per the report for the 32KB configs — so 2 stages might just fit or overflow). BLOCK_N=32: K,V tiles 8KB each → 16KB/stage → 3 stages 48KB ✓. But smaller N → more loop overhead.

OK, I'm overthinking. Let me just fix the compile error and make reasonable choices, then iterate with harness feedback. 3 rounds left; use them wisely.

Decision: Fix GQA path with minimal changes:
1. In `_split_launch_config`: require G power of two? Or pad? Let me do the pad approach properly since it generalizes and keeps GQA benefits for odd G... but odd G shapes aren't benchmarked, so fallback is fine and simpler. However — wait, there's a risk with fallback: shapes like "24x4x256:4096:64" (G=6) would use original kernel — correct. Fine.

But hmm, actually there's another consideration: `tl.dot` requires M≥16: with G pow2 and BLOCK_M≥16... BLOCK_M = min(64, next_pow2(max_len_extend)) could be <16

Considering the limited time by the user, I have to give the solution based on the thinking directly now.