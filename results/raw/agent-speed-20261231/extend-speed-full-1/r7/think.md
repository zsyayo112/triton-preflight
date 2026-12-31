We need to speed up the 256-token case. Currently BLOCK_M=128, num_warps=8 was worse than BLOCK_M=64/4 warps (1.11 vs 1.26). The 256 case: 2 m-tiles × 32 heads × splits... grid 448 = 1×2×224, so head_num*SPLITS1=224, SPLITS1=7, splits=6. History read 2 times (2 m tiles). Bandwidth is only 36 GB/s effective — something else is bottlenecking. Register spills 84 with BLOCK_M=128... actually 105 spills also at BLOCK_M=64.

Key insight: with GQA, 32 query heads share 8 KV heads (kv_group_num=4). Each program reads the same KV 4 times (once per query head) × 2 m-tiles = 8x redundant reads. At 32K history: KV bytes = 32768 tokens × 8 kv heads... actually per kv head: 32768×128×2 bytes ×2 (K,V) = 16.8MB per kv head per read. With 8 kv heads and 8 reads → 1 GB. At 794 GB/s → 1.3ms. Hmm, but reported 36 GB/s effective at 3.7ms reading... "把历史的 K、V 各读一遍，折合每秒 36 GB" means counting one read of KV as reference: 32768×128×2×2×8 heads = 134MB... 134MB/3.7ms = 36GB/s. So actual traffic 8× = 1.07GB / 3.7ms = 290 GB/s. Not bandwidth bound apparently. Something else is limiting — maybe register spills or low occupancy.

The GQA-folded path from round 4/5 got 1.71 overall but 3.68/1.95/0.70 — the 256 case got worse. Round 6 got 2.38.

We have limited info. Best approach from round 3 baseline (2.48): the main issue is the 256 case at 1.26. The history is read 8× redundantly. Options:

1. GQA folding in split kernel: fold kv_group_num query heads into M dimension. R = kv_group_num × BLOCK_M rows? For BLOCK_M=64, G=4 → R=256 rows × D=128 — huge register usage. That's what caused spills.

2. Reduce redundancy differently: since num_m_tiles=2 for 256, and kv_group_num=4, we could process multiple heads... Actually simplest: keep BLOCK_M=64 but loop over m-tiles inside kernel? No.

Alternative: The causal part for 256 tokens is small compared to 32K prefix. The prefix dominates. The prefix part loads kv_indices and gathers K/V from buffer — random-ish access? kv_indices shuffled slots → each token's K at random slot. Gather of 64 tokens × 256 bytes each — fine.

Why is 256 case slow (3.72ms) vs 64 case (0.891ms) when it's just 2 m-tiles instead of 1? Grid 448 vs 416, nearly same number of programs, each doing same prefix work. 2× the m-tiles → 2× work → expected ~1.8ms, got 3.7ms. Register spills 84 with BLOCK_M=128, but round 6 result was with BLOCK_M=128/num_warps=8 and got 3.724ms — worse than round 3's 1.26 (which presumably was ~3.29ms with BLOCK_M=64). So round 6 hurt. We're back at round 3 config for 256: BLOCK_M=64, 4 m-tiles? No — 256/64 = 4 m-tiles. Round 3: grid would be 1×4×... SPLITS computed with base_wgs = 1×4×32=128, splits = min(max_useful, ceil(384/128)=3) = 3, SPLITS1=4, grid = 1×4×128=512.

So with 4 m-tiles the prefix KV read 4×4=16 times. To fix: fold GQA heads into M or reduce m-tile count.

Better idea: in split kernel, process all kv_group_num query heads for a given m-tile together by putting G into... M dimension folding: rows = G*BLOCK_M. For G=4, BLOCK_M=32 → R=128. Causal mask on token index. Q layout: q[token, head] — need to load q with head varying within group; row index r = g*BLOCK_M + m maps to token m, head = kv_head*G + g. Q stride per head is stride_qh, so offs = token*stride_qbs + head*stride_qh — can compute 2D offsets easily. Output scatter similarly. Causal: row's token = m. This was round 4/5 approach; 256 case got 0.70 — worse! Hmm, why? Because BLOCK_M... they probably used BLOCK_M=64, G=4 → R=256, huge. With BLOCK_M=16 → R=64 but then m-tiles=16, more programs each reading prefix → more redundant reads! Prefix reads scale with number of m-tile programs. Folding G reduces head-redundancy by 4 but if m-tiles increase...

Actually the fundamental traffic = (num_m_tiles) × (history bytes) since GQA folding eliminates head redundancy. For 256 tokens: with BLOCK_M=64, 4 m-tiles → 4× history = 536MB → at ~300GB/s... but we measured 3.7ms meaning ~145 GB/s effective of that. Something inefficient.

Wait — but do all m-tiles need the whole prefix? Yes, every query attends to whole prefix. So prefix traffic = num_m_tiles × prefix KV bytes (once GQA folded). 4 × 134MB = 536MB. Measured traffic (round 3, unfolded) 16× = 2.1GB. If round 3 achieved 1.26× → ~3.3ms → 650GB/s. Hmm that's near bandwidth! So actually it IS bandwidth bound with the 16× redundancy. Folding GQA → 4× redundancy = 536MB → ~0.7ms → 5.9× speedup potential. But round 4/5 got 0.70 for 256, meaning the GQA fold implementation was inefficient (register pressure).

Alternatively: don't fold, but loop over heads within kernel: for each m-tile and kv-head, loop over the 4 query heads sequentially, reusing K/V loaded... but K/V per start_n tile loaded once, dot for each of 4 q heads. That requires 4 accumulators of [BLOCK_M, 128] — 4×64×128 floats = too much. With BLOCK_M=32: 4×32×128 = 16384 floats = 64KB registers per program... too much? 96 CUs, each program with num_warps=4 → 256 threads... 16384 floats/256 threads = 64 regs per thread just for acc. Plus q. Might spill.

Fold approach: R = G×BLOCK_M rows, acc [R, BLOCK_DV]. Equivalent registers. With BLOCK_M=32, G=4 → R=128: acc 128×128 = 16384 floats. Same.

Hmm, but spills were reported 105 already with BLOCK_M=64 (acc 64×128=8192 floats = 32 regs/thread with 256 threads). Wait 4 warps = 128 threads? num_warps=4 → 128 threads. 8192/128 = 64 regs. Plus k, v, qk tiles.

Actually maybe the issue: the causal part. For the 256 case, the causal-branch program (split_id = SPLITS1-1) handles 256×256 causal attention — trivial. Not the issue.

Let me think about what made round 4/5 slow: maybe they folded G into M but kept BLOCK_M=64 → R=256, acc 256×128 = 32768 floats = 256 regs/thread at 128 threads → massive spills. Fix: BLOCK_M=16, G=4 → R=64. num_m_tiles = 16 → 16× prefix redundancy — bad. Unless splits compensate... splits multiply programs but each split covers part of prefix, total prefix traffic = num_m_tiles × prefix. 16 tiles × 134MB = 2.1GB — same as unfolded! No good.

So optimal: BLOCK_M=256? R = 256×G too big. Fold only pairs of heads? G=4: fold 2 heads → R = 2×BLOCK_M, halves head redundancy. BLOCK_M=64 → R=128, m-tiles=4 → traffic 4×2=8×... wait folded pairs: redundancy = m_tiles × (G/2) = 4×2 = 8×. Same as BLOCK_M=64 unfolded (4×4=16)? No: unfolded 4 m-tiles × 4 heads... each head reads full prefix → 16 reads? No wait. Per head program reads prefix once → 32 heads × 4 tiles = 128 reads?? No!

Hold on. History bytes per (kv head): 32768 × 128 × 2 × 2 (K,V) = 16.8MB. There are 8 kv heads → 134MB total per full pass. Each program (m-tile, query-head, split) reads its slice. Total = num_m_tiles × head_num × prefix = 4 × 32 × 134MB/... no: total traffic = num_m_tiles × head_num × (prefix bytes per kv head... each query head reads K/V of its kv head) = 4 m-tiles × 32 heads × 16.8MB = 2.15GB. Yes 16× the 134MB.

GQA fold G=4: programs = m_tiles × kv_heads = 4×8=32, each reads 16.8MB → 537MB (4×). Pair fold: 4×16=64 programs → 1.07GB (8×).

So full fold with R=256 is needed to get 4×. Registers: acc 256×128 fp32 = 128KB — impossible in registers (64KB per... RDNA3 VGPR: 512 VGPRs per thread, 4 waves... per CU 2 compute units... total register file per CU = 96 CU × ... whatever). Use num_warps=8 → 256 threads → 128 regs/thread for acc alone. Plus everything else → spills.

Alternative: split D? No.

Alternative approach: keep BLOCK_M=64 unfolded but reduce m-tile redundancy by having each program handle ALL 4 m-tiles of the prefix? No—each program loops over m-tiles for prefix: traffic = heads × prefix (1×!) if one program per (head) handles all m-tiles with prefix loop... but then acc for all m-tiles needed simultaneously. No.

Alternative: two-pass over prefix with kv in shared? Prefix too big.

Hmm, what about caching: 8 kv heads × 16.8MB = 134MB total, L2? RDNA3 W7900 has... not huge.

Practical alternative: fold GQA but split M: program handles BLOCK_M=64 tokens × G/2 heads... 

Let me reconsider round 4/5 numbers: 3.68 / 1.95 / 0.70. First case improved from 3.50 to 3.68 (16 tokens: 1 m-tile, unfolded reads 32×16.8MB=537MB... folded → 134MB → 4×... but they got only marginal improvement 3.5→3.68?). Hmm, for 16 tokens round 3 got 3.50 with grid 416 = 32 heads × 13 splits. Traffic = 32 heads... wait 16 tokens → 1 m-tile, programs = 32 heads × splits, each split reads prefix/12 slice; total = 32 × 16.8 = 537MB → 0.891ms → 603 GB/s. Folded: 134MB → should be ~0.25ms → 12× speedup. But round 4 got 3.68 → 0.85ms. So the fold didn't help at 16 tokens either! Something else limits.

Maybe the bottleneck is not bandwidth but the gather: kv_indices random slots → K loads are gathers of 256-byte rows. Also possibly the bottleneck is compute or latency/occupancy with spills (105 spills).

Or maybe bottleneck is exp (SFU) throughput? qk tile 64×64 exp per iteration... prefix 32768/64 = 512 iterations × 4096 exps = 2M exps per program... total 416 programs... exp on RDNA: 4 per clock per... hmm.

Actually 603 GB/s vs 794 peak = 76% — decent. For 256 case round 3: ~3.29ms, 2.15GB → 650 GB/s. Also near peak! So it IS bandwidth bound, and folding GQA should give big wins... unless round 4's fold was broken/slow due to spills.

Round 5: 0.70 for 256 = 5.9ms. Terrible — likely massive spills with R=256.

So plan: implement GQA fold carefully in the split kernel with modest R. For the 3 benchmark cases:

- Lq_new = 16: 1 m-tile, R = G×BLOCK_M? With BLOCK_M=16, G=4 → R=64. m-tiles=1 → traffic 134MB → ~0.2ms → 15×? But measured round 4 only 3.68... maybe their fold had other issues (e.g., they folded but BLOCK_M stayed 64 → R=256 spills even at 16 tokens; 0.85ms consistent with spill-bound).

- 256: BLOCK_M=32, G=4 → R=128, m-tiles=8 → traffic 8×134MB=1.07GB → 1.4ms → 3×. Or BLOCK_M=64, G=2 fold (pair): R=128, m-tiles=4, head_groups=2 → traffic 8×... 

Hmm wait, better: fold G=4 fully, BLOCK_M chosen so R ≤ 128: BLOCK_M=32 for 256 → 8 m-tiles. Traffic 1.07GB → ~1.6ms → 2.6×. BLOCK_M=64, R=256 with num_warps=8: acc 256×128/256 threads = 128 regs + rest → ~200 regs, might fit? RDNA3 max 512 VGPRs but occupancy 1 wave... spills maybe moderate. Traffic 537MB → 0.8ms → 5×.

Alternatively fold G=4, BLOCK_M=16, R=64 for all cases: 256 → 16 m-tiles → 2.1GB, no better than now.

Hmm. The real fix for 256: reduce m-tiles while folding. R = G*BLOCK_M = 256 needed for BLOCK_M=64.

Alternatively: don't fold heads; instead note that different query heads sharing kv head read identical K/V — could use... no cross-program sharing.

Another angle: maybe use bigger BLOCK_N to amortize? Traffic unchanged.

What about processing the causal part more cleverly — negligible.

Let me think about register budget. RDNA3: per SIMD 512 VGPRs... per wave32. Program with num_warps=4 = 4 waves distributed over 4 SIMDs? Each warp gets its own VGPRs. acc [256,128] fp32 split across 4 warps (128 threads... wait wavefront size 32; num_warps in Triton AMD = number of wavefronts). 256×128 = 32768 elements / 128 lanes = 256 VGPRs per lane for acc alone. With num_warps=8: 128 VGPRs. Plus q [256,128] bf16 = 128 lanes... q also 256×128/256 = 128 halfs = 64 VGPRs packed. k tile [128,64] bf16, v [64,128]. qk [256,64] f32 = 64 VGPRs. p similar. Total maybe 300+ → spills but maybe tolerable? Round 5 had R≥16 constraint... we don't know their exact config.

Safer: fold with BLOCK_M=32, R=128, num_warps=4 (128 lanes): acc = 128×128/128 = 128 VGPRs. q bf16 64. qk 128×64/128=64. Still heavy, ~300. num_warps=8: halves.

Given uncertainty, maybe incremental approach: This is round 7 (we're at round 3's best 2.48; previous rounds used). We have limited rounds (10 max, used 6). Risky.

Alternative simpler optimization targeting bandwidth: The current kernel loads K via gather with computed 2D offsets — each row 256 bytes contiguous. Fine.

What about `kpack=2` and `matrix_instr_nonkdim=16` — these are for CDNA... on gfx1100 maybe ignored.

Another thought: for the 256 case, why not just increase BLOCK_M back to 64 (round 3 config, 1.26) and additionally fold GQA pairs (G/2=2) to halve traffic: traffic 8× → 1.07GB → at 650GB/s ~1.65ms → 2.5×. R=128.

Or full fold G=4 with BLOCK_M=64, R=256, num_warps=8: traffic 537MB → maybe 1ms → 4×.

Honestly the cleanest big win: GQA fold with R = G*BLOCK_M where BLOCK_M adapts: choose BLOCK_M = max(16, 128//G) so R=128 fixed? For 256: BLOCK_M=32 → 8 tiles → 8× traffic. Hmm.

Or R=256 (BLOCK_M=64 for 256 case, BLOCK_M=16 for 16-token case with R=64). m-tiles: 16→1 (traffic 1×), 64→1 (R=256, traffic 1×!), 256→4 (traffic 4×). 64 tokens: currently 1 m-tile unfolded = 537MB; folded R=256 → 134MB → 0.25ms → 12×?? But round 4 measured 1.95 for 64... their implementation must've been bad.

I'm suspicious the fold didn't actually reduce measured bandwidth because... maybe the harness measures with kv_indices random and cache misses? Or maybe the "folded" round 4 kernel still had per-head programs? We can't know.

Given risk, maybe try a different lever: increase BLOCK_N to 128 to reduce loop overhead and index loads, improve memory coalescing? Traffic same but efficiency up. Current 603 GB/s → maybe 700.

Alternatively improve the reduce kernel — negligible time.

Honestly, let me consider that the 256 case bottleneck might be tail/occupancy: grid 512 programs (round 3) on 96 CUs — fine.

Actually wait — reconsider: is it really bandwidth? 2.15GB/3.29ms = 653GB/s = 82% of peak. Yes bandwidth-bound. So traffic reduction is the only lever. GQA fold is the lever. Round 4/5 attempts failed presumably due to implementation/register issues, but the idea is right. Let me implement carefully.

Design: new split kernel `_extend_split_gqa_kernel`:
- Program handles: (cur_seq, cur_block_m, cur_kv_head, split_id) — grid (batch, num_m_tiles, kv_head_num * SPLITS1).
- Rows R = BLOCK_M * G where G = kv_group_num (constexpr). Row r ↔ token m = r % BLOCK_M? or r // G? Choose r = g * BLOCK_M + m so causal mask depends on m = r % BLOCK_M. Better m = r % BLOCK_M → offs_token = cur_block_m*BLOCK_M + (r % BLOCK_M), head = cur_kv_head*G + (r // BLOCK_M).
- Q load: offs = (q_start + token)*stride_qbs + head*stride_qh + d. token and head computed per row: head depends on r//BLOCK_M. Compute offs_q2 = token[:,None]*stride_qbs + head[:,None]*stride_qh + offs_d[None,:]. Load [R, D].
- K/V same as before (per kv head).
- Causal: token_row[:,None] >= start_n + offs_n[None,:].
- Accumulate acc [R, DV], deno/e_max [R].
- Store partials indexed by (cur_seq, m_tile, kv_head, split, r). P_Acc layout: base = ((cur_seq*num_m_tiles + m_tile)*kv_head_num + cur_kv_head); offsets with R.
- Reduce kernel: grid (batch, m_tiles, kv_head_num), each loads [R, DV] partials across splits, merges, writes to O at token/head positions. R rows → offs_o = token*stride_obs + head*stride_oh.

Register concern: R=BLOCK_M*G. For benchmark: G=4. Choose BLOCK_M so R ≤ 128: BLOCK_M = min(64, 128//G)=32 → for 256: 8 m-tiles, traffic 8×. Hmm that gives 8×134MB=1.07GB→1.65ms→2.5×. For 16: 1 tile, R=128, traffic 134MB → 0.21ms → 15×?? Wait but current 16-token case is 0.891ms with 537MB at 603GB/s. Folded → 134MB at 603 → 0.22ms → 14× on that case. That would be huge. But round 4's fold got only 3.68 on 16 tokens (0.85ms) — meaning fold gave no benefit there, contradiction!

Unless... in round 4, the fold used BLOCK_M=64, R=256, and spills killed it. The 16-token case: R=256 spills → slow regardless of traffic. Plausible.

So if we get R=128 without spills, 16-token could be ~0.25ms. Let me estimate registers for R=128, D=128, BLOCK_N=64, num_warps=4 (128 lanes):
- acc: 128×128 f32 = 16384/128 = 128 VGPRs. 
- q: 128×128 bf16 = 16384/128 = 128 half = 64 VGPRs (packed 2/reg).
- k tile: 128×64 bf16 = 8192/128=64 half=32 VGPRs.
- qk: 128×64 f32 = 64 VGPRs. p same.
- v: 64×128 bf16 → 32.
Sum ~ 128+64+32+64+32+misc ≈ 340+. Exceeds 256 (good occupancy needs ≤ 256 for 2 waves... actually VGPR limit per thread 512 but spills occur above what compiler allocates; with waves_per_eu... spills reported 105 even in current version with R=64: acc 64 VGPRs... hmm current spills 105 at BLOCK_M=64?? acc 64×128/128 lanes = 64 VGPRs, q 32, k 32, qk 32... ~180 + spills 105 → 285?). Whatever the compiler does.

Use num_warps=8 (256 lanes) to halve per-lane: acc 64, q 32, qk 32... ~170 → maybe no/few spills. 

Config: R = 128 fixed? For 16-token case, BLOCK_M=16 → R=64, or BLOCK_M=32 with mask... BLOCK_M should ≤ Lq_new tiles; with Lq=16, BLOCK_M=16 → R=64, 1 m-tile. Good.

Actually simpler: set BLOCK_M = max(16, 128 // G) capped at next_pow2(Lq)? For Lq=16: BLOCK_M=16, R=64. Lq=64: BLOCK_M=32 → 2 m-tiles, traffic 2×134=268MB... vs R=128 with BLOCK_M=... hmm for 64 tokens we'd like 1 m-tile R=256. Trade-off.

Alternative: keep R = G * BLOCK_M with BLOCK_M = min(64, next_pow2(Lq)) and G folded fully, num_warps=8, accept R=256 for Lq≥64. Risky spills.

Middle ground: fold G fully but if R would exceed 128, fold only half the heads (G2=2) or use smaller BLOCK_M. Let me just pick: BLOCK_M = max(16, min(next_pow2(Lq), 128 // G))? For G=4: BLOCK_M = 32 (if Lq≥32). 256 → 8 tiles → 8× traffic → est 1.6ms → 2.6×. 64 → 2 tiles → 2× → 0.35ms → 9×. 16 → 1 tile → 1× → 0.22ms → 14×. Geomean maybe (14×9×2.6)^(1/3) ≈ 7.3×. Even if bandwidth efficiency drops to 400GB/s, still great.

But wait — is traffic really the limit, or is it latency at low program counts? 16-token: programs = 1×1×(8 kv heads × SPLITS). SPLITS from config: base_wgs = 1×1×8=8, splits = ceil(384/8)=48, max_useful = 32768/64=512 → 48 splits → SPLITS1=49 → 392 programs. Fine.

Also the causal-branch slot: for folded kernel, causal part also folded — fine, same code path structure.

Reduce kernel: grid (batch, m_tiles, kv_head_num) = for 16: 8 programs — tiny but work small (R×DV×SPLITS loads). Fine.

Also need num_m_tiles for grid: cdiv(Lq_new, BLOCK_M).

Implementation details for the split kernel (new, separate from existing to keep fallback):

```python
@triton.jit
def _extend_split_gqa_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer, P_Acc, P_ML,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_m_tiles, kv_head_num,
    Lq, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, G, SPLITS1,
):
```

R = BLOCK_M * G (constexpr computed inside: BLOCK_R: tl.constexpr = BLOCK_M * G).

Rows: offs_r = tl.arange(0, BLOCK_R); m_idx = offs_r % BLOCK_M; g_idx = offs_r // BLOCK_M.
token = cur_block_m*BLOCK_M + m_idx; mask_m = token < cur_seq_len_extend.
head = cur_kv_head * G + g_idx.
offs_q = (q_start + token[:,None])*stride_qbs + head[:,None]*stride_qh + offs_d[None,:].

Causal part: mask_causual = token[:,None] >= (start_n + offs_n[None,:]).

Partial storage: base = ((cur_seq*num_m_tiles + cur_block_m)*kv_head_num + cur_kv_head). P_ML size batch*m_tiles*kv_head_num*SPLITS1*R*2; P_Acc ... *R*BLOCK_DV.

Reduce kernel similar, writes O: offs_o = (q_start+token[:,None])*stride_obs + head[:,None]*stride_oh + offs_dv.

Split config: similar to _split_launch_config but base_wgs = batch * num_m_tiles * kv_head_num.

Launch with num_warps=8? For R=128, num_warps=8 gives 256 lanes → acc 64 VGPRs/lane. Try num_warps=8, num_stages=1, same extras.

Also choose BLOCK_M: let me define in launcher:
```
G = head_num // kv_head_num  (kv_group_num)
BLOCK_M = min(64, triton.next_power_of_2(Lq))
if BLOCK_M * G > 128: BLOCK_M = max(16, 128 // G)  # round down to pow2
```
For G=4 → BLOCK_M=32. R=128.

Hmm, but for 16-token case BLOCK_M=16 (since next_pow2(16)=16), R=64.

SPLITS: target more programs: base_wgs = batch*m_tiles*kv_head_num. For 16: 8 → splits=48. For 64: m_tiles=2, 16 → 24 splits. For 256: m_tiles=8, 64 → 6 splits. Hmm 256: 64×7=448 programs. Traffic: 8 tiles × 134MB = 1.07GB regardless of splits. 

Wait, can we reduce further for 256 by BLOCK_M=64, R=256, num_warps=8? acc 128 VGPRs/lane. Total maybe ~250 → possible spills but RDNA3 allows 512. Triton might handle. Traffic 537MB → 0.9ms at 600GB/s → 4.6×. Tempting but risky. Go with R=128 first (safer), maybe try R=256 later.

Actually, wait: should also double check correctness for empty history (prefix=0): splits loop range(0,0) fine; splits config: max_useful = max(1, 0//64)... prefix_per_req=0 → max(1, 0)=... `prefix_per_req = max(1, int(total_prefix)//...)` = max(1,0)=1, max_useful = 1//64 = 0 → max(1,0)... current code: `max_useful = max(1, prefix_per_req // BLOCK_N)` = max(1, 0) = 1 → splits = min(1, ...) = 1 <2 → None → fallback. Fine, keep same guard.

Also kv_group_num == 1 case: G=1, fold trivial, BLOCK_M = min(64,...). Fine.

Condition to use GQA path: only when beneficial? Rule 4 says other shapes must be correct; can fall back to original for shapes we don't handle. Conditions: use GQA split path when splits≥2 computed with kv_head-based base. Just mirror existing logic. Also require kv_group_num ≥ 1 obviously; works for any G since R=G*BLOCK_M... if G large (e.g., 8) BLOCK_M=16 → R=128 ok. If G=16 → BLOCK_M = max(16, 8)=16? 128//16=8 → max(16,8)=16 → R=256. Hmm cap: BLOCK_M = max(16, min(...)). If R>256 fall back? Add guard: if BLOCK_M*G > 256: return None.

Let me also keep BLOCK_N=64.

Now write the code. Replace `_split_launch_config` and add two kernels + dispatch in extend_attention_fwd. Keep old split kernels as unused? Rule: SEARCH blocks must match. I'll add new kernels after `_extend_reduce_kernel`, modify `_split_launch_config`, and modify dispatch section.

Launcher config function:

```python
def _gqa_split_launch_config(batch_size, head_num, kv_head_num, max_len_extend, Lq, Lv, total_prefix):
    if max_len_extend <= 0:
        return None
    BLOCK_DMODEL = triton.next_power_of_2(Lq)
    BLOCK_DV = triton.next_power_of_2(Lv)
    if BLOCK_DMODEL > 256 or BLOCK_DV > 256:
        return None
    G = head_num // kv_head_num
    BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
    if BLOCK_M * G > 128:
        BLOCK_M = max(16, 128 // G)
        if BLOCK_M * G > 256:
            return None
    BLOCK_N = 64
    num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
    base_wgs = batch_size * num_m_tiles * kv_head_num
    prefix_per_req = max(1, int(total_prefix) // max(1, batch_size))
    max_useful = max(1, prefix_per_req // BLOCK_N)
    target_wgs = 384
    splits = min(max_useful, -(-target_wgs // max(1, base_wgs)))
    if splits < 2:
        return None
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits, G
```

Wait BLOCK_M must be ≤ next_pow2(Lq)? Not necessarily—masked. But small Lq with big BLOCK_M wastes. Use triton.next_power_of_2(max_len_extend) capped 64; mask handles.

Hmm, for Lq=16: BLOCK_M=16, G=4 → R=64. Good.

Now the split kernel. Careful with types: use int64 for kv offsets.

Kernel body:

```python
@triton.jit
def _extend_split_gqa_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer, P_Acc, P_ML,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_m_tiles, kv_head_num,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    G: tl.constexpr, SPLITS1: tl.constexpr,
):
    BLOCK_R: tl.constexpr = BLOCK_M * G
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    pid2 = tl.program_id(2)
    split_id = pid2 % SPLITS1
    cur_kv_head = pid2 // SPLITS1

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
    m_idx = offs_r % BLOCK_M
    g_idx = offs_r // BLOCK_M
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = tok < cur_seq_len_extend

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_extend_start_idx + tok)[:, None] * stride_qbs
        + head[:, None] * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([BLOCK_R, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_R], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_R], dtype=tl.float32) - float("inf")
    offs_n = tl.arange(0, BLOCK_N)

    if split_id < SPLITS1 - 1:
        num_hs = SPLITS1 - 1
        chunk = (cur_seq_len_prefix + num_hs - 1) // num_hs
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        lo = (split_id * chunk).to(tl.int64)
        hi = tl.minimum(lo + chunk, cur_seq_len_prefix).to(tl.int64)
        for start_n in range(lo, hi, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < hi
            final_mask = mask_m[:, None] & mask_n[None, :]
            offs_kv_loc = tl.load(kv_indices + cur_seq_kv_start_idx + start_n + offs_n, mask=mask_n, other=0).to(tl.int64)
            offs_buf_k = offs_kv_loc[None, :] * stride_buf_kbs + cur_kv_head * stride_buf_kh + offs_d[:, None]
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
            offs_buf_v = offs_kv_loc[:, None] * stride_buf_vbs + cur_kv_head * stride_buf_vh + offs_dv[None, :]
            v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
            e_max = n_e_max
    else:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N):
            ...
            mask_causual = tok[:, None] >= (start_n + offs_n[None, :])
            ...
    # store
    base = ((cur_seq * num_m_tiles + cur_block_m) * kv_head_num + cur_kv_head)
    ml_off = base * (2 * SPLITS1 * BLOCK_R) + split_id * BLOCK_R + offs_r
    tl.store(P_ML + ml_off, tl.maximum(e_max, -1e20), mask=mask_m)
    tl.store(P_ML + ml_off + SPLITS1 * BLOCK_R, deno, mask=mask_m)
    acc_off = base * (SPLITS1 * BLOCK_R * BLOCK_DV) + split_id * (BLOCK_R * BLOCK_DV) + offs_r[:, None] * BLOCK_DV + offs_dv[None, :]
    tl.store(P_Acc + acc_off, acc, mask=mask_m[:, None] & mask_dv[None, :])
```

Reduce kernel:

```python
@triton.jit
def _extend_reduce_gqa_kernel(
    P_Acc, P_ML, O_Extend, qo_indptr,
    stride_obs, stride_oh, num_m_tiles, kv_head_num,
    Lv, BLOCK_DV, BLOCK_M, G, SPLITS1,
):
    BLOCK_R = BLOCK_M * G
    cur_seq = tl.program_id(0)
    cur_block_m = tl.program_id(1)
    cur_kv_head = tl.program_id(2)
    ... load lens, return if tile empty
    offs_r, m_idx, g_idx, tok, head, mask_m
    base = ((cur_seq*num_m_tiles + cur_block_m)*kv_head_num + cur_kv_head)
    two passes over splits for g_max then merge, same as before but R rows.
    offs_o = (cur_seq_extend_start_idx + tok)[:,None]*stride_obs + head[:,None]*stride_oh + offs_dv[None,:]
```

Dispatch in extend_attention_fwd: replace the split_cfg block with GQA version. Also remove old `_split_launch_config` usage; keep old kernels defined (unused) — fine, or delete. Keep them to minimize churn? They add compile time only if used. Keep.

num_warps: choose based on BLOCK_R: R=128 → 8 warps; R=64 → 4. Just pass num_warps=8 if BLOCK_R>=128 else 4.

P_Acc/P_ML sizes: batch*num_m_tiles*kv_head_num*SPLITS1*BLOCK_R*BLOCK_DV etc.

Now also: causal branch when prefix... fine.

One more consideration: for the 256 case with BLOCK_M=32, G=4: R=128, m_tiles=8, base_wgs=64, splits=min(512, ceil(384/64)=6)=6 → SPLITS1=7, grid (1,8,56)=448 programs. Each prefix program reads prefix/6. Total prefix traffic = 8 tiles × 134MB = 1.07GB. At 600GB/s → 1.78ms → 2.3×. Plus reduce. Better than 1.26.

Could push BLOCK_M=64 R=256 for 256 case... try later if time. Actually with 10-round limit and current best 2.48, let me also consider bumping target_wgs? More splits → same traffic. Fine.

Also consider: for 16 and 64 token cases, current already 3.5/3.45; folded should improve massively if bandwidth-bound theory holds. Risk: round 4 evidence suggests fold gave ~no improvement on 16 tokens. Hmm. That's worrying. Round 4: 3.68 vs 3.50. If traffic dropped 4× and time only dropped 5%, then not bandwidth bound — maybe latency/occupancy bound or the fold implementation had huge spills (R=256). With spills, yes time could stay same. I'll trust theory with R=128, num_warps=8.

Alternatively hedge: keep both paths? No—just go.

Also must ensure `tl.multiple_of(start_n, BLOCK_N)` fine with int64.

Note: `tok` etc are int32; `(cur_seq_extend_start_idx + tok)` — cur_seq_extend_start_idx is int32 loaded; strides may be int64? Pass strides as is; multiplication promotes. In original they cast kv loc to int64. For q offsets, token count small. Keep similar.

Edge: BLOCK_R when G doesn't divide... G = head_num//kv_head_num exact. head = cur_kv_head*G + g_idx < head_num. Good.

Reduce kernel num_warps: 4.

Also grid for reduce: (batch, num_m_tiles, kv_head_num).

Now the health check requires shared memory ≤ 65536 and reporting spills — can't run; just describe expectations? The instructions say "先体检（不上卡，编一遍...）" but I can't actually compile here — previous rounds the user ran it. I just provide the diff and note. Actually the harness presumably compiles. I should mention expected shared memory roughly.

Let me also double-check `chunk` computation uses num_hs = SPLITS1-1 ≥ 1 (splits≥2 → SPLITS1≥3). Good.

Write the SEARCH/REPLACE blocks.

Block 1: add new kernels after `_extend_reduce_kernel` end (before `def _split_launch_config`). SEARCH anchor: 

```
def _split_launch_config(batch_size, head_num, max_len_extend, Lq, Lv, total_prefix):
```
Insert new kernels before it. 

Block 2: replace `_split_launch_config` body with new GQA version (rename? keep name, change signature). Its current text:

```python
def _split_launch_config(batch_size, head_num, max_len_extend, Lq, Lv, total_prefix):
    """算 BLOCK_M/BLOCK_N/SPLITS；返回 None 就走原来的单内核。"""
    if max_len_extend <= 0:
        return None
    BLOCK_DMODEL = triton.next_power_of_2(Lq)
    BLOCK_DV = triton.next_power_of_2(Lv)
    if BLOCK_DMODEL > 256 or BLOCK_DV > 256:
        return None
    BLOCK_N = 64
    BLOCK_M = min(64, triton.next_power_of_2(Lq))
    num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
    base_wgs = batch_size * num_m_tiles * head_num
    prefix_per_req = max(1, int(total_prefix) // max(1, batch_size))
    max_useful = max(1, prefix_per_req // BLOCK_N)
    target_wgs = 384  # 4 x 96 CU
    splits = min(max_useful, -(-target_wgs // max(1, base_wgs)))
    if splits < 2:
        return None
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits
```

Replace with new signature taking kv_head_num and returning G too.

Block 3: dispatch section in extend_attention_fwd. Replace:

```python
    split_cfg = _split_launch_config(
        batch_size,
        head_num,
        max_len_extend,
        Lq,
        Lv,
        kv_indices.numel(),
    )
    if split_cfg is not None:
        ...
        return
```

entire block through `return`. That's long; must match verbatim. I'll replace from `split_cfg = _split_launch_config(` to the `return` before `compact_q_tiles`. Need exact text. The block:

```python
    split_cfg = _split_launch_config(
        batch_size,
        head_num,
        max_len_extend,
        Lq,
        Lv,
        kv_indices.numel(),
    )
    if split_cfg is not None:
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits = split_cfg
        SPLITS1 = num_splits + 1
        num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
        p_acc = torch.empty(...)
        ...
        return
```

I'll include the whole thing in SEARCH. Long but fine.

New dispatch:

```python
    split_cfg = _split_launch_config(
        batch_size,
        head_num,
        head_num // kv_group_num,
        max_len_extend,
        Lq,
        Lv,
        kv_indices.numel(),
    )
    if split_cfg is not None:
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits, G = split_cfg
        SPLITS1 = num_splits + 1
        BLOCK_R = BLOCK_M * G
        kv_head_num = head_num // kv_group_num
        num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)
        p_acc = torch.empty(
            batch_size * num_m_tiles * kv_head_num * SPLITS1 * BLOCK_R * BLOCK_DV,
            dtype=torch.float32,
            device=q_extend.device,
        )
        p_ml = torch.empty(
            batch_size * num_m_tiles * kv_head_num * SPLITS1 * BLOCK_R * 2,
            dtype=torch.float32,
            device=q_extend.device,
        )
        _extend_split_gqa_kernel[(batch_size, num_m_tiles, kv_head_num * SPLITS1)](
            q_extend, k_extend, v_extend, k_buffer, v_buffer,
            p_acc, p_ml, qo_indptr, kv_indptr, kv_indices,
            sm_scale, k_scale, v_scale,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            v_extend.stride(0), v_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            num_m_tiles, kv_head_num,
            Lq=Lq, Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, G=G, SPLITS1=SPLITS1,
            num_warps=8 if BLOCK_R >= 128 else 4,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _extend_reduce_gqa_kernel[(batch_size, num_m_tiles, kv_head_num)](
            p_acc, p_ml, o_extend, qo_indptr,
            o_extend.stride(0), o_extend.stride(1),
            num_m_tiles, kv_head_num,
            Lv=Lv, BLOCK_DV=BLOCK_DV, BLOCK_M=BLOCK_M, G=G, SPLITS1=SPLITS1,
            num_warps=4,
        )
        return
```

Kernel signatures must match arg order. Let me write kernels fully.

One concern: `tl.dot` with M=BLOCK_R=64 or 128 fine (≥16).

Another: for Lq=16, BLOCK_M = min(64, next_pow2(max_len_extend)) = 16. But what if max_len_extend=16 but some request shorter — masked, fine.

In config, BLOCK_M uses max_len_extend; but also cap by next_power_of_2(Lq)? max_len_extend ≤ Lq typically (extend len ≤ total new tokens). Fine.

G=1 case: BLOCK_M=64, R=64, same as old behavior but grid uses kv_head_num=head_num — identical to old split kernel essentially. Fine.

Also note old split kernels remain but unused — dead code, fine.

Potential correctness issue: `mask_m` for rows where tok ≥ len: q loaded as 0, results stored masked. In reduce, mask same. OK.

Type: `pid2 // SPLITS1` etc fine.

`base` int: cur_seq*num_m_tiles... all int32; sizes could overflow for huge batch — same as before.

Now check reduce kernel loads P_ML with `other=float("-inf")` etc — copy pattern.

Write it all out.

Also the note about health check: mention expected smem ~ (q tile + k/v stages)... num_stages=1: smem for dot operands maybe 16-32KB. Just say we'll see.

Let me write final answer with 3 replace blocks. Keep explanations ≤3 sentences.