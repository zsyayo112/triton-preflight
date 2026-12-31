We need to improve. Current: 4.82 / 2.29 / 0.79. Geomean 2.06.

Key issue: the 256 case is 0.79x. The split path with split_count=3 for 256 tokens: grid 4*32*3=384 workgroups, each 8 warps... Actually with block_m_split = 64 for Lq=256, m_blocks_split=4. num_progs = 4*32=128. _pick_split_count(128, 32768): best_cost = cdiv(128,96)=2. For s=2: cdiv(256,96)=3, /2 = 1.5 < 2*0.98=1.96 → best=2, cost 1.5. s=3: cdiv(384,96)=4/3=1.33 <1.47 → best=3. s=4: cdiv(512,96)=6/4=1.5 not < 1.33. So split=3. 384 workgroups with 8 warps each = huge occupancy problem — 96 CUs... Actually each workgroup 8 warps on gfx1100 with 96 CUs; 384 workgroups is fine but the register spills (153) are killing it.

Big win available: the fundamental issue is the KV read. For 32768 history tokens, 8 kv heads, 128 dim, bf16: K+V = 32768*8*128*2*2 bytes = 134.2 MB. At 794 GB/s that's 169 µs. Current 16-token case takes 649 µs → 207 GB/s effective, i.e., only ~26% of peak. Hmm, but with 32 query heads sharing 8 kv heads, and 4 query heads per kv head — each of the 4 q heads in a group loads the same K/V. If L2 caches it, total DRAM traffic is 134MB. 649µs for 134MB = 207 GB/s. So we're far from bandwidth bound; it's compute/latency bound with register spills.

Big improvement idea: handle all 4 query heads of a KV group in one program, so K/V is loaded once. But then Q tile becomes BLOCK_M*4... Actually we can pack: q of shape [BLOCK_M, 4*128]? No—K is [128, BLOCK_N], Q per head [BLOCK_M,128]. Can't merge different heads into one dot with same K... Actually yes you can: stack heads along M: q_tile of shape [4*BLOCK_M, 128] where rows are (head, m). But causal mask depends on m only, fine. Then qk = [4*BLOCK_M, BLOCK_N]. That reduces K/V loads by 4x but the dot work is the same. With BLOCK_M=16 and 4 heads → 64 rows. Hmm that's exactly BLOCK_M=64 equivalent work. Not less compute. But it reduces loads. However the DRAM traffic isn't the bottleneck currently (207 GB/s vs 794).

Wait, actually for the 16-token case: 134 MB of KV, 649 µs. If we could reach say 500 GB/s, we'd get 270 µs → 11x. So the bottleneck is latency/occupancy/spills.

Registers spilling 131 VGPRs is terrible. Reduce register pressure: BLOCK_M=16, BLOCK_DV=128, acc is [16,128] fp32 = 2048 floats. With 4 warps = 128 lanes... hmm, per-lane 16 registers for acc. q [16,128] bf16. qk [16,64] fp32 = 1024. Hmm.

Actually the real problem may be that the split kernel loads K transposed via gather of kv_indices (non-coalesced along N dimension?). offs_buf_k = offs_kv_loc[None,:]*stride + offs_d[:,None]. stride_buf_kbs = 8*128=1024 elements. So consecutive n (columns) are 1024 elements apart; consecutive d (rows) are contiguous. Loading a [128, 64] tile where the fastest-varying index in memory... Triton will figure out. Each column is a contiguous 128-element (256 byte) chunk. That's fine coalescing (2 cache lines per column). Random slots → each 256B chunk separate. Fine.

Big win idea: process the 4 q-heads of a KV group together to reduce KV traffic 4x. For the 16-token case that could push toward bandwidth. Actually currently effective 207 GB/s means... hmm if the same K/V is read 4 times from L2 and only once from DRAM, then DRAM traffic is 134MB and 207GB/s effective. But wait — is the "折合每秒 207 GB" computed as bytes read assuming each read once? The harness says "把历史的 K、V 各读一遍，折合每秒 207 GB" — meaning it counts 134MB and divides by time. So the actual DRAM traffic might be higher if L2 misses. L2 on W7900 is 6MB (actually 4MB? RDNA3 CDNA... W7900 has 6MB Infinity Cache? RDNA3 has 4MB or 6MB). Anyway with 128 q-heads worth of programs each streaming 32768*128*2*2... no.

Let me think about what dominates. 96 workgroups × 4 warps = 384 warps on 96 CUs → 4 warps per CU, extremely low occupancy (each CU can hold many). Each workgroup processes 32768/3 ≈ 10922 tokens... wait no. With split_count=3 and BLOCK_N=64: each split does ~171 iterations of BLOCK_N=64. Each iteration: load K [128,64] bf16 = 16KB, V [64,128] = 16KB. With num_stages=1 there's no prefetch → latency exposed! Each iteration is serialized: load K, dot, load V, dot. That's ~32KB per iteration with no pipelining. 171 iterations × latency(~1µs?) ... Actually latency per iteration maybe 500ns-1µs if not overlapped → 171µs. Hmm, times...

The main lever: increase occupancy so latency is hidden. With 96 workgroups of 4 warps, there's basically 1 workgroup per CU, 4 warps out of possible 8-16 (RDNA3 CU holds up to 2048 threads = 32 wave32... but Triton uses wave64 on RDNA? No, AMD Triton uses wave32? Actually ROCm Triton uses wave64? For gfx1100 wavefront is 32 lanes for RDNA. Triton num_warps maps to wavefront size 64 on CDNA and 32 on RDNA I think. Hmm.)

Regardless: more concurrency. Options:
1. Increase split_count so more workgroups (each smaller chunk) → more waves. But 96 workgroups already = 1 wave. With spilling, register usage huge → occupancy limited.

Actually the spill: 131 VGPRs spilled means it needs ~250 VGPRs. Per CU there are 512 VGPRs. So only 1-2 wavefronts can reside... With 4 warps per workgroup and needing 250 VGPRs each → 1000 VGPRs > 512. That's catastrophic; it would spill to scratch and still fit? Hmm, spilling 131 means the allocated is like 256 max. 4 wavefronts × 256 = 1024 > 512 available. That can't launch... unless RDNA3 has 512 architectural VGPRs per SIMD and each CU has 4 SIMDs → per wavefront it can use up to 256 (half of 512 per SIMD if 2 wavefronts... ). Occupancy: 4 SIMDs × 512 = 2048 VGPR slots per CU. 4 wavefronts × 256 = 1024. OK fine, fits, occupancy 4/8 possible... 

Anyway, to go faster we need to reduce register pressure and increase parallelism.

Alternative approach that's much simpler and likely a big win: reduce KV traffic by loading K/V once per KV group instead of once per query head. For the 16-token case, currently grid = 32 heads × 3 splits = 96 programs, each reading its KV slice. If we group 4 q-heads → 8 programs × 3 splits = 24 programs, less parallelism. Bad. Unless we also increase splits.

Hmm. Let's reconsider: total work. For 16 new tokens: 32 q-heads × 32768 keys × 128 dim × 2 (QK and PV) × 2 flops = 32*32768*128*2*2 = 536 MFLOP... times... let me: per (q-token, head): 2*128 flops per key for QK + 2*128 for PV = 512 flops per key. Total = 16 tokens*32 heads*32768 keys*512 = 8.6 GFLOP. W7900 bf16 ~ 120 TFLOPS (RDNA3 dual issue). So 71 µs of pure compute minimum, but MFMA at low occupancy... 794 GB/s → 169 µs for KV. So memory bound-ish at 169µs ideal. We're at 649. So 3.8x headroom.

The key inefficiency: each KV element is loaded 4 times (once per q head in group) unless L2 catches it. With grid (m_blocks=1, head=32, split=3) and axis order... In Triton on AMD, program_id(0) is fastest-varying in scheduling? The grid is launched as (m_blocks_split, head_num, split_count) = (1, 32, 3). Workgroups are dispatched in x-fastest order. So the 32 heads for split 0 dispatch first, then split 1, etc. Actually with x=1, the order is (split, head) effectively. So all 32 heads of split 0 run first, each streaming 10922 keys × 128 × 2 × 2 bytes = 5.6 MB per program, 32 programs = 179MB but only 8 distinct KV heads → 8*10922*128*2*2 = 44.7MB unique. L2 is way too small (6MB), so essentially each of the 4 heads in a group re-reads from DRAM at different times → 4x DRAM traffic = 537 MB → at 794 GB/s = 676 µs. THAT'S the bottleneck! 649 µs measured ≈ 537MB/649µs = 827 GB/s ≈ peak. 

So we're bandwidth-bound at 4x redundancy. Fix: process the 4 query heads of a KV group in one program → 4x less traffic → ~169 µs ideal → 18x!

But then parallelism drops to 8 kv-heads × splits. With BLOCK_M covering 4 heads × 16 tokens = 64 rows... Actually we can stack the 4 heads' query rows: Q rows for head h at token m. But the Q load: q[token, head, dim] — we want [4*BLOCK_M, 128] tile where row index r = head_local*BLOCK_M + m. Address = (start+m)*stride_qbs + head*stride_qh + d. That's computable.

For 16 tokens: 4 heads × 16 = 64 rows per program. Grid = 8 kv heads × split_count. Need split_count ≈ 12 for 96 workgroups. Each split handles 32768/12 ≈ 2731 keys. Combine kernel over 12 splits.

Rows=64, D=128: acc [64,128] fp32 = 8192 floats — with 4 warps (wave32: 128 lanes... ) hmm register pressure. 8192/128 lanes = 64 registers per lane just for acc. Plus q [64,128] bf16 = 32 regs. Plus qk [64,64] fp32 = 32 regs. Tight but with 8 warps it halves: acc 32 regs/lane.

Hmm, but spills were 131 already with BLOCK_M=64? Actually for the 256 case block_m_split=64, 8 warps, spills 153.

Alternative simpler approach to reduce traffic without restructuring: keep 1 q head per program but make the 4 heads in a group run *concurrently and in lockstep* so their KV reads hit in L2. That requires them to be at the same offset in the prefix. With split into segments, if we order the grid so that heads of the same group and same split are adjacent, they'd read the same segment roughly in lockstep → L2 hit for 3 of 4. Currently grid=(1,32,3) → x is size 1, so ordering is head-fastest within split. Head 0..31 for split 0. Heads 0-3 are a group! They ARE adjacent. So they should already share L2... if they're in lockstep. They start at the same time, same split → same starting offset. But they progress at slightly different rates; each reads 2731 keys*256B = 700KB per segment... unique per segment 8 groups... hmm total working set of 4 concurrent heads reading the same region: as long as they're within L2 distance of each other, 3 of 4 hit L2. L2 6MB; each segment per group is 2731*128*2*2 = 1.4MB for K+V... 96 programs running concurrently, 24 distinct regions... hmm 96 programs × 1.4MB = 134MB total, but only 24 distinct... no wait, 8 groups × 3 splits = 24 distinct regions of 1.4MB = 33.6MB total distinct. L2 6MB can't hold that, but the 4 heads within a group are progressing in parallel so the reuse distance is small — they should hit. Unless the scheduling doesn't keep them in lockstep.

Hmm, but measured 207 GB/s effective (=134MB/649µs) vs 794 peak. If there were no redundancy, we'd be at ~169µs. If 4x redundancy at full BW, 676µs. Measured 649 → consistent with 4x redundancy at peak BW. So L2 is NOT catching the sharing. Why? Maybe because each program's 4 warps issue loads and the L2 replacement... or the ordering isn't as I think.

Hmm, on AMD, grid dims (x,y,z) → workgroup id order might be z fastest or something. Let me not rely on it.

So: explicit head-grouping is the robust fix. Let's design.

Actually alternative: reduce the redundancy by loading K/V once per group but keeping one program per q head is impossible. Grouping is the way.

Let me design the grouped split kernel:

- Only when kv_group_num > 1, batch_size == 1, Lq small (say <= 128?), long prefix.
- ROWS = kv_group_num * BLOCK_M where BLOCK_M is tokens per block.
- grid = (kv_group_num, split_count) or flatten.

For Lq_new = 16: BLOCK_M_tokens=16, group=4 → 64 rows. 
For 64 tokens: 64*4 = 256 rows — too many registers. Could use BLOCK_M_tokens=16 and 4 tiles → 4 m-blocks × 8 kv heads × splits.
For 256: 16 m-blocks × 8 × splits.

Hmm, register pressure with 64 rows and D=128 fp32 acc = 8192 floats. With 8 warps (wave32 → 256 lanes): 32 regs/lane for acc. Plus q bf16 [64,128]=8192 elems = 4096 regs of 32-bit /256 lanes = 16 regs. qk [64,BLOCK_N] fp32. BLOCK_N=64 → 4096/256=16. Plus p bf16. Total maybe 100 regs. Feasible.

But wait: MFMA on RDNA3 with 8 warps and 64x128x64 dot... fine.

Alternatively keep it simpler: instead of stacking heads into M, note that we could stack into... no, M is right.

Actually, hold on. Another consideration: with head-grouping, do we even need splits for the 256 case? Programs = 8 kv heads × m_blocks. For 256 tokens with 16-token blocks: 16 blocks × 8 = 128 programs. Each reads full 32768 KV. Total traffic = 8 heads × 32768 × 512 B = 134 MB (each KV byte read once per group... but read by 16 m-blocks → 16x redundancy!). Oops. Right: with m-blocking, each m-block reads the whole prefix. For causal, m-block i reads keys up to (i+1)*16 which is fine for the causal part but the prefix part is full. So redundancy = number of m blocks for the prefix.

For 256 tokens, 16 m-blocks → 16x prefix redundancy = 2.1 GB → 2.7ms. Bad! Currently with BLOCK_M=64, 4 m-blocks × 3 splits, each reads its segment: traffic = 4 mblocks × 32 q heads... hmm currently no grouping: 32 heads × 4 m-blocks = 128 programs each reading prefix/... with splits, each of 3 splits reads 1/3. Total = 32 heads × 4 mblocks × 134MB/... = 32*4/8(redundancy within group... ) ugh.

Let me recompute: total KV bytes read (assuming L2 perfect within group) = (#q_heads × #m_blocks) / ... no. Each program reads the whole prefix (32768 tokens) × 512 B/key = 16.8 MB (K+V for 32768 keys at one kv head = 32768*128*2*2 = 16.8MB). Number of programs (excluding splits which partition) = 32 heads × 4 m_blocks = 128. Total = 128 × 16.8MB = 2.15 GB. At 794 GB/s = 2.7 ms. Measured 5.19 ms. Hmm, so it's even worse than that; the 4-heads-per-group redundancy gives 2.15GB and it took 5.19ms → 414 GB/s. So there L2 was catching some.

Wait, for the 256 case with 2.06 round the split was applied giving 384 workgroups. Traffic still 2.15GB.

Ideal for 256: minimum traffic = 8 kv heads × 32768 × 512B = 134 MB, but each m-block must read prefix... unless one program handles ALL 256 query tokens for a kv head with all 4 heads → rows = 1024. Too much.

Alternative: block over M but with causal, m-block i only needs keys ≤ (i+1)*16 + ... plus full prefix. So prefix redundancy = m_blocks regardless. To avoid, we need m_blocks small. With head-grouping (4 heads) and m_blocks = ceil(256/64) = 4 → 4*8 = 32 programs, traffic = 32 × 16.8MB = 537MB = 676 µs. vs original 4.121 ms → 6x. But only 32 programs → need splits: ×3 splits = 96 programs, same traffic. 

Even better: m_blocks=1 requires 1024 rows. No.

Hmm, what about: for 256 tokens, use BLOCK_M_tokens=64, grouped 4 heads → 256 rows. acc [256,128] fp32 = 32768 floats. Way too much.

So: rows ≤ 64 seems right (acc 8192 floats = 32KB of registers... per CU there are 2048 VGPR slots×... 8192 floats spread over 256 lanes = 32 regs. OK.)

Hmm wait, but actually with 4 heads × 16 tokens = 64 rows, for 256 tokens that's 16 m-blocks. Traffic = 16 blocks × 8 groups × 16.8MB = 2.15GB. Bad again. So we need larger token blocks for longer sequences. Trade-off: rows = group_size × tokens_per_block ≤ 64ish → tokens_per_block ≤ 16 for group 4.

Hmm. That's a fundamental tension. Alternative: don't group heads but instead group... 

Wait. Let's reconsider. The redundancy factor = (num q heads) × (num m blocks) / (num kv heads) ... = 4 × m_blocks. Traffic = 4 × m_blocks × 134MB.

- 16 tokens: m_blocks=1 (BLOCK_M=16) → 4× → 537MB → 676µs. Measured 649. ✓.
- 64 tokens: BLOCK_M=64 → m_blocks=1 → 4× → 537MB → 676µs ideal, measured 1361. Hmm, 2x off. With split_count=3 → 96 programs. Hmm.

Wait for 64 tokens, block_m_split = 64, m_blocks_split=1, split=3 → 96 programs, each reads 1/3 of prefix: 5.6MB. Total 96×5.6 = 537MB. At peak = 676µs. Measured 1361 µs → 395 GB/s. So not at peak. Something else limiting: 96 workgroups × 8 warps... 

Hmm OK so both 16 and 64 are at ~half or quarter of peak. There's room even without removing redundancy. But removing the 4x redundancy is the biggest lever for 16 and 64.

Let's think about the ideal achievable:
- 16 tokens: with grouping, traffic 134MB → 169µs → 3.124/0.169 = 18x. Even 2x that = 9x.
- 64 tokens: traffic 134MB (m_blocks=1, grouping) → 169µs → 18x.
- 256 tokens: with grouping and m_blocks=4 (64 tokens/block × 4 heads = 256 rows... too big).

Hmm for 256: what if rows=64 with 4 heads × 16 tokens → 16 m-blocks → 2.15GB → 2.7ms → only 1.5x. With m_blocks = 4 and 4 heads×64 tokens = 256 rows: acc 256×128 fp32 = 131072 floats — impossible.

Unless... we don't need to keep all in registers: we could reduce redundancy differently — process m-blocks in a loop within one program? No, that doesn't reduce; each m block still reads the prefix.

Actually wait: for causal attention with 256 new tokens, m-block i only attends to keys up to i*16+16 within the new part, but the prefix is fully visible. So prefix read per m-block is unavoidable: total prefix reads = m_blocks × full prefix per head-group.

Unless we do: one program per (kv_head, key-block) computing partial contributions to all query tokens that see it... that's the split-KV over keys with all queries. Still same.

Alternative: accept 4x m-block redundancy but with grouping reduce from 4×m_blocks to m_blocks: for 256 with m_blocks=16 → 16×134MB = 2.15GB, same as now. Hmm, no gain for 256 unless bigger blocks.

Let's compute what the original does for 256: 4.121 ms with 128 programs, no splitting: traffic 2.15GB/4.121ms = 522 GB/s. Hmm that's decent. If we get grouping with 64-row blocks (16 m-blocks × 8 groups = 128 programs): traffic = 16×8×16.8MB = 2.15GB — same! Because redundancy is q_heads × m_blocks / kv_heads = 4×16 vs grouping 1×16 ... 

wait I messed up. Let me redo. Per program traffic = (keys it reads) × 512 B. Number of programs = q_heads × m_blocks (×splits which partition). Without grouping: 32 heads × 16 m_blocks = 512 programs × 16.8MB = 8.6 GB. With grouping (4 heads per program): 8 × 16 = 128 programs × 16.8MB = 2.15 GB. 

Earlier I said "currently 4 m-blocks with BLOCK_M=64" → 32×4 = 128 programs → 2.15GB. Yes. And with grouping at 64 rows = 4 heads×16 tokens → 16 m-blocks → 8×16=128 programs → 2.15 GB. Same! Because grouping 4 heads costs 4x more m-blocks if we keep rows constant.

So the win from grouping only comes if we can afford larger row counts. Rows = 64 currently for BLOCK_M=64. Grouping forces rows = 4×tokens_per_block; to keep traffic low we want few m-blocks i.e. large tokens_per_block i.e. large rows. Conflict.

Hmm, unless: within a program, loop over m-tiles! I.e., one program handles 4 heads × all 256 tokens by looping over 4 m-tiles of 64 rows each, reading the prefix ONCE and reusing... no — for each m-tile you need to iterate over keys. If we loop m outside and keys inside, prefix read 4 times. If keys outside and m inside, we need to keep 4 separate (acc, m, l) states — that's 4× the accumulator = 4× registers. Same as rows=256.

BUT: we can keep acc in shared memory? Not in Triton.

Alternatively: reduce acc precision to bf16? Not allowed to change results much. Actually we could keep acc in fp32 but... hmm.

Alternative for 256: use the causal structure. For 256 new tokens, the prefix dominates (32768 vs 256), so causal doesn't help.

OK so realistically: 256 tokens ideal traffic = m_blocks × 134 MB where m_blocks = ceil(256*group/64)... with rows≤64 → m_blocks=16 → 2.15GB → 2.7ms → 1.5x. With rows=128 (acc 128×128 fp32=16384 floats; 8 warps=256 lanes → 64 regs/lane for acc; plus q 32 regs bf16... maybe spills). m_blocks=8 → 1.07GB → 1.35ms → 3x.

Hmm. What about rows = 256 with 8 warps? acc = 32768 floats/256 lanes = 128 regs. Plus q [256,128] bf16 = 32768 elems = 64 regs. Too much, will spill heavily.

Hmm, but maybe we don't need to hold q! We could re-load q each key-block iteration? q is small (256×128×2 = 64KB) and would be in L2. Then per iteration: load q tile (from L2), dot. Hmm, Triton would still hold it.

Alternative: reduce BLOCK_DMODEL handling? No, D=128 fixed.

Let me reconsider: is the 256 case even worth optimizing to a large degree? Score is geomean of 3. Current 4.82, 2.29, 0.79 → 2.06. If we get 16→say 8, 64→8, 256→1.5, geomean = (8*8*1.5)^(1/3) = (96)^(1/3) = 4.58. 

If instead: 4.82→8, 2.29→8, 0.79→3 → (192)^(1/3)=5.77.

The 256 case is the biggest drag (0.79 → below 1). Fixing 256 to ~1.5 alone: (4.82*2.29*1.5)^(1/3) = (16.56)^(1/3) = 2.55. Then further improve 16 and 64.

Simplest fix for 256: just don't use the split path when m_blocks is large enough (i.e., only split when head*m_blocks < 96). Currently _pick_split_count is applied for batch==1 always. For 256: num_progs=128 > 96, but split still chosen because cost improvement. Let's check: best_cost=cdiv(128,96)=2; s=2: cdiv(256,96)=3/2=1.5<1.96 → yes. That's wrong: with 128 programs and 96 CUs... how many workgroups fit concurrently? With 8 warps and heavy registers, maybe only 1 per CU → 128 programs = 1.33 waves → 2 waves with 33% idle in the second. Splitting to 3 → 384 programs = 4 waves exactly. Hmm that should be fine, but the measured is 0.79x meaning split version (5.19ms) is slower than the non-split original (4.12ms). Because splitting adds partial writes (fp32 [3, 256, 32, 128] = 12.6MB write + read) and combine, plus the causal part assigned to last split creates imbalance. Actually for 256 tokens the last split does the entire causal block: 64 keys per m-block... small.

Hmm, actually maybe for 256 the issue is num_warps=8 with 384 workgroups → 3072 wavefronts... 

Let me think about the best strategy for 256 differently: no split, BLOCK_M=64, 32 heads, 4 m-blocks = 128 programs, num_warps=4 or 8. Original took 4.121 ms (with BLOCK_M=64, warps=4, num_stages=1). That's 522 GB/s effective on 2.15GB. Hmm, but actually is the traffic really 2.15GB? Only if no L2 reuse. With 4 q heads per kv group adjacent in scheduling and lockstep, maybe reuse happens → effective DRAM 537MB → 130 GB/s. Then there's a lot of headroom by improving L2 reuse.

Hmm, this is getting speculative. Let me focus on the most robust big win: head grouping to eliminate the 4x redundancy, combined with split-KV.

Design: unified kernel where the M dimension packs (kv_group heads × tokens).

Constraints:
- BLOCK_M (rows) = GROUP × TOK where GROUP = kv_group_num, TOK = tokens per block.
- Want rows ≈ 64-128.

For the benchmark: group=4.
- Lq_new=16: TOK=16 → rows 64, m_blocks=1. Programs = 8 kv heads × splits. Want ~96-192 programs → splits=12 or 24. Each split: 32768/12=2731 keys. Traffic = 134MB total (each key read once per group, once). → 169µs ideal. 
- Lq_new=64: TOK=16 → rows 64, m_blocks=4 → 4× redundancy = 537MB → 676µs. Or TOK=64 → rows 256, m_blocks=1. Hmm.

Hmm, alternatively for 64 tokens: TOK=64, rows=256. acc 256×128... 

What if we split the D dimension? acc [rows, 128] is required for output. But we could split V's D across programs? No, each output element needs sum over all keys — but we could have a program compute only half of D for V... that's "split-D" which requires re-reading K (the QK part) — no good.

OK, what about reducing register pressure by using BLOCK_N larger and... no, acc dominates.

Let me estimate register needs for rows=256, D=128, bf16 inputs, 8 warps (256 lanes on RDNA3 wave32):
- acc fp32: 256*128/256 lanes = 128 VGPRs
- q bf16: 256*128/2 = 16384 dwords /256 = 64 VGPRs (but could be reloaded... Triton keeps it)
- qk fp32 [256, BLOCK_N=64]: 16384/256 = 64
- p bf16: 32
Total > 288 → spills (max 256 per lane on RDNA3? arch VGPR limit is 256 for a single wavefront when using all... on gfx10+, 512 VGPRs total but a single wavefront can use up to 256? Actually the limit is 256 architectural VGPRs per wavefront... I think max is 256 for gfx10/11.)

So rows=256 impossible. rows=128: acc 64, q 32, qk(64) 32, p 16 → ~144 + addressing. Maybe feasible with 8 warps. TOK=32, m_blocks=8 for 256 tokens → traffic 8×134MB=1.07GB → 1.35ms → 3.05x. For 64 tokens: m_blocks=2 → 268MB → 338µs → 9.2x. For 16 tokens: TOK=16 rows=64, m_blocks=1 → 134MB → 169µs → 18x.

But we need the 4 heads' Q loaded... fine.

Hmm, but wait: is there an even better approach for the 256 case? What if we don't group heads but instead rely on L2 by ordering the grid so that the 4 heads of a group run concurrently and lockstep, AND use enough splits that each program's segment is small enough to fit in L2? The issue is 96 programs each streaming; the aggregate unique footprint per unit time. If 4 heads of a group are in lockstep, they read the same 4KB chunk at the same time → L2 hit. The problem is they're not synchronized. Grouping is deterministic. Let's go with grouping.

Now, complexity: I need to write a new kernel with grouped heads, plus keep the fallback. Also must handle general shapes: kv_group_num may be 1, various head counts, batch sizes. Rule 4 says other shapes must be correct, but shapes we don't care about can fall back to the original kernel (1.00x).

Plan: 
- New kernel `_fwd_grouped_split_kernel` used when batch_size == 1 and kv_group_num > 1 and prefix long. Actually also must be correct in general (any Lq, Lv, etc.), so write it generally and gate on conditions.

Let me write it carefully.

```python
@triton.jit
def _gsplit_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    o_partial, m_partial, l_partial,
    total_q, head_num, kv_group_num_rt?,   # careful: name clash
    SPLIT_COUNT: tl.constexpr,
    Lq, Lv, BLOCK_DMODEL, BLOCK_DV,
    GROUP: tl.constexpr,      # kv_group_num
    BLOCK_T: tl.constexpr,    # tokens per block
    BLOCK_N: tl.constexpr,
):
```

Row index r in [0, GROUP*BLOCK_T). head_local = r // BLOCK_T; tok = r % BLOCK_T.
Global head = kv_head * GROUP + head_local.
Token index = block_start + tok.

Q address: (q_start + tok)*stride_qbs + (kv_head*GROUP + head_local)*stride_qh + d.
As a tensor: rows = tl.arange(0, GROUP*BLOCK_T); tok = rows % BLOCK_T (use & if power of 2, but BLOCK_T is pow2 so % works); hl = rows // BLOCK_T.
q_offs = (q_start + tok[:,None])*stride_qbs + (kv_head*GROUP+hl[:,None])*stride_qh + offs_d[None,:]

Causal mask: query token index q_t = block_start + tok; key index k_t. Need k_t <= q_t.

Prefix part: no causal. Causal part: keys in [0, min(block_start+BLOCK_T, Lq_new)).

Now, we need rows = GROUP*BLOCK_T which must be ≥ 16 for tl.dot (MFMA min M is 16). If GROUP=1, need BLOCK_T≥16. If GROUP=4, BLOCK_T=16 gives 64. Fine. If GROUP=8 and BLOCK_T=16 → 128 rows.

Hmm, general shapes: this could produce weird row counts. Let's just require: batch==1, kv_group_num in {2,4,8} maybe, Lq_new <= some bound, prefix >= 2048, and Lv == Lq == 128 (power of 2). Otherwise fallback. Actually the fallback `_fwd_kernel` handles everything else. Good — keep risk low.

Actually, wait. Let me reconsider whether grouping is worth the complexity vs. simpler wins. Let me reconsider the numbers:

Current: 16 tokens 649µs. Theoretical min 169µs. Grouping gives potentially 3.8x on that cell → 18x total. That's huge. Definitely worth it.

But careful: with grouping we have only 8 × split programs. For 96 CUs we need split_count ~12-24. Partial buffers: [split, total_q, head_num, Lv] fp32 = 12*16*32*128*4 = 3.1MB. Fine. Combine kernel reads it.

Also, the combine kernel: total_q=16, head 32, split 12 → grid (1, 32) programs each handling 12 splits × 128 dims. Fine, cheap.

Hmm, but wait: is there a concern that with only 8 kv heads and each program reading a contiguous-ish random gather... The gather via kv_indices is random over 32768 slots; each key read = 128*2=256B for K and 256B for V. Random 256B reads at 794 GB/s... 256B = 2 sectors of 128B, or in RDNA3 cache line 128B. Should be OK-ish for bandwidth (need enough parallelism).

Actually hmm — one concern: for the 16-token case, the total data is 134MB and we want 169µs. With 96-192 programs each streaming 2731 keys, that's fine.

Now for the 256-token case with grouping: rows must be ≤128ish. GROUP=4, BLOCK_T=32 → rows=128, m_blocks = 8 for 256 tokens. Programs = 8 × 8 = 64 (×splits). Traffic = 8 m_blocks... no wait, traffic = (num programs) × (prefix bytes) = 64 × 16.8MB/splits... Let me recompute: total = m_blocks × kv_heads × prefix_bytes_per_head = 8 × 8 × 16.8MB = 1.07GB → 1.35ms at peak. Original 4.12ms → 3x. Plus splits for occupancy.

But register pressure at rows=128 is risky. Alternatively BLOCK_T=16, rows=64, m_blocks=16 → 2.15GB → 2.7ms → 1.5x. Safer. Hmm, 1.5 vs 3.0. 

Compromise: choose BLOCK_T based on Lq_new: BLOCK_T = 16 if Lq_new<=... hmm. Let's do: rows_target = 64 for safety; but allow rows=128 when Lq_new large? Let's first get something working and measured, then tune. Given 10 rounds but we're at round 8 now (this is the response to round 7). Actually "最多 10 轮" and this is the file at round 7's result, so we have rounds 8, 9, 10. Three more attempts. Risky to do a huge rewrite.

Hmm. Let me think about risk. A big new kernel might have bugs. But I can reason carefully.

Actually, maybe a safer intermediate step: keep the existing kernel structure but add grouping as a *compile-time* variant of the existing `_fwd_kernel`? That's complex too.

Alternative simpler huge win: **increase BLOCK_N** to reduce loop iterations and improve memory pipelining? With num_stages=1 there's no prefetch. Setting num_stages=2 would double shared memory (K tile 16KB ×2). Shared mem limit 65536. Currently 16384 used. Hmm, for BLOCK_M=64,D=128: q is 16KB in shared? The reported shared mem 16384 bytes. With num_stages=2 it'd be maybe 32KB+. That could help hide latency. But round 3 tried num_stages=2 and failed correctness (compile error, unrelated). 

Hmm, what limits us? For the 16-token case: 96 programs, 4 warps each = 384 warps. Per program: 171 iterations, each loading 32KB (K 16KB + V 16KB) sequentially with no overlap → each iteration ~ latency-bound. If DRAM latency ~ 700ns and no overlap: 171 × 0.7µs = 120µs per program, and 96 programs run concurrently (1 per CU) → 120µs total if latency-bound... but we measure 649. With 4x traffic = 537MB at 794 = 676µs. So we're exactly at bandwidth with 4x redundancy. So bandwidth with redundancy is the binding constraint. Removing redundancy is THE fix. 

Unless L2 reuse works. 4 heads of a group, adjacent, lockstep... they'd read the same address at nearly the same time. Why no reuse? Because within a program, 4 warps issue loads for the whole 16KB K tile at once; the program then computes. Different programs progress at different rates but each iteration is ~ (32KB / (794GB/s / 96 programs)) = 32KB/8.3GB/s = 3.9µs. Variation between programs could be large. Also L2 is 6MB (or 4MB); 96 programs × 32KB in flight = 3MB. Reuse window might just work if perfectly synced... apparently not.

Hmm, actually maybe the issue: the grid order. Triton/ROCm: grid (x=m_blocks=1, y=head=32, z=split=3). Workgroups dispatched... in ROCm the dispatch order for 3D grids is typically x fastest? or z fastest? If z is fastest, then (head=0,split=0),(head=0,split=1),(head=0,split=2),(head=1,split=0)... that's still heads 0-3 adjacent-ish. Either way heads 0..3 of a group are adjacent. Unless only ~96 run at once and dispatch is fine.

Whatever — explicit grouping is deterministic and 4x.

Let me now also reconsider: could we instead just make each program handle 4 q heads with BLOCK_T=16 tokens → rows=64 — same rows as now (BLOCK_M=64 for the 64-token case), but 4x less traffic. For the 16-token case, rows=64 instead of 16 → 4x more compute but we're bandwidth bound so free. Compute: 4x more work but at 16 tokens the QK flops were tiny anyway. Total flops unchanged actually! (We compute the same total number of (query, key) pairs.) The only waste: with BLOCK_T=16 and 4 heads, for the 16-token case there's no waste. For 64-token case: m_blocks=4, causal within → fine.

So: rows = GROUP × BLOCK_T. For the benchmark group=4:
- Lq_new=16: BLOCK_T=16 → rows 64, 1 m-block. traffic 134MB. 
- Lq_new=64: BLOCK_T=16 → rows 64, 4 m-blocks → 537MB. Or BLOCK_T=64 → rows 256 (too big). Or BLOCK_T=32 → rows 128, 2 m-blocks → 268MB → 338µs → 9.2x.
- Lq_new=256: BLOCK_T=32 → rows 128, 8 m-blocks → 1.07GB → 1.35ms → 3.05x.

With rows=128, 8 warps: acc = 128*128 fp32 = 16384 elems / 256 lanes = 64 VGPR. q bf16 128*128/2/256 = 32. qk [128, 64] fp32 = 8192/256=32. p bf16 16. k tile [128,64]... loaded via shared or registers? In Triton, tl.dot operands go through shared memory typically (or registers for the "dot operand" layout). Total maybe 180-220 VGPR. Might spill a bit but OK-ish. Risky.

Let's be moderate: make rows a tunable chosen as: rows = GROUP * BLOCK_T where BLOCK_T chosen so rows ≤ 128 if Lq_new ≥ 128 else 64. Hmm.

Actually, let me simplify: choose BLOCK_T = max(16, min(next_pow2(Lq_new), 64 // GROUP... )) hmm.

Let me define: ROWS_MAX = 128 when GROUP ≤ 8 ... I'll parametrize and pick:
- BLOCK_T such that GROUP*BLOCK_T ≤ 128, BLOCK_T = clamp(next_pow2(Lq_new), 16, 128//GROUP).
For group=4: BLOCK_T = clamp(next_pow2(Lq), 16, 32).
- Lq=16 → 16 → rows 64. m_blocks=1.
- Lq=64 → 32 → rows 128, m_blocks=2 → 268MB.
- Lq=256 → 32 → rows 128, m_blocks=8 → 1.07GB.

Good. And splits chosen to fill 96 CUs: num_progs = kv_heads * m_blocks = 8*m_blocks.
- Lq=16: 8 progs → split = 12 → 96. 
- Lq=64: 16 progs → split=6 → 96. 
- Lq=256: 64 progs → split=2 → 128? cdiv(64*s,96)/s: s=1→1, s=2→ cdiv(128,96)=2/2=1 → not < 0.98. Hmm cost equal. s=3: cdiv(192,96)=2/3=0.67 <0.98 → s=3 → 192 progs. Hmm, but 192 = 2 waves. Whatever, more parallelism per split is fine? Actually more splits = more partial writes. With 64 programs and 8 warps each = 512 warps; occupancy per CU maybe 1-2 workgroups. 64 programs on 96 CUs = 67% utilization → split=2 gives 128 → 1.33 waves. Hmm.

Actually the real occupancy question: how many workgroups run concurrently per CU? With 8 warps and ~200 VGPRs: VGPR budget per CU = 512 per SIMD × 4 SIMDs = 2048. 8 warps × 200 = 1600 → 1 workgroup per CU. So 96 workgroups = 1 full wave. To get 2 waves worth we'd need... no, we want exactly ≥96 with even distribution, and ideally each CU gets 1. With 192 programs → 2 sequential per CU, that's fine (better load balance). Actually since each split is 1/s of the work, having 96*s programs means each does 1/s of the total; total work same. Perfect balance at 96 programs if each CU takes exactly 1. With 128 programs: 96 + 32 → the 32 extra run after → 2x time for those CUs... no: 128 programs on 96 CUs: 32 CUs get 2, 64 get 1 → makespan = 2 units vs ideal 1.33. So 96 or 192 (multiples of 96) is best. Hmm, but with 2 workgroups per CU concurrently (if registers allow), 128 could be fine.

Given the 16-token case with 96 programs at 4 warps worked (649µs ≈ bandwidth bound), 96 programs is enough to saturate BW? It got 827 GB/s effective (537MB/649µs) — that's above the stated 794, so my traffic estimate is off, or the peak is higher for reads. Anyway 96 programs × 4 warps saturated it. With 8 warps and 1 workgroup/CU, 96 programs should also saturate.

So target: num_progs = kv_heads × m_blocks × split ≈ 96 (or 192).
- Lq=16: 8 × 1 = 8 → split 12 → 96. 
- Lq=64: 8 × 2 = 16 → split 6 → 96. 
- Lq=256: 8 × 8 = 64 → split... 96/64 not integer. split=2 → 128. Hmm. Or use BLOCK_T=16 → rows 64, m_blocks=16 → 128 progs, split... 

Alternatively for 256: choose m_blocks to make kv_heads*m_blocks close to 96: 12 m-blocks → 96 programs. m_blocks=12 with BLOCK_T=32 covers 384 tokens ≥ 256, so m_blocks = cdiv(256,32) = 8 fixed. Can't choose freely; but we can pick BLOCK_T: BLOCK_T=32→8 blocks(64 progs); the last block partially empty. Fine, use split=2 (128 progs) or split=3 (192). Let's compute cost: with 64 progs: waves = cdiv(64,96)=1 → cost 1 per unit... each program does full prefix/1. Makespan = 1 wave of full-prefix work = 16.8MB per program × 64 programs / 794GB/s = 1.07GB/794 = 1.35ms. With split=2: 128 progs, 32 in second wave → makespan 2 × (8.4MB) → 1.68GB/794 = 2.1ms?? No: with 128 programs, total traffic is the same 1.07GB. If 96 run first then 32, makespan = 2 × time(1 program of half work) = 2 × (8.4MB/8.3GBps per CU...) hmm. Per-program time = bytes/BW_share. If BW is shared evenly among active programs: 96 active → each gets 8.3 GB/s. Program of 8.4MB takes 1.0ms. Two waves = 2.0ms. Worse than 1 wave of 16.8MB = 2.0ms. Same! Because bandwidth-bound: total traffic / BW. Right — when bandwidth-bound, the makespan is just total traffic / BW, as long as there's enough parallelism to saturate. So splitting doesn't hurt as long as ≥~96 programs for saturation, and the extra partial-write traffic is small.

So for 256: total traffic 1.07GB → 1.35ms regardless of splits. Need enough programs to saturate: 64 programs × 8 warps = 512 warps. Is that enough to saturate 794 GB/s? Each warp needs many outstanding loads. With num_stages=1, each iteration issues loads then waits. Hmm, more programs = better. Let's use split to get ≥96 or so, but partial traffic: o_partial = split × 256 × 32 × 128 × 4B = split × 4.2MB. With split=2: 8.4MB extra write + 8.4MB read = 17MB, negligible vs 1.07GB. Fine.

OK so the plan is solid. Now: how many rounds do I have? Rounds 8, 9, 10. Let me write this carefully in one go, with a safe fallback.

Actually, wait. Let me reconsider a much simpler alternative that gets the same 4x: **keep BLOCK_M as the token block but process all GROUP q-heads by looping over heads inside the kernel**, reusing the loaded K/V tiles! I.e., for each key block, load K and V once, then do GROUP separate dots against GROUP different Q tiles. But that needs GROUP accumulators (acc[GROUP][BLOCK_M, DV]) — same register cost as rows=GROUP*BLOCK_M. No savings. Unless BLOCK_M=16 and GROUP=4 → 4 accs of [16,128] = same as [64,128]. Yeah identical. So just use rows=GROUP*BLOCK_M=64, which is the same as what I said. And a single tl.dot on [64,128]×[128,64] is more efficient than 4 dots of [16,128].

So the "stacked rows" formulation is right and the register cost is what it is (rows=64 is the current config's cost, which already works with 131 spills... hmm, spills are bad).

Wait, currently for the 16-token case block_m_split = max(16, min(64, next_pow2(16))) = 16, num_warps=4 (since block_m_split<64). rows=16, and it spills 131 VGPRs?! That seems odd for a [16,128] acc with 4 warps (128 lanes → 16 regs). Unless the compiler is doing something dumb. Hmm, 131 spills with rows=16... Maybe the reported spill is for the 64-token case. Round 7 reported per case: 16-token: 131 spills; 64-token: 153; 256: 153. All with 16384 bytes shared. Hmm, shared 16384 for BLOCK_M=16, D=128: q tile 16*128*2 = 4096 bytes... plus K/V tiles. Whatever.

Spills suggest the compiler is generating bad code. Maybe because of the transposed K load pattern, or int64 indexing.

Hmm, int64! `offs_kv_loc.to(tl.int64)` then multiplied by stride → int64 arithmetic everywhere → 2x registers for addresses. For 32768 tokens × 8 heads × 128 dim = 33.5M elements, fits in int32 easily. The int64 was added for safety (rule about overflow). We could conditionally use int32 when the buffer is small enough: if k_buffer.numel() < 2^31 then int32. That could halve address register pressure! Good idea, low risk.

Actually stride_buf_kbs = 8*128 = 1024; slot up to 33.5M... offset = slot*1024 up to 3.4e10 > 2^31. So for the benchmark (32768 tokens), int32 would overflow if slots go up to 32768 → 32768*1024 = 33.5M < 2^31 = 2.1e9. OK fine, fits. So condition: k_buffer.numel() (= slots*heads*dim) < 2^31 → use int32. That's a safe constexpr switch. Might reduce spills significantly.

Let me include that: add a constexpr `IDX64` and pass `k_buffer.numel() >= 2**31`.

Hmm, but careful: `offs_kv_loc * stride_buf_kbs` with int32 could overflow during the multiply even if the final is fine — no, if numel < 2^31 and slot < numel, then slot*stride ≤ numel roughly. Fine.

OK. Now let me decide the concrete plan for this round:

**Change 1**: Add grouped-head split kernel (the big win).
**Change 2**: int32 indexing when safe (helps spills).

Maybe do both at once? Risky but rounds are limited. Actually, let me do both — they're independent and I can reason about correctness.

Hmm, but if something fails, I lose a round. Rounds 8,9,10 available. Let me do the grouped kernel this round (round 8) plus the int32 thing (small, in the same new kernel).

Let me now write the kernel.

```python
@triton.jit
def _fwd_grouped_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    o_partial, m_partial, l_partial,
    total_q, head_num,
    SPLIT_COUNT: tl.constexpr,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    GROUP: tl.constexpr, BLOCK_T: tl.constexpr, BLOCK_N: tl.constexpr,
    IDX64: tl.constexpr,
):
    kv_head = tl.program_id(0)
    split_id = tl.program_id(1)
    cur_block_m = tl.program_id(2)

    cur_seq = 0
    q_start = tl.load(qo_indptr + cur_seq)
    q_len = tl.load(qo_indptr + cur_seq + 1) - q_start
    kv_start = tl.load(kv_indptr + cur_seq)
    prefix_len = tl.load(kv_indptr + cur_seq + 1) - kv_start

    tok0 = cur_block_m * BLOCK_T
    if tok0 >= q_len:
        return
    ...
```

Wait — for batch_size==1 we hardcode cur_seq=0, consistent with existing split kernel. Good.

Rows:
```
    BLOCK_ROWS: tl.constexpr = GROUP * BLOCK_T
    rows = tl.arange(0, BLOCK_ROWS)
    tok = tok0 + rows % BLOCK_T
    hl = rows // BLOCK_T
    heads = kv_head * GROUP + hl
    mask_m = tok < q_len
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv
    q_offs = tok[:, None] * stride_qbs + heads[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(Q_Extend + q_offs, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
```
Note: q dtype = q_extend dtype (bf16). We'll dot with k (bf16). Fine.

Prefix loop:
```
    n_blk_prefix = (prefix_len + BLOCK_N - 1) // BLOCK_N
    blk_per_split = (n_blk_prefix + SPLIT_COUNT - 1) // SPLIT_COUNT
    pre_start = split_id * blk_per_split * BLOCK_N
    pre_end = tl.minimum(prefix_len, pre_start + blk_per_split * BLOCK_N)
    acc = tl.zeros([BLOCK_ROWS, BLOCK_DV], tl.float32)
    deno = tl.zeros([BLOCK_ROWS], tl.float32)
    e_max = tl.zeros([BLOCK_ROWS], tl.float32) - float("inf")
    offs_n = tl.arange(0, BLOCK_N)
    for start_n in range(pre_start, pre_end, BLOCK_N):
        ...
```
Same as before but with `offs_kv_loc` gather and K transposed load.

Note: when pre_start >= prefix_len, the loop doesn't execute, and the program still writes acc=0, m=-inf, l=0. The combine handles m=-inf via w=exp(-inf - m_safe)=0. But careful: in the existing combine, `ms` for masked-out is -inf, and w = exp(ms - m_safe) = 0 → fine. And if all splits are -inf (no keys at all), m_safe=0, deno=0 → deno_safe=1, acc=0 → output 0. The original kernel produces acc/deno_safe where no_kv → deno=0 → 0. Consistent. But can prefix be empty AND causal part empty? causal part always has at least the self key when tok<q_len. So deno>0 for valid rows. For invalid rows (tok>=q_len) we don't store... we do store with mask_m. Fine.

Edge: `exp(ms - m_safe)` where ms=-inf and m_safe=-inf → nan. m_safe is guarded with tl.where(m_run==-inf, 0.0, m_run). Good.

Causal part (assigned to last split):
```
    if split_id == SPLIT_COUNT - 1:
        end = tl.minimum(q_len, tok0 + BLOCK_T)
        for start_c in range(0, end, BLOCK_N):
            ...
            mask_causal = tok[:, None] >= (start_c + offs_n)[None, :]
```
Yes since key index = query index in the extend buffer.

Store partials:
```
    part_off = (split_id * total_q + q_start + tok) * head_num + heads
```
tok is the row's token; heads is the row's head. Store o_partial at [split, q_start+tok, head, dv].
```
    tl.store(o_partial + ((split_id*total_q + q_start + tok)[:, None] * head_num + heads[:, None]) * Lv + offs_dv[None, :], acc, mask=...)
    tl.store(m_partial + part_off, e_max, mask=mask_m)
    tl.store(l_partial + part_off, deno, mask=mask_m)
```
Hmm, `(split_id * total_q + q_start + tok)` — tok is int32 vector; need to make sure no overflow. total_q*split_count small. Fine.

The existing combine kernel works on layout [split, total_q, head_num, Lv] and index (s*total_q + t)*head_num + h. Matches. 

Now: is `heads` guaranteed contiguous within the row block? rows = hl*BLOCK_T + tok, head = kv_head*GROUP + hl. Doesn't matter for correctness of stores since each row stores independently.

Now the launch config:
- GROUP = kv_group_num (must be ≥1; use only when ≥2)
- BLOCK_T: choose so GROUP*BLOCK_T ≤ 128 (or 64). Let's set ROWS = 64 if GROUP*16 <= 64... Let me define:
  BLOCK_T = max(16, min(64, 128 // GROUP)) but at least 16. For GROUP=4: 128//4=32 → BLOCK_T=32, rows=128. Hmm I wanted 64 for small Lq. Let's do:
  
  BLOCK_T = clamp(next_pow2(Lq_new), 16, max(16, 128 // GROUP))
  Then rows = GROUP*BLOCK_T ≤ 128 (when GROUP≤8).
  For Lq=16, GROUP=4: BLOCK_T=16, rows=64. m_blocks=1.
  For Lq=64: BLOCK_T=32, rows=128, m_blocks=2.
  For Lq=256: BLOCK_T=32, rows=128, m_blocks=8.

Hmm, rows=128 register pressure. Alternatively cap at 64: BLOCK_T = clamp(next_pow2(Lq),16, 64//GROUP) → for GROUP=4: 16. m_blocks: 1, 4, 16 → traffic 134MB, 537MB, 2.15GB. 256 case: 2.15GB → 2.7ms → 1.5x. With rows=128: 1.35ms → 3.05x.

I'd like rows=128 for the big case. Let's allow BLOCK_T up to 32 for GROUP=4 (rows 128) — but for Lq=16 use 16 (rows 64). Let's set:

```
rows_cap = 128
max_bt = max(16, rows_cap // GROUP)   # GROUP=4 -> 32; GROUP=8 -> 16; GROUP=1 -> 128?? 
BLOCK_T = min(triton.next_power_of_2(Lq_new), max_bt)
BLOCK_T

Considering the limited time by the user, I have to give the solution based on the thinking directly now.