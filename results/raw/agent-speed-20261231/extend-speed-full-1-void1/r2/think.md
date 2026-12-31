Let me think carefully about this task.

The kernel is an extend attention with prefix KV cache. Current config: BLOCK_M=64, BLOCK_N=64, num_warps=4, num_stages=1. Grid: (batch_size=1, head_num=32, cdiv(max_len_extend, 64)). For 16 new tokens: 1 M-block × 32 heads = 32 workgroups. Each workgroup scans 32768 prefix KV tokens in chunks of 64 → 512 iterations. Very few workgroups relative to 96 CUs, and long serial loop. The benchmark shapes: 1 request, 32 query heads, 8 KV heads, head dim 128, prefix 32768, new tokens 16/64/256.

Key optimization: flash-decoding — split prefix KV into chunks, parallelize across (M block, head, KV split), then combine partial results. But the combination needs either a second kernel or atomics. Writing a second kernel is allowed (@triton.jit, no autotune/heuristics; launch params given directly).

Alternative simpler big win: the current grid for 16 tokens: (1, 32, 1) = 32 workgroups. For 64: 64 workgroups. For 256: 4 M-blocks × 32 = 128 workgroups. The prefix loop is serial 512 iterations of 64×128 dot products. Memory-bound reading 32768 × 128 × 2 bytes × 2 (K and V) × 8 KV heads = ... wait, KV cache is per kv head (8 heads), but each query head reads its kv head. kv_group_num = 4, so 4 query heads share a KV head. Each (head, m-block) workgroup reads full K/V for its kv head: 32768×128×2B×2 = 16.8 MB per kv head. With 32 heads → 32 × 16.8MB = 537 MB reads (K and V) total, since each of 4 heads in group reads same data. At 794 GB/s → 0.68 ms lower bound. Plus Q/K_extend/O small.

Actually the fundamental traffic: each query head must read its KV head's full prefix (unless heads sharing KV cooperate). With GQA group 4, ideally 4 heads share loads via L2. L2 on W7900 is 8MB (actually 6MB? RDNA3... not critical). The 537MB reads at 794 GB/s = 676µs. Hmm but that's total; can't reduce unless we change parallelization so heads in the same group share. That's complex.

But wait — current kernel probably is far from bandwidth-bound because only 32-128 workgroups and long serial loops with latency. Speedup potential: increase parallelism via KV splitting (flash decoding). Split prefix into S chunks, each handled by a workgroup; partial results (acc, deno, e_max) written to scratch; second kernel combines across chunks for each (m, head).

Grid: for 16 tokens: 1 M × 32 heads × S splits. With S=32: 1024 workgroups. Each handles 1024 prefix tokens (16 iterations of BLOCK_N=64). Better occupancy.

Memory: scratch buffers: for each (m_total, head) we have S partial results each BLOCK_DV fp32 + deno + m. m_total ≤ max_len_extend (total new tokens across batch). Size: total_new_tokens × heads × S × (128+2) fp32. For 256 tokens × 32 heads × S=... but S chosen per shape. Allocate with torch.empty — allowed.

Second kernel: for each (token, head), read S partials and combine. That's a small kernel.

But also the causal part (new tokens attending to earlier new tokens) — each workgroup currently does prefix stage + causal stage. With split, the causal part should be done in exactly one split (e.g., the last one) or in the combine? Simplest: partial kernel handles prefix chunk only; a separate handling of the triangular new-token part... Hmm, that complicates. Alternative: each split handles a chunk of prefix; the causal triangle is added to the last split's partial (the split containing the "tail"). Then combine kernel merges S partials per row.

Alternatively, keep a single kernel but increase BLOCK_N and num_warps, and use larger BLOCK_M? For 16 tokens, M=16 only — BLOCK_M=64 wastes. But the prefix dominates: 32768 vs 16. The M dimension barely matters; the issue is 32 heads × few m-blocks = few workgroups. So KV splitting is THE fix.

Actually wait — can we avoid a second kernel by having each split write partials and combine with a second kernel? Two kernels is fine.

Simpler design: 

Kernel A (partial): grid (num_m_tiles, head, num_splits). Each program:
- compute its m tile rows.
- Determine prefix chunk range: chunk size = cdiv(cur_seq_len_prefix, S) rounded to BLOCK_N multiple. Process BLOCK_N iterations in that range.
- Also handle causal part if this split is the last one? Better: handle causal triangle inside kernel A only for split s == S-1, adding into the partial accumulators. Since causal part is small (≤256 tokens), fine.

Actually careful: causal part needs to be combined with prefix partials via the online softmax max. We can fold causal into one partial's running (e_max, deno, acc), then combine handles it uniformly.

- Write partial: acc [BLOCK_M, BLOCK_DV] fp32, m [BLOCK_M], deno [BLOCK_M] to scratch: shape [S, total_new_tokens, heads, DV]? Index: partial layout (split, token, head, dv). Also m and deno.

Kernel B (combine): grid (total_new_tokens? or m tiles × heads). Each program handles one row-block × head: loop over S, read m_s, deno_s, acc_s; compute global max M = max m_s; rescale: w_s = exp(m_s - M); deno = Σ deno_s w_s; acc = Σ acc_s w_s; output acc/deno. Also handle deno==0 → no_kv case (shouldn't happen since prefix 32768; but handle: if all m_s == -inf... prefix could be empty). Output store same transposed layout as original? Original stores O with .T indexing — interesting: offs_o uses stride_obs * row + stride_oh * head + offs_dv, then stores transposed. Actually they store `(acc/deno).T` at `O_Extend + offs_o.T` with mask transposed — this is equivalent to normal store; just a Triton codegen quirk maybe for coalescing. I can just do a normal store in kernel B.

Wait, why did they store transposed? `tl.store(O_Extend + offs_o.T, (acc / deno_safe[:, None]).T, mask=...)` — offs_o has shape [BLOCK_M, BLOCK_DV]; .T gives [DV, M]. Storing value [DV, M] at addresses [DV, M] — same as storing acc at offs_o. It's identity. Just weird. Keep simple.

Edge cases: history can be empty (prefix len 0). Then causal stage only. Splitting: S should adapt; if prefix is 0, use S=1 and partial handles causal. General correctness for other shapes: batch, heads, dims vary. If shapes get weird (e.g., D not power of 2, head dim > 256?), fall back to original kernel. Keep original kernel intact and add new path with a condition.

Requirement 4: other shapes must be correct; ones we don't care about can fall back to original kernel (1.00x). So gate the new path: e.g., batch_size == 1? Not necessarily — could support general batch but simplest to gate: use flash-decoding path when DMODEL ≤ 128 and DV ≤ 128, kv_group_num divides, dtype bf16/fp16? Actually gate on benchmark-like shapes: head_num etc. arbitrary. Let's make the new kernel general for Lq=Lv=D power-of-two up to 256, but gate to keep risk low: gate `Lq == Lv and Lq in (64,128,256)`? Hmm BLOCK_DMODEL = next_power_of_2(Lq). If Lq not power of 2, mask_d handles. Could still work. Keep original fallback for safety on odd shapes.

Number of splits S: choose to give enough workgroups. Total workgroups in kernel A = num_m_tiles × head_num × S. Want ≥ ~2×96? With 48 WGP / 96 CU, want maybe ≥ 192-384 workgroups, but also each split shouldn't be too small (overhead of partial write + combine). 

Benchmark: 16 tokens: m_tiles=1, heads=32 → base 32. S=16 → 512 workgroups, each scans 2048 prefix tokens = 32 BLOCK_N iterations. Partial writes: 16 splits × 32 heads × 16 rows × 128 × 4B = 16×32×16×128×4 = 4.2MB write + read back. Negligible vs 537MB.

64 tokens: 1 m-tile, 32 heads → S=16 → 512. 256 tokens: 4 m-tiles ×32 =128 base → S=8 → 1024, each 4096 tokens.

Choose S = clamp(cdiv(2*96*? ...)). Simple heuristic: S = max(1, min(32, cdiv(192, num_m_tiles*head_num)))? For 16: cdiv(192,32)=6 → S=6 → 192 workgroups. Hmm maybe target ~4 waves? Let's think: each workgroup with num_warps=4 (96 CUs, each CU can run multiple). Occupancy: RDNA3 CU supports many wavefronts. To saturate bandwidth we want enough concurrent loads. The prefix loop is a stream of dependent... actually loads of K chunk can prefetch (num_stages=2 or 3 with BLOCK_N=64: K tile 64×128 bf16 = 16KB; V same; with num_stages=2 → 64KB — over 64KB shared? SMEM limit 65536. K+V per stage = 32KB, 2 stages = 64KB fits barely; but Triton on AMD may use different pipelining (buffer load → registers). Hmm, on RDNA3 Triton uses shared memory for dot operands. 64×128 bf16 = 16384 B each; q 64×128 = 16KB held too. 2 stages K+V = 64KB + q 16KB = 80KB > 64KB. So num_stages=1 might be forced; Triton would reduce stages automatically? It errors or silently? Usually it errors "out of shared memory" or reduces. Current uses num_stages=1 and BLOCK_M=64: q(16KB)+K(16KB)+V(16KB)=48KB plus p maybe. OK.

Maybe better: BLOCK_N=128 with num_warps=4? K tile 128×128 bf16 = 32KB; q 16KB; V 32KB → 80KB. Too much. BLOCK_N=64 stays.

Alternatively increase BLOCK_M for the 256 case? Not the bottleneck.

The real win: parallelism. Let me estimate current time: reads 537MB → 676µs minimum. But with 32 workgroups (16-token case), each CU... 32 workgroups over 96 CUs: only 32 CUs busy → bandwidth limited to ~1/3 of peak? Not exactly—each workgroup with 4 warps issuing loads; memory system can still be saturated by fewer CUs if enough outstanding requests, but likely not. So split → near-bandwidth ~ maybe 2-3× speedup on 16-token case. For 256 tokens (128 workgroups) less gain but still (occupancy 1.33 waves → tail effects; split S=2-4 helps).

Also note: each of the 4 heads in a KV group reads the same K/V. L2 (8MB?) chunk 32768×128×2 = 8MB per tensor per head... K chunk for one kv head = 8MB, V same. Concurrent workgroups reading same KV head: with splitting, splits of different heads interleave. L2 hit could cut traffic up to 4×! The total unique KV data = 8 heads × 16MB = 128MB. If L2 captures group reuse, traffic drops toward 134MB → 169µs. Ordering grid so that the 4 heads of a group run concurrently helps. Grid axis ordering: program_id(0)=m tile, (1)=head, (2)=split. Workgroups launched in order axis0 fastest. Heads of same group are consecutive head indices; with 32 heads × S splits... For L2 reuse, want same kv head's 4 query heads' reads close in time. If grid = (m_tiles, heads, splits), launch order: all m tiles for head0, head1... Actually CUDA/Triton grid launch: x fastest. Order: (m=0,h=0,s=0),(m=1,h=0,s=0)... then h=1. So heads sequential — heads 0-3 (group 0) run around the same time if their total workgroups (4 × m_tiles × S) is small relative to concurrent capacity. For 16 tokens: 4×1×16=256 workgroups per group... concurrent workgroups maybe ~96-192. Hmm.

Alternatively make splits the fastest axis so that all splits of same head run together? We want the 4 heads of a group concurrent AND splits of a head spread across time so L2 can hold... each head's full K = 8MB, ×4 heads = 32MB if same time — exceeds L2 (probably 6-8MB). Can't hold all. Better: let L2 capture... honestly hard to control; just aim for baseline speedup from occupancy.

Alternative approach to reduce traffic: process 2 or 4 query heads per workgroup (share K/V loads in registers/SMEM). GQA group=4: one workgroup loads K,V once, computes 4 heads' Q·K and P·V. That cuts KV traffic 4× (down to unique 128MB + extend) → ~170µs floor. But register pressure: 4 heads × BLOCK_M × 128 fp32 accumulators = for BLOCK_M=16: 4×16×128×4B = 32KB regs... acc 16×128 fp32 per head = 2048 floats ×4 = 8192 regs per workgroup / 256 threads(4 warps... wave64: 4 waves=256 lanes) = 32 regs/thread just for accs. Plus q tiles 4×16×128 bf16. Feasible with BLOCK_M=16, BLOCK_N=64. For the 16-token benchmark exactly fits: M=16, one m-tile per head-group, 8 kv heads × 1 = 8 workgroups?! Too few — then split KV: 8 × S. With S=24 → 192 workgroups, each handles ~1365 tokens. 

Hmm, this "grouped head" kernel is more complex but much better bandwidth. Combine with splitting for parallelism. But correctness with varying kv_group_num: gate to kv_group_num in (2,4,8)? Benchmark has 4.

Let me think about what's simplest and robust: flash-decoding split with normal per-head workgroups. Expected: 16-token: from ~? Let me estimate current 16-token time. Hard without measuring; trust that split gives big win.

Given constraints (10 rounds, formatting issues last time), I should deliver a complete, correct diff in one response, reasonably compact. Let me design concretely.

Design v2:

Path A (new, flash-decoding) used when: batch_size small? Let's just gate on: dtype in (bf16, fp16), Lq == Lv, Lq ≤ 256, Lv ≤ 256, and (some condition to ensure benefit) — actually correctness must hold for "别的形状也要算对" — other shapes must be correct too, but we may fall back to original for shapes we don't optimize ("不想管的形状可以交给原来的内核"). So gate: use fast path only for the benchmark-ish regime: e.g., `batch_size == 1`? That'd be lame but safe. Better: support general batch via qo_indptr — kernel A already handles per-seq lengths via the compact/regular grid logic. I can support general batch with the regular grid (batch, heads, m_tiles, splits). The compact-tile thing only matters for uneven batches; fallback: if batch_size > 1 and uneven → use original kernel? Simpler: fast path requires batch_size == 1? The benchmark is batch 1. Other shapes "算对" — fallback to original counts as correct. Let me gate: `batch_size == 1 and Lq == Lv and Lq in {64,128,256}...` Hmm but "头数、头维、请求数、每个请求的历史和新 token 长度都会变" — they test other shapes in correctness (90 cases). Those not optimized → fallback 1.00x fine. But maybe some correctness cases are batch 1 with 32 heads etc. The fast path must be correct for whatever shapes it's enabled on. Keep gate tight: Lq == Lv, Lq ∈ {128} maybe also 64/256; dtype bf16/fp16; k_scale/v_scale == 1.0? Original applies k_scale, v_scale multiplies. Support them as before — fine, just carry through. kv_group_num any (heads % kv_heads == 0).

Gate: `batch_size == 1 and q_extend.dtype in (torch.bfloat16, torch.float16) and Lq == Lv and Lq <= 256 and triton.next_power_of_2(Lq) == Lq`? Hmm, non-pow2 Lq: mask handles but keep simple: require pow2. Also Lv ≤ 256. Also head_num ≤ some bound? Any fine.

Wait — should I also handle batch > 1? The m_tiles per batch and split search over qo_indptr... The compact grid machinery exists. To limit risk: fast path for batch_size == 1 only. Fallback original otherwise. Benchmark is batch 1 → wins where measured. Rule says other shapes must be correct — original kernel handles them. OK.

Kernel A:

```
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    strides...,
    Lq: constexpr, Lv: constexpr,
    BLOCK_DMODEL: constexpr, BLOCK_DV: constexpr,
    BLOCK_M: constexpr, BLOCK_N: constexpr,
    NUM_SPLITS: constexpr?  # runtime better
    ...
)
```

NUM_SPLITS: pass as runtime int; chunk sizing computed at runtime: `prefix_len = cur_seq_len_prefix; split_size = tl.cdiv(prefix_len, NUM_SPLITS)` rounded up to multiple of BLOCK_N: `split_size = ((prefix_len + NUM_SPLITS - 1)//NUM_SPLITS + BLOCK_N - 1)//BLOCK_N*BLOCK_N`. Then start = split_id*split_size, end = min(prefix_len, start+split_size). If start ≥ prefix_len → partial is empty (deno=0, m=-inf) — still must write partials (deno=0 handled in combine) or skip writing and have combine know? Combine reads all splits; unwritten scratch = garbage → must write. So empty splits write m=-inf, deno=0, acc=0. Alternatively combine only reads splits < cdiv... simpler: always write.

Causal part: assign to the LAST split (split_id == NUM_SPLITS-1)? If prefix empty, NUM_SPLITS computed... For correctness with prefix=0: all splits empty except we need causal handled once. Let last split handle causal always: after prefix loop, if split_id == NUM_SPLITS - 1: run causal loop over new tokens [0, cur_block_m_end) with the triangle mask, updating e_max/deno/acc (k_scale not applied for extend? Original: stage1 uses sm_scale*k_scale for prefix, stage2 uses sm_scale only, v_scale only stage1. Mirror that.)

Then write partials:
- partial_m: [NUM_SPLITS, num_new_tokens_total, head_num] fp32? Layout: to combine per (token, head), want coalesced. Kernel B: one program per (token, head) row? 256 tokens × 32 heads = 8192 programs, each loops S≤32 reading 128 floats + 2. Fine. Layout partial_acc: [S, tokens, heads, DV] contiguous; kernel B reads acc[s, t, h, :] — stride between s = tokens*heads*DV. Coalesced within row.

Scratch allocation: tokens_total = q_extend.shape[0]; heads; S. Size = S × tokens × heads × (DV+2) × 4 bytes. For 256×32×(128+2)... S=8: 8×256×32×130×4 = 34MB. Fine.

Combine kernel B:

```
@triton.jit
def _combine_kernel(
    O_Extend, partial_m, partial_deno, partial_acc,
    stride_obs, stride_oh,
    NUM_SPLITS: constexpr? runtime,
    Lv, BLOCK_DV, BLOCK_T? 
)
```
Grid: (tokens, heads)? Or (cdiv(tokens, BLOCK_T), heads) with BLOCK_T rows per program. Each program: row t, head h. Loop s in range(NUM_SPLITS): m_s = load; track max; then second loop rescale & accumulate. Or single loop with online: since only S small, do two-pass: pass1 max; pass2: w=exp(m_s-M); deno += deno_s*w; acc += acc_s*w (acc vector [DV]). Store acc/deno.

Handle deno==0 → output 0? Original: no_kv → deno_safe=1, acc=0 → output 0. If deno==0 then acc==0 and m==-inf; exp(m - M): if all -inf, M=-inf, m_s-M = NaN! Original handled via row_max_fixed -1e20. In split: if prefix empty for all splits but causal exists... causal always present (self). deno==0 only if both prefix and causal empty → impossible since diagonal always attends self (mask_m rows < len). Actually every row attends at least itself. So deno>0 always for valid rows. But masked-out rows (m ≥ len_extend) — we won't launch those (grid m_tiles = cdiv(len, BLOCK_M), and mask store). In kernel A, rows beyond len: q loaded as 0, causal mask excludes them (mask_m), prefix part: final_mask includes mask_m → those rows get -inf everywhere → partial m=-inf, deno=0. Combine: rows stored with mask_m → not stored. But combine computes exp(m_s - M) with M=-inf → NaN, then store masked out. NaN in registers fine, not stored. But "不许有 NaN" — means output no NaN presumably; masked store prevents. To be safe, clamp: M_fixed = where(M==-inf, -1e20?) hmm. Let me just guard: w = exp(m_s - M) where m_s=-inf, M=-inf → nan. Use `tl.where` or compute with safe: M_safe = tl.where(M == float("-inf"), 0.0, M)? Then w = exp(m_s - M_safe): m_s=-inf → 0; M=-inf case gives exp(-inf-0)=0 all → deno=0 → acc/deno → 0/0 NaN but masked out at store... still NaN computed but not stored. Rule "不许有 NaN" — I'd interpret as output memory. Masked store means not written. Original kernel also computes exp of -inf-(-1e20)? It uses row_max_fixed. Eh. To be extra safe, do final `tl.store(..., mask=mask)` and also `val = tl.where(deno==0, 0, acc/deno_safe)`. deno_safe = where(deno==0,1,deno). Mirrors original. NaN avoided except exp intermediate; use m_s - M with M possibly -inf → -inf - -inf = nan. Guard M: if M == -inf → all w should be 0? Then deno=0 → safe. Compute w = tl.exp(m_s - M) where m_s=-inf and M=-inf gives nan... Let me just add `M = tl.maximum(M, -1e20)`? No wait: original uses row_max_fixed=-1e20 when -inf, then n_e_max = max(that, e_max) — so their running max never -inf except initial e_max=-inf: exp(e_max - n_e_max) = exp(-inf - -1e20)=exp(-inf)=0. OK. For combine: M = max over m_s; if all -inf, set M = -1e20? Then w = exp(-inf - (-1e20)) = exp(-inf) = 0. Good: m_s=-inf, M=-1e20 → -inf - (-1e20) = -inf → exp=0. deno=0 → deno_safe=1, acc=0 → 0 stored (masked anyway). 

So combine: M = max_s m_s; M = where(M == -inf, -1e20, M)... actually simpler: M_fixed = tl.maximum(M, -1e20)? If M=-inf → -1e20. If M finite → M. Then w = exp(m_s - M_fixed). m_s=-inf → 0. Good, no NaN.

Kernel A writes m as -inf for empty (e_max initial -inf). Fine.

Now kernel A details:

Grid: (num_m_tiles, head_num, NUM_SPLITS)? For batch 1. program_id(0)=m tile, (1)=head, (2)=split. Wait launch order x-fastest: m tiles fastest → splits of same (m,h) far apart; fine.

Actually maybe grid = (NUM_SPLITS, head, m_tiles) to make splits fastest? Doesn't matter much.

Hmm, one subtlety: with splits, each workgroup re-loads q (small) and writes partial (small). Prefix scan split across S. Total prefix work same, more parallel.

Choose NUM_SPLITS at launch: base = num_m_tiles * head_num (batch 1). Target workgroups ~ maybe 4×96=384? But each split adds partial write cost S×tokens×heads×128×4B. For 16 tokens: S=32 → 32×16×32×128×4 = 8.4MB write + 8.4 read = 16.8MB extra vs 537MB main → 3%. OK. Let's target: S = cdiv(TARGET, base) where TARGET ≈ 384, clamp [1, 64], and also cap by prefix token count: S ≤ cdiv(prefix_len, BLOCK_N) (each split ≥1 BLOCK_N) and maybe S ≤ 64. Also don't split more than needed.

16 tokens: base=32, S = cdiv(384,32)=12 → 384 wg, each 2731 tokens ≈ 43 iters. prefix 32768/12=2731 → split_size rounded to BLOCK_N=64 → 2752. 12 splits → 33024 ≥ 32768, last partial. Good.

64 tokens: base=32 → S=12. 256: base=4×32=128 → S=3 → 384.

Alternatively target 768 for more waves? Tune later. Start TARGET=384.

num_warps=4, num_stages: try 2? SMEM: q tile 16KB (BLOCK_M=64? for 16 tokens BLOCK_M should be ≤ tokens; BLOCK_M = min(64, next_pow2(tokens))? If tokens=16, BLOCK_M=16 → q 4KB. K/V stages: BLOCK_N=64: K 16KB + V 16KB per stage. stages=2 → 64KB + q 4KB + p... p is 16×64 fp32 → registers? Triton converts p to bf16 for dot; p in smem? tl.dot(p, v): p needs to be in registers/smem as operand. Hmm AMD: dot operands via smem. 2 stages K/V = 64KB might exceed with q+p. num_stages=1 = 32KB + q + p ≈ 40KB fits. Keep num_stages=1 first (safe), maybe try 2 later.

BLOCK_M choice: min(64, next_pow2(Lq_total)). For tokens=16 → 16. Does BLOCK_M=16 hurt dot efficiency? tl.dot 16×128 @ 128×64 — fine (wgmma? AMD has mfma; 16 rows ok).

Actually wait, for the prefix part, M=16 tile means qk is 16×64 — small dot, more loop iterations overhead but bandwidth-bound anyway.

Combine kernel B grid: (cdiv(tokens, BLOCK_T), head)? tokens≤256, heads 32 → 8192 rows. One program per row: 8192 programs each tiny. Or BLOCK_T=8 rows: 1024 programs × ... Let me do grid (tokens, head_num) simple, BLOCK over DV only. Each program: loop S (≤64) reading 130 floats ≈ 520B×S... For S=12: reads 12×(128+2)×4 = 6.2KB per row; total = tokens×heads×6.2KB = 16×32×6.2KB=3.2MB. Fine. 8192 tiny programs — launch overhead ok. Better BLOCK_T maybe; keep simple first.

Actually alternative: skip kernel B by making splits write with atomic... no, two kernels cleaner.

Also must handle: o_extend written only by combine kernel. Kernel A doesn't touch o_extend. 

Empty history (prefix=0): splits: S computed as ≥1; kernel A: start=0≥prefix → skip prefix loop; last split does causal. Fine. But NUM_SPLITS>1 wastes; choose S=1 if prefix_len==0? Gate S = max(1, ...) with prefix 0 → cdiv(0, BLOCK_N)=0 → S=1. Good: S = min(S, max(1, cdiv(prefix_len, BLOCK_N))).

Also new tokens length: m_tiles = cdiv(Lq, BLOCK_M). Kernel A early return if m_tile*BLOCK_M ≥ Lq — grid exact so not needed but keep mask.

Now correctness of causal in last split: causal loop uses K_Extend/V_Extend with cur_seq_extend_start_idx offset. Same as original stage 2. The partial m/deno/acc after prefix then continue causal updates — online softmax consistent. 

Edge: NUM_SPLITS runtime — loops `for s in range(NUM_SPLITS)` in combine: runtime bound fine.

Strides: pass through.

Scratch tensors: torch.empty((S, tokens, heads, DV), fp32, device), m and deno: (S, tokens, heads) fp32. Allowed: torch.empty yes.

Wait, can I pass 3 separate tensors or pack? Separate fine.

Kernel A partial store: partial_acc layout [S, tokens, heads, DV]: offsets: split_id * (tokens*heads*DV) + (token_row) * (heads*DV) + head*DV + dv. token_row = cur_seq_extend_start_idx + m_tile*BLOCK_M + offs_m.

Hmm wait: is `tokens` the total across batch; batch 1 → qo_indptr[0]=0, len=Lq. Use actual indices.

Combine kernel B: grid (tokens, head): t = pid0, h = pid1. Read acc[s, t, h, :]. Loop s: m_s scalar load; deno_s scalar; acc_s [BLOCK_DV]. Two loops over S: first max, then combine. S runtime → loops fine.

Store: O[t, h, dv] with mask dv<Lv... and t<tokens always true (grid exact). mask_dv.

Precision: partial acc fp32, combine fp32 — matches original fp32 accumulation. Result should be as good or better.

Now the gate. Conditions for fast path:
- custom_mask None, causal (already enforced).
- batch_size == 1.
- q dtype in (bf16, fp16) — dot needs same dtype k; original casts q.to(k.dtype). Keep cast.
- Lq == Lv and BLOCK_DMODEL == Lq (pow2) and Lq ≤ 256; BLOCK_DV == Lv.
- head_num ≤ 65535? whatever. kv_group_num = head_num // kv_heads must divide — guaranteed by shapes.
- Also maybe require max_len_extend ≥ some threshold? If prefix tiny and tokens tiny, split overhead might slow, but benchmark fixed. For safety gate `cur_seq_len_prefix >= 4*BLOCK_N`? We don't know prefix at launch... we do: kv_indptr[1]-kv_indptr[0] on CPU? kv_indptr is a GPU tensor presumably; reading it costs sync. Avoid. Just enable always when shape-gate passes; overhead small.

Hmm, but rule: "别的形状也要算对" — the 90 correctness cases include shapes; those failing gate → original kernel → correct. Those passing gate → must be correct. My gate: batch1, pow2 Lq=Lv ≤256 (≥16?), bf16/fp16. Should be correct for any head counts etc.

Wait, one more: Lq could be like 32? next_pow2 fine. BLOCK_M = min(64, next_pow2(Lq)). BLOCK_N=64.

What about Lq=256, BLOCK_DMODEL=256: q tile 256... BLOCK_M for 256 tokens: min(64, 256)=64. q 64×256 bf16 = 32KB smem, K 16KB, V(BLOCK_DV=256) 64×256 bf16=32KB → 80KB > 64KB! For D=256 need smaller BLOCK_N or BLOCK_M. Gate Lq ≤ 128 for fast path? Benchmark D=128. D=256 correctness cases: if gated out → original → fine. Gate: `Lq == Lv and Lq in (64, 128)`? Hmm original supports up to 256 (BLOCK_DMODEL=next_pow2). Keep fast path for 32,64,128,256 but adjust BLOCK_N for 256: BLOCK_N = 32 if D=256? SMEM: q 64×256×2=32KB + K 32×256×2=16KB + V 16KB = 64KB exactly + p... risky. Simpler: gate Lq ≤ 128. Other dims → original kernel. But wait BLOCK_DMODEL for Lq=96 → 128 (next pow2) with mask; my gate Lq in (32,64,128)? Let me gate `Lq == Lv and Lq <= 128 and (Lq & (Lq-1)) == 0`. D=16? fine too. Keep ≥16? arbitrary; allow any pow2 ≤128.

Also dtype: o_extend dtype same as q presumably. Combine stores acc fp32 → cast to o dtype on store: `acc_out = acc / deno` then `.to(O_Extend.dtype.element_ty)`.

Now, num_warps for kernel A: BLOCK_M=16, BLOCK_N=64, D=128: work per iter: qk 16×128×64, pv 16×64×128. 4 warps ok. Maybe num_warps=2 for small? Keep 4.

Actually, hmm, let me reconsider BLOCK_N. The prefix loads K as [D, N] transposed (offs_d[:, None] rows, offs_n cols) then dot(q [M,D], k [D,N]). For coalescing: kv_indices gather — each row of K buffer is contiguous 128 elements (256B). Loading k [128, 64] where column j is slot kv_indices[j] — each column is a 256B contiguous chunk. Coalescing across threads... Triton handles. V loaded [N, D] rows contiguous — good.

Alternative big idea: since heads in same KV group read same data, and L2... skip.

Let me also double check the "compact tile" path: batch 1 → `_compact_extend_q_tiles_per_head` returns None (batch_size ≤ 1) → regular grid. So current grid for benchmark: (1, 32, cdiv(Lq,64)). For 16 tokens: (1,32,1) = 32 wg. Yes.

Now write the code.

```python
@triton.jit
def _fwd_split_partial_kernel(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    Lq: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS,
):
    cur_block_m = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_len_extend = tl.load(qo_indptr + 1) - tl.load(qo_indptr)
    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return
```

Wait — if we return without writing partials, combine reads garbage. Grid m_tiles = cdiv(Lq, BLOCK_M) so never out of range; keep but ensure writes happen... it's fine since condition never true; but to be safe, instead of early return, clamp? Just remove the early return and rely on masks; rows beyond len produce m=-inf,deno=0 partials, combine masks store. But combine grid is tokens exact so no store beyond. Keep kernel A without early return (rows masked). Actually q load mask_m handles.

Continue:

```python
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    offs_q = ((cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
              + cur_head * stride_qh + offs_d[None, :])
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    # split range of prefix
    offs_n = tl.arange(0, BLOCK_N)
    split_size = ((cur_seq_len_prefix + NUM_SPLITS - 1) // NUM_SPLITS + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    prefix_start = split_id * split_size
    prefix_end = tl.minimum(cur_seq_len_prefix, prefix_start + split_size)

    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        ... same as original stage 1 but with mask_n = (start_n + offs_n) < prefix_end? 
```

Original mask: (start_n+offs_n) < cur_seq_len_prefix. Here range ends at prefix_end ≤ prefix; within loop, mask_n = start_n+offs_n < prefix_end (equivalently < prefix_len since prefix_end≤prefix and start_n<prefix_end... start_n+offs_n could exceed prefix_end but < prefix_len? prefix_end = min(prefix_len, start+split). If prefix_end = prefix_len (last split), mask < prefix_len correct. If prefix_end = prefix_start+split_size < prefix_len, then positions ≥ prefix_end belong to next split → must mask at prefix_end. Use mask_n = (start_n + offs_n) < prefix_end. Since prefix_end ≤ prefix_len, also fine for the kv_indices load bound.

rest identical.

Causal part if split_id == NUM_SPLITS - 1:

```python
    if split_id == NUM_SPLITS - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            ... original stage 2 ...
```

Then write partials:

```python
    total_tokens = tl.load(qo_indptr + 1)  # since batch 1, qo_indptr[0]=0? Not guaranteed qo_indptr[0]==0!
```

Hmm, qo_indptr[0] might be nonzero in general? Typically starts at 0. For batch 1, total tokens = qo_indptr[1] - qo_indptr[0]; rows are qo_indptr[0] + i. Use cur_seq_extend_start_idx + ... for token row index; scratch indexed by row position within sequence: partial layout [S, Lq_max?...]. Simplest: index scratch by (row_in_batch) = cur_block_m*BLOCK_M + offs_m, and scratch token dim sized max_len_extend (or Lq = q_extend.shape[0] since batch1 → equals len). Pass tokens as runtime `num_tokens` = q_extend.shape[0]. Row index = cur_block_m*BLOCK_M+offs_m (local). But if qo_indptr[0] != 0, q_extend.shape[0] is total allocated... batch1 → tokens = qo_indptr[1]-qo_indptr[0] = shape[0] presumably contiguous. Use local indexing with num_tokens = qo_indptr[1]-qo_indptr[0]. Hmm but is o_extend row = cur_seq_extend_start_idx + local? Yes as original offs_o. Scratch local is fine.

Actually simpler: gate `qo_indptr[0] == 0`? Can't check CPU without sync... qo_indptr may be CUDA tensor. Just use local indexing; works regardless.

partial store:

```python
    tok = cur_block_m * BLOCK_M + offs_m  # local rows
    stride_st = ... compute from shapes passed: S*tokens*heads*DV etc. Pass strides or compute: pass `stride_ps` (= tokens*heads*DV) and `stride_pt` (= heads*DV)? Or pass num_tokens, head_num and compute inline.
```

Pass `num_tokens`, `head_num` runtime; compute offsets:
```python
    base = split_id * num_tokens * head_num * BLOCK_DV? 
```
Wait head dim stride: layout [S, tokens, heads, DV]: offset = ((split_id*num_tokens + tok)*head_num + cur_head)*BLOCK_DV + offs_dv. Hmm but DV here = BLOCK_DV (pow2 ≥ Lv). If BLOCK_DV > Lv, scratch sized BLOCK_DV — allocate with BLOCK_DV. Combine reads BLOCK_DV and masks store. Fine — allocate partial acc [S, tokens, heads, BLOCK_DV].

m/deno layout [S, tokens, heads]: offset = (split_id*num_tokens + tok)*head_num + cur_head.

Store acc: mask = mask_m[:,None] (and dv mask if BLOCK_DV>Lv? store full BLOCK_DV; garbage columns never read... combine reads BLOCK_DV, stores masked dv<Lv. Uninitialized partial acc columns for dv≥Lv: kernel A writes them? acc for dv≥Lv: v loaded with mask_dv other=0 → dot gives 0 → acc 0. Written anyway. m/deno always written. OK no mask needed except mask_m rows. Use mask=mask_m[:,None].

Combine kernel:

```python
@triton.jit
def _combine_split_kernel(
    O_Extend, P_M, P_DENO, P_ACC,
    num_tokens, head_num,
    stride_obs, stride_oh,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr,
    NUM_SPLITS,
):
    t = tl.program_id(0)
    h = tl.program_id(1)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv
    base_row = t * head_num + h
    # first pass: max
    m_run = tl.full((), float("-inf"), tl.float32)  # scalar
    for s in range(NUM_SPLITS):
        m_s = tl.load(P_M + (s * num_tokens + t) * head_num + h)
        m_run = tl.maximum(m_run, m_s)
    m_run = tl.maximum(m_run, -1e20)  # avoid -inf - -inf
    # wait if m_run = -1e20 and m_s=-inf: exp(-inf - (-1e20)) = 0 ok. If m_run finite: ok.
    deno = 0.0
    acc = tl.zeros([BLOCK_DV], tl.float32)
    for s in range(NUM_SPLITS):
        m_s = tl.load(...)
        w = tl.exp(m_s - m_run)   # m_s=-inf → 0
        d_s = tl.load(P_DENO + ...)
        a_s = tl.load(P_ACC + ((s*num_tokens + t)*head_num + h)*BLOCK_DV + offs_dv)
        deno += d_s * w
        acc += a_s * w
    deno_safe = tl.where(deno == 0.0, 1.0, deno)
    out = acc / deno_safe
    tl.store(O_Extend + t*stride_obs + h*stride_oh + offs_dv, out.to(O_Extend.dtype.element_ty), mask=mask_dv)
```

Wait: w = exp(m_s - m_run): if m_s = -inf and m_run = -1e20 → -inf → 0 good. But m_s could be -inf while m_run finite (empty split) → w=0, a_s=0, d_s=0 → contributes 0. 

But there's subtlety: a_s for empty split is 0 (acc zeros), d_s=0 — fine.

Scalar loads of m_s: `tl.load(ptr)` scalar fine. Loop with runtime bound NUM_SPLITS: ok.

But note exp of m_s - m_run where both could be... m_run ≥ m_s always, so ≤ 0, no overflow. Good.

Two loops read P_M twice; fine.

Performance of combine: tokens×heads programs = up to 8192, each loops 2×S. For S=12, D=128: reads 12×130×4 = 6.2KB ×2 loops (m read twice, small). Total ~ 16×32×6.2KB ≈ 3.2MB — negligible. But 8192 programs × small work: launch/scheduling overhead maybe ~10-20µs. Could vectorize rows: BLOCK_T rows per program. Let me add BLOCK_T constexpr, grid (cdiv(tokens,BLOCK_T), head). With BLOCK_T=16: for 16 tokens → 1×32 = 32 programs... too few? Each does S×(16×128) loads = 12×8KB=98KB — fine, 32 programs is low parallelism but tiny kernel anyway. Hmm. Choose BLOCK_T = 4? grid (cdiv(16,4)=4, 32)=128 programs. Eh. Actually total work tiny; either fine. Let me use BLOCK_T=8: 2×32=64 for 16 tokens... low. BLOCK_T=1? 512 programs for 16 tokens. Each program reads ~6KB — latency-bound but parallel enough. I'll do BLOCK_T as rows per program = 4, grid cdiv. Hmm, hard to reason; simpler: 1 row per program (grid (tokens, heads)), BLOCK over DV. For 256 tokens: 8192 programs. Fine.

Actually wait — there might be an even simpler high-impact alternative: keep ONE kernel and split only via... no, two kernels it is.

Launch code:

```python
    Lq, Lv = ...
    use_split = (
        batch_size == 1
        and custom_mask is None and is_causal  # already checked
        and q_extend.dtype in (torch.bfloat16, torch.float16)
        and Lq == Lv
        and Lq >= 16 and Lq <= 128 and (Lq & (Lq - 1)) == 0
        and o_extend.dtype == q_extend.dtype  # assume
    )
    if use_split:
        BLOCK_DMODEL = Lq; BLOCK_DV = Lv
        BLOCK_M = min(64, triton.next_power_of_2(Lq))
        BLOCK_N = 64
        num_m_tiles = triton.cdiv(Lq, BLOCK_M)  # Lq = tokens since batch1? tokens = q_extend.shape[0]
```

Careful: batch 1 → Lq (head dim) vs tokens: I conflated. Let tokens = q_extend.shape[0] (new tokens total). qo_indptr[1]-qo_indptr[0] = tokens. m_tiles = cdiv(tokens, BLOCK_M).

Head dim D = q_extend.shape[-1] (call it Dq). Gate on Dq.

S choice:
```python
        prefix? unknown host-side. Use fixed target:
        base = m_tiles * head_num
        S = max(1, min( (384 + base - 1)//base, ... ))
```
Also cap S ≤ 64 and maybe S ≤ tokens? No relation. Prefix unknown → can't cap by prefix/BLOCK_N host-side without sync. If S > needed, extra splits write empty partials (cheap) — correctness fine, slight waste. Cap S at, say, 64. Also if S==1 we could just... still run split path with S=1 (works). Or fall back to original kernel when S==1? Original kernel is known-good; for tiny inputs it's fine. Gate: use split path only if S ≥ 2? For benchmark base=32→S=12; 256 tokens base=128→S=3. Always ≥2 here. If S==1 → fallback original (avoid overhead). 

Hmm wait, also think about whether larger TARGET better. Each workgroup scans prefix/S tokens. 96 CUs; workgroups 4 warps each. RDNA3: each CU can hold multiple wavefronts; occupancy per CU limited by smem (48KB per wg? q16+K16+V16=48KB → only 1 wg per CU! 65536/49152 = 1). Hmm! SMEM per workgroup: with num_stages=1, Triton allocates buffers for q? q is loaded once outside loop — may stay in registers? tl.dot needs operands in smem on AMD? Actually Triton on RDNA: dot operands go through shared memory (buffer loads → smem → mfma). q loaded once, kept in smem for all iterations: 16KB. K,V double-buffered? num_stages=1 → single buffer each 16KB, but pipelining via `buffer_load` may still need 2. If total smem ~48-64KB → 1 workgroup per CU → 96 concurrent → 384 workgroups = 4 waves. OK TARGET=384 reasonable.

BLOCK_M=16 for 16 tokens: q smem 4KB; K/V 32KB → ~36-40KB → maybe 1-2 wg/CU. Fine.

Let me also consider num_warps=4 vs BLOCK_M=16: dot 16×64 out... 4 warps → each warp 4 rows? mfma 16×16... fine.

Alternatively BLOCK_M=16,BLOCK_N=128: K 128×128×2=32KB, V 32KB, q 4KB → 68KB >64. No. BLOCK_N=64.

Now — also the `waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2` launch opts: keep? matrix_instr_nonkdim=16 relates to mfma instruction shape; kpack=2 packs 2 elements. These were in original. Keep num_warps=4, num_stages=1, waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2 for kernel A. For combine kernel: num_warps=1? BLOCK_DV=128 elements, 1 warp (64 lanes) → 2 per lane. num_warps=1, num_stages=1. Hmm Triton might require ≥1. Use num_warps=1... but reductions none; fine. Actually maybe num_warps=2. Let me use 1 for max parallel programs... each program tiny; num_warps=1 gives 64 threads handling 128 floats. OK.

Wait, one concern: in kernel A, `for start_n in range(prefix_start, prefix_end, BLOCK_N)` with runtime bounds — Triton supports range with runtime scalars. Yes.

`tl.multiple_of(start_n, BLOCK_N)`? prefix_start is multiple of BLOCK_N? split_size rounded to BLOCK_N multiple, prefix_start = split_id*split_size → multiple. start_n from range(prefix_start, ..., BLOCK_N) → multiple of BLOCK_N if prefix_start is. Add `start_n = tl.multiple_of(start_n, BLOCK_N)`? multiple_of on loop var... original does it. But careful: hint must be true; it is. I'll include for address analysis. Hmm, actually tl.multiple_of(start_n, BLOCK_N) asserts start_n divisible — true. Keep? If unsure, skip; perf impact minor. Skip to reduce risk? Original had it. I'll include since true.

Now, k_scale/v_scale: pass through as before.

kv_indices int64 cast — keep `.to(tl.int64)`.

Also strides for buffers etc. — pass all needed. Kernel A needs q,k,v,buffer strides (not o). Kernel B needs o strides.

Grid for kernel A: (m_tiles, head_num, S). Order: put splits on axis 0? Launch order x fastest → consecutive x = different splits same (m,h) → they read different prefix chunks — no reuse between them; heads consecutive would give KV-group reuse. Hmm, for L2 reuse of KV group: want same kv head (4 query heads) concurrent. With grid (m_tiles, heads, S): x=m_tiles (1 for 16 tokens), y=heads, z=S. Launch order: (m,h,s) with x fastest then y then z: for s=0: all (m,h); then s=1... So heads iterate within each split wave. Group's 4 heads adjacent in y → concurrent. 

For 256 tokens: m_tiles=4, heads=32, S=3: order (m0..3, h0), (m0..3,h1)... heads adjacent → good.

Grid z dimension max 65536, fine.

Kernel B grid: (tokens, heads): x=tokens... each program independent. Order irrelevant mostly. Maybe (heads, tokens)? whatever: (tokens, head_num).

Now double-check the combine math vs original: original computes out = acc/deno where acc = Σ exp(qk - e_final)·v (with rescaling), deno = Σ exp(qk - e_final). Split: partial_s: acc_s = Σ_{chunk} exp(qk - m_s)·v, m_s = chunk max, deno_s = Σ exp(qk - m_s). Combine: M = max m_s; acc = Σ acc_s·exp(m_s - M); deno = Σ deno_s·exp(m_s-M); out = acc/deno. Exactly equal mathematically. Floating point slightly different — within tolerance (should be better than original actually).

Causal folded into last split: its m_s/deno_s/acc_s consistent.

One more check — original stage-2 (extend) does NOT apply k_scale (qk *= sm_scale only) and stage-1 does `qk *= sm_scale * k_scale`. And v: `dot * v_scale` in stage 1, plain in stage 2. Mirror exactly.

Now the fallback: keep everything else unchanged; in extend_attention_fwd compute use_split; if true run new path else original code path. Need BLOCK sizes etc.

Also `_get_block_sizes_for_extend_attention` stays for fallback.

Gate details:
```python
    use_split_path = (
        batch_size == 1
        and q_extend.dtype in (torch.bfloat16, torch.float16)
        and o_extend.dtype == q_extend.dtype
        and Dq == Dv and 16 <= Dq <= 128 and (Dq & (Dq - 1)) == 0
    )
```
where Dq = q_extend.shape[-1], Dv = v_extend.shape[-1].

Also require k_extend/v_extend dtype match? dot(q.to(k.dtype), k) — k dtype could differ; keep cast. Fine.

Also num tokens: tokens = q_extend.shape[0]; if tokens == 0? cdiv→0 tiles; skip → but then o empty. Guard tokens>0.

S computation:
```python
        m_tiles = triton.cdiv(tokens, BLOCK_M)
        base = m_tiles * head_num
        n_splits = max(1, -(-384 // base))
        n_splits = min(n_splits, 64)
        if n_splits == 1: fallback original
```
Hmm for tokens=16: base=32 → 12. tokens=64: BLOCK_M=64, m_tiles=1, base=32 → 12. tokens=256: BLOCK_M=64, m_tiles=4, base=128 → 3.

Wait tokens=64: BLOCK_M = min(64, next_pow2(64)) = 64 → 1 tile. OK.

Edge: what if prefix_len=0 → all splits empty except causal in last → works, though S=12 splits mostly idle. Fine.

Scratch alloc:
```python
        p_acc = torch.empty((n_splits, tokens, head_num, BLOCK_DV), device=q_extend.device, dtype=torch.float32)
        p_m = torch.empty((n_splits, tokens, head_num), device=..., dtype=torch.float32)
        p_deno = torch.empty_like(p_m)
```

Launch kernel A:
```python
        _fwd_split_partial_kernel[(m_tiles, head_num, n_splits)](
            q_extend, k_extend, v_extend, k_buffer, v_buffer,
            qo_indptr, kv_indptr, kv_indices,
            sm_scale, k_scale, v_scale, kv_group_num,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            v_extend.stride(0), v_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            tokens, head_num,
            D=Dq constexpr? pass Lq=Dq as constexpr, Lv=Dv,
            BLOCK_DMODEL=Dq, BLOCK_DV=Dv, BLOCK_M, BLOCK_N, n_splits,
            num_warps=4, num_stages=1, waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2,
        )
```

Hmm wait, do I need Lq (head dim) as constexpr for mask_d = offs_d < Lq — since gate ensures Dq == BLOCK_DMODEL pow2, mask_d always true; drop mask_d entirely! Gate guarantees Dq pow2 == BLOCK_DMODEL. Similarly Lv == BLOCK_DV → no mask_dv. Simplifies. But keep masks anyway? Dropping is safe given gate. I'll drop (fewer instructions) — but must be sure gate is airtight: BLOCK_DMODEL = Dq exactly (pow2). Yes.

Kernel B:
```python
        _combine_split_kernel[(tokens, head_num)](
            o_extend, p_m, p_deno, p_acc, tokens, head_num,
            o_extend.stride(0), o_extend.stride(1),
            BLOCK_DV, n_splits,
            num_warps=1, num_stages=1,
        )
```

In kernel B, out dtype: `.to(O_Extend.dtype.element_ty)`.

Wait, is `O_Extend.dtype.element_ty` valid in Triton? Yes, pointer dtype element_ty.

Now kernel A code in full:

```python
@triton.jit
def _fwd_split_partial_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    num_tokens, head_num,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NUM_SPLITS,
):
    cur_block_m = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend

    offs_q = (
        (cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    offs_n = tl.arange(0, BLOCK_N)
    split_size = (
        (cur_seq_len_prefix + NUM_SPLITS - 1) // NUM_SPLITS + BLOCK_N - 1
    ) // BLOCK_N * BLOCK_N
    prefix_start = split_id * split_size
    prefix_end = tl.minimum(cur_seq_len_prefix, prefix_start + split_size)

    for start_n in range(prefix_start, prefix_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < prefix_end
        final_mask = mask_m[:, None] & mask_n[None, :]
        offs_kv_loc = tl.load(
            kv_indices + cur_seq_kv_start_idx + start_n + offs_n, mask=mask_n, other=0
        ).to(tl.int64)
        offs_buf_k = (
            offs_kv_loc[None, :] * stride_buf_kbs
            + cur_kv_head * stride_buf_kh
            + offs_d[:, None]
        )
        k = tl.load(K_Buffer + offs_buf_k, mask=mask_n[None, :], other=0.0)
        qk = tl.dot(q.to(k.dtype), k)
        qk *= sm_scale * k_scale
        qk = tl.where(final_mask, qk, float("-inf"))
        row_max = tl.max(qk, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)
        offs_buf_v = (
            offs_kv_loc[:, None] * stride_buf_vbs
            + cur_kv_head * stride_buf_vh
            + offs_dv[None, :]
        )
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None], other=0.0)
        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot * v_scale
        e_max = n_e_max

    if split_id == NUM_SPLITS - 1:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            mask_n = (start_n + offs_n) < cur_block_m_end
            mask_causual = (cur_block_m * BLOCK_M + offs_m[:, None]) >= (start_n + offs_n[None, :])
            final_mask = mask_m[:, None] & mask_n[None, :] & mask_causual
            offs_k = (
                (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(K_Extend + offs_k, mask=mask_n[None, :], other=0.0)
            qk = tl.dot(q, k, out_dtype=tl.float32)
            qk *= sm_scale
            qk = tl.where(final_mask, qk, float("-inf"))
            row_max = tl.max(qk, 1)
            row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
            n_e_max = tl.maximum(row_max_fixed, e_max)
            re_scale = tl.exp(e_max - n_e_max)
            p = tl.exp(qk - n_e_max[:, None])
            deno = deno * re_scale + tl.sum(p, 1)
            offs_v = (
                (cur_seq_extend_start_idx + start_n + offs_n[:, None]) * stride_vbs
                + cur_kv_head * stride_vh
                + offs_dv[None, :]
            )
            v = tl.load(V_Extend + offs_v, mask=mask_n[:, None], other=0.0)
            dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot
            e_max = n_e_max

    # store partials
    tok = cur_block_m * BLOCK_M + offs_m
    p_off_m = (split_id * num_tokens + tok) * head_num + cur_head
    tl.store(P? 
```

Wait I need P_M, P_DENO, P_ACC params. Add them:
```python
    P_M, P_DENO, P_ACC,
```
store:
```python
    tl.store(P_M + p_off_m, e_max, mask=mask_m)
    tl.store(P_DENO + p_off_m, deno, mask=mask_m)
    p_off_acc = ((split_id * num_tokens + tok[:, None]) * head_num + cur_head) * BLOCK_DV + offs_dv[None, :]


Considering the limited time by the user, I have to give the solution based on the thinking directly now.