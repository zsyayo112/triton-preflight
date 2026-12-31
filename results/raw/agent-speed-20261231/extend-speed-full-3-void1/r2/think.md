The task: previous round failed formatting. I need to produce a correct diff block with exact SEARCH lines. I need to write the split-KV kernel. Let me write it carefully with valid Python/Triton syntax.

I must produce SEARCH/REPLACE blocks whose SEARCH lines match verbatim and appear exactly once.

Plan: add a new @triton.jit kernel `_fwd_kernel_split` that splits the prefix KV across program_id axis, computing partial (acc, deno, e_max), then a reduce kernel. Actually simpler: keep the existing kernel for the causal extend part but compute only the extend part and write partial results, then a combine kernel merges partials.

Design for batch_size == 1, Lq == 128, Lv == 128, kv_group_num == 4, prefix 32768. Grid: currently (batch, head_num, cdiv(extend,64)) = 1*32*4 = 128 programs for 256 new tokens... wait BLOCK_M=64 so cdiv(256,64)=4 → 128 programs. 96 CUs. Actually for 16 new tokens: 1*32*1 = 32 programs. 64: 32*1=32. 256: 32*4=128.

Each program reads full prefix 32768 × 128 × 2 bytes × 2 (K and V) = 16.8 MB per program... times 32 heads = but KV heads = 8, group num 4, so each kv head's data read by 4 query heads → 4x redundancy. Total memory traffic: 32 heads × 32768 tokens × 128 dim × 2 bytes × 2 = 32*32768*128*2*2 = 536 MB. At 794 GB/s → 0.68 ms. Hmm.

Better: reduce redundancy by having one program handle all query heads in a group? That's the GQA optimization: load K/V once for 4 query heads. With kv_group_num=4 and BLOCK_M=64, we could process 4 heads × 64 rows = 256 rows in one program, sharing K/V loads → 4x less traffic. But that's a bigger change.

Also split-KV for parallelism: with 32 programs (16 tokens case) we need more.

Let me consider the simplest big win: add split-KV along prefix, with num_splits chosen so total programs ≈ several hundred, plus optionally GQA head grouping.

Given constraints (I only submit a diff, and can't test myself... actually the harness tests). I should be careful to make something correct.

Let me think about a design that's robust and correct.

Approach: two kernels.

Kernel A (`_fwd_kernel_split`): grid = (num_programs_total, head_num) where num_programs_total = sum over seq of (tiles_per_seq * splits)? Simpler: assume batch_size==1 path for the fast path; otherwise fall back to original kernel. Rule 4 allows falling back for shapes we don't want to handle. The benchmark is 1 request. So gate: batch_size == 1 and Lv == Lq and kv_group_num ... let's handle general head num? Let's just require batch_size == 1 and prefix length > 0 and Lq == Lv and Lq % 16 == 0 etc. Keep it focused but also correct.

Actually to maximize benefit maybe handle batch_size>=1 generally with a grid over (split, q_tile, head) using max tiles. But complexity/bugs. Let's do batch_size==1 only for the new fast path; original kernel otherwise. That's safe and covers the benchmark.

Kernel A design (batch_size==1):
- grid dims: (num_splits * num_q_tiles, head_num) or 3D grid (num_q_tiles, head_num, num_splits)? Triton grid on ROCm supports 3 dims. Use grid = (num_q_tiles * num_splits, head_num) with pid0 decomposed.

Each program: 
 - cur_block_m = pid // num_splits, split_id = pid % num_splits
 - compute Q tile load [BLOCK_M, BLOCK_DMODEL]
 - loop over prefix range [split_start, split_end) where split range = chunk of cur_seq_len_prefix.
 - compute acc, deno, e_max (no causal mask needed since all prefix tokens visible; only boundary mask)
 - store to partial buffers: partial_acc [num_q_tiles, head_num, BLOCK_M? ...] Actually store to [num_splits, total_q_tokens? ...]. Let's store: partial_acc layout [num_splits, max_tiles*BLOCK_M, head_num, BLOCK_DV]? Simpler: allocate tensors of shape [num_splits, num_q_tiles*BLOCK_M, head_num, Lv]? Memory: num_splits maybe 8, tokens up to 256, heads 32, dim 128 fp32 → 8*256*32*128*4 = 33.5 MB. Fine but allocation cost per call... torch.empty allowed.

Hmm, but with BLOCK_M=64 and 16 tokens, we'd waste. For 16 tokens, num_q_tiles=1, rows 64 but only 16 valid. We could pick BLOCK_M = min(64, next_pow2(Lq))? For Lq=16, BLOCK_M=16 is small for tl.dot efficiency but fine (min 16). Actually dot with M=16 is fine on ROCm? matrix_instr_nonkdim=16. Let's keep BLOCK_M = min(64, max(16, next_pow2(Lq)))? For Lq=256 → 64.

Hmm, careful: changing BLOCK_M changes grid but results should be identical-ish (numerics: sum order changes slightly but within tolerance since we compare vs float64 reference with RMS tolerance 1.2x original... risk! Splitting the softmax changes accumulation order → different rounding. The tolerance is 1.2x RMS relative to float64. Flash attention with fp32 accumulation is quite accurate; splitting into more partials usually improves or stays similar. bf16 inputs, p cast to bf16 for the dot — same as original. Should be fine, maybe better.

Actually one accuracy concern: original casts p to v.dtype (bf16). Split version same. Fine.

Now the causal/extend part: for each q tile, the program with split_id == 0 handles the extend triangle (tokens cur_block_m*BLOCK_M ... end). Then partial for that split includes it; but its e_max differs. That's fine — combine kernel takes max properly.

But careful: for the extend part, only split 0 does it, so load imbalance: split 0 does prefix/num_splits + extend. OK.

Alternatively assign extend to the last split. Fine.

Combine kernel: grid = (num_q_tiles, head_num) → for Lq=16, 1*32 = 32 programs, each doing small work. Could also just do it in the same kernel with atomics? No. Let's do a combine kernel with grid (num_q_tiles, head_num, 1) and BLOCK over splits (num_splits padded to pow2). Each program: load [BLOCK_S, BLOCK_M, BLOCK_DV]? That's 3D — Triton supports 3D blocks. num_splits maybe up to 16, BLOCK_M 64, DV 128 → 16*64*128 fp32 = 512KB registers — too much. Better: loop over splits sequentially in combine kernel: for s in range(num_splits): load acc_s [BLOCK_M, BLOCK_DV], m_s, deno_s; do online update. That's a serial loop but small. Combine work: num_splits * 64 * 128 loads. Fine.

Actually alternative simpler design: avoid combine kernel entirely by having each split write its partial output and... no, need combine.

Let me estimate performance benefit. Traffic reduction: none directly, but parallelism: 32 → 32*num_splits. With num_splits chosen so that total programs ≈ 96*? Let's pick num_splits = clamp(ceil(96*2 / (num_q_tiles*head_num)), 1, something) e.g. for 16 tokens: tiles=1, heads=32 → 32 programs; want ≥ 384 → num_splits = 12 → 384 programs, each reads 32768/12 ≈ 2731 tokens. Memory traffic unchanged (536 MB) → 0.68ms floor. Original at 43 GB/s → 12.5 ms?? That seems the reported 43 GB/s was overall. Hmm, with 32 programs each reading 16.8MB sequentially... each program does 512 iterations of BLOCK_N=64. Latency bound.

Also GQA sharing would cut traffic 4x → 134 MB → 0.17 ms. That's a bigger win but requires more redesign: process kv_group_num=4 query heads together in one program, with BLOCK_M rows each. We can do: load q for all 4 heads as [BLOCK_M*4, D]? But the layout: q is [token, head, dim], stride_qh between heads. For a fixed token row block and 4 heads, we can load a [4, BLOCK_M, D]... tl.dot needs 2D. We could form q as [BLOCK_M, 4*D]? No.

Alternative: reshape as [BLOCK_M * kv_group, D] where row index = head_local * BLOCK_M + m. Offsets: token = base + m, head = kv_head*group + head_local. offs = token*stride_qbs + head*stride_qh + d. With row r → head_local = r // BLOCK_M, m = r % BLOCK_M. That's expressible: 
rows = tl.arange(0, BLOCK_M*KV_GROUP)
m_off = rows % BLOCK_M ... integer mod on tensor, fine.
head_local = rows // BLOCK_M
token_off = cur_block_m*BLOCK_M + m_off
head = cur_kv_head*kv_group_num + head_local
offs_q = token_off[:,None]*stride_qbs + head[:,None]*stride_qh + offs_d[None,:]
Then q tile [BLOCK_M*KV_GROUP, D] = [256, 128] for group 4, BLOCK_M 64. Registers: 256*128 bf16... fp32 acc [256,128] = 128KB per program → too much? With 4 warps (96 CUs, 128 threads?) On RDNA3 wavefront = 64 lanes. num_warps=4 → 256 threads. acc [256,128] fp32 = 32768 floats /256 threads = 128 registers per thread just for acc. Plus q. Too much → spills. Could use BLOCK_M=16 with group 4 → 64 rows: acc 64x128 fp32 = 8192 floats/256 threads = 32 regs. OK.

Hmm. But is the memory traffic actually the bottleneck? 536MB at 794GB/s = 0.68ms; if we can hit that, huge speedup vs original (unknown original time). The claim "实测带宽只有 43 GB/s" suggests original is ~12ms for the 32K case? Let's compute: for 256 new tokens, 128 programs, each reading 16.8MB → total 2.1GB?? Wait: 128 programs = 4 q-tiles × 32 heads, each reads full prefix 16.8MB → 2.15 GB. Hmm that's 2.7ms at peak. With 43GB/s → 50 ms. That's the original. So there's lots of room.

Reducing redundant reads: 4 q-tiles read the same KV → 4x waste (for 256 tokens). GQA 4 heads read same KV → another 4x waste.

Ideal traffic: prefix KV read once per q-tile-group... With GQA grouping and q-tile blocking: KV read once per (kv_head, q_tile) = 8 kv heads × num_q_tiles. For 16 tokens: 1 q tile → 8×16.8MB = 134 MB → 0.17 ms.

That's a 30x speedup potential. Worth doing. But complexity risk. Let me think about how to structure it well.

Combined kernel design "flash-decoding + GQA":
- Fast path conditions: batch_size == 1, Lv == Lq, kv_group_num <= 8 maybe, prefix > 0, Lq % 16 == 0 (or pad), Lv % 16 == 0.
- BLOCK_M (query rows per program) = 16 or 32; ROWS = BLOCK_M * kv_group_num.
- Grid: (num_q_tiles * num_splits, kv_head_num) — with grid axis 1 = kv heads (8), axis 0 = tiles*splits.
- Each program handles ROWS query rows for one kv head, one split of prefix.

For 16 tokens: tiles=1, splits=S, kv_heads=8 → 8S programs. Want ~ 8S ≥ 192 → S = 24? Each program reads 32768/24=1365 tokens × 2 × 128 × 2 bytes = 700KB. Hmm, more splits = more parallelism but each program re-reads... no, no redundancy: total = 8 kv heads × 32768 × 128 × 2 × 2 bytes = 134 MB regardless of splits. Good. Choose splits so that programs ≈ 4×96 = 384 → S=48. Hmm, maybe just pick S such that num programs in [192, 768].

Register pressure: ROWS = BLOCK_M * group. Let's set BLOCK_M=16, group=4 → ROWS=64, DV=128 → acc 64×128 fp32. With num_warps=4 (256 threads) → 32 regs/thread for acc. Plus q 64×128 bf16 = 8192 half → 16 regs. Fine. Or num_warps=2 (128 threads) → 64 regs acc. Let's use num_warps=4? For dot 64×128 by 128×BLOCK_N... 

Actually wait — the tl.dot(q[ROWS,D], k[D,BLOCK_N]) with ROWS=64, K-dim=128, N=BLOCK_N=64. Fine.

Hmm, but there's a subtlety: different query rows in the same program belong to different heads but the same token range — causal masking applies per token row m (same for all heads). Good, mask depends only on m_off. 

For the extend (causal) part, each q-tile program with split 0 loops over new tokens 0..tile_end. Fine.

Splitting: prefix range for split s: [s*chunk, min((s+1)*chunk, prefix_len)). chunk = cdiv(prefix_len, num_splits) rounded to multiple of BLOCK_N maybe.

Partial output layout: partial_acc [num_splits, ROWS_total?, ...]. Let's index partial buffers by [num_splits, q_total_rows... ]. Simplest: allocate
 pa = torch.empty([num_splits, 1?]...). Let's define: rows = num_q_tiles*BLOCK_M (= total padded new tokens), heads = head_num. Layout: pa: [num_splits, head_num? or kv_head, ...]. Let's do pa shape [num_splits, num_q_tiles * BLOCK_M, head_num, BLOCK_DV] fp32. For 256 tokens: 256*32*128*4 = 4MB per split; ×48 splits = 192MB. Too much! Reduce: choose num_splits adaptively so splits ≤ 16? 16*4MB=64MB. Hmm allocation of 64MB per call is slow-ish (torch caching allocator makes it cheap after first, and it's reused). But writing 64MB and reading 64MB costs 128MB extra traffic — comparable to the 134MB main traffic! Bad.

Better: limit partial buffer size. num_splits × tokens × heads × dim × 4 bytes. For 256 tokens: per split 4 MB. So num_splits must be small-ish, like 8 → 32MB. Hmm.

Alternative: have split programs within a kv head reduce via... no.

Alternative: use fp16/bf16 for partial acc? Accuracy concern. Actually partial acc values are pre-normalization (scaled by exp(m - max)), deno... We could store acc normalized by its own denominator: store o_partial = acc/deno and lse = m + log(deno). Then combine: out = sum_s exp(lse_s - lse) * o_s / sum exp(lse_s - lse). Storing bf16 loses precision (~3 decimal digits) → RMS error would be ~1e-2 relative, likely worse than 1.2x original. Original error with bf16 p and fp32 accum: the dot output is bf16 p × bf16 v accumulated fp32; error ~ 1e-3 relative maybe. Casting final to bf16 output is required anyway (o_extend is bf16), so output rounding ~4e-3 relative. If we store partials in bf16, we add another 4e-3 → RMS maybe 1.5-2x. Risky. Store fp32.

Let's reduce num_splits smartly: total programs needed for occupancy ~ 96 CUs, each CU can hold multiple programs. Actually we want maybe 2-4 waves of 96. With kv_head axis = 8 and tiles=1, need num_splits ~ 24-48 for 200-400 programs.

Compromise: store partials in fp32 but with BLOCK_DV = Lv... it is what it is.

Alternatively: avoid the split partial buffer redundancy by having each program handle multiple splits? no.

Hmm, let's reconsider: maybe use fewer splits and rely on the fact that each program is doing lots of sequential work; bandwidth achieved per program... The real question: with 32 programs (kv heads 8 × ... wait without GQA grouping we had 32 programs of full-head). 

Let me think about achievable: with GQA grouping alone (no split): programs = num_q_tiles × kv_heads = 1×8 = 8 for 16 tokens. Too few → each reads 16.8MB... total 134MB but only 8 programs → each program ~512 iterations, latency-bound, maybe 8/96 of peak = 66 GB/s → 2ms. Bad. So we need splitting.

With splits: programs = 8 × S. Choose S = 16 → 128 programs, each reads 32768/16 = 2048 tokens → 1MB. Total 134MB. Partial buffer: 16 splits × 16 tokens... wait for the 16-token case rows=16 (BLOCK_M=16), heads=32, dim 128, fp32: 16*16*32*128*4 = 4MB. Fine.
For 256 tokens: rows = 256 (4 tiles × 64, or with BLOCK_M=16, 16 tiles × 16 = 256), heads 32 → per split 256*32*128*4 = 4MB, × S. With S=16 → 64MB. Write+read 128MB extra vs 134MB main. Ugh, doubles traffic. But with 16 tiles × 8 kv heads = 128 programs already without splitting! So for 256 tokens we don't need splits at all. 

So: choose BLOCK_M small (16) so that num_q_tiles = cdiv(Lq, BLOCK_M) provides parallelism, and only add splits when tiles*heads < threshold.

For 16 tokens: tiles=1, kv_heads=8 → 8 programs; need splits ~ 24. Partial buffer 16-24 splits × 4MB... wait per split for 16 tokens: rows=16, heads=32, dv=128 → 16*32*128*4 = 256KB. ×24 = 6MB. Negligible!

For 64 tokens: tiles=4, ×8 = 32 programs → splits ~ 8-12; per-split buffer 64*32*128*4=1MB → 12MB. OK.

For 256 tokens: tiles=16 ×8 = 128 programs → splits = 1-3 (or 1). Per-split 4MB.

Great, the partial buffer scales inversely with parallelism — total partial bytes ≈ total_rows*heads*dim*4*splits, and splits ~ target/(tiles*heads) → partial bytes ≈ target*BLOCK_M*dim*4 = constant-ish. 

Let's set target = 96*4 = 384? Let's compute splits = clamp(ceil(384 / (tiles*kv_heads)), 1, 32). Also chunk per split must be ≥ BLOCK_N maybe; limit splits ≤ cdiv(prefix_len, BLOCK_N) and maybe ≤ prefix_len/512 to avoid tiny chunks.

For 16 tokens: splits = 48 → capped 32 → programs = 256. Each split reads 1024 tokens. Traffic still 134MB (each kv head read once total across splits). Good: 0.17ms ideal.

Hmm wait, but is 134MB right? prefix 32768 tokens × 8 kv heads × 128 dim × 2 bytes × 2 (K and V) = 32768*8*128*2*2 = 134.2 MB. Yes. Plus Q/O negligible. At 794 GB/s → 0.169 ms. Original maybe 50ms → 300x? Unlikely to reach; but even 5x speedup would be great.

Also note the kv_indices gather: kv_indices per token, loading [BLOCK_N] indices then gathering rows of K (128 contiguous halves = 256 bytes) — coalescing is okay since rows are 256B contiguous.

Now the causal extend part: it reads from K_Extend/V_Extend, tiny.

Now think about numerics: with GQA grouping, ROWS = BLOCK_M * group, mixing heads in one dot — fine.

Wait, one issue: for the extend part with group, the causal mask per row m_off: token index = cur_block_m*BLOCK_M + m_off. Fine.

Now the combine kernel: grid = (num_q_tiles, head_num)? Work per program: loop over splits, each loads [BLOCK_M, BLOCK_DV] fp32 (16×128 = 2048 floats) + m + deno. For 256 tokens: 16 tiles × 32 heads = 512 programs, each loops 1-3 splits. Cheap. For 16 tokens: 1×32 = 32 programs each looping 32 splits: 32×16×128 = 64K floats loaded = 256KB per program... total 8MB read. Hmm, that's fine but the loop is serial with 32 iterations of small loads → latency. Could parallelize combine over DV chunks: grid = (tiles, heads, cdiv(DV, 64)). Let's do grid=(num_q_tiles, head_num) but BLOCK over splits? Let me do combine with grid (num_tiles*head_num) and inner loop over splits; with num_splits ≤ 32 and BLOCK_M*Dv=16*128, it's ~32 sequential 8KB loads → fine (~ few µs).

Alternatively store partials in a layout allowing vectorized loads: pa [splits, rows, heads, dv] contiguous — each (s, tile, head) is a contiguous [BLOCK_M, DV] block? rows = tile*BLOCK_M + m, so for fixed head, elements stride = heads*DV. Not contiguous but coalesced within DV=128 fp32 = 512B contiguous per row. Good.

Let me now write the code.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend, O_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_obs, stride_oh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_splits,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    KV_GROUP: tl.constexpr,  # runtime? needs constexpr for ROWS
):
```
kv_group_num as constexpr is fine (it's a compile-time known int from shapes). ROWS = BLOCK_M * KV_GROUP as constexpr arithmetic.

Program id mapping: pid0 = tile * num_splits + split? Better: split = pid0 % num_splits, tile = pid0 // num_splits — so consecutive pids share same tile? For L2 locality, programs with same tile but different kv... hmm. Actually consecutive programs reading different parts of the same kv head's prefix... Let's use pid0 = tile * num_splits + split (split fastest) so a tile's splits are adjacent. Doesn't matter much.

Let me write it:

```
    pid = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    split_id = pid % num_splits
    cur_tile = pid // num_splits

    cur_seq = 0  # batch size 1
    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr + 1) - q_start
    kv_start = tl.load(kv_indptr)
    prefix_len = tl.load(kv_indptr + 1) - kv_start

    if cur_tile * BLOCK_M >= seq_len_extend:
        return
```
Careful: q_start is int64? qo_indptr dtype int32 typically. cur_seq_extend_start_idx = tl.load(qo_indptr) → int32. Multiplying by stride_qbs (python int) — Triton will treat as int32 possibly overflow for large. Use .to(tl.int64) for safety on offsets involving tokens*stride. In original they multiply directly. I'll cast to int64 for base indices to be safe.

Row decomposition:
```
    offs_r = tl.arange(0, BLOCK_M * KV_GROUP)
    offs_m = offs_r % BLOCK_M   # hmm, tl.arange then % 
    head_local = offs_r // BLOCK_M
```
Wait, better ordering: row index r = head_local * BLOCK_M + m. Then q offset = (token_base + m)*stride_qbs + (cur_kv_head*KV_GROUP + head_local)*stride_qh.

Actually alternative layout: r = m * KV_GROUP + head_local; then within a warp consecutive rows are different heads — no memory coalescing benefit either way since each row is 256B contiguous. Keep r = head_local*BLOCK_M + m.

Mask m: mask_m = (cur_tile*BLOCK_M + offs_m) < seq_len_extend.

Q load:
```
    tok = q_start + cur_tile*BLOCK_M + offs_m
    heads = cur_kv_head*KV_GROUP + head_local
    offs_q = tok.to(tl.int64)[:,None]*stride_qbs + heads[:,None]*stride_qh + offs_d[None,:]
    q = tl.load(Q_Extend+offs_q, mask=mask_m[:,None] & mask_d[None,:], other=0.0)
```
Note q rows are bf16 (Q_Extend dtype). We do tl.dot(q, k) with q bf16, k bf16.

Prefix loop:
```
    chunk = tl.cdiv(prefix_len, num_splits)  # round to BLOCK_N multiple
    chunk = ((chunk + BLOCK_N - 1)//BLOCK_N)*BLOCK_N
    pref_lo = split_id*chunk
    pref_hi = tl.minimum(pref_lo + chunk, prefix_len)
```
If pref_lo >= prefix_len: skip loop (still may do extend if split 0).

Loop:
```
    for start_n in range(pref_lo, pref_hi, BLOCK_N):
        offs_n = start_n + tl.arange(0,BLOCK_N)
        mask_n = offs_n < pref_hi
        loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0).to(tl.int64)
        k = tl.load(K_Buffer + loc[None,:]*stride_buf_kbs + cur_kv_head*stride_buf_kh + offs_d[:,None], mask=mask_n[None,:] & mask_d[:,None], other=0.)
        qk = tl.dot(q, k, out_dtype=tl.float32) * (sm_scale*k_scale)
        qk = tl.where(mask_n[None,:], qk, float("-inf"))
        ... online softmax ...
        v = tl.load(...)
        acc = acc*re_scale[:,None] + tl.dot(p.to(v.dtype), v) * v_scale
```
Note: rows fully masked (invalid q rows) → qk all -inf → row_max_fixed -1e20 etc. Fine, and stores masked.

Careful with `qk = tl.where(mask_n[None,:], qk, -inf)`: broadcasting [1,BN] to [ROWS,BN] — Triton allows implicit broadcast in where? Yes, tl.where supports broadcasting.

Extend loop (only if split_id == 0):
```
    if split_id == 0:
        cur_block_m_end = tl.minimum(seq_len_extend, (cur_tile+1)*BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            offs_n = start_n + tl.arange(0,BLOCK_N)
            mask_n = offs_n < cur_block_m_end
            mask_causal = (cur_tile*BLOCK_M + offs_m[:,None]) >= offs_n[None,:]
            final = mask_m[:,None] & mask_n[None,:] & mask_causal
            ... same but from K_Extend ...
```
Note: in the extend part rows are grouped by head but mask_m depends on offs_m — correct.

Storing partials: layout pa [num_splits, rows_total, head_num, BLOCK_DV]? rows_total = num_tiles*BLOCK_M. Index: ((split_id * rows_total) + cur_tile*BLOCK_M + offs_m) * ... hmm but the ROWS dim in the program is (head_local, m) which maps to (head, row) in output. So:

out_row = cur_tile*BLOCK_M + offs_m  (token index within extend)
out_head = cur_kv_head*KV_GROUP + head_local

partial layout: pa shape [num_splits, max_rows, head_num, BLOCK_DV], index = ((s*max_rows + out_row)*head_num + out_head)*BLOCK_DV + offs_dv.

But careful: rows out_row are shared across heads; each program writes distinct (out_head, split) so no conflict. Good.

Store:
```
    ptr = PA + ((split_id*max_rows + cur_tile*BLOCK_M + offs_m).to(tl.int64)[:,None]*head_num + heads[:,None])*BLOCK_DV + offs_dv[None,:]
    tl.store(ptr, acc, mask=mask_m[:,None] & mask_dv[None,:])
```
where head_num passed as runtime arg (or constexpr). Also store pm, pdeno:
PM layout [num_splits, max_rows, head_num], same shape logic.

Actually acc is [ROWS, BLOCK_DV]. Store fine.

Combine kernel:
```
@triton.jit
def _combine_kernel(PA, PM, PD, O_Extend, qo_indptr,
   stride_obs, stride_oh, max_rows, head_num, num_splits,
   Lq, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, num_warps...):
    tile = tl.program_id(0); head = tl.program_id(1)
    q_start = tl.load(qo_indptr)
    seq_len_extend = tl.load(qo_indptr+1) - q_start
    if tile*BLOCK_M >= seq_len_extend: return
    offs_m = tl.arange(0, BLOCK_M); offs_dv = tl.arange(0,BLOCK_DV)
    mask_m = tile*BLOCK_M+offs_m < seq_len_extend
    mask_dv = offs_dv < Lv
    e_max = full [BLOCK_M] -inf; deno = 0; acc = 0
    for s in range(num_splits):
        base = (s*max_rows + tile*BLOCK_M)*head_num + head  ... 
```
Hmm index: ((s*max_rows + row)*head_num + head). Let me compute ptr = PA + ((s*max_rows + tile*BLOCK_M + offs_m)*head_num + head)[:,None]*BLOCK_DV + offs_dv.

Then online:
```
        m_s = tl.load(PM + (s*max_rows+tile*BLOCK_M+offs_m)*head_num+head, mask=mask_m, other=-inf)
        d_s = tl.load(PD + ..., mask=mask_m, other=0.)
        a_s = tl.load(ptr, mask=mask_m[:,None]&mask_dv[None,:], other=0.)
        m_new = tl.maximum(e_max, m_s)
        m_new = tl.where(m_new == -inf, -1e20, m_new)  # careful
        alpha = tl.exp(e_max - m_new); beta = tl.exp(m_s - m_new)
        acc = acc*alpha[:,None] + a_s*beta[:,None]
        deno = deno*alpha + d_s*beta
        e_max = m_new
```
Note m_s for a split that had no work (pref_lo>=prefix or the extend split): we'd store e_max=-inf, deno=0, acc=0 → beta=exp(-inf - m_new)=0. Good, as long as we store those values. But splits beyond range: we ensure every (tile, split) program writes its partial (even if loops empty). Since grid covers all splits, yes each program writes. But programs that early-return due to `cur_tile*BLOCK_M >= seq_len_extend` don't write — combine kernel also returns for those tiles. Grid for combine is (cdiv(seq_len_extend, BLOCK_M), head_num) → consistent. Good, but with batch_size==1 and grid computed as cdiv(Lq, BLOCK_M) using max_len_extend — must match. Since batch=1, max_len_extend should equal seq_len_extend. I'll compute num_tiles = cdiv(max_len_extend, BLOCK_M) and in the split kernel return if tile*BLOCK_M >= seq_len_extend. And combine grid = (num_tiles, head_num) with the same early return. Fine.

Also handle: m_new could be -1e20 if all -inf; exp(-inf - (-1e20)) = exp(inf)?? e_max - m_new = -inf - (-1e20) = -inf → exp = 0. OK good. But if e_max = -1e20 (stored as -1e20 from previous?) No: we store the raw e_max which might be -1e20 (from row_max_fixed) when everything is masked. Hmm: in the split kernel, e_max starts as -inf; n_e_max = max(row_max_fixed, e_max) where row_max_fixed = -1e20 when row all -inf. So e_max becomes -1e20, not -inf. Then stored pm = -1e20, deno = 0, acc = 0. In combine: m_new = max(e_max, -1e20)... if all splits give -1e20 → m_new=-1e20, alpha=exp(-inf - (-1e20))... wait e_max init -inf, m_new = max(-inf, -1e20) = -1e20, alpha = exp(-inf - (-1e20)) = exp(-inf) = 0, beta = exp(-1e20 - (-1e20)) = exp(0)=1 → acc = 0*1 = 0, deno=0. Then final: deno==0 → output 0 (or use no_kv handling). Same as original. Good.

Then final store to O_Extend, transposed like original? Original stores `tl.store(O_Extend + offs_o.T, (acc/deno).T, mask=...)`. Why transposed? Probably for coalescing... offs_o is [BLOCK_M, BLOCK_DV] with dv contiguous (stride 1 in memory along dv). Storing acc/deno with shape [BLOCK_M, BLOCK_DV] directly would be fine and coalesced. The .T thing looks like an artifact. I'll just store directly without transpose — same result.

Now the launch code. Conditions for fast path:
- batch_size == 1
- k_scale/v_scale present — k_scale is passed as tensor? In SGLang, k_scale is a scalar float or tensor. Original passes k_scale into the kernel and multiplies. Keep same.
- Lv == Lq (so one head dim), kv_group_num == head_num // k heads.
- prefix > 0 for the request? If prefix == 0, splits meaningless but code still works (loops empty, split 0 handles extend). Actually with prefix=0, pref_lo=0 >= pref_hi=0, loop skipped. Fine.
- Lq, Lv must be powers of two? BLOCK_DMODEL = next_power_of_2(Lq) with masking handles non-pow2, but tl.dot needs K dim ≥16 and dims multiples of 16 ideally. Masking with offs_d < Lq handles it. I'll require Lq % 16 == 0 and Lv % 16 == 0 maybe, else fall back. Simpler: fast path requires Lq == Lv and Lq in {32,64,128,256}? Let's require Lq % 16 == 0 and Lv == Lq and BLOCK_DMODEL <= 256 to bound registers.
- Also need kv_group_num >= 1. If kv_group_num == 1 (MHA), ROWS = BLOCK_M, no reuse benefit; splitting still helps parallelism. Let's allow it generally with KV_GROUP=kv_group_num, and BLOCK_M chosen so ROWS ≈ 64: BLOCK_M = max(16, 64 // kv_group_num)? For group=4 → 16. For group=1 → 64? Hmm, for group=1 with BLOCK_M=64 we get fewer tiles. Let's just set BLOCK_M such that ROWS = BLOCK_M*KV_GROUP is in [16,64]: BLOCK_M = clamp(64//KV_GROUP, 16, 64) → group 1: 64; group 2: 32; group 4: 16; group 8: 16 (ROWS=128 — hmm that's 128 rows, acc 128x128 fp32 = 64KB → too many regs). Cap: if KV_GROUP >= 8 then BLOCK_M = 16 → ROWS=128 too big. Let's cap ROWS ≤ 64: BLOCK_M = max(16, min(64, 64 // KV_GROUP)); if KV_GROUP > 4 → ROWS = 16*KV_GROUP > 64. Just fall back to original kernel when KV_GROUP > 4 or KV_GROUP not in {1,2,4,8}. Simplest: require KV_GROUP in {1,2,4} for fast path (common GQA). Actually 8 is common for some models but benchmark has 4. Let's allow up to 8 by BLOCK_M=8? tl.dot needs M≥16. So ROWS min 16 → for group 8, BLOCK_M must be ≥2... M=16 with BLOCK_M=2 gives tiles = cdiv(Lq,2) many tiles. Messy. Restrict KV_GROUP ≤ 4 for the fast path; others fall back.

Let me now also decide num_splits:
```
    num_tiles = cdiv(max_len_extend, BLOCK_M)
    base_programs = num_tiles * kv_head_num
    num_splits = 1
    if prefix_len > 0:
        target = 384  # ~4 waves
        num_splits = max(1, min(32, cdiv(target, base_programs)))
        # also limit by chunk size
        num_splits = min(num_splits, cdiv(prefix_len, 1024))  # at least 1024 tokens per split
```
Hmm for the benchmark: prefix 32768, base = 1*8 = 8 → cdiv(384,8) = 48 → min 32 → min with cdiv(32768,1024)=32 → 32 splits. Programs = 256, each 1024 tokens. Partial buffer: 32 splits × 16 rows × 32 heads × 128 × 4 = 8MB. Fine.

For 256 tokens: base = 16 tiles × 8 = 128 → cdiv(384,128)=3 splits → chunk 10923 → each program does 10923 prefix tokens + extend. Programs 384. Partial: 3×256×32×128×4 = 12.6MB. Fine.

For 64 tokens: tiles=4, base=32 → 12 splits; partial 12×64×32×128×4=12.6MB.

Hmm, is target=384 good? Each program reads chunk×256B×2. With 32 splits and 8 kv heads: each program 1024 tokens → 512KB. 256 programs over 96 CUs → 2.67 waves. Reasonable.

Maybe also consider L2: kv head rows scattered; whatever.

Now the buffers: allocate with torch.empty in the launch code (allowed: "torch.empty、zeros、full、arange、tensor"). Yes.

Sizes: max_rows = num_tiles*BLOCK_M. PA: [num_splits, max_rows, head_num, BLOCK_DV] fp32 — but BLOCK_DV vs Lv: use Lv padded? Just use BLOCK_DV = next_pow2(Lv) for masking? Simpler: allocate dim = Lv and pass BLOCK_DV = next_power_of_2(Lv) with mask_dv; buffer index uses BLOCK_DV stride. Let me just allocate [..., BLOCK_DV] to keep indexing simple with BLOCK_DV stride. Slight waste if Lv not pow2. Fine.

Now num_warps: ROWS=64, BLOCK_DV=128. acc 64×128 fp32. num_warps=4 → 256 threads → 32 regs each for acc. Good. Keep num_stages? For latency hiding on the gather loop, num_stages=2 or 3 helps (software pipelining of loads). Triton on ROCm supports num_stages. But shared memory: k tile [128, 64] bf16 = 16KB, v tile [64,128] = 16KB → 32KB per stage; 65536 limit → 2 stages OK. Let's use num_stages=2. Hmm, but original used num_stages=1 with explicit opts matrix_instr_nonkdim=16, kpack=2. Those are AMD-specific options in Triton 3.6? They exist (for MFMA). I'll keep them.

Risk: num_stages=2 with the two dots might exceed shared memory. Let's compute: with num_stages=2, Triton pipelines the loads: K tile (BLOCK_DMODEL × BLOCK_N = 128×64 bf16 = 16KB) and V (BLOCK_N×BLOCK_DV = 64×128 = 16KB) → 32KB × 2 stages = 64KB. Right at the limit (65536). Plus Q maybe. Risky. Use BLOCK_N=64 and num_stages=2 → 64KB might fail to compile ("shared memory overflow"). Safer: num_stages=2 with BLOCK_N=32 → 16KB/stage... Actually maybe use num_stages=3 with BLOCK_N=32? Let's start conservative: BLOCK_N=64, num_stages=1 (like original) — the loop still can overlap somewhat? With 1 stage no pipelining; performance may be latency-bound but we have 256 programs → 2.67 waves per CU, and each CU can host multiple programs concurrently if registers allow. Hmm.

Given I can't test, I'd rather pick something safe and iterate. The instructions say each round I get feedback (compile check, correctness, timing). So let's make a solid first attempt and iterate.

Let me choose: BLOCK_M=16 (with group 4 → ROWS=64), BLOCK_N=64, num_warps=4, num_stages=2. Shared memory estimate: Triton pipelines loads inside the loop; k and v tiles 16KB each → 32KB per buffer; 2 stages → 64KB. Limit is 65536 → exactly at limit, might fail. Use num_stages=1 first? Then I get compile-safe and measure, then try 2.

Hmm, actually with num_warps=4 = 256 threads and registers: acc 32 regs + q (64×128 bf16 = 8192 halves/256 = 32 halves = 16 regs) + temporaries. Probably ~100 regs. Fine.

Let me reconsider whether to also keep the original kernel untouched for fallback — yes.

One more consideration: `tl.dot` requires the K dimension (BLOCK_DMODEL=128) fine, and M=ROWS=64 ≥ 16, N=BLOCK_N=64 fine. Second dot: p [64, 64] × v [64, 128] → K dim = 64 ok.

Now, precision: p cast to bf16 for dot as original. Fine.

Let me also double check `offs_r % BLOCK_M` — in Triton, `%` on int32 tensor with constexpr is fine.

Alternative to avoid mod/div: build 2D then reshape? Triton has tl.reshape. Could do: offs_m = tl.arange(0,BLOCK_M); offs_h = tl.arange(0,KV_GROUP); then token offsets = offs_m[:,None], head = offs_h[None,:], and flatten... tl.reshape of a [BLOCK_M, KV_GROUP] to [ROWS] is possible but mod is simpler and cheap.

Now the combine kernel num_warps: small work; num_warps=2 or 4. With BLOCK_M=16, DV=128 → 2048 elements. num_warps=2 (128 threads) → 16 elements/thread. Fine. Let's use num_warps=4 to be consistent? Use 2.

Hmm, actually can I merge combine into... no, keep separate.

Another thought: should I worry that the split kernel's `if split_id == 0:` branch containing a loop causes both branches to compile with max resources? It's fine.

Let me now think again about whether the extend-part being done only by split 0 creates imbalance: split 0 does prefix_chunk + extend. For 256 tokens with 3 splits: split0 does 3×10923 prefix + up to 256 extend. Minor.

Alternatively assign extend to the last split. Doesn't matter.

Edge: prefix_len == 0 → chunk = 0, pref_lo = split*0 = 0, pref_hi = min(0,0)=0, loop range(0,0) empty. But we'd compute num_splits ≥ 1. Actually if prefix==0, set num_splits=1 and let split 0 do everything. Better: if prefix_len == 0: num_splits = 1.

Also need `prefix_len` at runtime — but launch code (Python) doesn't know kv_indptr contents without sync (it's a GPU tensor; extend_seq_lens_cpu gives new lens on CPU but prefix lengths need kv_indptr which is on GPU). Hmm! For batch_size==1, can I get prefix length on CPU? kv_indptr is a device tensor; reading it requires a sync (.item() / cpu()). That costs time and might be disallowed (only listed ops). Rule 3: "启动代码里能调用的，只有原文件里出现过的、你自己定义的，和 torch.empty、zeros、full、arange、tensor 这类建张量的". So I cannot call .item()/.cpu() on kv_indptr.

So num_splits must be chosen without knowing prefix_len. I can compute an upper bound: total kv tokens = kv_indices.shape[0] (number of slots used across the batch). For batch=1, prefix_len ≤ kv_indices.shape[0]. So use upper = kv_indices.shape[0] to bound splits: num_splits ≤ max(1, upper // 1024) etc. If actual prefix is smaller, some splits are empty (they still write zero partials — wasted writes but correct). Since the benchmark has exactly prefix=32768 = kv_indices length presumably, fine.

Also `max_len_extend` is a Python int available. Good.

So:
```
    kv_total = kv_indices.shape[0]
    num_splits = 1
    if prefix_cap > 0:
        num_splits = min(32, max(1, triton.cdiv(384, base_programs)), ...)
```
Careful with min of expressions; write plainly:

```
    base_programs = num_tiles * kv_head_num
    num_splits = 1
    if kv_total > 0:
        want = triton.cdiv(TARGET_PROGRAMS, base_programs)
        cap = max(1, kv_total // MIN_SPLIT_TOKENS)
        num_splits = max(1, min(want, cap))
```
TARGET=384, MIN_SPLIT_TOKENS=1024.

For 256 tokens: base=128, want=3, cap=32 → 3. Good.

Now chunking inside kernel uses prefix_len actual: chunk = cdiv(prefix_len, num_splits) rounded up to BLOCK_N. If num_splits=32 and prefix=32768 → chunk=1024, splits 0..31 cover exactly. Good.

Now let me write the actual code blocks.

Also must be careful: the launch must write into o_extend and return; if fast path not taken, fall through to original.

Let me write the diff. I'll do two replacement blocks:
1. Insert new kernels + helper before `def extend_attention_fwd` — I can anchor on the `def extend_attention_fwd(` line and its docstring? Better anchor: the lines
```
def extend_attention_fwd(
    q_extend,
```
Hmm, must appear once — "def extend_attention_fwd(" appears once. I'll use:

SEARCH:
```
def extend_attention_fwd(
    q_extend,
```
REPLACE: new kernels + helper then those two lines. Good.

2. Insert fast-path launch inside extend_attention_fwd after computing BLOCK sizes. Anchor:

```
    BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )
```
Replace with that plus fast path attempt. Good — but the fast-path launch needs variables computed before; it's after kv_group_num is defined. Yes, that block comes after.

Let me write the code carefully.

```python
_SPLIT_TARGET_PROGRAMS = 384
_SPLIT_MIN_TOKENS = 1024


def _try_split_extend(Lq, Lv, kv_group_num, max_len_extend, kv_total):
    """返回 (BLOCK_M, BLOCK_N, num_splits) 或 None（这种形状走原来的内核）"""
    if kv_group_num not in (1, 2, 4) or Lq != Lv:
        return None
    if Lq % 16 != 0 or Lq > 256:
        return None
    if kv_total <= 0 or max_len_extend <= 0:
        return None
    block_m = max(16, min(64, 64 // kv_group_num))
    num_tiles = triton.cdiv(max_len_extend, block_m)
    want = triton.cdiv(_SPLIT_TARGET_PROGRAMS, num_tiles * 8)  # kv head num unknown here
    ...
```
Hmm need kv_head_num. Pass it. Let me just inline the logic in extend_attention_fwd to keep it simple.

Inline:

```python
    # 快路径：1 个请求、K/V 头维一致、KV 头数 <= 4 时，按 (KV 头 × Q 块 × 历史分片) 铺开
    fast = (
        batch_size == 1
        and Lv == Lq
        and kv_group_num in (1, 2, 4)
        and Lq % 16 == 0
        and Lq <= 256
        and max_len_extend > 0
        and kv_indices.shape[0] > 0
    )
    if fast:
        S_BLOCK_M = max(16, min(64, 64 // kv_group_num))
        S_BLOCK_N = 64
        num_tiles = triton.cdiv(max_len_extend, S_BLOCK_M)
        kv_head_num = k_extend.shape[1]
        want_splits = triton.cdiv(384, num_tiles * kv_head_num)
        cap_splits = max(1, kv_indices.shape[0] // 1024)
        num_splits = max(1, min(want_splits, cap_splits))
        max_rows = num_tiles * S_BLOCK_M
        p_acc = torch.empty(
            (num_splits, max_rows, head_num, BLOCK_DV),
            dtype=torch.float32, device=q_extend.device,
        )
        p_max = torch.empty((num_splits, max_rows, head_num), dtype=torch.float32, device=q_extend.device)
        p_den = torch.empty_like(p_max)
        _fwd_kernel_split[(num_tiles * num_splits, kv_head_num)](...)
        _combine_extend_partials[(num_tiles, head_num)](...)
        return
```
Wait: BLOCK_DV computed from _get_block_sizes_for_extend_attention. Use it.

Careful: p_acc uses BLOCK_DV (padded) but I index with BLOCK_DV stride — consistent.

Note: q_extend might be non-contiguous? strides passed. Fine.

One issue: dtype of partial buffers vs q dtype — independent, fp32.

Another: for Lq up to 256 and max_len_extend 256 → max_rows 256. p_acc size 3*256*32*128*4 = 12.6MB. Allocation each call via torch.empty — caching allocator reuses. OK.

Now write kernels.

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    PartAcc,
    PartMax,
    PartDen,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    k_scale,
    v_scale,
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
    num_splits,
    head_num,
    max_rows,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    KV_GROUP: tl.constexpr,
):
    pid = tl.program_id(0)
    cur_kv_head = tl.program_id(1)
    split_id = pid % num_splits
    cur_tile = pid // num_splits

    q_start = tl.load(qo_indptr).to(tl.int64)
    seq_len_extend = (tl.load(qo_indptr + 1) - tl.load(qo_indptr)).to(tl.int64)
    kv_start = tl.load(kv_indptr).to(tl.int64)
    prefix_len = (tl.load(kv_indptr + 1) - tl.load(kv_indptr)).to(tl.int64)

    if cur_tile * BLOCK_M >= seq_len_extend:
        return

    ROWS: tl.constexpr = BLOCK_M * KV_GROUP
    offs_r = tl.arange(0, ROWS)
    offs_m = offs_r % BLOCK_M
    offs_h = offs_r // BLOCK_M
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = (cur_tile * BLOCK_M + offs_m) < seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    tok = q_start + cur_tile * BLOCK_M + offs_m
    heads = cur_kv_head * KV_GROUP + offs_h
    offs_q = tok[:, None] * stride_qbs + heads[:, None] * stride_qh + offs_d[None, :]
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([ROWS, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([ROWS], dtype=tl.float32)
    e_max = tl.zeros([ROWS], dtype=tl.float32) - float("inf")

    chunk = ((prefix_len + num_splits - 1) // num_splits + BLOCK_N - 1) // BLOCK_N * BLOCK_N
    pref_lo = split_id * chunk
    pref_hi = tl.minimum(pref_lo + chunk, prefix_len)

    for start_n in range(pref_lo, pref_hi, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)   # careful: start_n not multiple of BLOCK_N? chunk is multiple of BLOCK_N so start_n = pref_lo + k*BLOCK_N, pref_lo = split*chunk multiple of BLOCK_N. Yes multiple.
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < pref_hi
        loc = tl.load(kv_indices + kv_start + offs_n, mask=mask_n, other=0).to(tl.int64)
        offs_k = loc[None, :] * stride_buf_kbs + cur_kv_head * stride_buf_kh + offs_d[:, None]
        k = tl.load(K_Buffer + offs_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)
        qk = tl.dot(q, k, out_dtype=tl.float32)
        qk = qk * (sm_scale * k_scale)
        qk = tl.where(mask_n[None, :], qk, float("-inf"))
        row_max = tl.max(qk, 1)
        row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)
        n_e_max = tl.maximum(row_max_fixed, e_max)
        re_scale = tl.exp(e_max - n_e_max)
        p = tl.exp(qk - n_e_max[:, None])
        deno = deno * re_scale + tl.sum(p, 1)
        offs_v = loc[:, None] * stride_buf_vbs + cur_kv_head * stride_buf_vh + offs_dv[None, :]
        v = tl.load(V_Buffer + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
        acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale
        e_max = n_e_max
```
Wait: `e_max - n_e_max` where e_max = -inf initially and n_e_max finite → -inf → exp = 0. Good. If both -inf? n_e_max is never -inf due to row_max_fixed. But if the loop doesn't execute, e_max stays -inf. Fine.

Careful with `q` dtype and `tl.dot(q, k, out_dtype=tl.float32)`: q loaded as bf16, k bf16 → ok. In original stage 2 they use tl.dot(q, k, out_dtype=tl.float32) directly. Good.

Extend part:

```python
    if split_id == 0:
        block_end = tl.minimum(seq_len_extend, (cur_tile + 1) * BLOCK_M)
        for start_n in range(0, block_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < block_end
            causal = (cur_tile * BLOCK_M + offs_m[:, None]) >= offs_n[None, :]
            final = mask_m[:, None] & mask_n[None, :] & causal
            offs_k = (q_start + start_n + offs_n[None, :]) * stride_kbs + cur_kv_head * stride_kh + offs_d[:, None]
            k = tl.load(K_Extend + offs_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)
            qk = tl.dot(q, k, out_dtype=tl.float32) * sm_scale
            qk = tl.where(final, qk, float("-inf"))
            ...
            offs_v = (q_start + start_n + offs_n[:, None]) * stride_vbs + cur_kv_head * stride_vh + offs_dv[None, :]
            v = tl.load(V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
            acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v)
            e_max = n_e_max
```
Note: in extend loop, rows beyond seq_len_extend (invalid q rows) → final mask false everywhere → -inf → handled.

Hmm: `mask_m[:, None] & mask_n[None,:] & causal` — causal already includes offs_m bounds implicitly? If offs_m row is invalid (tok >= seq_len_extend) then causal compares garbage token index; mask_m handles it. Keep all three.

Store partial:
```python
    out_row = cur_tile * BLOCK_M + offs_m
    part_base = (split_id * max_rows + out_row).to(tl.int64)[:, None] * head_num + heads[:, None]
    tl.store(
        PartAcc + part_base * BLOCK_DV + offs_dv[None, :],
        acc,
        mask=mask_m[:, None] & mask_dv[None, :],
    )
    tl.store(PartMax + part_base, e_max, mask=mask_m)
    tl.store(PartDen + part_base, deno, mask=mask_m)
```
Wait part_base is [ROWS,1] then *BLOCK_DV + offs_dv[None,:] → [ROWS, BLOCK_DV]. Good. And for PartMax: part_base is [ROWS,1]; need [ROWS]: `tl.store(PartMax + part_base, ...)` with shape [ROWS,1] value e_max [ROWS] — shape mismatch. Use part_base_1d = (split_id*max_rows + out_row).to(tl.int64) * head_num + heads. Then part_base = part_base_1d[:, None].

Combine kernel:

```python
@triton.jit
def _combine_extend_partials(
    PartAcc, PartMax, PartDen, O_Extend, qo_indptr,
    stride_obs, stride_oh,
    num_splits, head_num, max_rows,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr, BLOCK_M: tl.constexpr,
):
    cur_tile = tl.program_id(0)
    cur_head = tl.program_id(1)
    q_start = tl.load(qo_indptr).to(tl.int64)
    seq_len_extend = (tl.load(qo_indptr + 1) - tl.load(qo_indptr)).to(tl.int64)
    if cur_tile * BLOCK_M >= seq_len_extend:
        return
    offs_m = tl.arange(0, BLOCK_M)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_m = (cur_tile * BLOCK_M + offs_m) < seq_len_extend
    mask_dv = offs_dv < Lv
    out_row = cur_tile * BLOCK_M + offs_m
    base = out_row.to(tl.int64) * head_num + cur_head
    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    for s in range(0, num_splits):
        pbase = ((s * max_rows).to(tl.int64) + base)
        a = tl.load(PartAcc + pbase[:, None] * BLOCK_DV + offs_dv[None, :], mask=mask_m[:, None] & mask_dv[None, :], other=0.0)
        m_s = tl.load(PartMax + pbase, mask=mask_m, other=float("-inf"))
        d_s = tl.load(PartDen + pbase, mask=mask_m, other=0.0)
        n_e_max = tl.maximum(e_max, m_s)
        n_e_max = tl.where(n_e_max == float("-inf"), -1e20, n_e_max)
        alpha = tl.exp(e_max - n_e_max)
        beta = tl.exp(m_s - n_e_max)
        acc = acc * alpha[:, None] + a * beta[:, None]
        deno = deno * alpha + d_s * beta
        e_max = n_e_max
    no_kv = deno == 0.0
    deno_safe = tl.where(no_kv, 1.0, deno)
    offs_o = (q_start + out_row)[:, None] * stride_obs + cur_head * stride_oh + offs_dv[None, :]
    tl.store(O_Extend + offs_o, acc / deno_safe[:, None], mask=mask_m[:, None] & mask_dv[None, :])
```
Note `(s*max_rows)` — s is int32 loop var, max_rows int32; s*max_rows could overflow? small. fine, but cast: `.to(tl.int64)`. Let me write `pbase = base + (s * max_rows).to(tl.int64)`.

Hmm, `tl.exp(e_max - n_e_max)` with e_max=-inf and n_e_max=-1e20: -inf - (-1e20) = -inf → 0. good.

Wait there's an issue: m_s loaded with other=-inf for masked rows, and e_max init -inf → n_e_max = -inf → replaced by -1e20. fine.

But what about the case where all splits are "empty" for valid rows? Then deno=0 → output 0. When would that happen? If prefix_len==0 and extend loop... split 0 always runs extend loop covering the tile, unless block_end==0 which can't happen for a valid tile. Actually if seq_len_extend>0 and tile valid, block_end>0, so at least one n iteration. But those rows might have all-masked (causal) entries? Row m=cur_tile*BLOCK_M+0 has at least itself. Rows invalid are masked out anyway. So deno>0 for valid rows. Good.

Also num_splits grid: I use runtime `num_splits` in a Python `range` inside jit → Triton supports range with runtime bounds (it becomes a scf.for). Yes.

Now `tl.multiple_of(start_n, BLOCK_N)` in prefix loop: start_n = pref_lo + k*BLOCK_N; pref_lo = split_id*chunk where chunk multiple of BLOCK_N. OK valid. But careful: `tl.multiple_of` on the loop induction var — in the original they do it. Keep it; it's safe since chunk is a multiple of BLOCK_N.

Hmm wait: chunk = ceil(ceil(prefix/num_splits)/BLOCK_N)*BLOCK_N. Yes multiple of BLOCK_N.

Now the launch call argument order must match.

Potential issue: `pid % num_splits` and `pid // num_splits` with num_splits runtime int — fine.

Also: `heads = cur_kv_head * KV_GROUP + offs_h` — cur_kv_head is program_id int32, KV_GROUP constexpr. Good.

`tok` int64 since q_start int64. Good.

One more: for ROWS = BLOCK_M*KV_GROUP where KV_GROUP=1, BLOCK_M=64 → ROWS=64. mod/div trivial.

Now, is `offs_r % BLOCK_M` correct for r = head_local*BLOCK_M + m? r // BLOCK_M = head_local, r % BLOCK_M = m. Yes.

Potential Triton issue: `tl.arange(0, ROWS)` where ROW

Considering the limited time by the user, I have to give the solution based on the thinking directly now.