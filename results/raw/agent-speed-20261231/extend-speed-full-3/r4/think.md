We need to produce a change block. Current file is the original kernel (fastest so far = original). Previous attempts at split-KV failed correctness on 1-token queries (Lq=1?). Error cases: 32 heads x 8 kv x 128 dim, new tokens=1, prefix 4095/4097. So split-KV path broken.

We need to submit something this round. Options: fix the split kernel, or revert to original and make simpler speedups. Since we don't have prior code (not shown), we must write a new version based on current file. We must produce SEARCH/REPLACE blocks matching current file exactly.

We can't see previous failed code, so we write fresh. Let's think about what's fastest for this benchmark: single request, 32 q heads, 8 kv heads, dim 128, prefix 32768, new tokens 16/64/256.

Original kernel: BLOCK_M=64, BLOCK_N=64, 4 warps, num_stages=1. Grid for batch=1: (1, 32, cdiv(T,64)) → 32*4=128 programs for T=256, 32 for T=64 (2 blocks? T=64 → 1 block → 32 programs), T=16 → 32 programs. Only 32 programs on 96 CUs for T=16/64 — underutilized. KV is shared across 4 query heads per KV head (kv_group_num=4), so K/V loads repeated 4x unless scheduled together.

Big win: split-KV (flash decoding) for small T. But that failed correctness. The failed cases: new=1, prefix=4095. Probably bug in split handling. Rather than debug, maybe implement a careful split-KV now.

Alternative simpler speedups that preserve numerics closely:

1. For the prefix loop, avoid the `acc * re_scale` rescale? Numerics must match within 1.2x RMSE of float64 reference — original passes. Any changes keep error similar as long as algorithm same.

2. Increase BLOCK_M to 128 for T=256? Original uses 64. T=256 → 4 blocks/head → 128 programs; fine.

3. num_stages=2 or 3 for pipelining KV loads. With shared memory 64KB limit: BLOCK_N=64, dim 128, bf16: K tile 64x128x2 = 16KB, V tile 16KB. num_stages=2 → 64KB exactly (K and V both? Actually stages buffers both loads: 2*(16+16)=64KB, plus q 64x128x2=16KB... exceeds). With BLOCK_M=64, q is 16KB. num_stages=2 might exceed 64KB. Hmm Triton allocates shared for dot operands. Let's compute: q tile [64,128] bf16 = 16KB. K tile [128,64] transposed load → [BLOCK_DMODEL, BLOCK_N] = 16KB per stage. V tile [64,128] = 16KB per stage. num_stages=1: 16+16+16=48KB? Actually Triton with num_stages=1 doesn't double buffer. num_stages=2: q 16 + 2*(16+16) = 80KB > 64KB. So can't pipeline at BLOCK_M=64,BLOCK_N=64. Could reduce BLOCK_N to 32: stages: q16 + 2*(8+8)=48KB fits. Might help latency.

But the biggest structural win is split-KV for T=16/64 where only 32-64 programs. For T=256, 128 programs is okay-ish.

Actually let's reconsider: T=16: programs = 32 heads * 1 block = 32. Each program iterates prefix 32768/64 = 512 iterations of dot(64x128 @ 128x64) + dot. KV bytes per program: 32768*128*2*2 = 16MB. Total across 32 programs = 512MB, but with L2 sharing across 4 heads same KV → effective 128MB unique. At 794GB/s → 128MB/794GB/s ≈ 161µs. Compute: each program does 512 iters × 2 dots of 64×64×128 = 2*512*64*64*128*2 flops... let's compute flops: QK: 2*64*64*128 per iter = 1.05M, PV same = 2.1M per iter, ×512 = 1.07 GFLOP per program ×32 = 34 GFLOP... wait that's with BLOCK_M=64 padded (only 16 real rows) — waste 4x. W7900 bf16 ~ 305 TFLOPS? RDNA3 W7900: ~ 122.9 TFLOP fp16? Actually W7900 ~60 TFLOPs fp32, bf16 maybe 122? Anyway compute not bottleneck.

Memory lower bound: 128MB → ~161µs at full bandwidth; with 32 programs on 96 CUs, each CU streams... 32 programs can't saturate? Each SM streaming 16MB at... probably limited. So split-KV would help a lot for T=16/64.

The failed correctness: new=1 tokens. Perhaps the issue: when split, causal stage-2 part also must be handled, and combine. Since we don't know the bug, let's write carefully.

Design split path (only when beneficial): conditions: batch_size==1 (simplify), kv_group_num==4? Keep general though. Let's implement general but simple: use split only when batch_size==1 and cur_seq_len_prefix large relative to T? Actually condition: num_programs = head_num * cdiv(T, BLOCK_M) < 96 (or some threshold) and prefix > 0.

Simpler: For the eval, T ∈ {16,64,256}, batch=1, prefix=32768. Choose BLOCK_M based on T: for T<=16 use BLOCK_M=16 (less padding waste in causal but prefix dominates anyway; but q tile smaller → more shared room). Actually prefix loop dominates; BLOCK_M=64 with only 16 valid rows wastes compute but memory same. Fine to keep 64? With split, choose num_splits so total programs ≈ 96*k.

Let me design:

Split kernel `_fwd_kernel_split`: each program handles one split of prefix for one (head, m-block). Computes partial acc (fp32) and m/l? Store partial output (unnormalized acc) and (e_max, deno) per row. Then combine kernel.

But also causal part (new tokens among themselves) — for prefix attention only, the causal part must be added. Options: (a) include causal in split 0 only? Causal part is over new tokens, small (≤256). Each split program could compute causal portion too, but then combine double counts. Better: split only the prefix; causal part computed in the combine kernel? That's awkward. Alternative: treat causal part as part of last split's range? The causal loop is over new-token KV with masking; we could give each split program a subrange of total KV = prefix + causal, with masking. Simpler approach: have split programs handle prefix splits; program handling the last split additionally processes causal part. But causal part is small; combining: combine kernel computes over splits weighted.

Simplest robust approach: extend the whole KV space: total length = prefix + T. Define logical positions: prefix positions 0..P-1 map via kv_indices to buffer; positions P..P+T-1 map to K_Extend with causal masking q_idx >= pos-P.

Each split s handles range [s*chunk, min((s+1)*chunk, total)). For positions in extend region, need causal check: q_row_idx >= pos - P. Only last split(s) containing extend region. That's more complex but uniform.

Alternatively keep original two-stage structure but parallelize prefix: keep stage-2 causal in the same program as... hmm.

Alternative much simpler: don't split; instead increase parallelism by splitting heads? Heads already 32. Or reduce BLOCK_M to 16 → more m-blocks but T=16 → still 1 block.

Another approach: since kv_group_num=4, 4 query heads share KV. Could process all 4 heads of a KV group in one program with BLOCK_M covering 4 heads? That reduces KV loads 4x (big win if bandwidth-limited by 4x duplicate fetches, but L2 should catch). Actually with grid (batch, head, mblock) and 32 heads, heads 0-3 same KV head launch 4 programs likely concurrently on different CUs, L2 (8MB on W7900? actually 8MB) — KV stream 16MB per head group; 4 programs streaming same 16MB concurrently — L2 can serve if synchronized. Risky.

Let's just do split-KV carefully. I'll write it fresh and test mentally.

Plan:

- Keep original `_fwd_kernel` unchanged as fallback.
- Add `_fwd_kernel_split` and `_combine_kernel`.
- Launcher decides: if batch_size == 1 and prefix_len... but prefix length varies per request; for batch=1 it's kv_indptr[1]-kv_indptr[0]. Condition: prefix_len >= some threshold (e.g., 1024) and head_num * cdiv(T, BLOCK_M) < 96? For T=256 with BLOCK_M=64 → 128 programs; maybe still split? 128 > 96, skip. T=64 → 32 programs, split by 3 → 96. T=16 → 32 programs.

Hmm but also consider T=16: BLOCK_M=64 pad. Fine.

Actually also consider making BLOCK_M smaller for T=16 to reduce q load etc. Not critical.

num_splits: choose so that head_num * m_blocks * num_splits ≈ 96 * waves. For 32 heads, 1 m-block: num_splits = 3 → 96 programs. Each split handles ~10923 prefix tokens ≈ 171 iterations. Latency hiding: with num_stages=2 and BLOCK_N=64... shared memory: BLOCK_M=64,BLOCK_N=64,D=128: q 16KB; K,V per stage 16KB each; num_stages=2 → 16+2*32=80KB >64KB. Use BLOCK_M=64? For split maybe use BLOCK_M=64 but num_stages=1 (48KB). Or BLOCK_N=32 with stages=3: q16 + 3*16=64KB exactly (K 32x128x2=8KB, V 8KB → 16KB per stage; 3 stages=48+16=64). Tight.

Simpler: BLOCK_M=64, BLOCK_N=64, num_stages=1 first; correctness priority. Then tune.

Actually wait — maybe the bigger win is simply not wasting: for T=16, BLOCK_M=64 means dot is 64x64 but only 16 rows valid → compute 4x wasted but memory-bound anyway.

Split kernel details:

Grid: (m_blocks, head_num, num_splits)? Or (head_num, num_splits, m_blocks)? For L2 reuse of KV across heads sharing kv head: heads with same kv_head should read same split region concurrently. Order axes: axis0 = m_block, axis1 = head, axis2 = split? Triton grid launch order: program_id(0) fastest. Scheduling order roughly linear. Put head adjacent to m_block so 4 heads × same split run together: grid (m_blocks, head_num, splits) → consecutive programs share same split? program_id(0)=m, (1)=head: linear order = m fastest, then head. Consecutive 32*m_blocks programs = same split, all heads → same KV region! Good: for m_blocks=1, programs 0..31 are split0 heads0..31 → all read split 0 region (16MB/num_splits ≈ 5MB each... total split region = prefix/num_splits tokens × 8 kv heads... each kv head region = 32768/3 *128*2*2 bytes = 5.6MB; 4 heads share). L2 8MB can hold several. Good.

Partial storage: acc_partial [splits, total_tokens, heads, Dv] fp32; and m/l [splits, total_tokens, heads] fp32. Sizes small.

Combine kernel: for each (token, head): combine splits. Also need causal stage handling.

Handle causal: Let me give causal part to split index == num_splits-1? But combine then must know which split has causal contribution — just include it in that split's partial (acc, m, l). That works! The last split computes prefix range [s*chunk, P) plus causal loop over extend tokens. Then combine all splits uniformly.

Wait, but causal loop over all extend tokens (up to 256) in last split only — fine, small.

Edge: prefix could be empty (P=0) → then last split (s = num_splits-1) handles causal only; other splits have empty ranges → their m=-inf, l=0, acc=0. Combine handles m=-inf.

But if P=0 and no split needed, just use original kernel. Condition to use split: P>0.

Now chunk alignment: chunk = ceil(P / num_splits / BLOCK_N) * BLOCK_N, ensuring coverage. Let's define num_splits such that chunks align. Standard: chunk = triton.cdiv(cdiv(P, num_splits), BLOCK_N)*BLOCK_N? Then actual splits used = cdiv(P, chunk) ≤ num_splits. Pass actual num_splits.

For m-blocks: each m-block does its own causal loop but only last split. Also prefix loop per m-block.

Index computation per split s: start = s*chunk; end = min(start+chunk, P). Loop start_n from start to end step BLOCK_N.

Store partial: O_partial layout [num_splits, total_q, head_num, Dv]? total_q = qo_indptr[batch_size]. For batch=1, total_q = T. Keep general batch? The launcher: only use split when batch_size==1 to keep simple; other shapes fallback. Fine per rules.

Actually careful: batch_size==1 but qo_indptr shape [2]. total tokens = T.

Combine kernel: grid (T*head_num?) or (T, head_num). Each program handles one (token, head): load num_splits × (m, l, acc row). acc row is 128 floats × splits. Use BLOCK: offs_dv vector. loops over splits. Simple.

Alternatively combine via small matmul... keep simple: program per (token, head), loop splits scalar. num_splits small (≤8). Load m/l as scalars, acc as vector.

Numerics: original uses exp with e_max etc. Partial results: each split computes its own max m_s and sum l_s and acc_s (unnormalized, using v_scale in prefix and none in causal — note prefix multiplies by v_scale, causal doesn't; k_scale in prefix). Combine: global m = max over splits; acc = sum acc_s * exp(m_s - m); deno = sum l_s*exp(m_s-m); out = acc/deno. Multiply v_scale: since prefix dot multiplied by v_scale and causal not... wait original: `acc = acc * re_scale + dot * v_scale` in stage1, stage2 `acc = acc*re_scale + dot`. So acc = v_scale * (prefix contributions) + causal contributions. Weird but that's the semantics: v_scale scales V contribution from buffer. So in split, keep same: prefix part ×v_scale, causal part not. Then combine is linear — fine.

Also qk scaling: stage1 `qk *= sm_scale*k_scale`, stage2 `qk *= sm_scale`. Keep.

Now correctness pitfalls from before: maybe they messed up. Let's write carefully.

Store partials with layout: O_partial shape torch.empty((num_splits, T, head_num, Lv), fp32); M_partial, L_partial shape (num_splits, T, head_num) fp32.

Wait Lv vs BLOCK_DV: store BLOCK_DV with mask dv<Lv. Use stride: O_partial strides: token stride head_num*BLOCK_DV? Simpler: allocate as (num_splits, T, head_num, BLOCK_DV_pow2?) Let's just use Lv directly since Lv is head dim of v; BLOCK_DV=next_pow2(Lv)≥Lv. Use contiguous [num_splits, T, head_num, Lv] and store with mask offs_dv<Lv. Offsets: ((s*T + tok)*head_num + h)*Lv + d.

Combine: grid (T, head_num): 
```
offs_dv = arange(BLOCK_DV); mask
m = -inf; acc = zeros; l = 0
for s in range(num_splits):
    ms = load(M_partial + ((s*T+tok)*head_num+h))
    ls = load(L_partial...)
    a = load(O_partial + ... offs_dv, mask)
    nm = max(m, ms)
    # rescale
    acc = acc*exp(m-nm) + a*exp(ms-nm)  # careful -inf: exp(-inf - nm) = 0; if nm=-inf too (all splits empty) → nan
    ...
```
Handle all-empty: if final m==-inf → output 0 (original: no_kv → deno=0 → store 0 via deno_safe? Original: no_kv where deno==0, deno_safe=1, acc=0 → 0). But with masked positions... every token has at least itself (causal includes self), so deno>0 always when T≥1 and kv exists... if prefix empty and causal includes self, fine.

To avoid nan when ms=-inf and nm=-inf: use where(nm==-inf, 0, exp(...)). Simpler: since self-attention always includes causal self for the last split, m finite at least for last split... but other splits may be -inf; nm after first finite is finite. Order loop so... just guard: alpha = tl.where(ms == -inf, 0.0, tl.exp(ms - nm)) hmm when nm=-inf, ms=-inf → exp(nan?) -inf - -inf = nan. Guard both: 
```
new_m = maximum(m, ms)
scale_old = where(new_m == -inf, 0.0, exp(m - new_m))
scale_new = where(new_m == -inf, 0.0, exp(ms - new_m))
acc = acc*scale_old + a*scale_new
l = l*scale_old + ls*scale_new
m = new_m
```
When new_m==-inf both scales 0, fine. But m starts -inf and ms finite → new_m finite, exp(-inf - finite)=0 fine.

Final: out = acc / max(l, tiny)? original: deno==0 → 1. l should be >0. Use where(l==0,1,l).

Now split kernel:

```
@triton.jit
def _fwd_split_kernel(
    Q, K_Ext, V_Ext, K_Buffer, V_Buffer, qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    strides..., 
    O_part, M_part, L_part,
    prefix_len, chunk, num_splits,
    Lq: constexpr, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N,
):
    cur_m_block = program_id(0)
    cur_head = program_id(1)
    split_id = program_id(2)

    q_start = load(qo_indptr+0); q_len = load(qo_indptr+1)-q_start  # batch=1
    if cur_m_block*BLOCK_M >= q_len: return
    kv_start = load(kv_indptr+0)  # prefix_len passed separately
```
Since batch=1, qo_indptr[0]=0, kv_indptr[0]=0. But keep general-ish: just use them.

```
    cur_kv_head = cur_head // kv_group_num
    offs_d, offs_dv, offs_m...
    mask_m = cur_m_block*BLOCK_M + offs_m < q_len
    load q.
    acc = zeros; deno=zeros; e_max=-inf

    # prefix portion for this split
    p_start = split_id * chunk
    p_end = min(p_start + chunk, prefix_len)
    for start_n in range(p_start, p_end, BLOCK_N):  # hmm start_n not multiple_of
```
Wait chunk aligned to BLOCK_N so p_start aligned; loop bound min. mask_n = (start_n+offs_n) < p_end. Use mask_m & mask_n.

Then causal if split_id == num_splits-1:
```
    if split_id == num_splits - 1:
        cur_block_m_end = min(q_len, (cur_m_block+1)*BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            ... same as original stage2
```
Store: 
```
    tok = q_start + cur_m_block*BLOCK_M + offs_m
    base = ((split_id * q_len + (tok - q_start...)) ...
```
Since batch=1, tok index = cur_m_block*BLOCK_M+offs_m within T=q_len. Offsets: ((split_id*T + row)*head_num + head)*Lv... head_num not passed; pass head_num? We have q stride... compute O_part strides manually: pass num_heads = q_extend.shape[1]. Add args.

Store M_part: ((split_id*T + row)*num_heads + cur_head), mask_m. Same L_part.

Store acc: ((split_id*T + row)[:,None]*num_heads + cur_head)*Lv? Wait layout [num_splits, T, num_heads, Lv]: offset = ((split_id*T + row)*num_heads + cur_head)*Lv + offs_dv. Store acc/deno? Store raw acc and separate m,l (deno). Combine: out = (Σ acc_s e^{m_s-m}) / (Σ l_s e^{m_s-m}). acc_s here is unnormalized sum of p@v with max m_s. Yes store acc raw, l = deno raw.

Combine kernel as above.

Now also q load mask uses mask_m; rows beyond q_len produce garbage but masked store.

Potential issue: `for start_n in range(p_start, p_end, BLOCK_N)` where p_start/p_end are runtime ints — fine.

Now the launcher:

```
use_split = False
if batch_size == 1:
    prefix_len = int(kv_indptr[1] - kv_indptr[0])? 
```
But we can't call .item() on GPU tensor? kv_indptr likely on device. Original kernel loads it in kernel. We need num_splits and chunk computed host-side. We could compute from extend_seq_lens_cpu? That's new tokens CPU. Prefix length not on CPU. Hmm. We can compute chunk from... we need prefix length. Options: pass kv_indptr to a tiny kernel? Or compute splits inside kernel: choose num_splits host-side fixed (e.g., 4 or 8) and chunk computed in-kernel from prefix_len. That avoids host knowledge.

Design: fixed SPLIT_COUNT constexpr passed (e.g., 4). In kernel: chunk = cdiv(cdiv(prefix_len, SPLIT_COUNT), BLOCK_N)*BLOCK_N; num_splits = cdiv(prefix_len, chunk) (≤ SPLIT_COUNT). Programs with split_id >= num_splits → store m=-inf,l=0,acc=0 (or just return after storing -inf? Combine reads M_part for all SPLIT_COUNT; must ensure all written). Have all programs run; if p_start >= prefix_len → skip loops, store -inf/0. Simple: compute p_end = min(p_start+chunk, prefix_len); loop range(p_start, p_end, BLOCK_N) does nothing if p_end<=p_start. Then causal only if split_id == num_splits-1 (computed in kernel). num_splits = cdiv(prefix_len, chunk). If prefix_len==0: num_splits = 0 → causal never assigned! Handle: if split_id == num_splits - 1 with num_splits=0 → split_id==-1 never. But we won't use split path when prefix=0 anyway; but host doesn't know prefix... We could always use split path when batch==1 and it's safe: with prefix=0, SPLIT_COUNT-1 splits empty, split0 gets causal; combine works. But overhead for tiny prefix. Gate on... host doesn't know. Could gate on max_len_extend? No.

Alternative: read kv_indptr via `.item()`? kv_indptr is torch tensor possibly CUDA; item() syncs — slow, and rules restrict? Not prohibited but bad. Actually in SGLang these indptrs are on GPU. Hmm.

We could compute a heuristic: use split when head_num * cdiv(max_len_extend, BLOCK_M) < 96 (host-known) — for T=16/64 yes (32), T=256 no (128). And when batch==1. Prefix might be 0 in some test cases (rule 4: history can be empty) — split path with prefix=0 still correct (just overhead). But correctness cases include new=1 prefix=4095 — split path active and must be correct.

Also choose SPLIT_COUNT based on T: target ~96-192 programs. programs = head_num * m_blocks * SPLIT_COUNT. For T=16,64 (BLOCK_M=64 → 1 m-block): head=32 → SPLIT_COUNT=3 → 96. Maybe 4 → 128. Let's pick SPLIT_COUNT = 4 (constexpr, power of 2 not required). Or compute: SPLIT_COUNT = max(1, 96 // (head_num*m_blocks)) → 3. Use 3? Each split then ~11k tokens. Hmm 96 programs exactly = one wave. Slight tail effects; 4 splits → 128 programs = 1.33 waves. Probably 3 fine. But with 48 WGPs... 96 CUs. One program per CU.

Actually also num_warps=4 → each program uses 4 warps = 2 WGPs? RDNA3: 4 WGPs per CU? A CU has 4 SIMD... "48 WGP, each 2 CUs, 96 CUs". Wave64. num_warps=4 → 256 threads... occupancy per CU multiple programs.

Let's pick SPLIT_COUNT such that programs ≈ 128-192? We'll tune later; start with something reasonable.

Also for T=256: 128 programs already; skip split (use original). Or use split=2 → 256. Keep original for now; maybe later.

Now, what about L2-friendly grid ordering: grid=(m_blocks, head_num, SPLIT_COUNT) → program_id(0)=m, (1)=head, (2)=split. Linear order: m fastest, head next, split slowest → all heads for split0 first. 

But wait: original kernel grid is (batch, head, mblock) with head axis 1... whatever.

Combine kernel: grid (T, head_num)? T up to 256, head 32 → 8192 programs tiny; better one program handles a row block: grid (cdiv(T,BLOCK_T), head_num) each handles BLOCK_T rows × Lv. Let's do BLOCK_T=16, loop splits. acc block [BLOCK_T, BLOCK_DV]. Load m/l [BLOCK_T].

```
@triton.jit
def _combine_kernel(O_part, M_part, L_part, O_Ext, stride_obs, stride_oh,
                    q_len, num_heads, num_splits, Lv: constexpr,
                    BLOCK_DV: constexpr, BLOCK_T: constexpr):
    pid_t = program_id(0); head = program_id(1)
    offs_t = pid_t*BLOCK_T + arange(BLOCK_T)
    offs_dv = arange(BLOCK_DV)
    mask_t = offs_t < q_len
    mask = mask_t[:,None] & (offs_dv[None,:] < Lv)
    m = full([BLOCK_T], -inf); l = zeros; acc = zeros([BLOCK_T, BLOCK_DV])
    for s in range(num_splits):
        base = (s*q_len + offs_t)*num_heads + head
        ms = load(M_part+base, mask=mask_t, other=-inf)
        ls = load(L_part+base, mask=mask_t, other=0.0)
        a = load(O_part + base[:,None]*Lv + offs_dv[None,:], mask=mask, other=0.0)
        nm = maximum(m, ms)
        so = where(nm==-inf, 0, exp(m-nm))
        sn = where(nm==-inf, 0, exp(ms-nm))
        acc = acc*so[:,None] + a*sn[:,None]
        l = l*so + ls*sn
        m = nm
    out = acc / where(l==0,1,l)[:,None]  # l>0 always
    store O_Ext...
```
Hmm wait: `exp(m-nm)` when m=-inf,nm finite → 0 fine. When both -inf → guarded.

But note: original semantics when no_kv: deno==0 → store acc/1 = 0. Here l==0 only if all splits empty → impossible with causal self. Fine.

Offsets for O_Ext store: offs_o = (offs_t[:,None])*stride_obs + head*stride_oh + offs_dv[None,:]. Note original stores transposed `.T` — irrelevant, same values.

Wait original stores `(acc/deno).T` with mask transposed — equivalent to normal store. Fine.

Now split kernel store of M/L partial: base = (split_id*q_len + row)*num_heads + head where row = cur_m_block*BLOCK_M+offs_m. num_heads runtime arg.

Now precision: original stage-1 computes in fp32 with bf16 inputs; p.to(v.dtype) bf16 for dot. Split does identical per-split, combine in fp32. Error similar. The failed cases were probably a logic bug, not precision.

Potential subtle bug sources:
1. `tl.exp(e_max - n_e_max)` when e_max=-inf and n_e_max finite → exp(-inf)=0 ok. When both -inf → nan. In original, row_max_fixed ensures n_e_max ≥ -1e20, so never -inf after first iteration... first iteration e_max=-inf, n_e_max finite → fine. In split with empty range: acc stays 0, deno 0, e_max -inf → store M=-inf. OK. But in causal loop when prefix empty: same as original. OK.

2. Masked q rows (mask_m false): q=0, qk computed but masked to -inf... final_mask includes mask_m so those rows all -inf → row_max=-inf → fixed -1e20 → fine, stored masked anyway.

3. num_splits computed in-kernel must match between split kernel and combine kernel: pass SPLIT_COUNT constexpr; combine needs actual num_splits = cdiv(prefix_len, chunk) — combine kernel can recompute: pass prefix_len, chunk... chunk depends on SPLIT_COUNT and prefix_len; recompute in combine: chunk = cdiv(cdiv(prefix_len,SPLIT_COUNT),BLOCK_N)*BLOCK_N; num_splits=cdiv(prefix_len,chunk). Same formula both kernels. Or simpler: have combine loop over all SPLIT_COUNT and splits beyond actual have M=-inf,L=0 → contribute 0 (guarded by exp(-inf - nm)=0 when nm finite; when all... first split always has data if prefix>0; if prefix==0 then split0 has causal). But programs with split_id >= num_splits still must write M/L (they do, as -inf/0). So combine can just loop SPLIT_COUNT. 

Wait but if split_id >= num_splits, its causal condition split_id==num_splits-1 false, and loop empty → stores -inf,0, acc 0. Good. And M_part must be allocated [SPLIT_COUNT,...] and all entries written — yes since grid covers all split ids and every program stores.

Edge: what if prefix_len>0 but chunk*SPLIT_COUNT... num_splits ≤ SPLIT_COUNT, split num_splits-1 gets causal. Good.

4. `tl.multiple_of(start_n, BLOCK_N)` — p_start is multiple of BLOCK_N (chunk aligned), loop from p_start — fine to keep hint.

5. int64 for kv_indices — keep.

6. When q_len < BLOCK_M etc fine.

7. Combine when T not multiple of BLOCK_T — masked.

8. v_scale: applied in prefix loop as original. In split prefix loop same.

Now, is there risk the split path is slower than original for some shapes where triggered? Trigger: batch==1 and head_num * cdiv(max_len_extend,BLOCK_M) < 96. For tiny prefixes (e.g., prefix 100, T=16), split adds overhead: extra kernel launch + partial traffic. Original: 32 programs each 2 iterations. Split: 96 programs each <1 iter + combine. Probably similar or slightly worse but correctness fine; those shapes aren't in benchmark except maybe not. Rule says results must not be worse — benchmark is the 3 cells; other shapes "算 1.00 倍，不扣分" only for shapes we don't handle... but "结果不许变差" refers to accuracy vs float64, and speed only measured on 3 cells. So fine.

Actually wait — also need to double check the benchmark cells: T=16: programs=32<96 → split. T=64: 32<96 → split. T=256: 128 → not split → original path. Hmm, T=256 original might also benefit... but leave.

Actually should we also split T=256? 128 programs on 96 CUs → 1.33 waves; split=2 → 256 programs, 2.67 waves — probably not better. Keep.

But wait, for T=64 with BLOCK_M=64: 1 m-block per head... q_len=64 → 1 block. Yes 32 programs.

Now choose SPLIT_COUNT: host computes = max(2, ceil(96 / (head_num*m_blocks)))? For 32 → 3. Let me compute m_blocks = cdiv(max_len_extend, BLOCK_M). SPLIT_COUNT = cdiv(192, head_num*m_blocks) capped? Eh. Let's do: target = 128; splits = max(1, target // (head_num*m_blocks)); for 32 → 4. Hmm 128 vs 96. RDNA3 W7900: 96 CUs. One program = 4 warps = 256 threads; CU can hold multiple. More programs → better load balance but more combine overhead. I'll pick splits = 4 initially, tune later.

Actually, wait. Let me reconsider num_warps for split kernel. Keep 4.

Also consider BLOCK_N for split: 64. With num_stages=1. Maybe try 2 later after correctness.

Also: for T=16, BLOCK_M=64 wasteful but fine.

One more consideration: the original kernel's grid for batch=1 is (1, head, mblocks) → 2D... it's 3D. Fine.

Now write the code changes.

Change 1: add split kernel + combine kernel after `_fwd_kernel` (insert before `def extend_attention_fwd`). SEARCH anchor: `def extend_attention_fwd(` ... need unique. Use the lines:

```
def extend_attention_fwd(
    q_extend,
```
Unique.

Change 2: launcher logic. Insert before `_fwd_kernel[grid](` call:

```
    compact_q_tiles = _compact_extend_q_tiles_per_head(...)
```
Add split branch and separate launch, else original. Structure:

```
    use_split = (
        batch_size == 1
        and head_num * triton.cdiv(max_len_extend, BLOCK_M) < 96
        and Lq == BLOCK_DMODEL
        and Lv == BLOCK_DV
    )
    if use_split:
        m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
        num_splits = max(1, min(8, 128 // (head_num * m_blocks)))
        ...
```
Hmm 128//32 = 4. cap 8.

Wait also require prefix possibly >0? Can't know host-side. It's fine even if 0.

Actually also `max_len_extend` might be 0? Then m_blocks=0 → grid 0. Original has same issue. Guard m_blocks>=1: max_len_extend could be None? Signature has max_len_extend. Original uses triton.cdiv(max_len_extend, BLOCK_M). Keep same assumption.

Split launch:

```
        o_partial = torch.empty((num_splits, q_extend.shape[0], head_num, Lv), dtype=torch.float32, device=q_extend.device)
        m_partial = torch.empty((num_splits, q_extend.shape[0], head_num), dtype=torch.float32, device=...)
        l_partial = same
        grid = (m_blocks, head_num, num_splits)
        _fwd_split_kernel[grid](...)
        _combine_kernel[(triton.cdiv(q_extend.shape[0], 16), head_num)](o_partial, m_partial, l_partial, o_extend, o_extend.stride(0), o_extend.stride(1), q_len, head_num, num_splits, Lv=Lv, BLOCK_DV=BLOCK_DV, BLOCK_T=16, num_warps=4)
```
Wait q_len for combine = total tokens = q_extend.shape[0] (batch=1 → all tokens). Pass q_extend.shape[0].

Hmm but combine writes to o_extend which is [total, heads, dim]. stride_obs = o_extend.stride(0).

Note: allocate partials — allowed (torch.empty).

Now write split kernel:

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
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
    O_partial,
    M_partial,
    L_partial,
    head_num,
    SPLIT_COUNT: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_block_m = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)

    cur_seq = 0  # batch_size == 1
    q_start = tl.load(qo_indptr)
    q_len = tl.load(qo_indptr + 1) - q_start
    prefix_start = tl.load(kv_indptr)
    prefix_len = tl.load(kv_indptr + 1) - prefix_start

    if cur_block_m * BLOCK_M >= q_len:
        return
    ...
```
Wait early return before storing partial → M/L unwritten for that (split, head, rows)? Rows beyond q_len are masked in combine anyway (mask_t). But M_partial entries for rows ≥ q_len don't exist (allocated T=q_len). cur_block_m*BLOCK_M >= q_len → whole block out of range → grid has m_blocks = cdiv(max_len_extend, BLOCK_M) ≥ cdiv(q_len,...) so this only triggers if max_len_extend > q_len (batch=1 → equal). Safe to return.

Continue:

```
    cur_kv_head = cur_head // kv_group_num
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = (cur_block_m * BLOCK_M + offs_m) < q_len
    mask_d = offs_d < Lq
    offs_q = ((q_start + cur_block_m * BLOCK_M + offs_m[:, None]) * stride_qbs + cur_head * stride_qh + offs_d[None, :])
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")
    offs_n = tl.arange(0, BLOCK_N)

    chunk = ((prefix_len + SPLIT_COUNT * BLOCK_N - 1) // (SPLIT_COUNT * BLOCK_N)) * BLOCK_N
    num_splits = (prefix_len + chunk - 1) // chunk
    p_start = split_id * chunk
    p_end = tl.minimum(p_start + chunk, prefix_len)

    for start_n in range(p_start, p_end, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        mask_n = (start_n + offs_n) < p_end
        final_mask = mask_m[:, None] & mask_n[None, :]
        offs_kv_loc = tl.load(kv_indices + prefix_start + start_n + offs_n, mask=mask_n, other=0)
        offs_kv_loc = offs_kv_loc.to(tl.int64)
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
        v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & (offs_dv[None, :] < Lv), other=0.0)
        dot = tl.dot(p.to(v.dtype), v)
        acc = acc * re_scale[:, None] + dot * v_scale
        e_max = n_e_max
```

Hmm `range(p_start, p_end, BLOCK_N)` with runtime bounds — Triton supports. But `tl.multiple_of(start_n, BLOCK_N)` requires divisibility; p_start multiple of BLOCK_N yes.

Wait — issue: when p_start >= p_end (empty), loop skipped, fine.

Causal part:

```
    if split_id == num_splits - 1:
        cur_block_m_end = tl.minimum(q_len, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            ... original stage 2 ...
```
Note when prefix_len==0 → num_splits=0 → no split gets causal! Bad. Fix: num_splits = max(1, cdiv(prefix_len, chunk)). With prefix 0 → chunk = 0? chunk formula: ceil(prefix/(SPLIT*BN))*BN = 0 → division by zero in num_splits. So compute num_splits = max(1, (prefix_len + chunk - 1)//chunk) and chunk = max(chunk, BLOCK_N). Let me define:

```
    n_blocks_total = (prefix_len + BLOCK_N - 1) // BLOCK_N  # number of BN-blocks
    blocks_per_split = (n_blocks_total + SPLIT_COUNT - 1) // SPLIT_COUNT
    p_start = split_id * blocks_per_split * BLOCK_N
    p_end = tl.minimum(p_start + blocks_per_split * BLOCK_N, prefix_len)
    num_splits = (n_blocks_total + blocks_per_split - 1) // blocks_per_split  # blocks_per_split >= 1
```
blocks_per_split ≥ 1 always since SPLIT_COUNT≥1 and if n_blocks_total=0 → (0 + SC-1)//SC = 0! → division by zero. So blocks_per_split = max(1, ...). Use:

```
    blocks_per_split = (n_blocks_total + SPLIT_COUNT - 1) // SPLIT_COUNT
    blocks_per_split = tl.maximum(blocks_per_split, 1)
```
Then num_splits = cdiv(n_blocks_total, blocks_per_split) ≥ ... if n_blocks_total=0 → num_splits = 0//1 = 0. max(1,...) → 1. Then split0 gets causal. Good. And other splits: p_start = split*BLOCK_N... blocks_per_split=1 → p_start=split_id*BLOCK_N, p_end=min(...,0)=0 → empty. Good.

Actually we could just always assign causal to `split_id == tl.maximum(num_splits,1) - 1`.

Store:

```
    rows = cur_block_m * BLOCK_M + offs_m
    ml_base = (split_id * q_len + q_start + rows) * head_num + cur_head
```
Wait q_start=0 for batch1 but keep general: total token index = q_start + rows. Partial arrays sized [SPLIT_COUNT, total_tokens?]. We allocate based on q_extend.shape[0] = total tokens (batch=1). Index = split_id * total_q + q_start + rows. Pass total_q? q_len here is this request's length = total for batch1. Since batch==1, q_len == total. Use q_len.

```
    tl.store(M_partial + ml_base, e_max, mask=mask_m)
    tl.store(L_partial + ml_base, deno, mask=mask_m)
    offs_o = ((split_id * q_len + q_start + rows)[:, None] * head_num + cur_head) * Lv + offs_dv[None, :]
```
Hmm careful: ((split_id*q_len + q_start + rows)[:,None]*head_num + cur_head)[:, None]*Lv... shape. Let me write:

```
    tok_idx = split_id * q_len + q_start + rows  # [BLOCK_M]
    tl.store(M_partial + tok_idx * head_num + cur_head, e_max, mask=mask_m)
    tl.store(L_partial + tok_idx * head_num + cur_head, deno, mask=mask_m)
    offs_o = (tok_idx[:, None] * head_num + cur_head) * Lv + offs_dv[None, :]
    tl.store(O_partial + offs_o, acc, mask=mask_m[:, None] & (offs_dv[None, :] < Lv))
```
Wait `(tok_idx[:,None]*head_num + cur_head)` → [BLOCK_M,1]; *Lv + offs_dv → [BLOCK_M, BLOCK_DV]. Good.

dtype: O_partial fp32; acc fp32. tl.store auto-casts? Store acc (fp32) into fp32 pointer fine.

Combine kernel:

```python
@triton.jit
def _combine_split_kernel(
    O_partial,
    M_partial,
    L_partial,
    O_Extend,
    stride_obs,
    stride_oh,
    total_q,
    head_num,
    num_splits,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    cur_head = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_t = offs_t < total_q
    mask_dv = offs_dv < Lv

    m = tl.zeros([BLOCK_T], dtype=tl.float32) - float("inf")
    l = tl.zeros([BLOCK_T], dtype=tl.float32)
    acc = tl.zeros([BLOCK_T, BLOCK_DV], dtype=tl.float32)
    for s in range(num_splits):
        base = (s * total_q + offs_t) * head_num + cur_head
        m_s = tl.load(M_partial + base, mask=mask_t, other=-float("inf"))
        l_s = tl.load(L_partial + base, mask=mask_t, other=0.0)
        a_s = tl.load(
            O_partial + (base[:, None] * Lv + offs_dv[None, :]),
            mask=mask_t[:, None] & mask_dv[None, :],
            other=0.0,
        )
        n_m = tl.maximum(m, m_s)
        sc_old = tl.where(n_m == float("-inf"), 0.0, tl.exp(m - n_m))
        sc_new = tl.where(n_m == float("-inf"), 0.0, tl.exp(m_s - n_m))
        acc = acc * sc_old[:, None] + a_s * sc_new[:, None]
        l = l * sc_old + l_s * sc_new
        m = n_m
    l_safe = tl.where(l == 0.0, 1.0, l)
    offs_o = offs_t[:, None] * stride_obs + cur_head * stride_oh + offs_dv[None, :]
    tl.store(O_Extend + offs_o, acc / l_safe[:, None], mask=mask_t[:, None] & mask_dv[None, :])
```

num_splits passed as runtime int (host computes same formula: blocks_per_split etc.). Host: prefix_len unknown! Host doesn't know prefix_len → can't compute num_splits for combine. Options: combine loops SPLIT_COUNT always (constexpr) — splits beyond actual have M=-inf → contribute 0. But they were stored -inf? Yes every program stores. So combine loops SPLIT_COUNT (pass as constexpr or runtime = same value). Just pass num_splits=SPLIT_COUNT and loop range(SPLIT_COUNT). Extra iterations cost tiny (loads of -inf... still loads a_s vector! Wasteful: loads BLOCK_T×BLOCK_DV fp32 per extra split. For SPLIT_COUNT=4 vs actual maybe 4 anyway (prefix 32768, chunk: n_blocks_total=512, blocks_per_split=128, num_splits=4). Equal. Fine. But for small prefix, actual splits < SPLIT_COUNT → wasted loads, negligible.

Actually simpler: pass SPLIT_COUNT and loop it. Good.

Now also make sure M_partial for masked rows... rows ≥ q_len don't exist; all stored rows masked by mask_m; but combine reads only offs_t < total_q. All good.

One more check: in split kernel, `q_len` used for partial indexing — batch=1 so q_len = total_q. OK.

Now the launcher. Also need `use_split` conditions. Let me also require Lv == BLOCK_DV and Lq == BLOCK_DMODEL? Not necessary — masks handle. But keep it simple, allow general.

Also potential issue: Triton `range` with runtime start/stop and constexpr step — supported.

`tl.multiple_of(start_n, BLOCK_N)` on loop var from range with runtime start — the hint asserts divisibility; p_start = split_id*blocks_per_split*BLOCK_N divisible. OK.

Also `start_n` in causal loop: range(0, cur_block_m_end, BLOCK_N) — same as original.

Variable name collision: `p` used for probabilities; fine.

Now num_warps etc for split kernel: num_warps=4, num_stages=1? The prefix loop is long; num_stages=2 would help but shared mem: BLOCK_M=64,BLOCK_N=64,D=128 bf16: q 16KB... Triton pipelining buffers K and V loads: per stage 16+16=32KB; stages=2 → 64KB + q 16KB = 80KB > 64KB limit → compile fail or spill? It would fail to launch (out of shared memory). So keep num_stages=1. Alternatively BLOCK_N=32, stages=2: 2*(8+8)+16 = 48KB OK. Hmm but BLOCK_N=32 halves dot efficiency; memory-bound anyway. Could try later. Start with BLOCK_N=64, stages=1.

Wait, actually does Triton allocate shared for q? q used in dot each iteration; with pipelining, q stays in registers or shared... On AMD, dot operands go through shared? wgmma-like... RDNA3 uses dot instructions with operands in VGPRs typically; Triton on RDNA3: tl.dot lowers to... buffer load to shared? I think on CDNA3 (MFMA) operands can be in VGPR; on RDNA3 (gfx1100) wmma also VGPR operands. Shared memory used for layout conversions of loaded data. Hard to predict. Keep num_stages=1 to be safe; tune after correctness.

Now also consider: should T=256 also use split? head_num*m_blocks = 32*4=128 ≥ 96 → no split. Original stays. But maybe split=2 helps? Leave for later rounds.

Also `num_splits` host value for combine grid loop = SPLIT_COUNT.

Now SPLIT_COUNT choice: `num_splits_target = 128 // (head_num * m_blocks)`? For 32 heads: 4. Let me instead compute splits = max(1, triton.cdiv(96, head_num*m_blocks))? = 3. Hmm. Which is better? Each split does prefix/3 ≈ 10923 tokens = 171 iters. With 96 programs exactly filling 96 CUs, but programs with 4 warps... occupancy: 1 program/CU likely (shared 48KB → only 1 per CU given 64KB limit). So 96 programs = exactly 1 wave, all parallel. 128 programs → 1.33 waves → tail. But per-program work smaller... total time = waves × per-program time roughly; 96 programs: 1 wave × T1; 128: 2 waves × T1*(3/4)? Actually 128 programs → 96 run first, 32 after → time ≈ 2 × (3/4)T1 = 1.5T1 vs 96 → 1×T1? Hmm no: with 96 programs each doing W/3 work... wait work per program = prefix/(splits). splits=3 → W/3 each, 1 wave → time W/3 (if bandwidth saturated). splits=4 → W/4 each, 128 programs → ceil(128/96)=2 waves → 2W/4 = W/2 > W/3. So 3 better if bandwidth-limited and perfectly packed. But tail/imbalance... choose splits = cdiv(96, programs)? = 3. Hmm but maybe 96 isn't the right concurrency; also L2. Let's pick splits = max(1, 96 // (head_num * m_blocks)) → 3 for our case. Or just hardcode via formula: splits = triton.cdiv(96, head_num*m_blocks). I'll use cdiv.

Hmm, wait: is 96 the CU count; with num_warps=4 (256 threads = 4 waves of 64), each CU can run multiple programs concurrently (shared mem 48KB → 1 program/CU if 64KB... 65536/49152 = 1). So 96 concurrent. splits=3 → 96 programs. OK.

But actually maybe better: BLOCK_M=32 for T=16? No—T=16 < 32 still 1 block.

Let me also double-check the trigger for T=256: not split. Good, original numerics unchanged there.

Now write SEARCH/REPLACE blocks.

Block A: insert two kernels before `def extend_attention_fwd(`.

Block B: launcher: replace

```
    compact_q_tiles = _compact_extend_q_tiles_per_head(
        batch_size, max_len_extend, BLOCK_M, extend_seq_lens_cpu
    )
    use_compact_tile_grid = compact_q_tiles is not None
    if use_compact_tile_grid:
        grid = (compact_q_tiles, head_num)
    else:
        grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))

    _fwd_kernel[grid](
```
with split branch added:

```
    compact_q_tiles = _compact_extend_q_tiles_per_head(
        batch_size, max_len_extend, BLOCK_M, extend_seq_lens_cpu
    )
    use_compact_tile_grid = compact_q_tiles is not None
    if use_compact_tile_grid:
        grid = (compact_tiles, head_num)
    else:
        grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))

    m_blocks = triton.cdiv(max_len_extend, BLOCK_M)
    if batch_size == 1 and head_num * m_blocks < 96 and m_blocks > 0:
        split_count = max(1, triton.cdiv(96, head_num * m_blocks))
        total_q = q_extend.shape[0]
        o_partial = torch.empty((split_count, total_q, head_num, Lv), dtype=torch.float32, device=q_extend.device)
        m_partial = torch.empty((split_count, total_q, head_num), dtype=torch.float32, device=q_extend.device)
        l_partial = torch.empty((split_count, total_q, head_num), dtype=torch.float32, device=q_extend.device)
        _fwd_split_kernel[(m_blocks, head_num, split_count)](
            q_extend, k_extend, v_extend, k_buffer, v_buffer,
            qo_indptr, kv_indptr, kv_indices,
            sm_scale, k_scale, v_scale, kv_group_num,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            v_extend.stride(0), v_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            o_partial, m_partial, l_partial,
            head_num,
            SPLIT_COUNT=split_count,
            Lq=Lq, Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=1, waves_per_eu=1,
            matrix_instr_nonkdim=16, kpack=2,
        )
        _combine_split_kernel[(triton.cdiv(total_q, 16), head_num)](
            o_partial, m_partial, l_partial, o_extend,
            o_extend.stride(0), o_extend.stride(1),
            total_q, head_num, split_count,
            Lv=Lv, BLOCK_DV=BLOCK_DV, BLOCK_T=16,
            num_warps=4,
        )
        return

    _fwd_kernel[grid](
```

Wait, `split_count` as constexpr SPLIT_COUNT but also passed runtime to combine — fine.

Hmm, one concern: `head_num * m_blocks < 96` — for our T=16/64 → 32 < 96 true. But careful: BLOCK_M from `_get_block_sizes_for_extend_attention` = 64.

Also `max_len_extend` could be None? Original passes to cdiv; assume int.

Now potential compile issues in split kernel:

- `chunk`/`blocks_per_split` computations with tl ints — fine.
- `for start_n in range(p_start, p_end, BLOCK_N)` where p_start, p_end are tl tensors (scalars). Triton supports range with tensor bounds? `range()` in Triton requires... In Triton, `for i in range(a, b)` with runtime a,b works (lowered to scf.for). Yes.
- `tl.multiple_of(start_n, BLOCK_N)` — start_n is loop var; ok.
- Two sequential loops with same accumulator — fine.
- `if split_id == num_splits - 1:` — runtime condition on scalar; Triton supports scalar if? `if` with non-constexpr scalar condition — Triton supports this (scf.if) as long as it's a scalar. Yes, original code uses `if ... : return` with runtime conditions, and `if found == 0`. Fine.

- In causal loop, variable names: use distinct to avoid conflicts? Reusing qk, p etc. in separate loops fine.

- `q.to(k.dtype)` in prefix; causal loop uses `tl.dot(q, k, out_dtype=tl.float32)` where q is bf16 already. Keep same.

Also note original loads k with mask `(mask_n[None,:]) & (mask_d[:,None])` — shape [BLOCK_DMODEL, BLOCK_N]. Keep.

Edge: Lv < BLOCK_DV mask for v loads — original used mask_dv. Keep.

Another check on the combine: `base = (s * total_q + offs_t) * head_num + cur_head` — offs_t is vector [BLOCK_T]; s*total_q scalar; fine.

`O_partial + base[:,None]*Lv + offs_dv` — base[:,None] [BLOCK_T,1]. Good.

Potential issue: storing `acc` (unnormalized, could be large) fp32 fine.

Precision: partial sums in fp32, combine fp32 — better than original maybe.

ULP check: "最大误差最多多 1 个 ULP" vs original? It says compared to float64 reference: RMSE ≤ 1.2× of the compared object (original kernel presumably), max error at most 1 ULP more. The failed test earlier had huge errors → logic bug. Our version should be fine numerically (same algorithm, fp32 combine).

Wait, one subtle thing: original stage-2 (causal) `qk *= sm_scale` — no k_scale. Keep exactly.

Also `row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)` keep.

Now, will `range(p_start, p_end, BLOCK_N)` where p_end < p_start... when p_start ≥ p_end loop empty — but is p_end ever < p_start? p_end = min(p_start + chunk, prefix_len); if p_start > prefix_len → p_end = prefix_len < p_start → range with stop < start → empty (Python semantics). scf.for with lb > ub → zero iterations? Triton lowers to loop; if ub < lb, trip count computed as max(0,...)? Triton computes trip count = ceil((ub-lb)/step) which could be negative → loop might run weird? Safer: p_end = tl.maximum(p_end, p_start)? Or clamp p_start = min(p_start, prefix_len)? Let me clamp: 

```
p_start = tl.minimum(split_id * blocks_per_split * BLOCK_N, prefix_len)
p_end = tl.minimum(p_start + blocks_per_split * BLOCK_N, prefix_len)
```
Then p_end ≥ p_start always. Good.

num_splits for causal: `last_split = tl.maximum((n_blocks_total + blocks_per_split - 1) // blocks_per_split, 1) - 1`. With blocks_per_split≥1. if n_blocks_total=0 → (0+bps-1)//bps = 0 → max(1,0)=1 → last=0. Good.

Now also need `num_splits` not needed elsewhere since combine loops SPLIT_COUNT.

Double-check combine handles splits where M=-inf: guarded. 

One more: `tl.exp(m - n_m)` when m=-inf, n_m=-inf → nan but guarded by where(n_m==-inf, 0, ...). tl.where evaluates both branches — exp(nan?) → -inf - -inf = nan, exp(nan)=nan, but where picks 0.0. Fine (nan discarded).

Now, does the split kernel handle `cur_seq_len_extend` etc.? We inline batch=1.

What about `qo_indptr` load: `tl.load(qo_indptr)` scalar. Fine.

Now also grid axis order for L2: (m_blocks, head_num, split_count): program_id(0)=m fastest. For m_blocks=1: order heads then splits → split0's 32 heads consecutive → good L2 reuse (4 heads share KV). 

Now also think: is `head_num * m_blocks < 96` the right trigger, or should we also require prefix large? If prefix tiny, split adds overhead but correctness fine. The 3 benchmark cells all have prefix 32768. Fine.

Also should we bump `num_warps`? Keep 4.

Let me also double check `_fwd_split_kernel` signature arg order matches call. I'll write carefully.

Also `kpack=2`, `matrix_instr_nonkdim=16`, `waves_per_eu=1` — these are AMD-specific options used in original; include for consistency? They might affect compile. Keep same as original for split kernel. For combine kernel, plain num_warps=4.

Potential problem: `tl.dot` with BLOCK_M=64... fine.

One more consideration: `o_partial` size: split_count × total_q × head_num × Lv fp32 = 4×256×32×128×4 = 16MB for T=256 (not used) — for T=64: 4×64×32×128×4=4MB. Allocation per call — torch.empty cheap. Fine.

Also `device=q_extend.device`.

Now also think about whether we should ALSO handle batch_size==1 but max_len_extend large... fine.

Let me now also sanity check the previous failure: "新1-前缀4095" — new tokens=1. Our split handles T=1: m_blocks=1, BLOCK_M=64. mask_m row0 only. Causal loop: cur_block_m_end = min(1, 64)=1 → 1 iteration, mask causal row0 col0. Fine.

Prefix 4095: n_blocks_total = ceil(4095/64)=64; blocks_per_split = ceil(64/4)=16; num_splits=4. Each split 16 blocks=1024 tokens; last block of split3 masked to 4095. Good.

Now write final answer with two SEARCH/REPLACE blocks. Keep explanation 1-2 sentences.

Also mention: 体检 expectation? They said "改完，先体检" — but we just submit diff; they run checks. Provide brief note on expected shared memory? Not required. Keep short.

Let me write the code.

Block 1: insert kernels. Anchor:

```
def extend_attention_fwd(
    q_extend,
    k_extend,
```
This appears once. Replace with new kernels + same lines.

Actually inserting ~200 lines in one block is fine.

Block 2: launcher replacement.

Check original launcher text exactly:

```
    compact_q_tiles = _compact_extend_q_tiles_per_head(
        batch_size, max_len_extend, BLOCK_M, extend_seq_lens_cpu
    )
    use_compact_tile_grid = compact_q_tiles is not None
    if use_compact_tile_grid:
        grid = (compact_q_tiles, head_num)
    else:
        grid = (batch_size, head_num, triton.cdiv(max_len_extend, BLOCK_M))

    _fwd_kernel[grid](
```

Replace with added branch.

Now write split kernel fully:

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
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
    O_partial,
    M_partial,
    L_partial,
    head_num,
    SPLIT_COUNT: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_block_m = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)

    q_start = tl.load(qo_indptr)
    q_len = tl.load(qo_indptr + 1) - q_start
    if cur_block_m * BLOCK_M >= q_len:
        return
    prefix_start = tl.load(kv_indptr)
    prefix_len = tl.load(kv_indptr + 1) - prefix_start
    cur_kv_head = cur_head // kv_group_num

    offs_d

Considering the limited time by the user, I have to give the solution based on the thinking directly now.