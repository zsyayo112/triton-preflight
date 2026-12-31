The missing kernels need to be defined. I need to add `_fwd_split_kernel` and `_combine_split_kernel`.

Let me write them carefully.

Design:
- `_fwd_split_kernel`: grid (m_blocks, head_num, split_count). Each program handles prefix range [split_start, split_end) computed from cur_seq_len_prefix split into split_count aligned chunks. Plus the causal part handled by the last split only.

Wait, causal part: the causal stage 2 depends on q rows in this block; for split path, only split == SPLIT_COUNT-1 does the causal part. That's fine correctness-wise.

Actually simpler: each split handles a prefix range; the last split also does the causal loop. Then combine.

Partial outputs: acc fp32 [BLOCK_M, BLOCK_DV], m (e_max), deno.

Combine: for each query row, compute max of m, rescale, sum.

Let me write.

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh, stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    o_partial, m_partial, l_partial,
    head_num,
    SPLIT_COUNT: tl.constexpr,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
```

o_partial layout: (split_count, total_q, head_num, Lv) so stride = split * total_q*head_num*Lv ... pass total_q? Use head_num, Lv... I'll compute offsets with strides passed. Simpler: pass stride_op_s, stride_op_t, stride_op_h. Let me just compute inside: o_ptr + ((split_idx * total_q + t) * head_num + h) * Lv + d. Need total_q. I'll pass total_q as arg. Actually m_partial and l_partial have shape (split, total_q, head_num). Let me pass `total_q`.

Let me write it.

Grid: (m_blocks, head_num, split_count). program_id(0)=m block, (1)=head, (2)=split.

Split ranges: cur_seq_len_prefix = P. Split into SPLIT_COUNT chunks aligned to BLOCK_N: nblk = cdiv(P, BLOCK_N); per = cdiv(nblk, SPLIT_COUNT); start = split*per*BLOCK_N; end = min(P, start+per*BLOCK_N). If start >= end and not last split -> still need to write zeros with m=-inf. Combine handles m=-inf via exp fine as long as deno=0. Let's handle: if all m are -inf → deno_safe. Combine: global max = max over m; if -inf, set to 0 and result 0.

Actually careful: writing acc=0, m=-inf, l=0 for empty splits, combine handles.

Also causal part must not be masked by prefix. Fine.

Now note: for the split path, only triggered when head_num*m_blocks < 96. In the test shapes: 32 heads, Lq=128 → BLOCK_M=64. For new tokens 16: m_blocks=1, 32*1=32 <96 → split_count = cdiv(96,32)=3. 64 tokens: m_blocks=1 → 3. 256 tokens: m_blocks=4 → 32*4=128 ≥ 96 → no split, uses original path. Hmm the test includes 256. That's fine, it gets 1.0 from... no, it uses original kernel with maybe tuning. Actually for 256 we might want speedup too. But we're at 4 rounds already; the task says get correct first.

Wait, but there's an important issue: with BLOCK_M=64 and only 16 new tokens, 48 of 64 rows wasted. And the prefix work: 32768 tokens × 64 rows... For Lq=16: m_blocks=1. The work is head_num(32) × prefix. That's the dominant cost. Splitting into 3 gives 96 programs. Each does 32768/3 ≈ 10923 KV tokens. Memory bound: total KV read = 32768 × 8 kv heads × 128 × 2 bytes × 2 (K and V) = 134 MB. At 794 GB/s → 169 µs. With 32 programs only 32 of 96 CUs busy → ~3x slower. So split to 3 → good.

But actually better: with kv_group_num=4, we could split on kv head dimension... no, heads=32 query heads mapping to 8 kv heads. Each kv head's data is read by 4 query heads → L2 should catch. With 32 programs reading distinct (kv_head) → 8 distinct KV blocks each read 4 times. Fine.

Hmm, but for BLOCK_M=64 with 16 real rows, the dot is 64x64x128 — wasteful but it's memory bound anyway.

Actually better idea for speed: for small Lq, use BLOCK_M = next_pow2(Lq)? But BLOCK_M affects grid. Let's keep BLOCK_M=64 for now but maybe reduce to 16 for Lq<=16? That reduces register/compute but not memory. Memory bound → doesn't matter much. Actually smaller BLOCK_M reduces the amount of... no, K/V loading is the same. So keep 64.

Let me also worry: num_warps=4 with BLOCK_M=64, BLOCK_DMODEL=128, BLOCK_N=64. Shared mem: k tile 128x64 bf16 = 16KB, v tile 64x128 = 16KB → 32KB with 1 stage. OK, reported 16384 bytes.

Now, one more: the reported health check said "gfx1100 32x8x128:4096:64:4 要 16,384 字节" — that's from some other grid config presumably.

Let me now also reconsider: is split needed at all for 256? head*m_blocks = 128 ≥ 96. Could raise threshold to 192 so 256 also splits (split_count = cdiv(192,128)=2). Hmm, but that halves per-program work and doubles programs to 256 → more waves. Marginal. Actually with 128 programs on 96 CUs, we get 1.33 waves — poor tail. Splitting to 2 → 256 programs = 2.67 waves. Not obviously better. But memory-bound kernels benefit from more concurrency. Let's set threshold higher, like 128 programs → split so total programs >= 192? Let me use: target = 192; if head_num*m_blocks < target: split_count = min(cdiv(target, head*m_blocks), ...). Hmm risky for correctness? No, correctness is fine.

But careful about over-splitting: more splits = more partial buffer traffic. o_partial is (split, total_q, head, Lv) fp32: for 256 tokens × 32 × 128 × 4 = 4 MB per split. Writing + reading that is 8MB extra vs KV 134MB. Fine.

Let me be conservative: threshold 96 as currently. Just make it work. Actually let's improve a bit: use target 96 but also allow splitting when head*m_blocks == 96..128? I'll keep simple.

Hmm, but "结果不许变差" and score is geomean of 3 cells including 256. For 256, original path: grid (1, 32, 4) = 128 programs. That's already decent. Fine.

Now also for 16 and 64 tokens with 32 heads: 32 programs → split 3 → 96 programs.

Let me write the combine kernel.

```python
@triton.jit
def _combine_split_kernel(
    o_partial, m_partial, l_partial, O_Extend,
    stride_obs, stride_oh,
    total_q, head_num, split_count,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr, BLOCK_T: tl.constexpr,
):
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = tl.arange(0, BLOCK_DV)
    mask_t = offs_t < total_q
    mask_d = offs_d < Lv
    m_base = (offs_t * head_num + h)
    # iterate splits
    m_run = tl.full([BLOCK_T], float("-inf"), tl.float32)
    for s in range(0, split_count):
        ms = tl.load(m_partial + s * total_q * head_num + m_base, mask=mask_t, other=float("-inf"))
        m_run = tl.maximum(m_run, ms)
    m_safe = tl.where(m_run == float("-inf"), 0.0, m_run)
    acc = tl.zeros([BLOCK_T, BLOCK_DV], tl.float32)
    deno = tl.zeros([BLOCK_T], tl.float32)
    for s in range(0, split_count):
        ms = tl.load(m_partial + s*total_q*head_num + m_base, mask=mask_t, other=float("-inf"))
        ls = tl.load(l_partial + s*total_q*head_num + m_base, mask=mask_t, other=0.0)
        w = tl.exp(ms - m_safe)  # -inf -> 0
        acc += tl.load(o_partial + ((s*total_q + offs_t[:,None])*head_num + h)*Lv + offs_d[None,:],
                       mask=mask_t[:,None] & mask_d[None,:], other=0.0) * w[:, None]
        deno += ls * w
    deno_safe = tl.where(deno == 0.0, 1.0, deno)
    tl.store(O_Extend + offs_t[:,None]*stride_obs + h*stride_oh + offs_d[None,:],
             (acc/deno_safe[:,None]).to(O_Extend.dtype.element_ty),
             mask=mask_t[:,None] & mask_d[None,:])
```

Note: o_partial stores acc already scaled? In split kernel, acc accumulates p@v with rescaling. m = e_max, l = deno. Combine: sum_s acc_s * exp(m_s - M) / sum_s l_s * exp(m_s - M). Yes correct.

Careful: exp(ms - m_safe) where ms = -inf gives 0. Good. But if m_s = -inf and m_safe = 0 → exp(-inf)=0. Good.

Also -inf - -inf = nan, but m_safe is 0 when m_run==-inf, so fine.

Grid for combine: (cdiv(total_q, 16), head_num). BLOCK_T=16, BLOCK_DV=128 → tile 16x128 fp32 acc = 8KB registers... 2048 floats / (4 warps*64 lanes... ) fine.

Now the split kernel body. Note the store: I store o_partial without transpose (row-major over [m, d]).

Also need `num_splits` computed to avoid empty. Let me compute inside kernel:
```
nblk = (cur_seq_len_prefix + BLOCK_N - 1) // BLOCK_N
per = (nblk + SPLIT_COUNT - 1) // SPLIT_COUNT
start_n0 = split_id * per * BLOCK_N
end_n = tl.minimum(cur_seq_len_prefix, start_n0 + per*BLOCK_N)
```

Then loop start_n from start_n0 to end_n.

Store partials with mask_m.

Also handle rows where mask_m false: they store garbage but combine only reads rows < total_q. Fine, but the store must be masked to not write out of bounds: mask = mask_m[:,None] & mask_dv[None,:].

Let me set m_partial/l_partial stores: offset = (split_id*total_q + row)*head_num + cur_head, mask=mask_m.

Need total_q in kernel. I'll pass it.

Now the last split also does causal. But what if SPLIT_COUNT splits and the causal part is big? For our case prefix 32768 and causal ≤ 64, negligible.

Also edge: if cur_seq_len_prefix == 0, nblk=0, per=0, start_n0=0, end_n=0, loop empty. Good.

Let me write the code.

Also need to handle: `tl.load(kv_indices + cur_seq_kv_start_idx + start_n + offs_n, ...)`.

Now writing the full insertion. I'll add the two kernels after `_fwd_kernel`.

One concern: `waves_per_eu`, `matrix_instr_nonkdim`, `kpack` are AMD-specific launch opts; fine on gfx1100.

For combine kernel, num_warps=4, BLOCK_T=16 — maybe num_warps=2 better. Keep 4.

Also `_fwd_split_kernel` num_stages=2 as mentioned earlier for pipelining. Shared mem: with 2 stages K and V tiles = 64KB > 65536? K tile 128x64 bf16 = 16KB, V tile 64x128 = 16KB, per stage 32KB → 2 stages = 64KB. Limit 65536. Tight. The health check reported 16384 for num_stages=1 presumably. Hmm 16384 = one 128x64 bf16 tile. Let me use num_stages=2 → 65536? Risky. Let me keep num_stages=1 to be safe on the shared memory limit, or use BLOCK_N=32 with stages... Actually pipelining helps memory-bound a lot.

Hmm. Let's think: Triton on AMD pipelines loads into shared memory (for the dot operands). With num_stages=1, no double buffering. Reported 16384 bytes means only one buffer allocated (K or V). Actually q is 64x128 = 16KB too. Hmm, maybe q stays in registers.

Let's try num_stages=2: needs 2× (K 128×64×2 = 16KB) + 2× (V 64×128×2=16KB) = 64KB. Plus maybe q 16KB → 80KB > 64KB. Too much.

Reduce BLOCK_N to 32 with num_stages=2: K 128×32×2=8KB, V 32×128×2=8KB → 16KB/stage → 32KB + q 16KB = 48KB. Fits. But BLOCK_N=32 means more loop iterations; fine.

Alternatively keep BLOCK_N=64, num_stages=1. Given it's purely memory-bound with 96 programs, latency hiding matters. But the gather from kv_indices is random-access into the buffer — actually kv_indices for a random permutation → each 64-token block reads 64 random 256-byte rows (8 heads×128×2 = 2048 bytes per slot per... wait stride_buf_kbs = 8*128 = 1024 elements = 2048 bytes). Reading 128 contiguous bf16 = 256 bytes from a random slot. That's poor coalescing? 256 bytes contiguous is 2 cache lines (128B each). OK.

Actually the whole KV per slot per head is 2048 bytes; we read a 256-byte slice. Fine.

Given memory bound at 794 GB/s and 134MB total → 169µs minimum. With random access, maybe less. Latency hiding: use num_stages=2 with BLOCK_N=32? Or just rely on many programs (96 programs, each 4 warps = 384 warps over 96 CUs → 4 warps/CU, low occupancy). Hmm, W7900 CU can hold many waves.

Better: increase parallelism more. Instead of relying on num_stages, split more aggressively. But partial buffer cost grows.

Let me reconsider: the real bottleneck for 16-token case: 32768 prefix × 8 kv heads × 2 (K,V) × 128 dim × 2 bytes = 134MB. But we launch 32 heads × 1 m_block; each of the 4 heads in a group reads the same KV. With L2 (W7900 has 6MB? Actually 8MB Infinity Cache), the 4x reuse helps if they're co-scheduled.

With split 3 → 96 programs. Each reads 32768/3 × 256B × 2 = 5.6MB. 96 programs → good.

Alternatively split more, e.g., split_count = 6 → 192 programs. Let's make target 192? partial buffer for 16 tokens: 6 × 16 × 32 × 128 × 4 = 1.5MB. Trivial. For 64 tokens: 6×64×32×128×4=6MB. Fine.

I'll set target = 192 and split_count = cdiv(192, head*m_blocks) capped at... let's cap at 32.

Hmm but over-splitting hurts the causal (last split) imbalance: last split does prefix/6 + causal. Minor.

Let's use target = 192.

Actually for 256-token case: head*m_blocks = 128 < 192 → split_count = 2 → 256 programs. Each program handles half the prefix + the causal part for the last. Reasonable.

Hmm, but risk: it may be slower than original. Original for 256: 128 programs, no partial buffer. Adding split=2 gives 256 programs on 96 CUs = 2.67 waves vs 1.33 waves. Both are "bad" in wave-quantization terms but memory bound... Total work same. With 128 programs each CU gets ~1.33 programs; imbalance. With 256, 2.67. Hmm.

Risky. Let me be more careful: set the condition to only split when head*m_blocks < 96, as in current code (which was the "fastest" version presumably). Then 256 → original path → 1.00x, and 16/64 → split. Geomean would be (3×3×1)^(1/3)... if split gives 3x.

Actually we can also improve the 256 path separately by tuning num_warps/BLOCK_M. Let's leave it.

Hmm, but we want geomean up. Let's just get correctness first, then tune.

Decision: keep threshold 96, split_count = cdiv(96, head*m_blocks). For 16 tokens: cdiv(96,32)=3.

Hmm, 96 programs on 96 CUs is exactly 1 wave if each program is 1 "CU unit". With num_warps=4 → 4 waves per CU. Reasonable.

Actually maybe split_count = cdiv(96,32) = 3 gives 96. Good.

Now write code.

One more: BLOCK_M=64 but Lq=16 → q rows 16. The dot 64x64x128 wastes 4x compute. Since memory bound, ok. But register pressure. Fine.

Let me write.

Also must ensure `o_partial` dtype fp32 and combine stores to o_extend with proper dtype cast.

Let me now produce the diff: insert two kernels before `def extend_attention_fwd`.

I'll do a SEARCH block on:
```
def extend_attention_fwd(
    q_extend,
```
That appears once. Good.

Let me write the kernels carefully with correct Triton syntax.

Potential issue: `tl.load(o_partial + ...)` where index computed with int64? total_q*head_num*Lv could be large but for these sizes fine. Use int32 default; o_partial size = split*total_q*head*Lv. For 256 tokens: 2*256*32*128 = 2M. Fine.

Let me write.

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
    o_partial,
    m_partial,
    l_partial,
    total_q,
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
    cur_kv_head = cur_head // kv_group_num

    cur_seq = 0
    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx
    ...
```
batch==1 guaranteed by caller. I'll pass cur_seq=0 hardcoded but better to keep generic: use tl.program_id? grid is 3D (m, head, split) so no batch axis. Caller guarantees batch_size==1.

offs_m etc.

Then:
```
    n_blk_prefix = (cur_seq_len_prefix + BLOCK_N - 1) // BLOCK_N
    blk_per_split = (n_blk_prefix + SPLIT_COUNT - 1) // SPLIT_COUNT
    prefix_start = split_id * blk_per_split * BLOCK_N
    prefix_end = tl.minimum(cur_seq_len_prefix, prefix_start + blk_per_split * BLOCK_N)
```
Types: ints, fine.

Loops with `range(prefix_start, prefix_end, BLOCK_N)`.

Then causal if split_id == SPLIT_COUNT - 1.

Note stage-2 loop uses `start_n` again — separate scope but same name in same function; Triton might complain. Rename to `start_c`.

Store partials.

Let me write final code.

For `q` dtype: q loaded as bf16 (from q_extend). In stage1 original code does `tl.dot(q.to(k.dtype), k)`. Do same.

Write it out.

Also `re_scale` initial: e_max = -inf, re_scale = exp(-inf - n_e_max) = 0. Good, matches original.

Let me write.

Now the shared memory: I'll keep num_stages=1, num_warps=4.

Let me produce final answer.

Combine kernel grid: (cdiv(total_q, BLOCK_T), head_num) with BLOCK_T=16. For total_q=16: 1×32 = 32 programs. Small. Fine.

Write the diff.

Also `m_partial`/`l_partial` need to be initialized for rows with mask_m false? Not read. OK.

One thing: for rows where mask_m is true but the whole prefix empty and no causal → deno 0 → deno_safe 1, acc 0 → output 0. Original kernel does the same (no_kv). Good.

But careful in combine: w = exp(ms - m_safe); if all splits have ms=-inf then m_safe=0, w=0, deno=0 → 0. Good.

Final code.