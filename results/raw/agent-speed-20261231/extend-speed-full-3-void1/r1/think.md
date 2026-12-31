We need to optimize this Triton attention prefill kernel for RDNA3 (W7900). Key issues:

- For new tokens = 16 or 64, grid is 1×32 heads = only 32 workgroups. The GPU has 96 CUs. So we're massively underutilizing. The main cost is reading KV history (32768 tokens × 8 kv heads × 128 dim × 2 bytes × 2 (K and V) = 32768*8*128*2*2 = 128 MB... let's compute: 32768 × 8 × 128 × 2 bytes = 67,108,864 bytes per K buffer; ×2 (K and V) = 134 MB. At 794 GB/s that's ~0.17 ms. Original takes 3.1 ms, only 43 GB/s effective. So we're way off bandwidth — compute bound due to small grid and spills.

Optimization: split the KV sequence dimension across multiple programs (flash-decoding style split-K), then combine. Grid becomes (split_k, batch, head) with 32 heads × say 8 splits = 256 workgroups. Each program computes partial (acc, deno, e_max) and writes to workspace, then a second kernel combines. That allows parallelizing over 32k history.

Alternatively use smaller BLOCK_M... but the main bottleneck for 16 new tokens: only 32 blocks, each doing 32768/BLOCK_N iterations with BLOCK_N=64 → 512 iterations of dot(16×128 × 128×64)... tiny tiles, poor utilization, register spills.

Plan: implement split-KV (flash decoding). For batch_size=1 with long prefix, launch grid (num_split, head_num). Each split handles a chunk of prefix + the causal extend part handled by split... careful: causal part within extend. Design:

Simplest approach: total KV work for a query block = prefix + extend (causal). Split prefix into SPLIT_K chunks; the extend part is small (≤256 tokens) and can be handled by... each split handling its own prefix chunk, and one designated split (the first, split 0) also handling the causal extend part. Then a combine kernel reduces.

Precision: must be within 1.2x RMSE of original vs float64 ref, max error +1 ULP. Hmm, "最大误差最多多 1 个 ULP" — that's tricky. Combining partial softmax results in fp32 should be fine, actually likely more accurate. But order of summation changes → results differ slightly. The tolerance is presumably relative to fp32 accumulation differences; typical grading: compare against float64 reference; RMSE vs float64 reference must be ≤1.2× original's RMSE. Since we accumulate in fp32 same as original, splitting into chunks and combining should be comparable or better. Max error +1 ULP... ULP of what — probably of float32 output? Risky but standard flash-decoding should be acceptable. Actually with bf16 inputs, exp computed... original uses tl.exp in fp32. Split version: partial results stored in fp32, combined in fp32. Differences arise from rescaling order. Should be fine.

Alternative simpler speedup without new kernels: increase parallelism by splitting KV heads? No, 8 kv heads × group 4 → 32 q heads already used.

Another approach: split along kv within the same kernel using atomics? Messy. Two-kernel approach is standard.

Also for the 256 case: grid 4 blocks × 32 heads = 128 workgroups > 96 CUs, so somewhat occupied, but each program does 512+ iterations. Splitting into e.g. 4 splits gives 512 workgroups.

Design details:

Kernel 1: `_fwd_kernel_split` — same as _fwd_kernel but with a `SPLIT_KV` chunking: each program handles prefix range [split_id * chunk, ...). Compute partial acc (fp32), deno, e_max, store to workspace tensors: partial_out [num_tokens_total, head_num, SPLIT_K, head_dim], partial_lse... simpler: store m (e_max) and deno and acc.

Grid: (batch, head, SPLIT_K) or flattened. For batch>1 with varying lengths, chunk sizes per sequence: chunk = cdiv(prefix_len, SPLIT_K). Splits beyond a sequence's needs just write deno=0/acc=0 (or skip writing and combine handles). Simpler: each program always writes its partial with deno possibly 0; combine kernel loops over SPLIT_K.

Also extend part: assign to split 0.

Combine kernel: for each (token, head): read SPLIT_K partials, compute global max, weighted sum. Grid (batch*?, head)... The number of query tokens varies. We can launch grid (total_q_tokens, head) with one program per token per head: total tokens up to 256, heads 32 → 8192 programs, each loops SPLIT_K small vectors of dim 128. That's fine but tiny work per program; fine.

Actually simpler: fold combine into one program per (token, head) with BLOCK_DV loop.

But wait — rule 3: allowed to call in launch code: things in original file, own definitions, torch.empty/zeros/etc. We can define our own wrapper kernels and helper functions. We can allocate workspace with torch.empty.

Condition for using split path: only when beneficial — e.g., batch_size==1? Actually works generally, but keep it simple: use split path when prefix is long and grid small. Rule 4: other shapes must be correct, but can fall back to original kernel (1.00×). So we can restrict split path to the tested shapes: batch_size==1, Lq==Lv, prefix long, maybe causal. Actually batch_size could be >1 too but let's just handle general with care or fallback.

Let me restrict: use split path when batch_size == 1 and Lv == Lq and cur prefix > some threshold? The tests: 1 request, bf16, 32 q heads, 8 kv heads, dim 128, prefix 32768. Keep general-ish: use when batch_size small... Let's just use when batch_size == 1 (grid small anyway). Hmm but with batch>1 and long prefix, original grid may be fine. Keep fallback.

SPLIT_K choice: want total workgroups ≥ 96×(some factor). heads=32, so SPLIT_K=8 → 256 programs. Each handles 4096 prefix tokens. With BLOCK_N=64: 64 iterations. Good. Maybe SPLIT_K=16 → 512 programs, each 2048 tokens. Given RDNA3 96 CUs, 256 programs gives ~2.67 waves. Choose SPLIT_K=8.

Actually also consider BLOCK_M: for 16 new tokens, BLOCK_M=64 wastes 48 rows. The kernel uses next_power_of_2(Lq) for BLOCK_DMODEL=128 fine. BLOCK_M=64 with 16 tokens → dot 64×64. tl.dot min M for wgmma... on RDNA3 (CDNA? no, RDNA3 uses wgmma mtia). Triton on gfx1100: tl.dot requires M,N,K ≥16. BLOCK_M=64 with 16 valid rows still computes 64. Could reduce BLOCK_M to 16? dot [16,128]x[128,64]. That reduces work 4×. But register pressure/spills... spills 106 vector regs currently. Hmm.

For 16 tokens: BLOCK_M=16 would compute dot 16×64×128 per iter — quarter of FLOPs. Combined with split-K 8, total compute drops a lot. But memory reads dominate ideally: each split reads distinct KV chunk once; total KV read = full 134MB regardless (plus extend part read once by split0). At 794 GB/s → 0.17 ms. So we have huge headroom; compute efficiency matters.

Choose BLOCK_M = min(64, next_pow2(max_len_extend))? For 16 → 16; 64 → 64; 256 → 64. Fine.

num_warps: with BLOCK_M=16, BLOCK_N=64, D=128: tiles small; 4 warps? On RDNA3, warp = 64 lanes (wavefront64?) Actually Triton on RDNA uses wave32/wave64. num_warps=4 typical. Keep 4.

Register spills: 106 VGPR spills currently. With BLOCK_M=16 maybe less. We can't check without running? The task says "先体检（不上卡，编一遍，告诉你要多少共享内存、溢出多少寄存器）" — we report; the harness compiles? Actually the user says after each change, we do health check, correctness, timing; "停在哪一关，会告诉你原因" — the environment will tell us. But we can't run locally; we just produce the diff and they run it. Actually the conversation: we submit changes, user runs tests and reports back. This is a single turn? We respond with the change blocks; presumably next user message gives results. We should just produce the best first attempt.

Let me now write the code.

Structure:

Add new kernel `_fwd_kernel_splitk` (modified copy) and `_combine_kernel`, plus dispatch in extend_attention_fwd.

Simpler: modify _fwd_kernel to add constexpr SPLIT_KV and optional outputs; but cleaner to write new kernels to avoid breaking original path.

Let me write:

```python
@triton.jit
def _fwd_kernel_split(
    Q_Extend, K_Extend, V_Extend,
    O_Extend,           # used only when SINGLE_SPLIT? not needed
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    strides...,
    Partial_O, Partial_Deno, Partial_EMax,   # workspace
    SPLIT_K: tl.constexpr,
    ... constexprs ...
):
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    split_id = tl.program_id(2)
```

Wait for batch_size=1 grid (1, 32, SPLIT_K). Fine general too.

Each program: compute prefix chunk [lo, hi) where lo = split_id * chunk, hi = min(lo+chunk, prefix_len). chunk = cdiv(prefix_len, SPLIT_K) — but prefix_len is runtime; use tl.cdiv(cur_seq_len_prefix, SPLIT_K).

Also if split_id == 0, also do the causal extend stage (same as stage 2). Hmm, but that unbalances: split 0 does chunk + extend. For 256 tokens, extend part = 256 causal ~ half of 256... BLOCK_M=64 → 4 blocks each ≤256 causal tokens; comparable to a chunk of 4096? No, much smaller. Fine.

Alternatively distribute extend across splits too, but causal structure complicates. Keep split0 does extend.

Store partials: layout [total_q_tokens, head, SPLIT_K, dim]? For combine, per (token, head) we read SPLIT_K × dim contiguous. Let's allocate Partial_O shape (total_tokens, head_num, SPLIT_K, BLOCK_DV?) Use Lv padded? Use Lv exactly with stride. Allocate torch.empty((total_q, head, SPLIT_K, Lv), fp32). Partial_Deno/EMax shape (total_q, head, SPLIT_K) fp32.

In kernel: offs_o indexing: (token)*stride... compute strides directly: Po layout contiguous: offset = ((token * head + cur_head) * SPLIT_K + split_id) * BLOCK_DV + offs_dv. Use mask_dv.

Store e_max and deno unconditionally (even if this split has empty chunk, e_max=-inf, deno=0).

Combine kernel: grid (total_q_tokens, head_num). Each program loads SPLIT_K values of m and deno, computes global max, weights, loads partial O (SPLIT_K, BLOCK_DV), weighted sum, divide by total deno, store to O_Extend[token, head, :].

Handle no_kv: deno==0 → output 0 (matching original behavior: deno_safe=1, acc=0 → 0). Original outputs 0 when deno 0 (can that happen? only if no kv at all). Keep: if total deno == 0 → store 0.

Numerics: weights = exp(m_i - m_global); acc_total = sum(w_i * acc_i); deno_total = sum(w_i * deno_i). exp(-inf - m) = 0, times acc 0 fine; but if all -inf → m_global=-inf → exp(nan?) exp(-inf - (-inf)) = exp(nan) = nan. Guard: m_global_fixed = where(m_global==-inf, -1e20? ) Actually if deno total 0 we output zeros anyway; but nan*0? w=exp(-inf - -inf)=exp(nan)=nan; nan*acc(0)=nan; sum nan. So guard m_global = max(m_global, -1e20) similar to original? Original uses row_max_fixed -1e20 then p=exp(qk - n_e_max) with qk=-inf gives exp(-inf+1e20)... hmm -inf - (-1e20) = -inf → 0. OK. In combine: m_g = tl.max(m_i); m_g = tl.where(m_g == -inf, -1e20... but wait weights exp(m_i - m_g): for m_i=-inf → 0. For all -inf, m_g fixed to -1e20? exp(-inf +1e20)=0? -inf - (-1e20) = -inf → 0. Good, all weights 0, deno_total 0 → store zeros.

Precision: fine.

Now which shapes take split path? Use when batch_size == 1 and Lv == Lq and prefix > 0? Also need Lv == Lq for BLOCK_DV==BLOCK_DMODEL; combine uses Lv. Actually could support Lv≠Lq too since separate partial dims. Keep condition: Lv == Lq and batch_size == 1 (and maybe kv_indices dtype whatever). Also prefix ≥ some size e.g. 2048 to benefit; small prefix → original.

Also handle empty prefix (cur_seq_len_prefix == 0): splits would have chunk=0; only extend matters. Then just use original kernel (prefix 0 → original grid small but fast anyway). Condition prefix >= threshold.

Now BLOCK_M for split path: choose based on max_len_extend: min(64, next_power_of_2(max_len_extend)). For 16 → 16. Hmm but is BLOCK_M=16 with num_warps=4 efficient on RDNA3? dot 16×128 by 128×64. The mtia instruction is 16×16×16 or 16×16×32? wgmma m16n16k16. Fine.

Alternatively keep BLOCK_M=64 always for simplicity? For the 16-token case, compute 4× more FLOPs but memory bound anyway? Let's estimate: with SPLIT_K=8, 256 programs on 96 CUs. Each program reads chunk 4096 tokens ×128×2B×2 = 2MB. Total 134MB. Compute: per program with BLOCK_M=64: 512/8=64 iterations × (2 dots of 64×64×128) = 64×2×2×64×64×128 ≈ 134 MFLOP... total ×256 programs? No—total compute = tokens_q_rows_padded(64) × kv(32768) × dim × 2 dots × 2 × heads... = 64×32768×128×4×32 = 34 GFLOP. RDNA3 W7900 bf16 ~ 122 TFLOPS (double rate)... theoretical 0.28 ms. With BLOCK_M=16: 8.6 GFLOP → 0.07ms. Memory 0.17ms floor. So BLOCK_M=16 helps balance. For 16-token case choose BLOCK_M=16? But grid for stage... single block covers all 16 tokens, mask fine.

But careful: spills. BLOCK_M=16, BLOCK_N=64, D=128: q tile 16×128 fp... registers: acc 16×128 fp32 = 2048 regs per program /... per wavefront. With 4 warps (wave64? on RDNA3 Triton uses wave64? I think num_warps=4 → 4 wavefronts of 64 = 256 lanes). acc 16×128=2048 floats /256 lanes = 8 regs/lane. Fine. k tile 128×64 bf16 = 8192 /256 = 32 regs. qk 16×64 = 1024/256=4. v 64×128 = 32 regs. Should fit.

Let me also consider increasing BLOCK_N to 128 for fewer iterations? Keep 64.

num_stages: original uses 1. For split kernel, software pipelining (num_stages=2) could help latency hiding, but shared memory: k tile 128×64×2 = 16KB, v tile 64×128×2=16KB; ×2 stages = 64KB > 65536 limit? Exactly at limit. Keep num_stages=1? Original achieved 16384 bytes shared. Hmm with num_stages=2 it'd be 65536, right at cap — risky. Keep 1. Actually could try 2 later.

Actually wait: original reports 16384 bytes shared = q(64×128×2=16KB)? Probably k tile. Fine.

Now write the split kernel. To reduce code duplication maybe parametrize _fwd_kernel, but safer to write standalone new kernel plus combine kernel, and dispatch. Also need helper for block sizes.

Let me write the full new code:

```python
def _get_block_sizes_for_extend_attention(Lq, Lv):
    return triton.next_power_of_2(Lq), triton.next_power_of_2(Lv), 64, 64, 4
```
Keep.

New split kernel:

```python
@triton.jit
def _fwd_kernel_splitkv(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    Partial_O, Partial_Deno, Partial_EMax,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    SPLIT_K: tl.constexpr,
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

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (cur_block_m... 
```

Wait: grid axis 2 is split; but BLOCK_M blocks along extend? With split path, extend part handled by split 0 entirely — need all extend tokens. If extend > BLOCK_M, split 0 would need loop over m-blocks. Tested max_len_extend ≤256; BLOCK_M=64 → 4 m-blocks. Option: grid (batch, head, SPLIT_K) and inside, split 0 loops over m blocks? That serializes. Alternative: keep grid axis for m-blocks too: grid (batch, head, SPLIT_K * num_m_blocks)? Complicates.

Simpler: grid = (batch, head, SPLIT_K), and each program handles ALL extend rows via loop over m blocks for split 0... messy.

Alternative cleaner design: grid (batch, head, SPLIT_K) where each split handles a chunk of the FULL kv space? The causal extend part: split s handles extend rows where... Standard flash-decoding for prefill causal: treat total kv per row = prefix + extend. Row r (0..L-1) attends prefix + 0..r. If we split the prefix into SPLIT_K chunks and give the "extend" work to... hmm.

Alternative: make split dimension cover prefix chunks AND give split 0 the extend, with extend rows processed in an inner loop over m blocks (only split 0 does, others skip). For 256 extend tokens and BLOCK_M=64: split0 does chunk(4096) + 4 m-blocks of ≤256 kv → adds ~256×... negligible. OK, inner loop over m-blocks for extend.

But then Partial_O layout per (token, head, split): token index = cur_seq_extend_start_idx + row. For split0, loop m blocks: rows mb*BLOCK_M + offs_m. We can just run the stage-2 loop inside `for mb in range(0, cdiv(extend, BLOCK_M))`. Runtime loop bound fine.

Actually simpler: choose BLOCK_M = next_power_of_2(min(extend_len, 256))? For 256 extend, BLOCK_M=256: q tile 256×128 — registers heavy (256×128 fp32 acc = 32768/256 lanes=128 regs). Spills. No.

Inner loop it is. Or... alternative: grid axis 3D: (batch, head, SPLIT_K) where split 0..SPLIT_K-2 handle prefix chunks, and additionally have extra programs for extend m-blocks: total axis2 = SPLIT_K + num_m_blocks? Let's do: axis2 size = SPLIT_K + MB where MB = cdiv(extend, BLOCK_M). If split_id < SPLIT_K: prefix chunk. Else: m-block index = split_id - SPLIT_K, handles causal extend for that m block (no prefix). Each program writes partials for its rows. Then combine sums over SPLIT_K+MB partials. 

That's elegant: no inner loops, load balanced-ish. Grid: (batch, head, SPLIT_K + MB). For 256: 32×(8+4)=384 programs. For 16: MB=1, 32×9=288.

But programs with MB part: their chunk of work is causal extend only. Fine.

Combine kernel sums over NPART = SPLIT_K + MB.

Store partials always. Partial_O shape (total_q_tokens, head, NPART, Lv) fp32. total_q_tokens = qo_indptr[-1]? We know q_extend.shape[0]. Use that.

Wait but for batch>1 with different lengths, partial slots for tokens beyond... every token gets exactly NPART partials (each m-block program writes its rows; masked rows? rows beyond extend don't exist). MB covers exactly extend tokens; last m-block may have partial rows (masked store: only store valid rows? we can store full BLOCK_M rows but token indices beyond sequence belong to next sequence!). Careful: masked rows would write into other sequences' partial buffers. Use mask on store (mask_m), and in combine, deno for invalid... all rows of a sequence are covered by exactly one m-block; masked rows within a block aren't stored. Combine reads per-token, so only valid tokens read. Fine — store with mask_m.

Prefix-chunk programs: chunk may be empty for high split ids if prefix small; still store e_max=-inf, deno=0, acc=0. Store unconditionally (they're valid token rows anyway, full BLOCK_M? prefix chunk program also handles all extend rows? No wait — prefix chunk programs compute partial attention for ALL query rows? Hmm!

Rethink: In flash decoding split-KV, each split program processes the whole query block's rows against its KV chunk. But here "query rows" = extend tokens. A prefix-chunk program must produce partials for ALL extend rows (each row attends whole prefix). So prefix-chunk programs need BLOCK_M covering all extend rows... back to square one: 256 rows × acc 256×128.

Hmm. So split over KV requires each program handle all rows for its chunk, OR split over both (row-block, kv-chunk) producing more partials.

Option: grid (batch, head, num_row_blocks × NPART) flattened... partials indexed [token, head, part]. Each program = (row_block mb, part p). part p < SPLIT_K: prefix chunk p for rows of block mb. part >= SPLIT_K: causal extend block mb (only one per mb). Number of programs per (seq,head) = MB × (SPLIT_K + 1). For 256, MB=4, SPLIT_K=8 → 36 per seq-head ×32 = 1152 programs, each reading 4096-token chunk... wait no: each row block reads the same KV chunks — KV read multiplied by MB! For 256 tokens, MB=4 → K,V read 4× = 536 MB → 0.67 ms. Bad for 256 case.

For 16/64 cases MB=1, no duplication. For 256: MB=4 → 4× traffic. Original 256 case takes 4.15 ms; even 0.67ms is 6× better. But can we avoid? Alternative for 256: BLOCK_M=256 too big; use MB=4 but reduce SPLIT_K so total programs similar... traffic is the issue not programs. Hmm 536MB at 794GB/s = 0.675ms. Acceptable (6.1×). But could also choose BLOCK_M=128 → MB=2, acc 128×128 fp32 = 64 regs/lane... plus spills maybe. Let's consider BLOCK_M=128 for extend≥128: acc 128×128 = 16384 fp32; with 4 warps (256 lanes) = 64 regs/lane for acc alone; q bf16 128×128=32 regs... likely spills. num_warps=8 (512 lanes): acc 32 regs/lane. Hmm.

Keep it simple: MB=1 for extend ≤64; for 256 use MB=4 with BLOCK_M=64. Or special: choose SPLIT_K adaptive so that traffic duplication acceptable. Actually alternative: for the 256 case, original already has 128 workgroups; the problem there is also low BW utilization (32 GB/s). The split approach with MB=4: programs = 32 heads × 4 row blocks × (8+1) = 1152; each reads 4096×128×2×2 = 2MB → total 536MB, ~0.68ms minimum. Speedup ~6×. Good enough.

Alternatively distribute prefix chunks across row-blocks differently: row block mb only reads... no, causality requires all rows see all prefix. Unavoidable unless BLOCK_M covers all rows.

Hmm, wait — alternative: don't split prefix per row-block; instead note rows in the same sequence share prefix. The KV re-read across row blocks is the cost. With BLOCK_M=256, no re-read but register blowup. What about keeping q in... no.

Alternative: two-level: since dim=128 and we could split D? Splitting head-dim for QK dot requires reduction — no.

Accept MB duplication. For tested cases it's fine.

Actually, we could reduce duplication by choosing SPLIT_K smaller for larger MB? Traffic = MB × full KV. Doesn't depend on SPLIT_K. Fine.

Alternatively for extend=256, use BLOCK_M=256 but with num_warps=8? Let's not; keep MB=4.

Hmm, actually wait. Let me reconsider: is it better to just give each program a (row_block, kv_chunk) and have kv chunks partitioned so total = MB×(SPLIT_K)+MB programs as above. Yes that's what we have.

Combine kernel: per (token, head): loop p in range(NPART): load m, d, and O row (BLOCK_DV). Vectorize: offs_p = arange(0, NPART_POW2), mask p<NPART. Load m as (NPART,) vector, d as vector, O as (NPART, BLOCK_DV) 2D load. Compute. NPART up to maybe 8+4=12 → pad to 16. 2D load 16×128 fp32 = 8KB. Fine.

Partial layout: Partial_O: (total_tokens, head, NPART, BLOCK_DV)? Use Lv for dim; stride: token_stride = head*NPART*Lv... pass strides or compute. Let's allocate contiguous and compute offsets inline: base = ((token * head_num + cur_head) * NPART + p) * Lv. Need head_num runtime arg. Or reshape: allocate (total_tokens*head_num, NPART, Lv). Pass stride_po_t = head*NPART*Lv etc. Simpler: pass NPART, Lv, head_num and compute.

Actually simplest: allocate Partial_O as (total_tokens, head_num, NPART, Lv) and compute offsets manually with runtime ints.

Combine kernel grid: (total_tokens, head_num). Each program: token = pid0, head = pid1. Loads.

Edge: no_kv (deno total == 0): store 0. matches original (acc/deno_safe with acc=0 → 0). Actually original when deno==0 stores acc/1 = 0. Same.

Now precision vs original: original accumulates across 512 BLOCK_N iterations with rescaling; split version accumulates within chunk then combines. Similar error. RMSE tolerance 1.2× — fine.

ULP concern: "最大误差最多多 1 个 ULP" — ambiguous; presumably measured vs float64 reference and they allow 1 ULP more than original's max error? Since both fp32 accumulate, differences are tiny. OK.

Now, also the stage-1 loop in original loads kv_indices then gathers K with stride — random access into buffer. Coalescing: K load transposed offs_d[:,None] over kv positions: consecutive offs_n → stride_buf_kbs apart (8×128 elements = 2KB). Each column is 128 contiguous elements (offs_d) = 256 bytes contiguous per token. That's fine-ish.

Now dispatch condition in extend_attention_fwd:

```python
use_split = (
    batch_size == 1
    and Lv == Lq  # keep simple? actually support general? let's require Lv==Lq for BLOCK_DV==BLOCK_DMODEL not needed really
    and ...
)
```

Let's just require: Lv == Lq, batch_size == 1, prefix length (kv_indptr[1]-kv_indptr[0]) >= 4096 maybe, max_len_extend >= 1. Hmm but rule 4 wants other shapes correct — fallback to original handles that.

But also we might want batch>1 support eventually; tests only batch 1. Keep batch==1.

Actually also handle: what if batch_size==1 but prefix small? threshold: use split when prefix >= 2048? If prefix < BLOCK... original might be fine. Use threshold 1024.

SPLIT_K selection: aim total programs ≈ 2-4× 96. heads=32. programs = heads × MB × (SPLIT_K+1). For heads=32, MB=1: SPLIT_K=8 → 288 programs (3 waves). SPLIT_K=16 → 544. More splits = more parallelism but each chunk smaller; combine overhead grows. Let's pick SPLIT_K = 8. Could also pick based on prefix/chunk size: chunk should be ≥ BLOCK_N×some. chunk = cdiv(prefix, SPLIT_K) = 4096 for prefix 32768. Good.

Generalize: SPLIT_K = clamp(cdiv(prefix, 2048), 1, ...)? Let's do: SPLIT_K = min(32, max(1, cdiv(prefix_len, 4096)))? For 32768 → 8. Fine.

Hmm, wait: also consider whether we even need the MB split for extend when extend small: MB=1 for ≤64.

BLOCK_M for split path: 64 (same). For extend=16, BLOCK_M=64 wastes compute but memory-bound; but register spills hurt. The original spills 106 VGPRs — that's a big deal. With BLOCK_M=64, q 64×128 bf16, acc 64×128 fp32... Original has these spills with num_warps=4. Maybe use num_warps=8 for split kernel? Hmm. On gfx1100, wavefront size 32 for Triton? Triton AMD: num_warps maps to wavefronts of 64? I believe AMD wavefront = 64 lanes typically but Triton supports wave32/64. Not sure. Keep num_warps=4, BLOCK_M=64? Or BLOCK_M = min(64, next_pow2(extend))?

For extend=16: BLOCK_M=16 → q 16×128, acc 16×128 → fewer regs, less spill, 4× less compute. dot m16 fine. Let's set BLOCK_M = min(64, next_power_of_2(max_len_extend)). For 16→16, 64→64, 256→64 (MB=4).

But BLOCK_M=16 changes spills positively. Good.

Now num_stages=1, keep other launch opts (waves_per_eu, matrix_instr_nonkdim=16, kpack=2).

Workspace allocation: torch.empty with dtype torch.float32, device q_extend.device. Allowed: torch.empty. Partial_O size total_tokens×head×NPART×Lv fp32. For 256: 256×32×12×128×4 = 50 MB. Fine.

Combine launch: grid (total_tokens, head_num). num_warps=1? BLOCK_DV=128, vector ops; num_warps=1 or 2. Use 1... Actually 2D tile (16,128) = 2048 elements; num_warps=4 default. Use num_warps=4? Small kernel; either fine. Choose num_warps=4? For tiny per-program work, more warps per CU helps occupancy? Each program tiny; 256×32=8192 programs. num_warps=1 gives more programs per CU. Let's use num_warps=2? Hmm just use 4 (safe) — actually for latency, kernel is memory bound reading 50MB... 50MB/794GBps=0.06ms. num_warps=1: 8192 programs × 32 lanes... fine either way. I'll pick num_warps=4? Hmm, wait each program loads (NPART,128) fp32 = up to 6KB. Whatever, pick 4? Let me pick 2. Eh—choose 4 to be safe with vectorization.

Hmm, actually we could fold combine work per (token,head) but launch grid (total_tokens, head_num) — 8192 tiny programs is fine.

Now also must keep original _fwd_kernel untouched for fallback. Add new kernels and dispatch.

Write combine kernel:

```python
@triton.jit
def _combine_splitkv_kernel(
    Partial_O, Partial_Deno, Partial_EMax,
    O_Extend,
    stride_obs, stride_oh,
    head_num,
    NPART: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    token = tl.program_id(0)
    head = tl.program_id(1)
    offs_p = tl.arange(0, BLOCK_P)
    mask_p = offs_p < NPART
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_dv = offs_dv < Lv

    base = (token * head_num + head) * NPART
    m = tl.load(Partial_EMax + base + offs_p, mask=mask_p, other=float("-inf"))
    d = tl.load(Partial_Deno + base + offs_p, mask=mask_p, other=0.0)
    m_g = tl.max(m, 0)
    m_g = tl.where(m_g == float("-inf"), -1e20... 
```

Hmm wait, if m_g == -inf (all empty), set to 0? weights exp(m - m_g): m=-inf → 0 regardless. Set m_g = where(isinf, 0.0). Then w = exp(m - m_g) → exp(-inf)=0. deno_total = sum(w*d)=0 → store zeros. Good.

```python
    w = tl.exp(m - m_g)
    d_tot = tl.sum(w * d, 0)
    o_ptrs = Partial_O + (base + offs_p[:, None]) * Lv + offs_dv[None, :]
    o = tl.load(o_ptrs, mask=mask_p[:, None] & mask_dv[None, :], other=0.0)
    out = tl.sum(o * w[:, None], 0)
    out = tl.where(d_tot == 0.0, 0.0, out / tl.where(d_tot == 0.0, 1.0, d_tot))
    tl.store(O_Extend + token * stride_obs + head * stride_oh + offs_dv, out, mask=mask_dv)
```

Note: w for masked p: m=-inf → exp=0, o masked other=0 → fine. d_tot==0 case: out/1 → 0, where gives 0. Also could have deno>0 but... fine.

Wait, one subtlety: exp(m - m_g) where m could be -inf and m_g finite → 0. Good. If a partial has empty chunk we store e_max=-inf, deno=0, acc=0 (store acc zeros). We must ensure acc initialized to zeros even when loop empty. Yes acc = tl.zeros.

But should we even launch prefix-chunk programs with empty chunks? chunk = cdiv(prefix, SPLIT_K); split_id*chunk >= prefix → empty. They still write zeros. Fine.

Now split kernel code (prefix part):

```python
@triton.jit
def _fwd_splitkv_kernel(
    Q_Extend, K_Extend, V_Extend,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    Partial_O, Partial_Deno, Partial_EMax,
    sm_scale, k_scale, v_scale,
    kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    head_num, num_row_blocks,
    SPLIT_K: tl.constexpr,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    pid_z = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    cur_row_block = pid_z % num_row_blocks   # hmm ordering
    split_id = pid_z // num_row_blocks
```

Ordering for memory locality: better that consecutive pid_z share... whatever. Let me use split_id = pid_z // num_row_blocks, row block = pid_z % num_row_blocks. Or interleave so that all row blocks of split 0 run together (they share KV reads in L2? W7900 has 128MB? no, 96MB? W7900 has 96MB Infinity Cache? Actually W7900: 96 MB? It has... RDNA3 workstation card with 96MB? I recall W7900 has 96MB? Navi32? W7900 is Navi32? No—W7900 is Navi32? W7900 = Navi32? Hmm, W7900 has 96MB? Not sure; irrelevant).

Order: pid_z = split_id * num_row_blocks + row_block? Then row blocks of same split adjacent → they read same KV chunk → cache reuse. Good for 256 case (4× reuse within L2 if scheduled together). Let's do that: split_id = pid_z // num_row_blocks, rb = pid_z % num_row_blocks.

Hmm wait, but grid axis 2 max size 65535 — fine.

Then:

```python
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = (rb * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    offs_q = ((cur_seq_extend_start_idx + rb * BLOCK_M + offs_m[:, None]) * stride_qbs
              + cur_head * stride_qh + offs_d[None, :])

    if split_id < SPLIT_K:
        q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)
        chunk = (cur_seq_len_prefix + SPLIT_K - 1) // SPLIT_K
        start = split_id * chunk
        end = tl.minimum(start + chunk, cur_seq_len_prefix)
        for start_n in range(start, end, BLOCK_N):
            ... same as stage 1 but with local start_n ...
    else:
        rb2 = split_id - SPLIT_K
        q = tl.load(...)
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (rb2 + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            ... stage 2 ...
```

Store partials:

```python
    po_base = ((cur_seq_extend_start_idx + rb * BLOCK_M) * head_num + cur_head) * NPART? 
```

Wait NPART = SPLIT_K + num_row_blocks. The partial slot for this program is split_id (for prefix splits) or... row-block's causal part: which slot? For token row r in block rb, its partials come from: all SPLIT_K prefix splits (each row block has its own prefix-split partial) AND one causal partial for its row block. Index scheme: partial index p in [0, NPART). Let p = split_id for split_id < SPLIT_K, and p = ... we need each (row block, split) to have unique p per token. But prefix-split partials for row block rb: p should encode rb too? No! Because combine sums over p for a fixed token; token belongs to exactly one row block. So partial array per (token, head) has entries: for each prefix split s (SPLIT_K of them) + causal partial of token's row block (1). Total SPLIT_K+1 per token. But different row blocks write to... if we allocate NPART = SPLIT_K + 1 slots per token, then prefix-split program (s, rb) writes to slot s for its rows; causal program (SPLIT_K, rb) writes slot SPLIT_K. 

So NPART = SPLIT_K + 1. pid_z = split_id * num_row_blocks + rb, split_id in [0, SPLIT_K]. 

po offset: ((token_abs * head_num + cur_head) * NPART + p) * Lv + dv, where token_abs = cur_seq_extend_start_idx + rb*BLOCK_M + offs_m. Store with mask_m & mask_dv. p is scalar per program.

Partial_EMax offset: (token_abs * head_num + cur_head) * NPART + p.

Great, NPART = SPLIT_K+1, BLOCK_P = next_pow2(NPART).

Stage 1 loop body: same as original stage 1 (with k_scale, v_scale). Note original applies `acc = acc * re_scale[:, None] + dot * v_scale` and deno without v_scale. Keep.

Stage 2: same as original stage 2.

Both branches share q load — load q before branch (needed in both). But masked rows q=0 fine.

Register pressure: two dot pipelines; compiler may allocate for worst branch. Fine.

One concern: in the prefix branch, `for start_n in range(start, end, BLOCK_N)` with runtime bounds — fine, same as original.

`tl.multiple_of(start_n, BLOCK_N)` — start = split_id*chunk where chunk arbitrary; alignment not guaranteed, drop multiple_of or keep? multiple_of on loop var start_n asserts divisibility; start may not be multiple of BLOCK_N. Drop it.

Now the launch code:

```python
    use_split = False
    if (
        batch_size == 1
        and Lv == Lq
        and max_len_extend > 0
        and triton.cdiv(max_len_extend, 64) * 32 ... 
    )
```

Let's decide threshold: use split when the non-split grid would be small relative to 96 CUs and prefix long. Condition: batch_size == 1 and Lv == Lq and kv prefix >= 1024? We need kv_indptr values on CPU — they're tensors on GPU presumably. Reading them requires .item() (sync) — allowed? Rule 3 restricts calls in launch code to original-file things + own + torch.empty/zeros/etc. `.item()` is a tensor method... risky. max_len_extend is given as scalar (host). For batch 1, prefix length = kv_indices length? kv_indptr[1] = len(kv_indices) presumably. Hmm, can't read GPU tensor without sync. But we can use... For batch_size==1, we could use kv_indices.shape[0]? Not guaranteed equals prefix? kv_indices contains prefix slot indices; length = total prefix tokens. Likely. But to be safe use extend length? The condition could be based on max_len_extend and heads: grid small when batch*heads*MB < 96. heads known. prefix unknown without sync.

Simpler: use split whenever batch_size == 1 and Lv == Lq and max_len_extend <= 512 (arbitrary)? If prefix is 0, split still works (chunk=0, all splits empty, causal only) — correct but maybe slower? With prefix=0, programs = heads×(SPLIT_K+1)×MB, most empty; overhead small. But to be safe for perf on untested shapes, threshold on... we don't know prefix cheaply. Use max_len_extend as proxy? Not correlated with prefix.

Alternative: compute grid sizing from known: batch_size, head_num, max_len_extend. If batch_size==1: programs without split = head_num × MB. If that's < 96, split helps regardless of prefix (unless prefix tiny, but then whole thing is fast anyway and split overhead small). Choose SPLIT_K based on... we want chunk size reasonable; without prefix length, SPLIT_K fixed 8? If prefix = 100, chunk=13, splits mostly empty — slight overhead, negligible.

Let me set: use_split = batch_size == 1 and Lv == Lq and Lq is power-of-2-ish? Lq any; mask_d handles. Also require q dtype bf16/fp16? Original works for any. Keep general.

Also num_row_blocks = cdiv(max_len_extend, BLOCK_M_split) where BLOCK_M_split = min(64, next_pow2(max_len_extend)).

SPLIT_K: choose so heads × MB × (SPLIT_K+1) ≈ 2-4×96? For heads=32: SPLIT_K=8 → 32×9=288 for MB=1. Make SPLIT_K depend on head_num and MB: target = 256 programs; SPLIT_K = max(1, min(32, target // (head_num*MB) - 1)). For head_num=32, MB=1: 256//32-1=7 → 8 programs... use -1 then ensure ≥1: SPLIT_K = max(1, 256//(head_num*MB) - 1). 256//32=8 → 7. Then programs=32×8×... (SPLIT_K+1)=8 → 256. OK SPLIT_K=7? Ugly; use target 288: 288//32=9 → 8. Let me just compute SPLIT_K = max(1, min(64, (288 + head_num*MB - 1)//(head_num*MB) - 1))? For 32,1: ceil(288/32)=9 → 8. Good. For head_num=8, MB=1: 36-1=35 → chunk small... cap at 32? fine.

Actually chunk size matters for efficiency: chunk = prefix/SPLIT_K should be ≥ ~512. But unknown prefix. Whatever — tests fixed. Keep formula with cap 32.

Hmm, but wait: maybe simpler and more robust: SPLIT_K=8 fixed when batch_size==1. For other head counts untested anyway (fallback correctness maintained since kernel is general). Let me keep formula but simple: SPLIT_K = 8 if head_num * MB <= 96 else ... eh. Let me do:

```python
SPLIT_K = max(1, min(32, triton.cdiv(256, head_num * num_row_blocks) - 1))
```

32 heads, MB1 → cdiv(256,32)=8 → 7. Hmm I wanted 8. min... programs = 32×8=256 with SPLIT_K=7. Fine, 256.

Or target 320: 10-1=9 → 320 programs. Eh. 256 fine.

Now num_warps for split kernel: 4. BLOCK_M=64 (or 16). BLOCK_N=64.

Wait — for BLOCK_M=16 (extend=16): does tl.dot support M=16 on gfx1100? Yes (wgmma 16x16x16). Original used 64. OK.

Hmm, but actually think again about whether BLOCK_M=16 vs 64 matters for spills: original spills 106 VGPRs with BLOCK_M=64, BLOCK_N=64, D=128, num_warps=4. That's a lot. With BLOCK_M=16, acc 16×128, q 16×128 → much smaller. Good for 16-token case.

For 64 and 256, BLOCK_M=64 same as original → same spills. Could reduce spills via num_warps=8? Uncertain. Keep 4; iterate later based on feedback.

Also consider BLOCK_N=128 to halve iterations? k tile 128×128 bf16 = 32KB shared, v 128×128 = 32KB → 64KB at stages... shared limit 65536. Original 16384 for BLOCK_N=64 suggests k (16KB) only? With BLOCK_N=128 → 32KB maybe + v... risky. Keep 64.

Now, the combine kernel launch: grid (q_extend.shape[0], head_num). total tokens = q_extend.shape[0]. num_warps=4? For BLOCK_DV=128 and BLOCK_P up to 33 (SPLIT_K=7→NPART=8, BLOCK_P=8). Tile 8×128 fp32 = 4KB. num_warps=1? Let's use num_warps=1... Hmm vectorization: 128 floats per row; 32 lanes → 4 per lane. fine. I'll use num_warps=1? Actually more warps → better latency hiding across programs but each CU can host many programs anyway (wave32/64). num_warps=1 minimal overhead. Hmm, but occupancy per CU limited by wavefront slots; many tiny programs fine. I'll pick num_warps=1. Hmm, risk: tl operations on (8,128) with 1 warp = 1024 elements /32 lanes = 32 regs. Fine.

Wait, actually — is there an even better approach avoiding second kernel: since combine needs cross-program reduction, two kernels needed. Fine.

Precision check: partial O stored fp32 — good.

Now write the actual diff. We add after _fwd_kernel (or before extend_attention_fwd) two new @triton.jit kernels and modify extend_attention_fwd body.

Also note rule: "启动参数由启动代码直接给" — fine.

Let me now write the code carefully.

```python
@triton.jit
def _fwd_splitkv_kernel(
    Q_Extend,
    K_Extend,
    V_Extend,
    K_Buffer,
    V_Buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    Partial_O,
    Partial_Deno,
    Partial_EMax,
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
    head_num,
    num_row_blocks,
    SPLIT_K: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    cur_seq = tl.program_id(0)
    cur_head = tl.program_id(1)
    pid_z = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    split_id = pid_z // num_row_blocks
    cur_row_block = pid_z % num_row_blocks

    cur_seq_extend_start_idx = tl.load(qo_indptr + cur_seq)
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    row0 = cur_row_block * BLOCK_M
    mask_m = (row0 + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = (
        (cur_seq_extend_start_idx + row0 + offs_m[:, None]) * stride_qbs
        + cur_head * stride_qh
        + offs_d[None, :]
    )
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:, None] & mask_d[None, :], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
    deno = tl.zeros([BLOCK_M], dtype=tl.float32)
    e_max = tl.zeros([BLOCK_M], dtype=tl.float32) - float("inf")

    if split_id < SPLIT_K:
        chunk = (cur_seq_len_prefix + SPLIT_K - 1) // SPLIT_K
        start_n = split_id * chunk
        end_n = tl.minimum(start_n + chunk, cur_seq_len_prefix)
        for start_n in range(start_n, end_n, BLOCK_N):
            mask_n = (start_n + offs_n) < cur_seq_len_prefix
            final_mask = mask_m[:, None] & mask_n[None, :]
            offs_kv_loc = tl.load(
                kv_indices + cur_seq_kv_start_idx + start_n + offs_n,
                mask=mask_n, other=0,
            )
            offs_kv_loc = offs_kv_loc.to(tl.int64)
            offs_buf_k = (
                offs_kv_loc[None, :] * stride_buf_kbs
                + cur_kv_head * stride_buf_kh
                + offs_d[:, None]
            )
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
            offs_buf_v = (
                offs_kv_loc[:, None] * stride_buf_vbs
                + cur_kv_head * stride_buf_vh
                + offs_dv[None, :]
            )
            v = tl.load(V_Buffer + offs_buf_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
            dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot * v_scale
            e_max = n_e_max
    else:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_row_block + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            mask_n = (start_n + offs_n) < cur_block_m_end
            final_mask = mask_m[:, None] & mask_n[None, :]
            mask_causual = (row0 + offs_m[:, None]) >= (start_n + offs_n[None, :])
            final_mask &= mask_causual
            offs_k = (
                (cur_seq_extend_start_idx + start_n + offs_n[None, :]) * stride_kbs
                + cur_kv_head * stride_kh
                + offs_d[:, None]
            )
            k = tl.load(K_Extend + offs_k, mask=mask_n[None, :] & mask_d[:, None], other=0.0)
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
            v = tl.load(V_Extend + offs_v, mask=mask_n[:, None] & mask_dv[None, :], other=0.0)
            dot = tl.dot(p.to(v.dtype), v)
            acc = acc * re_scale[:, None] + dot
            e_max = n_e_max

    # store partials
    tok = cur_seq_extend_start_idx + row0 + offs_m
    po_ptrs = (
        (tok[:, None] * head_num + cur_head) * (SPLIT_K + 1) + split_id
    ) * Lv + offs_dv[None, :]
    tl.store(Partial_O + po_ptrs, acc, mask=mask_m[:, None] & mask_dv[None, :])
    lse_ptrs = (tok * head_num + cur_head) * (SPLIT_K + 1) + split_id
    tl.store(Partial_EMax + lse_ptrs, e_max, mask=mask_m)
    tl.store(Partial_Deno + lse_ptrs, deno, mask=mask_m)
```

Careful with po_ptrs arithmetic types: tok int32? tl.program_id int32; strides int32... tok * head_num * (SPLIT_K+1) * Lv could overflow int32 for large token counts? total tokens × heads × NPART × Lv = 256×32×9×128 ≈ 9.4M — fine. But general safety: cast tok to int64: tok = ... .to(tl.int64)? For large seq lens yes. Let me cast: `tok = tok.to(tl.int64)`. Slight cost, negligible.

Wait `(tok[:, None] * head_num + cur_head) * (SPLIT_K + 1) + split_id) * Lv` — SPLIT_K+1 is constexpr int; fine.

Hmm, note `split_id` used in offset; for causal branch split_id == SPLIT_K, slot SPLIT_K. Good, NPART = SPLIT_K+1.

Combine kernel:

```python
@triton.jit
def _combine_splitkv_kernel(
    Partial_O,
    Partial_Deno,
    Partial_EMax,
    O_Extend,
    stride_obs,
    stride_oh,
    head_num,
    SPLIT_K: tl.constexpr,
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_p = tl.arange(0, BLOCK_P)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_p = offs_p < (SPLIT_K + 1)
    mask_dv = offs_dv < Lv

    base = (token * head_num + head) * (SPLIT_K + 1)
    m = tl.load(Partial_EMax + base + offs_p, mask=mask_p, other=float("-inf"))
    d = tl.load(Partial_Deno + base + offs_p, mask=mask_p, other=0.0)
    m_g = tl.max(m, 0)
    m_g = tl.where(m_g == float("-inf"), 0.0, m_g)
    w = tl.exp(m - m_g)
    d_tot = tl.sum(w * d, 0)
    o = tl.load(
        Partial_O + (base + offs_p[:, None]) * Lv + offs_dv[None, :],
        mask=mask_p[:, None] & mask_dv[None, :],
        other=0.0,
    )
    out = tl.sum(o * w[:, None], 0)
    safe = tl.where(d_tot == 0.0, 1.0, d_tot)
    out = tl.where(d_tot == 0.0, 0.0, out / safe)
    tl.store(
        O_Extend + token * stride_obs + head * stride_oh + offs_dv,
        out,
        mask=mask_dv,
    )
```

Wait: masked p entries m=-inf → w=0, good. But what if m_g fixed 0 and some m=-inf: exp(-inf)=0 fine.

Edge: d_tot could be 0 only when all splits empty (no kv at all) → out 0 matches original.

Hmm wait, one more check: original when deno==0 stores 0 (acc 0 / 1). Ours matches.

NaN check: exp overflow? m values are qk*scale bounded; fine.

Now dispatch in extend_attention_fwd. Replace the block from `BLOCK_DMODEL, ... =` through kernel launch with conditional. Let me restructure:

```python
    BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_warps = (
        _get_block_sizes_for_extend_attention(Lq, Lv)
    )

    # 长历史 + 小 batch：把历史 KV 再切一刀（flash-decoding），让 96 个计算单元都忙起来
    use_split = (
        batch_size == 1
        and Lv == Lq
        and max_len_extend > 0
        and q_extend.shape[0] > 0
    )
    if use_split:
        BLOCK_M_SPLIT = min(64, triton.next_power_of_2(max_len_extend))
        num_row_blocks = triton.cdiv(max_len_extend, BLOCK_M_SPLIT)
        SPLIT_K = max(1, min(32, triton.cdiv(256, head_num * num_row_blocks) - 1))
        total_q = q_extend.shape[0]
        partial_o = torch.empty(
            (total_q, head_num, SPLIT_K + 1, Lv),
            dtype=torch.float32,
            device=q_extend.device,
        )
        partial_deno = torch.empty(
            (total_q, head_num, SPLIT_K + 1),
            dtype=torch.float32,
            device=q_extend.device,
        )
        partial_emax = torch.empty_like(partial_deno)

        _fwd_splitkv_kernel[(batch_size, head_num, SPLIT_K * num_row_blocks + num_row_blocks)](
            q_extend, k_extend, v_extend,
            k_buffer, v_buffer,
            qo_indptr, kv_indptr, kv_indices,
            partial_o, partial_deno, partial_emax,
            sm_scale, k_scale, v_scale,
            kv_group_num,
            q_extend.stride(0), q_extend.stride(1),
            k_extend.stride(0), k_extend.stride(1),
            v_extend.stride(0), v_extend.stride(1),
            k_buffer.stride(0), k_buffer.stride(1),
            v_buffer.stride(0), v_buffer.stride(1),
            head_num, num_row_blocks,
            SPLIT_K=SPLIT_K,
            Lq=Lq, Lv=Lv,
            BLOCK_DMODEL=BLOCK_DMODEL, BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M_SPLIT, BLOCK_N=BLOCK_N,
            num_warps=num_warps,
            num_stages=1,
            waves_per_eu=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
        _combine_splitkv_kernel[(total_q, head_num)](
            partial_o, partial_deno, partial_emax, o_extend,
            o_extend.stride(0), o_extend.stride(1),
            head_num,
            SPLIT_K=SPLIT_K, Lv=Lv, BLOCK_DV=BLOCK_DV,
            BLOCK_P=triton.next_power_of_2(SPLIT_K + 1),
            num_warps=1,
        )
        return
    # ... original path unchanged
```

Wait — grid axis 2 should be num_row_blocks * (SPLIT_K + 1) = SPLIT_K*num_row_blocks + num_row_blocks. Yes.

But careful: for batch_size==1 only, cur_seq=0.

Also `q_extend.shape[0] > 0` — if total_q==0 nothing to do; original would launch with grid z=cdiv(max_len,64) possibly 0... whatever,

Considering the limited time by the user, I have to give the solution based on the thinking directly now.