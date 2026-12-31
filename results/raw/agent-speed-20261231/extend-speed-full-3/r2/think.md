The format issue: I need to use the exact markers `<<<<<<< SEARCH` and `=======` and `>>>>>>> REPLACE`. The user said "第 1 行语法不对：invalid syntax：<<<...SEARCH" — probably I wrote it inside a code fence or with different marker. Let me just output the diff blocks plainly, with the exact 7-char markers.

Now let me actually think about the optimization.

Problem: single request, 32 query heads, 8 KV heads, head_dim 128, prefix 32768, new tokens 16/64/256. Grid currently: batch=1 so compact grid returns None (batch_size<=1), grid = (1, 32, cdiv(Lq,64)) → for Lq=16: (1,32,1)=32 programs; Lq=64: (1,32,1)=32; Lq=256: (1,32,4)=128 programs. GPU has 48 WGP × 2 CU = 96 CUs. So for 16 and 64 tokens only 32 programs → 1/3 of the GPU utilized. Huge win from split-KV.

Also memory: each program reads K,V of prefix: 32768 tokens × 128 dim × 2 bytes = 8 MB per KV head for K, 8MB for V → 16MB per program. But 4 query heads share a KV head. With 32 programs each reading 16MB = 512MB but only 4 distinct KV heads × 16MB = 128MB unique. Hmm, at 794 GB/s, 128MB takes 161 µs. Hmm, that's if L2 doesn't help. Actually L2 on W7900 is 4MB (or 8MB?). RDNA3 W7900 has 8MB infinity cache? Actually it's 4MB... Let's not worry.

Better approach: split the prefix into S splits so grid = (splits, head_num) = 8×32 = 256 programs. Each program reads 16MB/8 = 2MB. Unique data still 128MB but now spread across 256 programs on 96 CUs → better latency hiding. Actually total DRAM traffic is dominated by unique KV reads if the 4 heads sharing a KV head are scheduled together... but with 32 programs and 128MB unique, traffic is 128MB minimum regardless. Time = 128MB/794GB/s = 161µs. Hmm, but with only 32 programs, we can't saturate bandwidth: each program is a single workgroup on one CU; to saturate we need many concurrent loads. 32 workgroups on 96 CUs → each CU has 1 workgroup; with num_warps=4 that's few in-flight loads. So bandwidth would be way below peak. So split-KV should give big speedup.

Let me think about the design more carefully.

Approach: Add a split-KV kernel:
- `_fwd_split_kernel`: for each (split, head, m_block), computes partial attention over its slice of prefix + the causal part? The causal part is small (≤256 tokens), we can assign it to... hmm. Simpler: split only the prefix; the causal part computed by one designated split (split 0) or better: compute partial LSE for the whole range [0, prefix_len) split evenly, and handle the extend causal part as part of... Actually simplest: treat the "extend" tokens also as part of the key sequence to split, but with causal masking within the m block. That complicates.

Cleaner: each split handles a chunk of the prefix. Split 0 additionally handles the whole causal extend part (since it's ≤ BLOCK_M*... well up to Lq tokens = 256, cheap). Then combine.

But if we put all causal work on split 0, imbalance: causal work = 256 tokens vs prefix chunk 32768/8 = 4096 tokens. 6% overhead. Fine. Actually better: split prefix+causal into equal chunks over the concatenated range where causal chunk positions map to extend tokens. Let's keep it simple: split the prefix into NSPLIT chunks; split 0 also does the causal part. Hmm, but for Lq=256, BLOCK_M=64 → 4 m-blocks, each with its own causal part. That's fine, split 0 does BLOCK_M×256 extra.

Actually even better: to balance, we can just split the prefix, and let each split s do causal only if s == 0. Alternatively distribute: total work = prefix + causal ≈ 32768 + 256; negligible.

Combining: partial results stored as (num_splits, batch*?...) Let's define buffers:
- partial_out: [num_q_tiles_total? ...]

Simplest layout: shape [S, total_new_tokens, head_num, Lv] fp32 for acc, [S, total_new_tokens, head_num] fp32 for deno (or LSE). Store in fp32. For 256 tokens × 32 heads × 128 × 4B × S. With S=8: 256*32*128*4*8 = 33.5MB. That's a lot of memory traffic to write and read back: 33.5MB write + 33.5MB read = 67MB → 84µs. That's comparable to the KV read time (128MB→161µs). Too much overhead!

Reduce S for large Lq: for Lq=256 with BLOCK_M=64, we already have 4×32=128 programs which is > 96. So no split needed there. For Lq=16 or 64: 32 programs, need S ≈ 3-6 to reach ~96-192. Partial buffer: 64 tokens × 32 heads × 128 dim × 4B = 1MB per split. With S=4: 4MB write+read = 8MB → 10µs. Acceptable vs 161µs.

Alternative trick to reduce combine cost: store partial as bf16? No — accuracy. Store fp32 acc and LSE. Actually storing fp32 acc (already weighted sum of V normalized? no) — standard: store unnormalized acc and m + deno, or store LSE.

Alternative better approach: instead of atomics/combine, note that heads sharing a KV head could be processed together in one program (GQA packed): BLOCK_M covering 4 query heads × 16 tokens = 64 rows. That gives grid = 8 kv heads × ... = fewer programs, worse parallelism. No.

Hmm, but wait — there's another consideration: the KV read traffic. With 4 query heads per KV head and split-KV, each of the 4 query-head programs reads the same K/V chunk. If scheduled concurrently they hit L2. Actually with 32 programs and 96 CUs, all are resident, so the 4 heads sharing a KV head read the same data at roughly the same time → L2 should serve 3 of them. Infinity cache on Navi32 is 4MB (W7900 = Navi32 XTX? Actually W7900 is Navi31 with 8MB Infinity Cache? Let me recall: RX 7900 XTX has 96MB... no, that's not right either. RDNA3 has "Infinity Cache" of 4MB on Navi32, 8MB? RX 7900 XTX (Navi31) has 8MB? Hmm. Actually RDNA3 consumer GPUs removed Infinity Cache except for the "MALL" (Memory Attached Last Level) — 7900 XTX has 8MB MALL? I recall Navi31 has 8MB, Navi32 4MB, Navi33 4MB. Let's assume ~8MB.)

Anyway, the key bottleneck is DRAM: unique KV = 8 kv heads × 32768 × 128 × 2B × 2 (K and V) = 8*32768*128*2*2 = 134.2 MB. At 794 GB/s → 169 µs. That's the floor. Currently with 32 programs we're probably much slower.

Hmm wait, but can we reduce KV traffic? No, all of it is needed.

So the target: get to ~170-200µs for all three cases (they all read the same amount of prefix). Lq=256: causal part adds a bit; also 128 programs already, but with 32 heads × 4 m-blocks, each reads full 32768 prefix → traffic 128 × 16MB = 2GB unless L2 caches. Hmm! That's a big deal: for Lq=256, the 4 m-blocks of the same head each read the whole prefix. With split-KV and BLOCK_M=... hmm.

Better idea for Lq=256: use BLOCK_M=256 (all query tokens in one block) so only 32 programs each reading the prefix once → but then only 32 programs. Combine with split-KV: BLOCK_M = 256, split prefix into S chunks. Rows = 256, BLOCK_DV=128 → acc register usage: 256×128 fp32 per program = 32768 floats = 128KB registers... too much (per CU 512KB VGPR total, per workgroup with 4 warps... 256*128*4B/ (4 warps*64 lanes*256 regs*4B)... 128KB of registers for acc alone; a workgroup of 4 warps has 4*64=256 lanes × 256 regs × 4B = 256KB max. So acc = 128KB is half. Plus q (bf16 256×128=64KB) — too much. Use num_warps=8: 8*64*256*4 = 512KB per workgroup but max per workgroup is 256KB (per thread 256 regs). With 8 warps = 512 lanes × 256 regs × 4B = 512KB available if the whole CU is used for one workgroup. Hmm, RDNA3: 512 VGPRs per SIMD? Each CU has 2 SIMDs (WGP has 2 CUs = 4 SIMDs). Per thread max 256 architectural VGPRs.

Let's be more conservative: BLOCK_M=128 with num_warps=8? acc = 128×128 fp32 = 64KB / 512 lanes = 128 B = 32 regs per lane. Fine.

Let's think about what config maximizes speed.

Total DRAM traffic ideally = 134 MB (KV) regardless. To achieve peak bandwidth we need enough concurrent memory requests. Rule of thumb on RDNA: need many workgroups. 96 CUs, each running 1-2 workgroups.

Plan: use split-KV always (when prefix is long), with S chosen so that S × n_m_blocks × head_num ≈ 2-4 × 96.

For Lq=16, 64: n_m_blocks=1 (with BLOCK_M=64, but rows=16 wastes; use BLOCK_M=16? tl.dot needs M≥16 for the MMA. BLOCK_M=16 with 32 heads → 32 programs. S=8 → 256 programs.)

Partial buffer size: for Lq=64: 64×32×128 fp32 = 1MB per split; ×8 = 8MB write + 8MB read = 16MB extra traffic → 20µs on top of 169µs. ~12% overhead. With S=4: 8µs, and 128 programs — still ok-ish? 128 programs over 96 CUs = 1.33 waves, imbalanced. Hmm.

Alternative: avoid the combine pass entirely by having splits cooperate via atomics? Messy.

Alternative much better idea: **pack GQA heads into the M dimension**. For Lq=16 and kv_group_num=4: a program handles 1 KV head and 4 query heads × 16 tokens = 64 rows of Q, reading the same K/V once. That reduces KV traffic 4× if the heads aren't already sharing L2! And it lets BLOCK_M=64 be fully utilized. But it reduces program count to 8 kv heads × n_blocks. Then split-KV is essential: 8 × 8 splits = 64 programs, or 16 splits = 128.

Hmm, but does the traffic actually get deduped by L2 currently? Hard to know. Let's consider: with 32 programs each streaming 16MB sequentially through a 4-8MB L2... The 4 heads sharing a KV head are programs 0,1,2,3 (head index = program_id(1)), and they run concurrently. They all start at n=0 and iterate at similar rates, so they'd hit the same cache lines within a short window. L2 of 8MB can hold maybe 8MB of the 16MB stream, and each head reads the same 16MB at nearly the same rate → very likely near-100% L2 hit rate. So effective DRAM traffic may already be ~134MB. Then the issue is purely bandwidth saturation from having only 32 workgroups.

Hmm, with 32 workgroups of 4 warps = 128 warps on 96 CUs... each CU (2 SIMDs) has 1/3 chance... Let's think: 32 workgroups spread over 96 CUs, 32 CUs busy each with 1 workgroup (4 warps = 2 per SIMD). Each warp issues loads for K/V; the loop is a long dependency chain but the loads are independent. With num_stages=1 and BLOCK_N=64, each iteration loads K (64×128 bf16 = 16KB) then computes, then loads V (16KB) then computes. The loads of the next iteration can't start until... actually the compiler may not prefetch with num_stages=1. This is a big issue: software pipelining! With num_stages=1, the K load latency (~ hundreds of cycles for DRAM) is fully exposed. Each iteration: load 16KB K, dot, load 16KB V, dot. 512 iterations for 32768.

Increasing num_stages to 2-3 would let Triton pipeline the loads, dramatically improving throughput. That's likely the single biggest win, and it's cheap. But shared memory limits: 65536 bytes. With BLOCK_N=64, D=128, bf16: K tile 16KB, V tile 16KB → 32KB per stage. num_stages=2 → 64KB. Plus Q is in registers (64×128 bf16). Hmm, Triton on CDNA/RDNA: tl.dot operands usually come from registers... Actually on RDNA, Triton's `dot` lowers to MFMA which requires operands in VGPRs (for MFMA_32x32 with v_gpr). Triton may keep loaded tiles in registers and use shared memory for layout conversions. Hmm. Let's just say num_stages=2 with BLOCK_N=64 needs 64KB SMEM which is at the limit (65536 exactly). Risky. Could use BLOCK_N=32 with num_stages=3: K+V = 8+8=16KB per stage → 48KB. Or BLOCK_N=64, num_stages=2 → 64KB might exceed if extra buffers needed.

Honestly I can't test. The instructions say I should "体检" (compile-check) — the user will run it. Hmm, actually the user says "每次改完，先体检（不上卡，编一遍...)" — meaning *I* should compile? But I can't run code here. Actually the workflow described: "停在哪一关，会告诉你原因" — the harness tells me. So I just submit changes and the harness reports.

Given limited rounds (9 left), I should make a robust, high-impact change.

Let me design the split-KV kernel carefully.

Design:

Add a new kernel `_fwd_split_prefix_kernel` that computes partial (acc, deno, e_max) for a range of prefix positions, plus optionally the causal extend part, and writes to partial buffers. Then a `_combine_kernel` that reduces.

Actually simpler and less error-prone: write partial results as (out_partial [S, T, H, DV] fp32, lse_partial [S, T, H] fp32) where out_partial holds the *unnormalized* acc and lse = e_max + log(deno). Then combine:
- M = max over s of lse[s]
- w[s] = exp(lse[s] - M)
- out = sum_s out_partial[s]*w[s] / sum_s w[s]

If a split has no valid data (e.g., prefix chunk empty or beyond), lse = -inf, out = 0. exp(-inf - M) = 0. Need care: if M = -inf (all splits empty) → but prefix non-empty guaranteed if we only launch when prefix>0; the causal part... Let's handle: for rows where total deno==0 (no kv at all), output 0.

Also need to handle: the causal split part. Let me instead split the *whole* key range [0, prefix_len + cur_block_m_end) conceptually... simpler: assign the causal work to the LAST split or to split 0? Let me just define: split s covers prefix positions [s*chunk, min((s+1)*chunk, prefix_len)). Additionally, split s == 0 also covers the causal extend part (all BLOCK_N tiles up to cur_block_m_end). Slight imbalance but simple and correct.

Hmm, alternatively: distribute the causal tiles round-robin too. For Lq=256 with BLOCK_M=64, each m-block's causal loop is up to 4 tiles of 64. Minor. Keep it on split 0.

Wait, actually there's a subtlety: for correctness we must ensure each (m_block, head) gets exactly one partial per split, and the combine handles all splits. Grid for the split kernel: (S, head_num, n_m_blocks) or flattened. Let's use grid = (n_m_blocks * S, head_num) for the fast path? Or keep 3D: (S, head_num, n_m) — but with batch_size=1 fast path only. Let's restrict the fast path to batch_size == 1 to keep it simple? The rule says other shapes should be correct but can fall back to original kernel with 1.00x. Test cases: 3 head configs, 15 edge shapes. The scoring is only on the 3 given shapes. So I'll implement a fast path guarded by conditions, and fall back otherwise. That reduces risk.

Guard conditions for split path:
- custom_mask None, is_causal True (already)
- batch_size == 1
- Lq <= 256? Lv == 128? Let's require BLOCK_DMODEL and BLOCK_DV are powers of 2 equal to Lq/Lv (i.e., Lq, Lv powers of two) — actually the original code handles non-power-of-2 with masks, and it works. For the split kernel I'll keep the same masking, so it works for any Lq/Lv. But BLOCK_DMODEL = next_power_of_2(Lq) is needed for tl.dot. Keep same.
- kv_group_num: any.
- prefix length: cur_seq_len_prefix — with batch 1 it's kv_indptr[1]-kv_indptr[0], known on GPU only! We can't read GPU tensors on CPU without sync (and we're not allowed... well, we could but it would be slow and maybe disallowed since only listed functions allowed; .item() isn't listed. Avoid.)

So the number of splits S must be fixed at launch time without knowing prefix length. That's fine: S is a constexpr-ish param, and the kernel computes chunk = cdiv(prefix_len, S) rounded to BLOCK_N. If a chunk is empty, the split writes lse=-inf, out=0, and combine ignores it. Wasted programs but correct.

Choose S at launch: S = clamp based on head_num * n_m_blocks vs 96: e.g., target ~256 programs. For head_num=32, n_m=1 → S=8 → 256. For n_m=4 (Lq=256) → S=2 → 256. Let's compute S = max(1, min(16, round_up_to_pow2(256 // (head_num*n_m_blocks))))? For 32 heads, n_m=1: 256/32 = 8 → S=8. n_m=4: 256/128=2 → S=2. Good.

Hmm, but is 256 programs better than 96 or 128? Each program with 4 warps: 96 CUs can hold maybe 2 workgroups each (if regs/smem allow) = 192. Let's target ~192-256.

Also: for the Lq=256 case, should we use BLOCK_M=64 (4 blocks, each reading whole prefix chunk → prefix read 4× per head... no wait with split-KV, m-block i reads only its chunk but all 4 m-blocks read the same chunk → 4× traffic unless L2 dedupes). Currently without split: 4 m-blocks × 32 heads each read 16MB → same 4× issue. So no regression. With S=2 and n_m=4: 256 programs, each reads 8MB... total nominal 2GB, dedup to 134MB if L2 works.

Alternatively for Lq=256, use BLOCK_M=128 or 256 to reduce redundant prefix reads. Hmm, BLOCK_M=128 with num_warps=4: acc 128×128 fp32 = 64KB → per lane (4 warps=256 lanes) 256 B = 64 regs. Plus q 128×128 bf16 = 32KB = 32 regs. Feasible. But registers might spill. BLOCK_M=64 with 4 warps: acc 32KB/256 lanes = 128B = 32 regs. Safe.

Let's not over-engineer. Keep BLOCK_M=64, BLOCK_N=64, num_warps=4 as the original, and just add split-KV + try num_stages=2.

Hmm, num_stages: the risk is shared memory. On RDNA3 with Triton 3.6, tl.dot with bf16 → wgmma doesn't exist on RDNA; it uses v_mfma_. Triton's pipeliner puts loaded tiles into shared memory when `num_stages>1`? Actually Triton's software pipeliner (`AxisInfo`/`tt.loop_pipeliner`) allocates multi-buffering in shared memory for loads that feed into dots, when the layout requires conversion. On AMD, global→shared isn't a thing (no async copy on RDNA; there's buffer_load directly to VGPR). Triton on AMD typically doesn't use shared memory for GEMM operands at all; it loads directly to registers with layout matching. Shared memory is only used for layout conversions (e.g., transposed loads, reductions across warps).

Actually here, K is loaded "transposed": `offs_buf_k` has `offs_d[:, None]` as the row and `offs_n[None,:]` as column, i.e., a [BLOCK_DMODEL, BLOCK_N] tile where the contiguous dimension (d, stride 1... wait K_Buffer layout is [slots, heads, dim] with stride_buf_khs = dim, stride_buf_kbs = heads*dim. So for fixed kv_head, element (d, n) is at slot[n]*stride_bs + d. Contiguous along d, which is the *first* axis of the tile → the tile is column-major-ish / strided. This is a "transposed" load which likely requires a layout conversion through shared memory on AMD. Hmm.

Alternatively load K as [BLOCK_N, BLOCK_DMODEL] (row-major, coalesced) and use tl.trans(k) — Triton handles it, possibly via shared memory too.

Given uncertainty, changing num_stages is risky for SMEM overflow but the harness will tell me. Actually, maybe I should make num_stages part of the launch and just try 2. But if it fails to compile (SMEM overflow), I lose a round. Hmm. But I have 9 rounds. Let me prioritize:

Round 1 (this): implement split-KV. That's the big structural win (3× parallelism for 16/64 cases, and reduces per-program serial work).

Actually wait. Let me reconsider: is the current kernel already bandwidth-limited? 32 workgroups, each doing 512 iterations of: load 16KB K + dot(64×128×64) + load 16KB V + dot. Per program 16MB... no wait: per program, K reads = 32768 × 128 × 2B = 8MB, V same = 8MB → 16MB per program. 32 programs → 512MB nominal, 134MB unique. If L2 dedupes, 134MB in T time. With 32 workgroups × 4 warps = 128 warps total; each CU has 4 SIMDs... wait W7900: 96 CUs = 48 WGPs × 2 CUs. Each CU has 4 SIMD16 units. So each CU can have 4×... a workgroup of 4 warps on a CU occupies... On RDNA, warps are 32 lanes = 2 SIMD16. So a 4-warp workgroup = 8 wavefronts occupying 2 SIMDs × 4 slots? Each SIMD16 can hold 10 wavefronts. So 4 warps → 8 wavefronts spread over 2-4 SIMDs. Low occupancy → poor latency hiding.

To saturate 794 GB/s we need lots of in-flight bytes. Per wavefront, a 128-byte load... With only 32 workgroups, we'd get maybe 100-200 GB/s. So the current time is likely ~1ms, and the ideal is ~170µs → potential 5x. Split-KV to 256 programs is the key.

Also, I should consider increasing the per-program memory-level parallelism: load K and V for iteration n+1 while computing n. That's what num_stages does. Even without it, more workgroups helps.

OK let me write the code.

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend, O_Partial, Lse_Partial,
    K_Buffer, V_Buffer, qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_pbs, stride_ph,   # partial: [T, H, DV]? need layout
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    num_splits,
    Lq, Lv, BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N,
):
```

Partial layout: let's use [num_splits, T_total, head_num, Lv] with strides. T_total = total new tokens across batch (q_extend.shape[0]). For batch 1, T = Lq.

I'll allocate: `o_partial = torch.empty((num_splits, q_extend.shape[0], head_num, Lv), dtype=torch.float32, device=...)`. Size: 8 × 64 × 32 × 128 × 4 = 8MB. Fine. For Lq=256 with S=2: 2×256×32×128×4 = 8MB. Fine.

Hmm, torch.empty is allowed.

lse_partial: [num_splits, T, head_num] fp32.

Combine kernel: grid (cdiv(T, BLOCK_M2), head_num) — for batch 1 only, plus we handle the causal-free full rows. Actually the combine output rows = T (all new tokens) for the single request. Each row attends to prefix (all splits) + causal part. The causal part is included in split 0's partial. So combine just merges S partials per row.

Combine kernel:
```python
@triton.jit
def _combine_kernel(O_Partial, Lse_Partial, O_Extend, stride_ps, stride_pt, stride_ph, stride_obs, stride_oh,
                    num_splits, T, Lv, BLOCK_T, BLOCK_DV):
    pid_t = tl.program_id(0); h = tl.program_id(1)
    offs_t = pid_t*BLOCK_T + tl.arange(0,BLOCK_T)
    mask_t = offs_t < T
    offs_d = tl.arange(0, BLOCK_DV); mask_d = offs_d < Lv
    m = tl.full([BLOCK_T], -inf)
    # need two passes or online: load all lse values [S, BLOCK_T]
```
Since S is small (≤16), we can load all lse at once as a 2D tile [S_POW2, BLOCK_T] with masking on split index. Then M = max over splits, w = exp(lse - M) (with -inf → 0). Then acc = sum_s w[s] * partial[s]. Accumulate loop over s with a scalar? Or 3D tile? Use a loop over s (unrolled since S is constexpr). Let's make NUM_SPLITS a constexpr so the loop unrolls.

Then out = acc / sum_w; if sum_w == 0 → 0.

Note: lse could be -inf and exp(-inf - M) where M is finite → 0. If M == -inf (all splits empty for that row) → exp(nan?) -inf - (-inf) = nan. Guard: M_fixed = where(M==-inf, 0, M) and w = where(lse==-inf, 0, exp(lse-M_fixed)). Good.

Now, accuracy: partial acc is unnormalized sum of p*v where p = exp(qk - e_max_split). Combine multiplies by exp(lse_s - M) which rescales. Equivalent to standard flash-decoding. Precision should be similar or better. Good.

Wait, careful: acc_s = sum_n exp(qk - m_s) v_n, deno_s = sum_n exp(qk-m_s), lse_s = m_s + log(deno_s). Then out = sum_s exp(lse_s - M) acc_s / sum_s exp(lse_s - M). Yes correct.

For rows with deno_s == 0 (no keys in split s), m_s = -inf, deno = 0, lse = -inf + log(0) = -inf. Set lse=-inf and acc=0. Fine. But careful with the original code's handling: `row_max_fixed = where(row_max==-inf, -1e20, row_max)`. So e_max starts as -inf, first iteration with all -inf row → row_max = -inf → fixed -1e20 → n_e_max = max(-1e20, -inf) = -1e20. Then re_scale = exp(-inf - (-1e20)) = exp(-inf) = 0... wait e_max = -inf initially, so re_scale = exp(-inf + 1e20) = exp(-inf)? -inf - (-1e20) = -inf. Yes 0. p = exp(-inf - (-1e20)) = exp(-inf) = 0. deno stays 0, acc stays 0. e_max = -1e20. Then next iteration real values: n_e_max = max(row_max, -1e20) = row_max (real). re_scale = exp(-1e20 - row_max) = 0. OK fine.

For lse computation in the split kernel: at the end, `lse = e_max + log(deno)`; if deno == 0 → -inf. Use: `has = deno > 0`; `lse = where(has, e_max + tl.log(deno), -inf)`. But e_max could be -1e20 with deno=0 → -inf anyway via where. Good.

Hmm, but there's a subtlety with the "-1e20" trick: if all entries in a split are masked (e.g., chunk beyond prefix, or causal masking for rows where mask_m false), deno = 0 → lse = -inf. Good.

Now the split kernel needs to handle the causal part. Let me write it as: 

```
cur_block_m = program_id(2)  # if grid is (S, head, n_m)
split = program_id(0)
```
Actually let me use grid = (num_splits * n_m, head_num)? Simpler: grid = (num_splits, head_num, n_m) like the original layout but replacing the m axis... The original non-compact grid is (batch, head, m). For split: (split, head, m). Max grid dims fine.

Now the kernel body:

```
if cur_block_m * BLOCK_M >= cur_seq_len_extend: return
...
# prefix part for this split
chunk = tl.cdiv(cur_seq_len_prefix, num_splits)  # round to multiple of BLOCK_N
chunk = ((chunk + BLOCK_N - 1)//BLOCK_N)*BLOCK_N
lo = split*chunk; hi = min(lo+chunk, prefix)
for start_n in range(lo, hi, BLOCK_N): ... (same as stage 1, with mask_n = start_n+offs_n < hi)
# causal part only for split 0
if split == 0: (stage 2 loop)
```

Hmm, careful: `range(lo, hi, BLOCK_N)` with runtime bounds is fine in Triton.

But there's a load-balancing concern: with split 0 also doing causal, when Lq=256, BLOCK_M=64, n_m=4, each split-0 program does 1..4 extra tiles. Negligible.

Alternatively distribute causal across splits: each split s handles causal tiles [s*causal_tiles/S, ...). Adds complexity. Skip.

Now, is it better to make the causal part included in the split range uniformly? For Lq=256, prefix chunk with S=2 is 16384 tokens; causal is ≤256. Negligible.

Now the memory for partial writes: each split program writes BLOCK_M × BLOCK_DV fp32 = 64×128×4 = 32KB. With 256 programs → 8MB written. Then read back 8MB. 16MB traffic → 20µs. Hmm, that's 12% of 170µs. Could reduce by writing bf16 partials? Accuracy risk. Or reduce S for Lq=256 (S=2 → 2×256×32×128×4 = 8MB total anyway).

Alternatively, we could avoid the extra pass by having split programs atomically accumulate... no.

Actually here's a thought: for Lq=256, we have 128 programs already (n_m=4, heads=32). Adding S=2 gives 256. The partial traffic doubles. Maybe S=2 is right, or even S=1 (just use the original path). Let me make S adaptive: 
- programs_base = head_num * n_m_blocks
- S = clamp(ceil(TARGET / base), 1, MAX_S) with TARGET = 192? and only if prefix is long (unknown) — we can gate on max_len_extend? No, prefix unknown. Just always use split path when the fast-path conditions hold; if prefix is short, S splits mostly idle → wasted but correct, and combine cost is the same.

Hmm, but if prefix is very short (e.g., 0 — "历史可以是空的"), then all splits produce -inf and combine gives 0 output... but wait: if prefix is 0 and there IS a causal part, split 0 computes it, lse finite → correct. Good. And for rows where both are empty (impossible: every row has at least itself due to causal including self). OK.

Let me also handle: rows in the m-block beyond cur_seq_len_extend → masked out, not stored.

Edge: `cur_block_m*BLOCK_M >= cur_seq_len_extend: return` — with the split kernel and combine, if a program returns early without writing partials, the combine would read garbage. So the combine must only read rows < T which correspond to valid m blocks. But we should ensure that all (m, split) programs for valid rows actually write. The early-return condition is per m-block, and combine grid covers exactly rows < T. Since n_m_blocks = cdiv(max_len_extend, BLOCK_M) and for batch 1, T = max_len_extend, all m-blocks with cur_block_m*BLOCK_M < T will run. Good, all partials written.

But to be safe, allocate o_partial/lse with torch.empty and ensure every (row<T, split) is written by exactly one program. Yes: grid z-dim = cdiv(T, BLOCK_M) covers rows 0..T-1; each valid m-block writes its rows. Good.

Now what about `max_len_extend`? For batch 1, is max_len_extend passed correctly? It's a parameter of extend_attention_fwd. For batch 1 it should equal the new token count. I'll use it but guard: if max_len_extend != q_extend.shape[0] and batch_size==1 → still fine? Let's just use n_m = cdiv(max_len_extend, BLOCK_M) and T = q_extend.shape[0]. If max_len_extend < T, some rows wouldn't be written → bug. Use n_m = cdiv(T, BLOCK_M) for batch_size==1 to be safe (since for batch 1, all rows belong to the single request). Actually careful: the kernel uses qo_indptr[0], qo_indptr[1] to get the actual length. If actual length < T, then rows beyond aren't processed and partial for them is garbage → combine would write garbage to O_Extend for those rows → but those rows are outside the request anyway (they'd be beyond qo_indptr[1])... but the output tensor might have those rows and we'd write garbage into them (not NaN necessarily, but "写到输出外面" rule). Hmm. Safer: have the combine kernel mask rows by `offs_t < cur_seq_len_extend` (read qo_indptr). Then unwritten rows are never stored. 

Let me do that: combine kernel loads qo_indptr[0], [1] and masks. And also the early-return in the split kernel ensures no writes out of bounds.

Hmm, but there's still the "read uninitialized memory" concern — reading o_partial for rows we don't store is fine as long as we don't store them. But if o_partial contains NaN garbage and we compute exp of it... we compute w from lse (masked), and acc = sum w_s * partial_s. If w_s = 0 and partial_s = NaN → 0*NaN = NaN. Hmm! Uninitialized memory could be NaN patterns. To be safe, use torch.zeros? That costs a memset (8MB → ~10µs). Hmm, that's significant.

Alternative: in the split kernel, when the m-block is invalid we still write zeros/-inf. I.e., instead of early return, we could compute nothing and write lse=-inf, acc=0 with mask... Actually the store is masked by mask_m so invalid rows aren't written anyway.

Better: make the combine's row mask exactly match the union of what split kernels wrote. Split kernel writes rows [cur_block_m*BLOCK_M, min((cur_block_m+1)*BLOCK_M, seq_len_extend)) masked by mask_m = row < cur_seq_len_extend. Combine covers rows 0..cdiv(T,BLOCK_T)*BLOCK_T masked by row < seq_len_extend (using the same qo_indptr). Then any row that combine reads was written by some split program as long as its m-block index matches: combine block b covers rows [b*BLOCK_T, (b+1)*BLOCK_T) and split blocks cover [m*BLOCK_M, ...) with the same partition if BLOCK_T == BLOCK_M. If BLOCK_T is a multiple of BLOCK_M and both start at 0, then rows written = rows < seq_len_extend, which is exactly combine's mask. And every row < seq_len_extend is covered by some split m-block (since cdiv(seq_len_extend, BLOCK_M) ≤ n_m blocks exist... need n_m ≥ cdiv(seq_len_extend, BLOCK_M); with T ≥ seq_len_extend and n_m = cdiv(T,BLOCK_M), yes).

So set BLOCK_T = BLOCK_M in the combine to guarantee alignment, or just use the same mask logic. I'll use BLOCK_T = BLOCK_M = 64 (for the fast path). Hmm, but combine for T=16 with BLOCK_T=64 wastes. Fine, T is small.

Actually, I realize there might be an issue with uninitialized reads producing NaN that then propagates through `acc` even with w=0 in the sum. Let's avoid: instead of `acc += w * partial`, do `acc += tl.where(w == 0, 0.0, w * partial)`. Hmm, tl.where with NaN in the non-selected branch still computes w*partial = NaN but where picks 0. That works: `tl.where(cond, a, b)` selects, so NaN in a is fine if cond selects b. But is the multiply itself an issue? No, no traps. OK, I could add that safety. Actually simpler: since lse is guaranteed written for all rows < seq_len_extend (split kernel always stores lse with mask_m), w is well-defined, and partial acc is also always stored (with mask_m). So all reads are of written memory. Only concern is if some split program returns early... it returns only when cur_block_m*BLOCK_M >= cur_seq_len_extend, in which case all its rows are ≥ seq_len_extend → masked in combine. 

Wait: the early return happens before loading. And the split kernel stores acc masked by mask_m (row < seq_len_extend). So all rows < seq_len_extend get written by all splits. 

But careful: rows in [seq_len_extend, T) are never written and never read (combine masks them). But those rows might be part of the output buffer for other requests — for batch=1 fast path there are none, and o_extend rows beyond the request... T = q_extend.shape[0] = seq_len_extend for batch 1 normally. Fine.

Now, one more concern: does the combine kernel writing O_Extend conflict with anything? No.

Let me now also double check the `num_splits` chunking when prefix is 0: chunk = cdiv(0, S) = 0 → rounded to 0. lo = 0, hi = min(0, 0) = 0 → loop doesn't execute. Good. For split 0, causal still runs. Good.

Now let's think about whether to also improve the inner loop (num_stages, BLOCK_N). Let me consider doing it in a later round after split-KV is verified.

Actually, wait. Let me reconsider the whole approach once more for max speed. The dominant cost is streaming 134MB of KV. The best kernel would maximize bandwidth utilization. Key factors:
1. Enough concurrent workgroups (split-KV) ✓.
2. Coalesced loads. K is loaded as [D, N] tile: address = slot[n]*stride_kbs + d. For fixed n (a column), d varies contiguously (128 elements = 256 bytes). The tile is [128, 64] with the fastest-varying tile axis being axis 0 (d). Triton will figure out coalescing: consecutive threads should read consecutive d. Since the tile's contiguous dim in memory is axis 0, Triton's default blocked layout for a [128,64] tile would assign... it uses the "order" from the pointer analysis. Should be OK.
3. Prefetching / pipelining (num_stages).

I think round 1: split-KV. Round 2+: tune num_stages / BLOCK_N / num_warps.

One more idea for later: since 4 query heads share a KV head, a single program could handle multiple query heads (pack into M) to cut L2 pressure. But L2 probably handles it.

Another important idea: the V load and dot. `acc = acc*re_scale + dot*v_scale`. Fine.

Let me now write the code.

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend,
    O_Partial, Lse_Partial,
    K_Buffer, V_Buffer,
    qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh,
    stride_kbs, stride_kh,
    stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh,
    stride_buf_vbs, stride_buf_vh,
    stride_pos, stride_pht,
    num_splits,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    split = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)      # batch 1 → index 0
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return
    ...
```

Hmm, `if ... return` inside triton.jit at top level is allowed (the original does it).

Wait — a problem: `tl.program_id(0)` is `split` and grid dim 0 = num_splits. OK.

Partial store offsets: O_Partial layout [num_splits, T, H, Lv] contiguous → offset = split*stride_pos + (row)*stride_pht? I'll pass stride_ps (split stride) = T*H*Lv, stride_pt = H*Lv, stride_ph = Lv. Row index within T = cur_seq_extend_start_idx + cur_block_m*BLOCK_M + offs_m (absolute, for batch 1 = offs). Use absolute to be general (works for batch 1 since start=0 usually).

Store: `tl.store(O_Partial + split*stride_ps + rows[:,None]*stride_pt + cur_head*stride_ph + offs_dv[None,:], acc, mask=...)`. Note the original stores O with a `.T` trick — `tl.store(O_Extend + offs_o.T, (...).T, mask=...)`. That's odd; probably for coalescing on RDNA. Storing acc as [M, DV] with DV contiguous should already be coalesced. The .T in the original... `offs_o` is [M, DV] shaped (offs_m[:,None]*stride + offs_dv[None,:]), and then they store `offs_o.T` with value `.T`, i.e., store a [DV, M] tile at the transposed offsets — same memory locations, just different thread mapping. Probably chosen for layout reasons. I'll keep the same pattern in combine for safety? For the combine output store I'll mimic the original.

Let me write the combine kernel:

```python
@triton.jit
def _combine_split_kernel(
    O_Partial, Lse_Partial, O_Extend, qo_indptr,
    stride_ps, stride_pt, stride_ph,
    stride_obs, stride_oh,
    T,
    Lv: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_T: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    pid_t = tl.program_id(0)
    cur_head = tl.program_id(1)
    q_start = tl.load(qo_indptr)
    q_len = tl.load(qo_indptr + 1) - q_start
    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < q_len
    offs_d = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lv
    offs_s = tl.arange(0, NUM_SPLITS_POW2?) 
```
Make NUM_SPLITS a power of 2 constexpr (I'll ensure S is a power of 2 at launch). Then `offs_s = tl.arange(0, NUM_SPLITS)`, load lse tile [NUM_SPLITS, BLOCK_T]:
```
lse = tl.load(Lse_Partial + offs_s[:,None]*stride_ls + (q_start+offs_t)[None,:]*stride_lt + cur_head*stride_lh, mask=(offs_s[:,None]<num_splits_runtime?)...
```
Since NUM_SPLITS is exactly the launch value, no split mask needed. But grid dim 0 = NUM_SPLITS so all exist. Good — all splits write (even empty ones write -inf). ✓.

```
    M = tl.max(lse, 0)              # [BLOCK_T]
    M = tl.where(M == float("-inf"), 0.0, M)
    w = tl.exp(lse - M[None, :])    # [S, T], -inf→0
    w = tl.where(lse == float("-inf"), 0.0, w)
    denom = tl.sum(w, 0)            # [T]
    acc = tl.zeros([BLOCK_T, BLOCK_DV], tl.float32)
    for s in range(NUM_SPLITS):   # constexpr loop → unrolled? tl.static_range
        p = tl.load(O_Partial + s*stride_ps + rows[:,None]*stride_pt + head*stride_ph + offs_d[None,:], mask=mask_t[:,None]&mask_d[None,:], other=0.0)
        acc += p * w[s][:, None]   # w[s] is a row of w → indexing a tensor row? Triton doesn't support w[s] directly.
```
Hmm, extracting row s from a [S, T] tile isn't directly supported. Alternative: load w per s separately, or restructure: loop over s, load lse_s as [BLOCK_T] vector, accumulate online:

```
    m_run = tl.full([BLOCK_T], -inf)
    acc = zeros
    den = zeros
    for s in tl.static_range(NUM_SPLITS):
        lse_s = tl.load(Lse + s*stride_ls + rows*stride_lt + head, mask=mask_t, other=-inf)
        m_new = tl.maximum(m_run, lse_s)
        m_new_safe = tl.where(m_new == -inf, 0.0, m_new)
        scale_old = tl.exp(m_run - m_new_safe)  # careful -inf - 0 = -inf → 0 ✓ ; but if m_run=-inf and m_new finite → exp(-inf)=0 ✓
        w_s = tl.exp(lse_s - m_new_safe)  # -inf - 0 = -inf → 0 ✓
        p = tl.load(O_Partial + ...)
        acc = acc * scale_old[:,None] + p * w_s[:,None]
        den = den * scale_old + w_s
        m_run = m_new
    out = acc / tl.where(den==0, 1.0, den)[:,None]
```
Careful with NaN: if m_run = -inf and m_new = -inf → m_new_safe = 0, scale_old = exp(-inf - 0) = 0, w_s = 0. acc = acc*0 + p*0. p loaded as 0 (masked other=0) but actual stored value is 0 anyway. No NaN since lse is -inf not NaN, and p is finite. ✓

If lse_s = -inf but m_new finite: w_s = exp(-inf) = 0 ✓.

Also mask rows ≥ q_len: lse_s loaded with other=-inf → den=0 → out = acc/1 = 0, and store is masked anyway. ✓

Use `tl.static_range` — available in Triton 3.x as `tl.static_range`. Yes.

Now, NUM_SPLITS must be a compile-time constant. Fine.

Now the store to O_Extend. Mimic original:
```
    offs_o = (rows[:,None]*stride_obs + cur_head*stride_oh + offs_d[None,:])
    tl.store(O_Extend + offs_o.T, out.T, mask=(mask_t[:,None]&mask_d[None,:]).T)
```

Now let me write the split kernel fully.

```python
@triton.jit
def _fwd_split_kernel(
    Q_Extend, K_Extend, V_Extend, O_Partial, Lse_Partial,
    K_Buffer, V_Buffer, qo_indptr, kv_indptr, kv_indices,
    sm_scale, k_scale, v_scale, kv_group_num,
    stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh,
    stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh,
    stride_pos, stride_pt, stride_ph, stride_ls, stride_lt, stride_lh,
    num_splits,
    Lq: tl.constexpr, Lv: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr, BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    split = tl.program_id(0)
    cur_head = tl.program_id(1)
    cur_block_m = tl.program_id(2)
    cur_kv_head = cur_head // kv_group_num

    cur_seq_extend_start_idx = tl.load(qo_indptr)
    cur_seq_len_extend = tl.load(qo_indptr + 1) - cur_seq_extend_start_idx
    cur_seq_kv_start_idx = tl.load(kv_indptr)
    cur_seq_len_prefix = tl.load(kv_indptr + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    offs_n = tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    rows = cur_seq_extend_start_idx + cur_block_m * BLOCK_M + offs_m
    mask_m = (cur_block_m * BLOCK_M + offs_m) < cur_seq_len_extend
    mask_d = offs_d < Lq
    mask_dv = offs_dv < Lv

    offs_q = rows[:, None]*stride_qbs + cur_head*stride_qh + offs_d[None,:]
    q = tl.load(Q_Extend + offs_q, mask=mask_m[:,None] & mask_d[None,:], other=0.0)

    acc = tl.zeros([BLOCK_M, BLOCK_DV], tl.float32)
    deno = tl.zeros([BLOCK_M], tl.float32)
    e_max = tl.zeros([BLOCK_M], tl.float32) - float("inf")

    # ---- this split's slice of the prefix ----
    chunk = (cur_seq_len_prefix + num_splits - 1) // num_splits
    chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    lo = split * chunk
    hi = tl.minimum(lo + chunk, cur_seq_len_prefix)

    for start_n in range(lo, hi, BLOCK_N):
        ... same as stage 1 but mask_n = (start_n+offs_n) < hi
```
Wait: `tl.multiple_of(start_n, BLOCK_N)` — with lo a multiple of chunk which is a multiple of BLOCK_N, still fine. But `range(lo, hi, BLOCK_N)` — Triton requires the loop bounds; using multiple_of hint might be wrong if lo isn't... it is a multiple of BLOCK_N since chunk is. I'll keep the hint or drop it. Let me drop it to avoid issues (it's just an optimization hint). Actually `tl.multiple_of` on a scalar... the original applies it to start_n. I'll keep it but it's safe.

Hmm, one concern: `chunk` when cur_seq_len_prefix is huge and num_splits=1 → lo=0, hi=prefix → same as original. Fine.

```
    # ---- causal part, only split 0 ----
    if split == 0:
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m+1)*BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            ... stage 2
```

Then epilogue:
```
    den_safe = tl.where(deno == 0.0, 1.0, deno)
    lse = tl.where(deno == 0.0, float("-inf"), e_max + tl.log(den_safe))
    off_p = split*stride_pos + rows[:,None]*stride_pt + cur_head*stride_ph + offs_dv[None,:]
    tl.store(O_Partial + off_p, acc, mask=mask_m[:,None] & mask_dv[None,:])
    off_l = split*stride_ls + rows*stride_lt + cur_head*stride_lh
    tl.store(Lse_Partial + off_l, lse, mask=mask_m)
```

Note: when deno==0, e_max may be -1e20 (finite) or -inf; log(den_safe)=log(1)=0 → lse = where(false,...) → -inf. ✓

Now the launch code.

```python
def _split_extend_attention_fwd(...):
    ...
```

Conditions for the fast path:
- batch_size == 1
- custom_mask None and is_causal (already checked)
- k_buffer/v_buffer... prefix might be 0; still fine.
- head_num ≥ 1, kv_group_num ≥ 1.
- Lv > 0, Lq > 0.
- Also, `Lq` and `Lv` need next_power_of_2 ≤ some limit. Keep generic.

num_splits selection: 
```
n_m = triton.cdiv(max_len_extend, BLOCK_M)  # for batch 1, max_len_extend should be T
```
Hmm, better use q_extend.shape[0] = T. For batch 1, n_m = cdiv(T, BLOCK_M).
```
base = head_num * n_m
S = 1
while S < 16 and base * S < TARGET: S *= 2   # TARGET ~ 192 or 256
```
For head_num=32, n_m=1: base=32 → S: 32<192→S=2 (64<192)→S=4(128<192)→S=8(256≥192 stop) → S=8. Good.
For n_m=4: base=128 → 128<192 → S=2 → 256. Good.
For n_m=8 (T=512): base=256 ≥192 → S=1 → then use the original kernel path (or the split kernel with S=1; simpler to fall back to the original kernel when S==1).

Hmm, with S=1 the split path would still work but adds partial-write traffic. Better: if S==1, call the original `_fwd_kernel` with the non-compact grid. Good.

But wait, there's a subtlety for T=16 with BLOCK_M=64: n_m=1, and only 16 of 64 rows used. The wasted compute: tl.dot with M=16 is fine. But BLOCK_M=64 wastes 4× compute on QK^T. Since we're memory bound, it doesn't matter much. But it does waste registers/SMEM. Could use BLOCK_M=16 for small T. tl.dot requires M ≥ 16 for the AMD MMA (mfma 16x16x16 or 32x32). BLOCK_M=16 works. Let me add: BLOCK_M = min(64, max(16, next_power_of_2(T)))? For T=16 → 16. That reduces wasted work 4×, and reduces partial buffer 4× (16×32×128×4×8 = 2MB). Nice. But it changes the block-size helper which is shared with the fallback path. I'll compute a separate block size for the split path.

Hmm, careful: with BLOCK_M=16 and BLOCK_N=64, the dot is [16,128]x[128,64] → fine.

Let me define in the split path:
```
BLOCK_M = 16 if T <= 16 else 32 if T <= 32 else 64
```
Or simply `min(64, triton.next_power_of_2(T))` with a floor of 16.

Now let me also reconsider TARGET. 96 CUs. With num_warps=4 per workgroup, and each CU being 2 SIMD... Actually "48 WGP × 2 CU = 96 CU". Each CU has 4 SIMD16 = 2 SIMD32 = can run 2 warps concurrently per slot... A workgroup of 4 warps maps to 2 wavefronts (32-lane) × ... hmm RDNA wavefronts are 32 or 64 lanes. With wave32, a 4-warp workgroup = 4 wavefronts. Each CU can host many wavefronts (up to 8-16 per SIMD). So multiple workgroups per CU are possible if registers allow. Registers: our kernel uses maybe 100-200 VGPRs per thread. With 256 threads (4 warps) and 512 VGPRs max per thread... total VGPR file per CU = 4 SIMD × 512 regs × 32 lanes × 4B = 256KB. Our acc alone (64×128 fp32 = 32KB) + q (16KB) + others. Per workgroup maybe 64-96KB → 2-3 workgroups per CU possible. So 96 CUs × 2 = 192 concurrent workgroups. TARGET=192 seems reasonable. Let me use TARGET = 192 and MAX_SPLITS = 16.

Hmm, but too many splits also means more combine traffic. For T=64, S=8: partial = 8*64*32*128*4 = 8MB. Write+read = 16MB = 20µs at 794GB/s. Compared to 170µs floor → 12% overhead. With S=4: 4MB → 10µs total, 128 workgroups. Hmm, 128 workgroups over 96 CUs = 1.33 waves → poor tail utilization (some CUs get 2, some 1 → 2× imbalance in the tail). 192-256 is smoother.

Let me pick S=8 for the 16/64 cases. Actually let's think about it differently: we want each workgroup to have enough work. With prefix 32768 and S=8, each does 4096 tokens = 64 iterations of BLOCK_N=64. That's plenty. S=16 → 32 iterations, still fine, and 512 workgroups. Partial traffic 16MB → 40µs. Too much. S=8 it is.

Alternatively reduce partial precision: store acc as fp32 but... we could store the *normalized* partial (acc/deno) plus lse; then combine is a weighted average. Doesn't save bytes.

OK. Another thought: could we skip the separate combine kernel by making the last split... no, needs a barrier.

Let me now think about whether the partial write/read traffic can be reduced by using a smaller intermediate: we could store acc/deno (normalized) — same size. No.

Alright, let's write it.

One more consideration: the number of programs also affects L2 reuse. With S=8 and 32 heads: 256 programs. Program (s, h, m). The 4 heads sharing a KV head with the same s read the same data → good L2 locality if scheduled together. Grid order: program_id(0)=split varies fastest? In Triton/CUDA the x dimension varies fastest in scheduling. So programs (0,0,0),(1,0,0),...,(7,0,0),(0,1,0)... i.e., consecutive x = different splits of the same head. That means the 8 splits of head 0 read *different* chunks — bad for L2 sharing among the 4 heads of the same KV group. Better to make head the fastest-varying: grid = (head_num, num_splits, n_m) with program_id(0)=head. Then programs 0..3 (heads 0-3, same kv head, same split) read the same chunk → perfect L2 reuse. Then splits vary.

So: grid = (head_num, num_splits, n_m), with cur_head = program_id(0), split = program_id(1), cur_block_m = program_id(2).

Hmm, but the original grid is (batch, head, m) with head as y. Whatever; I'll use (head_num, num_splits, n_m) — head fastest. Actually, does hardware schedule in x-fastest order? Yes, generally blocks are dispatched in linear order with x fastest. Good.

Hmm, but wait: 4 heads sharing a KV head reading the same 4096-token chunk (4096*128*2 = 1MB for K, 1MB for V = 2MB per split-chunk per kv head). 4 heads × concurrent → L2 needs to hold ~2MB for the group. With 96 CUs running ~192 workgroups concurrently covering 48 (head,split) pairs... it should be fine.

Actually hmm, there's a subtlety: maybe better to have the m dimension fastest? No, m=1 typically.

Let me finalize grid = (head_num, num_splits, n_m).

Now writing the launch code inside extend_attention_fwd:

```python
    use_split = (
        batch_size == 1
        and max_len_extend == q_extend.shape[0]   # hmm, maybe not require
    )
```
Let me not require max_len_extend consistency; I'll compute n_m from q_extend.shape[0] (T) and pass T. Actually the split kernel uses qo_indptr for the real length, so max_len_extend is only used for grid sizing. Use T = q_extend.shape[0]. For batch 1, T is the whole request's new tokens. Then rows = qo_indptr[0] + m*BLOCK_M + offs_m which for batch 1 = m*BLOCK_M + offs_m ≤ ... if actual len < T, masked. ✓

Let me write:

```python
    T = q_extend.shape[0]
    if batch_size == 1 and T > 0:
        BLOCK_M = min(64, max(16, triton.next_power_of_2(T)))
        n_m = triton.cdiv(T, BLOCK_M)
        base = head_num * n_m
        num_splits = 1
        while num_splits < 16 and base * num_splits < 192:
            num_splits *= 2
        if num_splits > 1:
            o_partial = torch.empty((num_splits, T, head_num, Lv), device=q_extend.device, dtype=torch.float32)
            lse_partial = torch.empty((num_splits, T, head_num), device=..., dtype=torch.float32)
            grid = (head_num, num_splits, n_m)
            _fwd_split_kernel[grid](...)
            _combine_split_kernel[(triton.cdiv(T, BLOCK_M), head_num)](...)
            return
```

Wait, `_combine_split_kernel` grid: cdiv(T, BLOCK_T) with BLOCK_T = BLOCK_M. For T=16, BLOCK_M=16 → 1 block. Fine.

Hmm, one thing: for the combine, BLOCK_T=BLOCK_M=64 and T=256 → 4 blocks × 32 heads = 128 programs. Each loads 8×64×128 fp32 = 256KB... that's 8MB total read. It's memory bound, fine.

Now about `Lv` possibly not a power of 2: BLOCK_DV = next_power_of_2(Lv). The partial buffer's last dim is Lv. Offsets use offs_dv < Lv masked. ✓

Also `tl.log` — is it available? `tl.log` exists in triton.language. Yes.

Potential issue: `tl.exp` of -inf → 0. On RDNA, exp(-inf) = 0 with the fast exp approximation? Triton uses `__expf`-like or libdevice exp. exp(-inf) should be 0. The original code already relies on exp(-inf - ...) = 0 (re_scale = tl.exp(e_max - n_e_max) with e_max=-inf initially). So it's already assumed

Considering the limited time by the user, I have to give the solution based on the thinking directly now.