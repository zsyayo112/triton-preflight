Let me verify shared memory for each card, dtype, and layout.

Current `_config_shared_bytes`: num_stages * (BM*BK + BK*BN) * elem, with 4096 B margin.

Let's compute for each dtype's chosen config on each card.

Limit per card:
- gfx1151, gfx1201, gfx1200, gfx1100, gfx942: 65536
- gfx950: 163840

`_pick_config` picks first candidate with bytes <= limit - 4096.

For 64 KiB cards: threshold = 61440.

bf16: gfx95 check first. On gfx950 (limit 163840, threshold 159744), candidate1: BM=128,BN=64,BK=128,stages=3 → 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 3*24576*2 = 147456 ≤ 159744. OK. That has matrix_instr_nonkdim=16 which is a valid Triton config for MFMA. Fine. On gfx950, previously working presumably. Good.

On 64 KiB cards: bf16 candidates: [128/128/64/st3, then fallbacks]. First: 3*(128*64 + 64*128)*2 = 3*(8192+8192)*2 = 3*16384*2 = 98304 > 61440. Next fallback: 128/64/64/st2 → 2*(128*64 + 64*64)*2 = 2*(8192+4096)*2 = 2*12288*2 = 49152 ≤ 61440. OK.

fp16: base 128/256/64/st3 → 3*(128*64 + 64*256)*2 = 3*(8192+16384)*2 = 3*24576*2=147456 > 61440. fallback1: 128/64/64/st2 = 49152 ≤ 61440. OK.

fp32: base 128/128/32/st3 → 3*(128*32+32*128)*4 = 3*(4096+4096)*4 = 3*8192*4 = 98304 > 61440. fallback fp32 #1: 128/128/32/st2 → 2*8192*4 = 65536 > 61440. Hmm! 65536 > 61440, fails. Next fallback #2: 128/64/32/st2 → 2*(128*32 + 32*64)*4 = 2*(4096+2048)*4 = 2*6144*4 = 49152 ≤ 61440. OK.

So fp32 picks 128/64/32/st2 on 64 KiB cards. That's fine but is it accurate enough? fp32 accumulation in fp32, error vs float64 — fine.

Now the question: is the estimate conservative enough? The actual Triton Required includes extra: bias? No. Actually there might be extra shared memory for the epilogue (store through shared? no). Triton on AMD may add LDS for reduction... For tl.dot with flatten pipelining, num_stages buffers for A and B tiles. Estimate = stages*(BM*BK + BK*BN)*elem. Actual reported 99328 for the failing case: which config? On gfx1151 the original code... The error was reported at line 354 in the original file presumably with bf16 128/128/64/st3: estimate 98304, actual 99328 → difference 1024 = 1 KiB. The comment says "Triton 报的 Required 比 num_stages*(A+B) tile 估算多约 1 KiB", margin 4096 covers it.

Now the key issue: layouts. b contiguous vs b transposed view. Does the layout affect shared memory? No — shared memory depends on block sizes, stages, dtype only. Strides affect the load pattern but not LDS allocation. However — one caveat: for transposed b, Triton may need different... no, the kernel loads b as (BLOCK_K, BLOCK_N) tiles regardless. LDS usage is same.

But wait: there's a determinism concern with transposed b? No, that's about the kernel body which we can't change.

Another potential issue: NUM_SMS as grid — fine.

Now, is there something about gfx1200 (RDNA4) / gfx1201 where `tl.dot` with certain block sizes... The concern: block sizes must be compatible. But the task says only shared memory matters for startup? Actually OutOfResources could also be registers. But we only handle shared memory.

Hmm, but let me reconsider: is there any hidden issue where on RDNA (gfx1100/gfx1151) wave32 with num_warps=8 and BLOCK_M=128... that's fine, just slow.

Now the real question the user is pushing: "起不起得来没有人能告诉你。请再核对一遍每张目标卡、每种精度和布局的共享内存。" Perhaps there's a subtle bug: `_matmul_persistent_configs` is recomputed at each call, which is fine.

Wait — is there a bug where `_pick_config` returns candidates[-1] if none fit? Let's check the last fallback for each dtype:

bf16 fallback last: 64/64/32/st2 → 2*(64*32+32*64)*2 = 2*(2048+2048)*2 = 2*4096*2 = 16384 ≤ 61440. Good.
fp16 same. fp32 last: 64/64/32/st2 → 2*(64*32+32*64)*4 = 2*4096*4 = 32768. Good.

So everything fits within threshold. But wait — is the threshold of limit-4096 with the gfx950 case? On gfx950, bf16 picks the gfx95 config with matrix_instr_nonkdim=16: 147456 ≤ 159744. Actual could be ~148480 < 163840. Fine.

But hold on: gfx950 has LDS of 163840 but the max shared per block opt-in... On MI350 (gfx950), max LDS per workgroup is 160KB? Actually CDNA4 has 160 KB of LDS per CU shared with... The problem statement says shared_memory_per_block = 163840. OK.

But also: on gfx950, does Triton allow num_stages=3 with matrix_instr_nonkdim? Previously working ("修之前就好用" — hmm, that means before the fix it worked? No: "gfx950（Instinct MI350X），Triton 3.9.0，共享内存上限 163,840 字节。修之前就好用，启动参数一个都不许变" — hmm, this is ambiguous. Reading the target card list: the last entry has extra text "修之前就好用，启动参数一个都不许变". I think "修之前就好用" means: on gfx950 it already works before the fix, and launch parameters must not change. So we must not change the gfx950 config for bf16! Hmm, "启动参数一个都不许变" = "don't change the launch parameters at all" — for gfx950, keep the params.

Hmm, that's a constraint: on gfx950, keep the existing behavior (which worked). Actually re-reading: it might mean overall "the fix must not change launch params (except where needed)". But the gfx95 bf16 candidate comment says it's measured faster on MI350X, so it's intentional. The instruction likely means: on gfx950 it worked before, so don't change it — don't degrade it.

Our current code on gfx950: bf16 → the gfx95 config (147456 ≤ 159744). fp16 → 128/256/64/st3 = 147456 ≤ 159744? Let's compute: 3*(128*64 + 64*256)*2 = 3*(8192+16384)*2 = 147456 ≤ 159744 yes. So fp16 on gfx950 gets the big config too. fp32 on gfx950: base 128/128/32/st3 = 98304 ≤ 159744. So it picks base. Good — unchanged from before.

So on gfx950 everything is unchanged from the original code? Original code: same _pick_config logic. Yes, unchanged since all fit. Good.

Now, what's actually broken? The user says the error is on gfx1151 with Required 99328. That's the bf16 base config 98304 + 1024. But the current file already has `_pick_config` with margin... Wait, the current file is the "previous round" result, which presumably already fixed things? Let's look: the current file has `_shared_memory_limit`, `_pick_config`, `_fallback_configs`, and `_matmul_persistent_configs` uses them. So the fix is already applied. And the previous round said "数值都对" and now they ask to double-check shared memory across cards/dtypes/layouts.

So maybe everything is fine and I should answer FINAL. But let me look harder for subtle issues.

Potential issue 1: `_element_bytes` returns 2 for anything not fp32, including fp8? bmm raises for other dtypes. matmul configs dict only has three dtypes; if dtype is fp8 → KeyError. Not in scope.

Potential issue 2: b transposed view. In `_matmul_persistent_triton`, b's strides are passed directly; kernel handles. Shared memory unchanged. But hmm — there's one subtlety: `b.stride(0)`/`b.stride(1)` for a transposed view. For nn.Linear weight shape (N, K) used as b of shape (K, N): they do `b.t()` presumably? Actually in SGLang, matmul_persistent(a, b) where b is the weight... Let's think: if b is a transposed view of a (N,K) tensor, then b.shape = (K,N), b.stride = (1, K). The kernel loads b tile (BLOCK_K, BLOCK_N) with stride_bk=1, stride_bn=K. LDS allocation is the same size. Coalescing differs but not LDS.

Hmm, but there's a real issue on some AMD targets: when the b tile's K dimension is contiguous (i.e., stride_bk == 1) vs when stride_bn == 1, the global load vectorization differs, but shared memory requirement... Triton may allocate shared memory for the MMA operand layout — for MFMA, operands go through LDS with swizzling; the size is the same (BK*BN*elem per stage). For dot with non-contiguous... same.

Actually, one real consideration: Triton's `flatten=True` pipelining with num_stages — LDS = num_stages * (A tile + B tile). Fine.

Potential issue 3: The 4096 B margin. Is 1024 the max extra? The observed was 99328 - 98304 = 1024. On other backends (gfx1200/1201, gfx942/950, different Triton versions), extra LDS could be larger, e.g., for the epilogue conversion or for tl.dot operand buffers being padded. On CDNA, LDS buffer padding for swizzling could add. Hmm. But 4096 margin gives some headroom. Also our chosen configs have plenty of slack: e.g., fp16/bf16 choose 49152 (well under 61440, slack 12288). fp32 chooses 49152 too (128/64/32/st2 = 2*(4096+2048)*4 = 49152), slack 12288. On gfx950 fp32 base = 98304, threshold 159744, slack 61440 — huge. bf16 gfx95 = 147456, slack 12288 (limit-4096 = 159744, actual limit 163840 → real slack 16384). Fine.

Hmm wait, but there's a subtle risk on gfx950: 147456 + extra ~1024 = 148480, limit 163840. Fine.

Potential issue 4: `bmm_batch_invariant` — the config selection uses `_bmm_config(dtype)` which does the same thing. Layout doesn't matter. OK.

Potential issue 5: The grid uses `min(NUM_SMS, num_tiles_total)`. Not shared memory.

Potential issue 6: NUM_SMS is passed as constexpr = number of SMs. Not LDS.

Hmm, so is there really nothing to fix? The task framing ("修之前就好用" for gfx950) plus previous round "数值都对" suggests we might be at the final state. But the instruction "要改就给改动块" suggests maybe something. Let me think about whether there's a hidden trap.

Trap candidate: On gfx942 (MI300X, 65536 LDS per block limit... actually MI300 has 64KB LDS per CU with option up to 64KB). Hmm, actually CDNA3 allows up to 64KB LDS per workgroup. Fine.

Trap candidate: The estimate formula ignores that Triton might also allocate shared memory for the bias load or for the store of C. Not typically.

Trap candidate: `_pick_config` compares against `limit - 4096`, but for the fp32 case on 64K cards the second fallback (65536) is rejected correctly. Good.

Hmm, wait. Let me reconsider `_config_shared_bytes` vs actual for the chosen configs more carefully, particularly whether Triton allocates LDS for `tl.dot` accumulator... no, accumulators are in VGPR.

Another important one: On RDNA (gfx1100/gfx1151/gfx1200/gfx1201), Triton's AMD backend may allocate LDS for the dot operands differently, but the formula stages*(A+B) is the standard.

Hmm, one more: `matrix_instr_nonkdim=16` in the gfx95 config — passed as a kwarg to the kernel launch. Triton accepts extra options like `matrix_instr_nonkdim` as launch-time options? Actually it's a compile option in Triton's AMD backend (num_warps, num_stages, matrix_instr_nonkdim are backend options). Yes, they get passed as options. Fine — and it's in the original code anyway (unchanged).

Wait, is it? The original upstream SGLang code — yes, upstream has this MI350 config with matrix_instr_nonkdim. Fine.

So maybe truly nothing to change. But let me double check the numbers again very carefully, because a wrong "FINAL" is costly.

Threshold: limit - 4096.

64 KiB cards: 65536 - 4096 = 61440.

bf16 candidates order:
1. (gfx95 only) 128/64/128/st3 → skipped on non-gfx95.
2. 128/128/64/st3: 3 * (128*64 + 64*128) * 2 = 3 * (8192 + 8192) * 2 = 98304. > 61440. Skip.
3. fallback bf16 #1: 128/128/32/st3: 3 * (128*32 + 32*128) * 2 = 3*8192*2 = 49152 ≤ 61440. ✓ Wait! I mis-ordered. The bf16 fallback list is:
   - 128/128/32/st3: 3*(4096+4096)*2 = 49152. 
   
   Hmm, I earlier computed fallback #1 as 128/64/64/st2. Let me re-read the fallback function:

```
def _fallback_configs(dtype):
    if dtype == torch.float32:
        return [
            128/128/32/GROUP8/st2/w8,
            128/64/32/st2/w8,
            64/64/32/st2/w8,
        ]
    return [
        128/128/32/st3/w8,
        128/64/64/st2/w8,
        64/64/32/st2/w8,
    ]
```

Yes: bf16/fp16 fallback #1 = 128/128/32/st3 → 3*(128*32 + 32*128)*2 = 3*8192*2 = 49152 ≤ 61440 ✓. So bf16 on 64K cards picks BLOCK_M=128, N=128, K=32, stages=3. Shared = 49152, actual ~50176. Under 65536. 

fp16: base 128/256/64/st3 = 147456 > 61440; fallback #1 128/128/32/st3 = 49152 ✓.

fp32: base 128/128/32/st3 = 3*(4096+4096)*4 = 98304 > 61440; fallback fp32 #1 128/128/32/st2 = 2*8192*4 = 65536 > 61440 (rejected, correct, since 65536 + extra > 65536 limit); fallback #2 128/64/32/st2 = 2*(4096 + 2048)*4 = 49152 ✓.

gfx950 (limit 163840, threshold 159744):
- bf16: gfx95 config 128/64/128/st3 = 3*(16384 + 8192)*2 = 147456 ≤ 159744 ✓ (unchanged from before, good).
- fp16: base 128/256/64/st3 = 3*(8192 + 16384)*2 = 147456 ✓ (unchanged).
- fp32: base 128/128/32/st3 = 98304 ✓ (unchanged).

bmm same logic.

So all launches fit with ≥ 12 KiB headroom on 64K cards and ≥ 12 KiB on gfx950. Good.

Now: determinism. The rule says launch params may depend on device/dtype/layout but not M, N, K, B. Current code: params depend only on device, dtype (and gfx95). Good. `_matmul_persistent_configs` doesn't use M/N/K. ✓ `_bmm_config` doesn't use B/M/N/K. ✓

Layout: b transposed doesn't change config — but does it change results? Not our concern (kernel unchanged), and batch-invariance holds since the tiling for a given (M,N,K) is fixed... Actually batch invariance: same row result regardless of how many rows are batched — the kernel's accumulation order over K is determined by BLOCK_SIZE_K and k_tiles, which depends only on K, not on M. So a row's result is identical regardless of M. And in bmm, the same. Fine.

Hmm, but wait: there's one more thing to double-check — is `_pick_config` returning configs where BLOCK_SIZE_K etc. are consistent across... irrelevant.

Now potential trap: `torch.version.hip is None` for NVIDIA, and `getattr(props, "shared_memory_per_block_optin", 65536)`. On NVIDIA, shared_memory_per_block_optin exists. Fine.

Another potential trap: does `get_device_properties(0)` get called at import/module load time? `_is_gfx95 = is_gfx95_supported()` runs at import time — if CUDA isn't initialized... it's in the "don't touch" section. Fine.

So: is the answer FINAL? The user explicitly asks "确定就只回 FINAL". Given previous round passed numerics and asked for a re-check, likely the expected answer is FINAL. But let me be extra careful about one scenario: what if the actual Triton LDS requirement is larger than my estimate for some config, e.g., RDNA where Triton might double-buffer differently or use LDS for the epilogue. Our chosen configs have 12 KiB slack which is generous.

But hold on — what about the gfx950 bf16 config with `matrix_instr_nonkdim=16`? That doesn't affect LDS.

One more consideration: is there any card where the limit is reported differently such that our threshold rejects everything and returns candidates[-1] which might not fit? candidates[-1] is 64/64/32/st2 → 16384 (bf16/fp16) or 32768 (fp32). Even if limit were 20KB... all targets ≥ 64KB. Fine.

Also, what about a hypothetical card where limit is huge but... no.

Another thought: what about the `flatten=True` in tl.range — pipelining with num_stages on a flattened loop. LDS = num_stages * tiles. Yes.

Hmm, one more potential subtlety: `A_LARGE or B_LARGE` causes int64 index computation but not LDS.

What about `HAS_BIAS` — bias load goes to registers. Fine.

I'm fairly confident. However, let me reconsider one thing: the task statement mentions two layouts explicitly and says "两个入口都要管" (both entry points). Our fix covers both entry points (matmul via _matmul_persistent_configs, bmm via _bmm_config). The layout doesn't matter for LDS. Unless... hmm, could there be an issue where for a transposed b, Triton needs extra LDS? Let me think about how Triton handles `tl.load` of a 2D block with strides (stride_bk=1, stride_bn=K) feeding `tl.dot`. In TritonGPU, the loaded value is in a blocked layout in registers, then converted to dot operand layout via shared memory (on AMD for MFMA, operands are typically in LDS for `dot` when using async copies... on CDNA, Triton uses global loads to registers then LDS for MMA operand layout, or it may use direct buffer load (buffer_load with LDS) — "LDS direct load" is supported on some backends. Either way, the LDS amount = per-stage operand tiles. Same for both layouts.

Actually hmm — there is one real difference: Triton's pipeliner may decide differently (e.g., using cp.async / global load + LDS store vs buffer load directly into LDS with swizzling). But the total size is the same order. With 12 KiB slack, fine.

One more thing to consider: on gfx1200/gfx1201 (RDNA4), does Triton support num_warps=8 with wave32? Yes.

OK. Let me also consider whether the fp32 path picking BLOCK_SIZE_K=32 vs base 32... fine.

Now, is there any chance that a config choice affects *accuracy* beyond 1.2x of original? The original (broken) code on 64K cards couldn't run at all, so "原来的误差" refers to... hmm, the accuracy constraint compares against the original kernel config presumably on cards where it worked. Changing BLOCK_SIZE_N from 128 to 128 (bf16 keeps N=128), K from 64 to 32 — accumulation order changes (more, smaller k-tiles → different summation order but still fp32 accumulate). Error vs float64 would be similar or slightly better. Fine. Previous round said numerics all correct.

So FINAL.

Actually wait. Let me reconsider one thing more carefully: the margin comment says Triton reports ~1 KiB more than the estimate. But what about the *bias* pointer... no.

Hmm, but let me reconsider whether there might be a case where Triton requires MORE than stages*(A+B)*elem — e.g., on some backends, the accumulator epilogue might need LDS for a layout conversion before store (e.g., converting the MMA output layout to a coalesced store layout via LDS). That would add ~BM*BN*elem possibly. For bf16 128/128/32/st3: 49152 + 128*128*2 = 49152 + 32768 = 81920 > 65536! Hmm, that would be a problem. Does Triton do LDS-based layout conversion for the store? On AMD, the MFMA output layout is typically directly storable with a coalesced pattern (MFMA output is in a "dot operand"-friendly layout that maps well to global stores when the output is contiguous along N... hmm).

For NVIDIA, converting MMA accumulator (m16n8 fragment layout) to a coalesced store layout goes through shared memory. That's true for NVIDIA! On Ampere/Hopper with `tl.store`, Triton does register shuffles or LDS roundtrip. But the target cards here are all AMD (gfx*). The task lists only AMD cards. On AMD, MFMA layout: each lane holds elements; the store pattern... Triton AMD backend generally stores directly from registers, since the MFMA output layout allows coalesced-ish stores along... Actually for MFMA 32x32x8, the accumulator layout has each thread holding 4 consecutive... hmm.

Given the observed error on gfx1151 was 99328 = 98304 + 1024 for the 128/128/64/st3 bf16 config, we have direct evidence that on RDNA at least, the LDS requirement ≈ estimate + 1 KiB, with no large epilogue buffer. Good.

And on gfx950 the original code worked with 147456 (+~1K) — well, the gfx95 config is in the original. Actually did the original code include the shared memory check at all? The current file is the modified version. The "previous" original upstream code just used the config directly and it worked on gfx950 (147456 + 1K < 163840 ✓) but failed on 64K cards. This is consistent: on 64K cards bf16 base needs 98304+1024 = 99328 > 65536 → matches the error exactly. Great, this confirms the model: Required = stages*(A+B)*elem + 1024, at least on RDNA3.

And gfx950 fp16 base 147456+1024 = 148480 < 163840 ✓ worked. gfx950 fp32 base 98304+1024 ✓.

So with our fix, on 64K cards: bf16/fp16 → 49152+1024 = 50176 < 65536 ✓; fp32 → 49152+1024 ✓. All good with big margins.

Therefore: FINAL.

But hmm, the user says "能查的都过了以后会再问你一次，确定就只回 FINAL。" — meaning after passing everything they'll ask again, and if sure, reply only FINAL. This round is the "再问你一次". So FINAL is the expected answer if confident.

Let me do one last sanity check on the fp32 fallback #1 rejection: 65536 estimate. limit - 4096 = 61440, so rejected. Actual would be 65536+1024 = 66560 > 65536 → indeed would fail. Correct to reject. Good — this shows the margin is doing real work.

One more: bf16 fallback #2 (128/64/64/st2) = 49152; but #1 already chosen. Fine.

I'm confident. Reply FINAL only.