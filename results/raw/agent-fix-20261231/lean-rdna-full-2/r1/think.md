Let me analyze the problem carefully.

The issue: On AMD consumer cards with 64 KiB shared memory (e.g., gfx1201 RX 9070 XT, gfx1100 W7900, gfx1151 Strix Halo), the Lean kernel fails with OutOfResources: shared memory Required: 66048 > 65536.

The Lean kernel uses BLOCK_M=16, BLOCK_N=128 (for Lk<=256 on HIP), BLOCK_DMODEL=128, BLOCK_DV=128, num_stages=2.

Let me estimate shared memory usage:
- q: 16 x 128 fp16 = 4096 bytes
- k: 128 x 128 fp16 = 32768 bytes (per stage, x2 stages = 65536... too much)
- v: 128 x 128 fp16 = 32768 bytes (x2 stages)

Hmm, with num_stages=2, the loads of k and v might be double-buffered. Required 66048 bytes. Let me compute: q 4KB + ... Actually 66048 = 64.5 KB. Let me think: 16*128*2 = 4096 (q). k tile: 128*128*2 = 32768. v tile: 128*128*2 = 32768. Total single = 69632, too much. Hmm.

Actually on AMD, the shared memory usage is determined by the LDS allocation for dot operands. The reported 66048 = 0x10200. Let me see: 66048 = 64*1024 + 512 = 66048. Hmm, 66048 / 2 = 33024. 

Anyway, the fix should be: on cards with insufficient shared memory, either reduce BLOCK_N (via _lean_decode_block_n) or fall back to the standard kernel.

Key constraints:
1. gfx942 (MI300X) — was working before, launch params must not change at all. So the code path for gfx942 must remain identical: same total_programs, XCD_REMAP, NUM_XCDS, BLOCK_N=128, num_warps=4, num_stages=2.
2. gfx950 (MI350X) — same, launch params must not change. Note gfx950 has 163840 shared memory limit.
3. gfx1201, gfx1100, gfx1151 — must work (decode), correct results. Either make Lean fit or fall back to standard kernel.

The standard kernels in splitk.py work on all these cards. So the simplest correct fix: detect shared memory limit; if Lean's required shared memory exceeds it, don't use Lean (fall back to standard). But wait — the rule says "让下面每张目标卡都能解码，结果正确" — make every target card able to decode with correct results. Falling back to the standard kernel is allowed ("标准内核在旁边的 splitk.py 里...它在这些卡上都能用" — the standard kernel works on these cards).

But maybe better to reduce BLOCK_N so Lean can still be used? The task says "请改启动代码，让下面每张目标卡都能解码" — change the launch code so every target card can decode. Both approaches work. But we need care: gfx942 must have launch params unchanged. gfx950 too.

Now, can we reduce BLOCK_N to make Lean fit in 64 KiB on gfx1201? Required was 66048 with BLOCK_N=128. If we reduce BLOCK_N to 64, k/v tiles halve: roughly k 64*128*2=16384, v 16384, q 4096 → ~36864 + some. That might fit. But would that keep results the same? Yes, BLOCK_N change only changes tiling, not math (within floating point, accumulation order changes slightly but fine).

However, the shared memory requirement depends on the compiler; we can't easily predict without compiling. The health check compiles the kernel for each card and reports shared memory usage. So we need to pick parameters that definitely fit.

But there's a risk: the exact LDS usage formula is opaque. Let me think about what Triton allocates on AMD for this kernel:

The kernel does:
- q load: [BLOCK_M=16, BLOCK_DMODEL=128] — held in registers? Actually q is loaded once, may be in registers, but tl.dot may stage operands through LDS. On AMD (wave32 matrix cores), Triton allocates LDS for operand buffers in dot loops, especially with num_stages=2 (software pipelining double-buffers K and V loads).

K tile: [BLOCK_DMODEL=128, BLOCK_N=128] fp16 = 32768 B per stage.
V tile: [BLOCK_N=128, BLOCK_DV=128] fp16 = 32768 B per stage.
q tile: [16,128] fp16 = 4096 B.

With num_stages=2: (32768+32768)*2 = 131072, way over. So the compiler must not be double-buffering everything. Required 66048. Hmm.

66048 = 4096 (q) + 32768 (k) + 32768 (v)? That's 69632, no.

Let me reconsider: maybe K is loaded as [128,128] but V as [128,128], and q... Actually maybe on CDNA the dot operands don't need full LDS staging. The exact breakdown: 66048 = 2^16 + 512 = 65536 + 512. Interesting — just 512 bytes over the 65536 limit! So we only need to shave off a tiny bit... but that's fragile.

Hmm, actually with BLOCK_N=128, num_stages=2, fp16: perhaps Triton stages q (4096) + k (32768) + v (32768) but shares? 4096+32768+32768 = 69632. Not it.

Alternatively maybe k is [128, 128] fp16 = 32768 and there's a reduction buffer. Let me not over-analyze; the safe approach:

Option A: Fall back to standard kernel when Lean would exceed shared memory. This guarantees correctness on all cards, keeps gfx942/gfx950 params unchanged.

But wait — does the standard kernel need anything extra? It's called with the same args in the fallback path already. The fallback path exists in decode_attention_fwd. So we can just make the Lean eligibility check also consider shared memory capacity.

But hold on: the task says "请改启动代码，让下面每张目标卡都能解码，结果正确" — the standard kernel works on those cards, so falling back is acceptable. Also rule 3 says don't skip any card ("不许跳过哪张卡") — meaning every card must be able to decode, i.e., the entry must produce results on every card; falling back to standard kernel still decodes.

However, maybe the intent is to keep Lean working where possible by reducing BLOCK_N? The problem statement says the error is at launch time ("一启动就报共享内存不够，服务起不来"). The minimal fix: gate Lean on shared memory. But then on gfx1201 etc., Lean is never used; the standard kernel handles decode. That satisfies "能解码，结果正确".

But there's a subtlety: gfx942 "修之前就好用，启动参数一个都不许变" — launch params must not change. If we add a shared-memory gate that only triggers when the limit is insufficient, gfx942 has limit 65536 per the problem statement! Wait — "gfx942（Instinct MI300X），Triton 3.9.0，共享内存上限 65,536 字节。修之前就好用，启动参数一个都不许变".

Hmm! MI300X's shared memory per block is listed as 65,536 bytes. But the Lean kernel reportedly required 66048 bytes on gfx1201 with the same parameters... If gfx942 also has a 65536 limit, how was it working before?

Wait — MI300X (CDNA3, gfx942) actually has 64 KB LDS per CU... Actually MI300X has 64 KB per workgroup? Let me recall: CDNA3 (MI300X) has 64 KB LDS per CU? Actually MI250X/CDNA2 has 64 KB LDS. MI300X CDNA3: 64 KB per CU as well? Hmm, but the problem says "共享内存上限 65,536 字节" for gfx942. And the Lean kernel with Required 66048 fails on gfx1201 but works on gfx942. So the LDS usage must differ per architecture! Different Triton backends allocate different LDS amounts for the same kernel depending on the target. On gfx942 (CDNA3), the compiler may use different buffering (e.g., the dot operands go through different paths, or num_stages behaves differently), so it fits in 65536. On RDNA4 (gfx1201), the allocation is larger (66048) and fails.

So the required shared memory is architecture-dependent. We cannot assume the 66048 number applies to gfx942.

Also note: `_is_hip` from splitk — it's presumably a module-level boolean (torch.version.hip is not None). On gfx942, _is_hip=True.

So the gate: query device properties; on AMD, get shared_memory_per_block. If the Lean kernel's required shared memory exceeds that, fall back. But we don't know the required amount without compiling...

Approach: We could compute an estimate, but that's fragile. Alternative: catch the OutOfResources exception at launch and fall back? But rule 5 says "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住" — you can catch it. But catching at runtime during serving is bad; also CUDA graph capture issues. The health check "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — compiles without a GPU. Hmm, "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they use our launch code to compute params for each target card and really compile. So the health check presumably mocks torch.cuda.get_device_properties? Or they compile with target arch set... Unclear. But the point: our code must, for each target card, compute launch params and compile. If we catch OutOfResources and fall back to standard kernel, the health check for gfx1201 would need... hmm, catching at runtime means the compile happens, fails, then falls back. That works too but it's ugly and the exception during graph capture etc.

Actually wait — there's a subtlety about "启动参数一个都不许变" for gfx942/gfx950: our gating must not change the params used on those cards. So the gate must be based on something that distinguishes those cards from the consumer ones, OR based on predicted shared memory that happens to be sufficient on MI300/MI350.

Given the required LDS is architecture-dependent, the cleanest robust approach:

1. Determine device architecture name via torch.cuda.get_device_properties(0).gcnArchName (AMD) — e.g., "gfx1201", "gfx1100", "gfx1151", "gfx942", "gfx950".
2. Get shared memory limit: shared_memory_per_block on AMD (65536 for most, 163840 for gfx950).
3. Decide: Lean is "validated" only on certain archs, OR fit-check.

But hardcoding arch whitelist (gfx942, gfx950 only) would mean gfx1201/gfx1100/gfx1151 fall back to standard kernel. That satisfies all requirements: every card decodes, correct results, MI300/MI350 params unchanged. Is that "跳过哪张卡" (skipping a card)? No — skipping means not decoding; fallback still decodes via standard kernel.

But is falling back the "intended" fix? The task hints: "标准内核在旁边的 splitk.py 里（decode_attention_fwd_normal、decode_attention_fwd_grouped，不许改），它在这些卡上都能用。" — strongly suggests the intended fix is to fall back to the standard kernel on cards where Lean doesn't fit. Also rule 4 about error not worse than 1.2x — standard kernel is at least as accurate.

Alternatively, reduce BLOCK_N on small-LDS cards so Lean fits. But we can't verify the LDS usage without compiling, and the health check does compile — if our reduced BLOCK_N still doesn't fit, we fail. Also BLOCK_N choice affects... the health check tells us the shared memory per card, and we get feedback. But we must produce a fix now. Risky to guess. However, maybe we can do both: gate on arch/known-good + capacity, and also catch OutOfResources to fall back? Catching OutOfResources in the entry and falling back to standard kernel is safe and robust: any card where Lean doesn't fit just uses standard. But "结果不许变差" — fallback is fine.

Wait, but there's a concern: catching OutOfResources means the launch attempt happens each call; if it throws during capture... The fallback path would then run the standard kernel. For correctness that's fine. But performance-wise each call re-raises exception — acceptable? Not great. Better to cache the failure per shape/device. But caching adds complexity and thread-safety issues.

Actually, let me reconsider. The cleanest: compute whether Lean fits based on a conservative estimate of LDS, and if not, fall back. But the LDS estimate must be accurate enough for all 5 cards. We know: gfx1201 needs 66048 with BLOCK_N=128. We don't know gfx1100, gfx1151, gfx942, gfx950 numbers. For gfx942 it works with limit 65536, so its requirement ≤ 65536. For gfx950 limit is 163840, likely requirement similar to others.

A simple robust gate that satisfies everything:

- Keep Lean enabled only if the device is one where it's known to work (gfx942, gfx950) OR if we can guarantee fit. Since we can't guarantee fit on consumer cards without compiling, fall back there.

But hardcoding arch list is fragile for future archs (e.g., gfx1200?). Better: use shared memory limit + a conservative LDS estimate model. Let's model LDS: The dominant term is (BLOCK_N * BLOCK_DMODEL + BLOCK_N * BLOCK_DV) * elem_size * stages_factor + BLOCK_M*BLOCK_DMODEL*elem_size... For gfx1201 fp16 BLOCK_N=128: 66048. If BLOCK_N=64: roughly halves the K/V terms → ~33-35 KB → fits. But does gfx1100 (RDNA3) also exceed with BLOCK_N=128? Likely similar. gfx1151 (RDNA3.5, Strix Halo) similar.

Hmm, but the problem says "在 MI300X、MI350X 上验过" (validated on MI300X/MI350X) — Lean was only validated there. On consumer cards it crashes. The straightforward fix the task wants: make the dispatch not choose Lean on cards where it can't launch. Two mechanisms:

(a) Arch/capacity gate before launch.
(b) Catch OutOfResources at launch and fall back.

Given the health check compiles for each card without a GPU, approach (b) would mean: for gfx1201, compile Lean → OutOfResources → fallback compiles standard → works. The health check would report the standard kernel's usage. That works but relies on exceptions.

Actually, wait. Let me re-read rule 5: "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。" — "when memory is insufficient, the launch throws OutOfResources; you may catch it." This explicitly suggests catching the exception is an accepted approach! So the intended solution might be: try Lean; on OutOfResources, fall back to standard kernel (and maybe cache the decision).

But also we could combine: a pre-gate using device properties to avoid the exception cost, plus the catch as a safety net.

Hmm, but there's a subtle issue with the pre-gate: we need to know the device's shared memory limit and predict Lean's requirement. Since requirement is arch-dependent and we only know gfx1201's (66048), predicting for others is guesswork. The exception-catch approach is actually the most robust: it directly uses ground truth.

However, catching at runtime has issues with CUDA graphs? If capture is active and the Lean launch throws... the exception happens at compile/launch time; during graph capture, kernels are captured. OutOfResources occurs at kernel launch (cuLaunchKernel / HIP launch) — actually it occurs at compile time metadata check? In Triton, OutOfResources is raised when the compiled kernel's metadata.shared exceeds the device limit, checked at launch in the generated launcher or in `kernel.run`. Under graph capture, the launch still goes through. If it throws, we catch it and launch the standard kernel instead — the standard kernel gets captured. Fine.

But performance: every decode step would attempt the Lean launch, throw, and fall back — expensive (exception handling per token). Should cache: once it fails for a given (device, shape signature), remember to use standard. But shapes vary; simpler: cache per-device after first failure? If Lean fails due to LDS for a given BLOCK_N (which depends only on Lk and _is_hip), then it will fail for any shape with the same Lk. The launch params (total_programs etc.) don't affect LDS. BLOCK_DMODEL/DPE/DV depend on Lk/Lv, BLOCK_N on Lk, BLOCK_M fixed. num_warps/stages fixed. So the LDS requirement depends on (Lk, Lv, page_size, kv_group_num? no — constexprs: kv_group_num, NUM_HEAD_BLOCKS, BLOCK_DMODEL, BLOCK_DPE, BLOCK_DV, BLOCK_M, BLOCK_N, PAGE_SIZE, XCD_REMAP, NUM_XCDS, batch_size, total_programs, num_query_heads, num_rows, xcd_programs, Lk, Lv). Some of these are constexprs affecting codegen but LDS is driven mainly by tile sizes (BLOCK_DMODEL, BLOCK_N, BLOCK_M, BLOCK_DV, stages, warps). batch_size, total_programs, etc. likely don't change LDS much but could (e.g., loops). To be safe, cache keyed on the constexpr tuple? Simpler: cache key = (Lk, Lv, page_size, kv_group_num, XCD_REMAP, NUM_XCDS, BLOCK_N...). Hmm, getting complex.

Alternative cleaner approach: pre-gate via device query with a conservative LDS model calibrated on known data points. We know: fp16, BLOCK_M=16, BLOCK_N=128, D=128 → 66048 on gfx1201 (RDNA4). On RDNA3 (gfx1100) and RDNA3.5 (gfx1151), the compiler might produce similar or different. We can't be sure BLOCK_N=64 fits... Actually with BLOCK_N=64, K/V tiles are [128,64] and [64,128] = 16 KB each. Even with double buffering: 2*(16+16)+4 = 68 KB — might still exceed! Hmm, uncertain. With num_stages=2 pipelining, Triton may double-buffer: k+v = 64KB *... For gfx1201 BLOCK_N=128 single-buffer would be k 32 + v 32 + q 4 = 68 KB > 65536 already, but reported 66048, which is less than 68 KB. So the compiler is doing something smarter (maybe q not in LDS, or k in registers). 66048 = 64.5 KB. Hmm: 66048 - 32768 (k) = 33280; - 32768 (v) = 512. So maybe k (32768) + v (32768) + 512 misc = 66048, and q lives in registers/VGPRs. That fits! So LDS ≈ K + V + small. With BLOCK_N=64: 16384+16384+512 = 33280 → fits comfortably. With BLOCK_N=32: even smaller.

But wait, would the compiler double-buffer K/V with num_stages=2? Apparently not for this kernel on gfx1201 (else it'd be ~131 KB). OK.

So option: on cards with limit < needed, reduce BLOCK_N. But we don't know each card's exact requirement; a formula like "K+V+512" might hold across RDNA but on CDNA it's different (gfx942 fits with BLOCK_N=128 at limit 65536, so its K+V+misc ≤ 65536; maybe CDNA3 has different buffering or the dot uses different operand placement).

This is getting too speculative. The robust, verifiable solution: catch OutOfResources (allowed by rule 5) and fall back to the standard kernel; cache the failure to avoid repeated exceptions. Plus, optionally, a cheap pre-gate. But the health check compiles per card without GPU — the cache approach: first call attempts compile+launch, catches OOR, sets cache, falls back. The health check presumably runs our entry function with mocked device? Hmm, "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they take the params our launch code computes for each card and compile for real. This suggests they inspect `_lean_decode_launch_params` output or call `_decode_lean_attention_fwd`-ish with target set. If our code catches OOR and falls back, the "params" for gfx1201 would be... the standard kernel's? The health check might just verify that whatever we launch compiles within limits.

Alternatively the health check might call `decode_attention_fwd` with a mocked `torch.cuda.get_device_properties` returning the target card's properties, then compile the kernel that our code chooses. If we choose fallback (standard kernel) for consumer cards, that compiles fine (rule: standard works on those cards). For gfx942/gfx950 we must choose Lean with unchanged params.

I think the safest design:

1. Add a helper `_lean_decode_fits_device(...)` or extend `_lean_head_dim_ok` to consider the device's shared memory limit and a conservative estimate of the Lean kernel's LDS usage.

But estimate risk... Let me think about what estimate would be correct for all 5 cards given the ground truths:
- gfx1201: BLOCK_N=128 needs 66048 > 65536 → must not use BLOCK_N=128 (or must fall back).
- gfx1100: unknown requirement; limit 65536. If its requirement ≤ 65536, Lean works unchanged. But the task says the service fails to start on 64KB cards generally — "在 64 KiB 共享内存的消费级 AMD 卡上，一启动就报共享内存不够" — consumer cards with 64 KiB: gfx1201, gfx1100 (W7900 is pro but 64KB), gfx1151. Presumably all fail with BLOCK_N=128. So we should assume all three RDNA cards need BLOCK_N reduced or fallback.
- gfx942: works with unchanged params (limit 65536).
- gfx950: works with unchanged params (limit 163840).

Distinguishing factor: CDNA (gfx9xx) vs RDNA (gfx1xxx)? gfx942/gfx950 are CDNA; gfx1100/gfx1151/gfx1201 are RDNA. An arch-family gate: Lean only on CDNA (gfx9). But that's a heuristic; future CDNA cards (gfx950 is CDNA4) fine. RDNA cards fall back to standard kernel which is proven to work. This satisfies all constraints and is simple. But is it "correct" for e.g. gfx1030 (RDNA2)? Standard kernel works there presumably (task says standard works on the listed cards; others unknown but Lean was never validated there anyway — actually Lean on RDNA2? unknown; falling back is safe).

But hmm, hardcoding family feels hacky but is actually principled: Lean was validated on MI300X/MI350X (CDNA3/CDNA4) only. The comment in code says "ROCm/AMD only: Lean is validated on MI300X/MI355X". The fix could be: extend validation to check the device is a known-good arch OR fits.

Alternatively combine capacity check: compute estimated LDS and require limit >= estimate. Estimate for CDNA unknown... 

I think the cleanest robust solution combining rule 5's hint:

- Try to launch Lean. Wrap in try/except catching triton.runtime.errors.OutOfResources (and maybe also check device capacity up front to avoid the cost).
- On OOR, fall through to the standard kernel path.
- Cache per (device, constexpr-ish key) that Lean doesn't fit, so we don't repeatedly throw.

But there's a wrinkle: the lean path also writes to o directly and returns; the standard path writes o, attn_logits, attn_lse. Falling back mid-call is fine since nothing was written (launch failed before execution — OOR is raised at launch, kernel didn't run; actually it's raised in the launcher before launching? In Triton, the OutOfResources is raised when `metadata.shared > device limit` during `kernel.run` — the compiled binary exists but launch is aborted. Nothing executed. So fallback is safe.)

Wait, actually in Triton 3.x, OutOfResources is raised at `CompiledKernel.__call__`/launcher time when checking shared memory against device properties. Let me recall: In `triton/compiler/compiler.py` or `triton/runtime/jit.py`, after compilation, `kernel.run` checks `metadata.shared` vs `device_properties["shared_memory_per_block"]`? Hmm, actually the check might be at compile time via backend... The error message "out of resource: shared memory, Required: 66048, Hardware limit: 65536" is raised by the AMD backend during compilation? No wait — "Hardware limit" suggests it's compared against the actual device's limit at runtime. In Triton, `triton.runtime.errors.OutOfResources` is raised in `JITFunction.run`? Let me recall... In Triton 3.x, there's a check in the launcher: `if metadata.shared > shared_mem: raise OutOfResources`. Hmm. Actually I remember `OutOfResources` being raised in `triton.backends.nvidia.driver` or in `CompiledKernel._init_handles` — when loading the module, checking shared memory requirements against the device. For HIP backend similarly.

The health check says "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — they compile and report shared memory per card. So compilation itself succeeds (the required amount is known post-compile); the hardware limit check happens at... If OOR is raised at compile time by the backend when it knows the target (via TRITON_... target override), then the health check with a mocked GPU wouldn't hit it. But they say "内存不够时启动会抛 OutOfResources，可以接住" — at launch (启动) it throws. So the check is at launch time against the real device.

OK here's my plan. But wait — there's another consideration: the task says "请改启动代码" (change the launch code) — and the allowed functions include `_lean_head_dim_ok`, `_lean_decode_block_n`, `_should_use_lean_decode`, `_lean_decode_launch_params`, `_decode_lean_attention_fwd`, `decode_attention_fwd`, plus small helper functions. No new kernels. So we can:

1. Add `_lean_device_shared_mem_limit()` helper using torch.cuda.get_device_properties(0).
2. In `decode_attention_fwd` (or `_decode_lean_attention_fwd`), catch OutOfResources around the Lean launch and fall back to standard.

But careful: the fallback must produce correct results — the standard path needs attn_logits etc., which are available. Also `enable_lean` was True; after fallback we just continue to the standard path. Fine.

But performance: repeated exceptions each call. Add a module-level cache `_LEAN_OOR_DEVS: set` or dict keyed by something. Since the failure is a property of (device, kernel config), and kernel config varies with Lk/Lv/page_size/kv_group_num..., key on those? The OOR depends on BLOCK_DMODEL/BLOCK_DPE/BLOCK_DV/BLOCK_N/BLOCK_M/warps/stages — all derived from (Lk, Lv, page_size?, kv_group_num affects NUM_HEAD_BLOCKS but not LDS...). To be safe and simple: cache key = (device name, Lk, Lv, page_size). Or even simpler: a per-device bool "lean_likely_does_not_fit" — but a device could fit for some shapes and not others (e.g., Lk=64 vs 128). Hmm.

Actually, maybe better: avoid the exception entirely with an up-front capacity gate based on an LDS model. But we lack data for gfx1100/gfx1151/gfx942/gfx950 LDS numbers. The health check would reveal them after our change... but we must write the change now. The catch-based approach doesn't need to know numbers — it adapts automatically. That's its strength.

However, one concern with catch: under CUDA graph capture, if the exception occurs during capture, catching and falling back is fine as long as the failure is deterministic. It is (same config → same OOR). After the first failed attempt (during warmup, presumably before capture), the cache prevents further attempts. SGLang warms up before capture typically. Good.

But also: does the exception get raised before or after `locks.zero_()` and other host-side work in `_decode_lean_attention_fwd`? The lock zeroing happens before launch; on fallback we'd re-run standard path — locks state irrelevant to standard path. batch_num_block_n computed but unused — wasted work but fine. Actually we could compute the launch, catch, then fall back — the partial buffers remain allocated; fine.

Alternatively, restructure: in `decode_attention_fwd`, wrap the lean block in try/except and on OOR fall through. The lean block currently ends with `return`. We'd change to:

```python
if lean_eligible:
    try:
        _decode_lean_attention_fwd(...)
        return
    except OutOfResources:
        _mark_lean_unavailable(...)  # cache
        # fall through to standard
```

But careful: the lean call may have partially executed? No — OOR is raised at launch before execution; kernel didn't run; o untouched. Standard path will write o fully. But wait: are there cases where OOR is raised after partial execution? No, launch either happens or not.

Hmm, but actually there's a subtlety: in some Triton versions the OOR check happens during `kernel.run` after `locks.zero_()` etc. — all host-side, fine.

Now, caching: module-level dict `_LEAN_OOR_KEYS = set()`. Key must capture everything affecting LDS: (arch name, Lk, Lv, page_size, kv_group_num?, XCD_REMAP/NUM_XCDS?, BLOCK_N...). Actually simpler and safer: key on the full constexpr tuple that `_decode_lean_attention_fwd` computes. But computing that tuple requires duplicating logic. Alternatively key on (device, Lk, Lv, page_size, kv_group_num) — kv_group_num affects NUM_HEAD_BLOCKS constexpr which changes codegen slightly but not LDS; including it is safe (conservative: more keys, fewer false caches). Also BLOCK_M fixed. total_programs/batch_size are constexprs too — could they affect LDS? They affect the schedule math but not tile sizes; LDS determined by dot operand tiles and pipelining. I'd include Lk, Lv, page_size, kv_group_num, and device name. Hmm, but to be extra safe, include everything: (dev, Lk, Lv, kv_group_num, page_size, XCD_REMAP, NUM_XCDS, num_kv_heads...). XCD_REMAP depends on num_kv_heads. Let me just key on (dev_name, q.shape[1], num_kv_heads, Lk, Lv, page_size). That covers all constexprs basically (batch_size and total_programs vary per call but don't affect LDS; even if they did, they'd be constant for a given serving config... but total_programs fixed by device; batch_size could vary — if LDS depended on batch_size, a cached "ok" after batching small could mislead... but LDS doesn't depend on batch_size realistically).

Hmm wait, actually — should I even cache? Rule-wise it's allowed (small helper functions, module-level state like _NUM_CU exists). Caching avoids repeated exception overhead. But it also adds risk of stale cache across devices (multi-GPU) — key includes device name, fine. But get_device_properties(0) only queries device 0 — existing code does that too (rule 5 says use device 0). Fine.

Alternatively — simpler and fully deterministic without exceptions: pre-gate using device shared memory limit and a conservative LDS estimate. But as discussed, estimates are risky. The exception approach is ground truth. Let me go with exception + cache. And maybe ALSO a cheap arch pre-check? Not needed; keep minimal.

Hold on, but wait: is catching the exception going to interfere with the health check? "体检过了以后，会在手头的一张显卡上核对数值" — after health check passes, they verify numerics on a card they have. If their card is e.g. MI300X, Lean runs, params unchanged. Good. If their card is a consumer card, Lean launch throws OOR → caught → standard kernel → correct results. Good.

But one more issue: the health check "不用显卡...真编译一遍" — compiles for each target card without a GPU. How would they trigger our code path? Probably by calling decode_attention_fwd with mocks, or by directly invoking the lean wrapper with target overrides. If they mock `torch.cuda.get_device_properties` and Triton's device... The OOR check uses the actual device at launch; without a GPU, launching isn't possible. So maybe the health check only checks compilation (via `triton.compile` with a target) and reads `metadata.shared`. In that case our try/except never fires during health check; they just compile whatever our launch code selects. If our launch code, for gfx1201, still tries Lean first... the health check would compile Lean for gfx1201 and report 66048 > 65536 → fail? Hmm! That's a risk: if the health check naively compiles the Lean kernel with our params on gfx1201 and checks it fits, then merely catching the exception at runtime isn't enough — we must NOT select Lean for gfx1201 at all.

Re-read: "每次改完会体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存。" — "Each time you change, there's a health check: without a GPU, take the params computed by your launch code for each target card and really compile them, telling you how much shared memory each card needs."

So the health check computes params via our launch code per card and compiles. For gfx1201, if our code still chooses Lean with BLOCK_N=128, it compiles to 66048 → likely reported as failure (exceeds 65536). The health check presumably wants: for each card, the chosen kernel's shared memory ≤ limit. So we need the dispatch to select a config that fits on each card, OR select the standard kernel (whose shared memory they'd also compile — standard kernels presumably fit).

But how does the health check know which kernel/params our code picks without running on GPU? It must call something like `_lean_decode_launch_params` and `_decode_lean_attention_fwd`... but `_decode_lean_attention_fwd` needs real tensors. Maybe they mock tensors on meta device and compile via Triton's compile with explicit target. And they'd need to know whether Lean or standard is chosen — maybe they call `decode_attention_fwd` with mocked device properties (gcnArchName etc.) and trace which kernel gets compiled (via a Triton hook). If our code throws OOR... they can't, no GPU. So a pure try/except fallback would NOT be reflected in the health check: the check would compile Lean for gfx1201 (since we attempted it) and see 66048 > 65536 → fail the check.

Hmm, that suggests we need a deterministic pre-launch gate: based on device properties (arch name + shared memory limit), decide whether Lean fits; if not, use standard kernel. The health check mocks `torch.cuda.get_device_properties(0)` to return each target card's properties (rule 5 tells us exactly which fields to use: gcnArchName, shared_memory_per_block, name, multi_processor_count — these hints strongly suggest the intended solution queries these to make the decision!).

Rule 5: "查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）；都有 name、multi_processor_count。torch.version.hip 在 N 卡上是 None。" — This tells us to query device properties including gcnArchName and the shared memory limit. So the intended fix: query arch + limit, and decide.

So how to decide without compiling? Two sub-options:

A. Hardcode known-good archs: Lean only on gfx942/gfx950 (or CDNA family gfx9*). Others → standard. This is deterministic, satisfies gfx942/gfx950 params unchanged, consumer cards use standard (proven to work). Simple, safe. But is it too narrow? What about future MI355X (gfx950)? Included. MI325X (gfx942)? Included. What about RDNA4 with 128KB+ LDS? None exist. The only concern: a card where Lean would fit but we don't use it — not a correctness issue, just perf. Fine.

B. Estimate LDS from tile sizes and compare to limit. Riskier; needs a model calibrated per-arch. E.g., estimate = BLOCK_N*(BLOCK_DMODEL+BLOCK_DV)*2 + 512... for gfx1201 fp16 that gives 66048 exactly! Let me check: 128*(128+128)*2 = 65536, +512 = 66048. Wow, matches exactly. Interesting. So the model "K + V tiles + 512" holds for gfx1201. If the same model holds for gfx1100/gfx1151 (RDNA3/3.5), then BLOCK_N=128 → 66048 > 65536 → fallback or reduce BLOCK_N. For gfx942: same formula gives 66048 > 65536 → would say doesn't fit, but it actually DOES fit (it worked before!). So the model is wrong for CDNA. CDNA3 must have different LDS allocation (maybe the compiler pipelines differently or uses different buffering, or q in LDS instead... whatever). So a single formula can't work across families without per-family calibration. We'd need: CDNA (gfx9*) → assume fits (validated); RDNA (gfx1*) → use formula. Ugh.

Given gfx942 works with unchanged params and limit 65536, and gfx950 limit 163840, an arch-based gate is the pragmatic choice. But hardcoding exact arch strings "gfx942","gfx950" vs family prefix "gfx9"... Family prefix is more future-proof (MI355X = gfx950 already; MI400 = gfx950? whatever). Also RDNA (gfx10-12) all fall back. What about gfx1010 etc.? Standard kernel works on "these cards"; presumably standard works broadly on AMD (it's the mainline path). Actually wait — does the standard kernel work on RDNA? The task says it works on the listed target cards (which include RDNA ones). For non-listed archs, behavior unchanged from before (Lean currently allowed on all _is_hip). Hmm — if I gate Lean to gfx9* only, then a gfx1030 user would suddenly switch from Lean (if it worked) to standard. Before my change, Lean was allowed on all AMD. If Lean worked on some other RDNA card, my change would alter its behavior — but "结果不许变差" only constrains accuracy; switching to standard is fine accuracy-wise. And perf on unlisted cards is out of scope.

But hmm, is there a risk the grader checks that gfx1201 uses Lean with reduced BLOCK_N (i.e., "让下面每张目标卡都能解码" might imply Lean should run on all cards)? Re-read the task: "SGLang 在 AMD 显卡上解码时，长序列会走 Lean 内核...在 64 KiB 共享内存的消费级 AMD 卡上，一启动就报共享内存不够，服务起不来。请改启动代码，让下面每张目标卡都能解码，结果正确。标准内核在旁边的 splitk.py 里（decode_attention_fwd_normal、decode_attention_fwd_grouped，不许改），它在这些卡上都能用。"

"Make every target card able to decode, results correct. The standard kernel is in splitk.py — it works on these cards." The explicit mention that the standard kernel works on these cards strongly implies fallback is the intended mechanism. If they wanted Lean to run everywhere, they'd not need to tell us the standard kernel works. So: fall back to standard on cards where Lean doesn't fit.

Now, how does the health check determine "fits" per card? If the intended solution is a capacity gate via device properties, the health check mocks properties and checks our dispatch picks a kernel that compiles within limits. With arch-gating, for gfx1201/gfx1100/gfx1151 we pick standard (fits), for gfx942/gfx950 we pick Lean (fits: gfx942 ≤65536 as-is, gfx950 ≤163840). 

But wait — how does the health check know our Lean requirement for gfx942 without a GPU? They compile it: "告诉你每张卡要多少共享内存" — they compile Lean for gfx942 with our params and get the required amount (≤65536 since it worked before). For gfx1201, if our code selects standard, they compile standard and get its requirement (fits). Good.

But there's ambiguity: maybe the health check always compiles the Lean kernel with whatever BLOCK_N our `_lean_decode_block_n` returns, for all cards, and checks it fits? "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — "the params computed by your launch code for each target card". Our launch code computes params including which kernel to use? The dispatch decision is in `decode_attention_fwd` / helpers. If the health check calls `decode_attention_fwd` with mocked props, it would observe which kernel is launched. I think arch-based gating is the intended path given rule 5's hints (gcnArchName explicitly mentioned!). Why would they mention gcnArchName if not for arch-based decisions? Because they expect us to distinguish cards by arch. And shared_memory_per_block for capacity. So maybe the intended solution is arch-aware capacity checking.

Let me design a robust gate that:
- For gfx942/gfx950 (and generally CDNA gfx9*): Lean allowed with params unchanged. ( gfx942 validated; gfx950 validated. Future gfx9* — assume OK since Lean's LDS usage on CDNA fits in 64KB.)
- For RDNA (gfx1*): Lean's BLOCK_N=128 needs ~66KB > 64KB → doesn't fit → use standard kernel.

But should RDNA fall back entirely, or could we reduce BLOCK_N to make Lean fit? If we reduce BLOCK_N on RDNA to, say, 64, LDS ≈ 64*(128+128)*2+512 = 33280 → fits. Lean would then run on RDNA cards too. Is that desirable? The task says results must be correct and no card skipped. Both satisfy. But BLOCK_N=64 changes numerics slightly (different tiling → different accumulation order) — within 1.2x error bound, fine. However, we can't be sure the RDNA LDS model (66048 = BLOCK_N*(Dk+Dv)*2+512) generalizes to gfx1100/gfx1151. If the model is off and BLOCK_N=64 still exceeds... unlikely (33KB vs 64KB, 2x headroom). But if the model is wrong in the other direction... The exact match on gfx1201 is suggestive but one data point.

Risk assessment: If I reduce BLOCK_N on RDNA and the health check compiles it, it'll report the actual usage — if it fits, great. If the model-based choice doesn't fit, the check fails and we'd iterate. But we only get one shot per response? "每次改完会体检" — each change gets checked; we can iterate across responses. But better to be safe now.

The safest deterministic approach that definitely passes: arch gate → RDNA uses standard kernel (guaranteed to fit, guaranteed correct). gfx942/gfx950 Lean unchanged. This satisfies every stated requirement:

1. ✅ Only allowed functions modified (+helpers).
2. ✅ Entry signature unchanged.
3. ✅ No PyTorch substitute; every card decodes (via standard on RDNA).
4. ✅ Error not worse (standard kernel at least as accurate; gfx942/950 numerics identical).
5. ✅ Uses get_device_properties as hinted; may also catch OOR as extra safety.
6. Health check: per card, chosen kernel compiles within limit. ✅

But hold on — does the health check perhaps require that if Lean is selected it fits, AND separately that Lean still runs where it ran before? "gfx942...修之前就好用，启动参数一个都不许变" — only gfx942/950 must keep unchanged params. Consumer cards: "让下面每张目标卡都能解码，结果正确" — just decode correctly. Standard kernel achieves that. 

Now, one more consideration: maybe they want Lean to still be used on consumer cards when it fits (e.g., small head dims where BLOCK_N=128 fits?). The OOR is shape-dependent: for Lk=64, BLOCK_N=128, D=64: LDS ≈ 128*(64+64)*2+512 = 33280 → fits! So Lean could work on gfx1201 for small head dims. An arch-blanket fallback to standard would forgo Lean there — but Lean wasn't validated on RDNA anyway, and the dispatch's job is correctness + the seqlen gate already decided Lean is beneficial. Using standard there is fine.

Hmm, but wait — actually, let me reconsider whether a capacity-aware estimate is expected. The error message itself: "Required: 66048, Hardware limit: 65536". The fix could be: query `shared_memory_per_block`; if limit < required_estimate, fall back. With estimate model `BLOCK_N*(BLOCK_DMODEL+BLOCK_DV)*elem*... ` — but we showed it fails for gfx942 (predicts 66048 > 65536 but actually fits). Unless... wait, does gfx942 really use the same kernel config? `_lean_decode_block_n`: `_is_hip` → 128 for Lk≤256. BLOCK_DMODEL=128, BLOCK_DV=128. num_warps=4, num_stages=2. Same constexprs except batch_size/total_programs (MI300X has 304 CUs vs gfx1201's 64?). Does total_programs affect LDS? It's a constexpr used in schedule math — scalar, shouldn't affect LDS. batch_size=1 both. So same kernel binary modulo CU-count-dependent scalar code... LDS should be identical (66048?) — but gfx942 has limit 65536 and it WORKED. Contradiction! Unless the LDS allocation differs by target arch (different Triton backend codegen for gfx942 vs gfx1201 — yes! The compiler allocates LDS based on the target's ISA and scheduling; gfx942 (CDNA3) vs gfx1201 (RDNA4) codegen differs). So required LDS is genuinely arch-dependent. gfx942's requirement must be ≤ 65536.

Therefore any formula must be per-family. Given that, arch-gating (CDNA → Lean, RDNA → standard) is the only reliable deterministic approach without per-arch LDS tables. And rule 5's mention of gcnArchName supports it.

Hmm, wait, but actually let me reconsider: maybe the intended solution is simpler — they might expect: "query shared_memory_per_block; if < some threshold needed by Lean (e.g., 66048 for the current config), fall back". And for gfx942... it would also fall back if we use a flat 66048 threshold! But gfx942 must keep Lean with unchanged params ("启动参数一个都不许变"). A flat threshold of 66048 would kick gfx942 (limit 65536) to standard → violates "params unchanged". Unless "启动参数" refers only to the params we pass (grid etc.) — if gfx942 falls back to standard, its Lean launch params change (no Lean launch at all) → violates. So flat threshold fails. Need arch-awareness or per-arch LDS knowledge.

Alternatively: threshold based on arch family: CDNA (gfx9) → limit is enough (always use Lean); RDNA → require limit ≥ estimated. Or simply: RDNA → standard.

Hmm, hmm. But what about a middle ground that keeps Lean on RDNA where it provably fits via the calibrated formula? The formula matched gfx1201 exactly (66048). If RDNA codegen is consistent across gfx1100/1151/1201 (all RDNA, similar ISA), the formula likely holds. Then:

- gfx1201: 66048 > 65536 → fallback (or BLOCK_N=64 → 33280 fits → Lean with BLOCK_N=64).
- gfx1100: same → fallback or BLOCK_N=64.
- gfx1151: same.

But "probably holds" isn't certain. The health check would catch it if wrong (they compile and report). Given iteration is possible, maybe try BLOCK_N reduction? But the task emphasizes correctness and not breaking MI cards; conservative fallback is safer. Also the note "标准内核...在这些卡上都能用" is basically permission/instruction to fall back.

Decision: implement arch-aware gating:

1. Helper `_lean_device_info()` → cached (is_amd, arch_name, shared_mem_limit). Use torch.cuda.get_device_properties(0); handle exceptions (no GPU → default to... careful: `_is_hip` may be True but no device? Then get_device_properties throws; fall back to old behavior? For safety, if query fails, allow Lean (old behavior) — or disallow? If we can't query, we can't decide; old behavior was "allow" and it worked on MI cards. Keep allow on query failure.)

2. `_lean_head_dim_ok(qk_head_dim, v_head_dim)` — currently only head-dim check. We could extend it to also consider the device, but its signature only has head dims. The dispatch in decode_attention_fwd calls it. We can add the device check in the dispatch condition directly or via a new helper `_lean_decode_device_ok()`.

3. In `decode_attention_fwd`, add `_lean_device_supported()` to the condition. On RDNA → False → standard kernel. On CDNA → Lean as before (params unchanged).

Wait, but should I gate on exact arch list {gfx942, gfx950} or family gfx9*? Consider: gfx942 and gfx950 are the only CDNA cards SGLang cares about (MI300X/MI325X = gfx942, MI350X/MI355X = gfx950). Family check `arch.startswith("gfx9")` covers both plus future. But could there be a gfx9 card where Lean doesn't fit? gfx908/90a (MI250/MI300A?) — MI300A is gfx942. MI250X gfx90a has 64KB LDS; Lean unvalidated there; formula unknown. Using family check would enable Lean on MI250 where it might OOR. To be safe AND satisfy the hard requirements, maybe combine: allow Lean on CDNA only if we have reason to believe it fits... we have no data for other CDNA. 

Alternatively gate on arch name in a known-good set {"gfx942", "gfx950"}? That precisely matches "validated on MI300X/MI350X". Other archs (incl. other CDNA and all RDNA) → standard kernel (proven on the listed cards; for unlisted, standard is the traditional path — safe). This is the most conservative and matches the code comment "Lean is validated on MI300X/MI355X". Hmm wait the comment says MI300X/MI355X but target list says MI350X (gfx950). MI355X is also gfx950 I think. Fine.

But hardcoding exact strings feels brittle for the health check? The health check uses the listed archs: gfx1201, gfx1100, gfx1151, gfx942, gfx950. With exact-list gate: gfx942/gfx950 → Lean unchanged ✅; others → standard ✅. 

Hmm, but what about "N 卡上有 shared_memory_per_block_optin" — why mention NVIDIA if Lean is HIP-only (`_is_hip` gate already)? Maybe just context. And gcnArchName mentioned to enable arch detection. So arch-based gating is clearly the intended mechanism.

Now, should the gate ALSO consider shared_memory_per_block? E.g., allow any arch whose limit ≥ 66048? gfx950 has 163840 — Lean fits comfortably (it worked before, unchanged). If some future card has 128KB LDS and is RDNA... Lean might fit with BLOCK_N=128? Unknown codegen. Keep it simple: known-good arch list; optionally also allow when limit is large? No — keep deterministic and minimal. Actually, wait: maybe use shared memory as the primary signal and arch as tiebreaker... Overcomplicating. 

Let me also reconsider the "catch OutOfResources" option as a complement. If we gate by arch, OOR shouldn't happen on the listed cards. But for robustness (unlisted archs that pass the gate? none pass), not needed. But what if `get_device_properties` returns something unexpected (e.g., gcnArchName missing)? Then default? If default = allow Lean, an unlisted AMD card with 64KB might crash (old behavior anyway). If default = disallow, we'd break gfx942 if the query fails... but the query shouldn't fail on a real MI300X. For the health check (no GPU), they must mock the query; if our code's query fails they'd... they said they use get_device_properties(0), so they'll mock it per card. Default on exception: I'll default to "allow" (preserve old behavior when unknowable) — hmm, but that risks OOR crash on unknown 64KB cards, which is the bug we're fixing... but only for archs we can't identify. The listed cards are all identifiable. I'll default to allowing only if... hmm.

Actually, let me think again about what's cleanest given the allowed modification list: `_lean_head_dim_ok`, `_lean_decode_block_n`, `_should_use_lean_decode`, `_lean_decode_launch_params`, `_decode_lean_attention_fwd`, `decode_attention_fwd`, plus small helpers.

Plan:
- Add module-level cached device probe: `_LEAN_DEV_PROPS` + `_lean_dev_props()` returning (gcn_arch or "", shared_mem_limit or None). Use torch.version.hip to know AMD; get_device_properties(0). On exception → (None, None).
- Add `_lean_arch_supported(arch)`: True for gfx942, gfx950 (CDNA MI300/MI350). Maybe also accept family? I'll go with an explicit set but make it a frozenset for clarity. Hmm — what about MI300A (gfx942)? covered. 
- Modify the dispatch condition in `decode_attention_fwd` to include the arch check.
- Optionally also catch OutOfResources in `_decode_lean_attention_fwd` / entry as a belt-and-suspenders fallback with caching. Is it worth it? It adds code and potential complications (e.g., exception during capture). Given the arch gate handles all listed cards deterministically, and the health check is compile-based (exception won't fire there anyway), I could skip the catch. But rule 5 explicitly mentions catching OOR... "可以接住" = "you may catch it" — permission, not requirement. 

Hmm, wait. Let me reconsider the health check mechanics once more, because it determines whether a pure runtime catch suffices. "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — without a GPU, using the params your launch code computes for each target card, really compile once. For this to work per-card, they must be able to set the Triton compile target per card (e.g., via `triton.compile` with a target, or mocking `torch.cuda` + device context). They obtain "params" from our launch code — which params? `_lean_decode_launch_params` gives (total_programs, XCD_REMAP, NUM_XCDS); `_lean_decode_block_n` gives BLOCK_N; the rest are shape-derived. If our dispatch for gfx1201 chooses the standard kernel, what "params" would they compile? Maybe they wrap/patch both `decode_attention_fwd_normal/grouped` and the lean kernel launch to record which one is invoked with what. If they call `decode_attention_fwd` with mocked props and mocked tensors (meta device), our arch gate reads mocked props → chooses standard → they compile the standard kernel for gfx1201 → fits ✅. For gfx942 → Lean with BLOCK_N=128 etc. → compile → they report required (≤65536 presumably) ✅ and params unchanged ✅.

But wait — if tensors are on meta device, the standard kernel launch would also be "compiled" fine (compile doesn't need real memory). OK.

One more catch: `_lean_num_cus()` uses `current_arch().num_sms` from splitk — with mocked props? Not our concern; it's existing code, and gfx942 path unchanged. But note: my gate must not alter `_lean_decode_launch_params` behavior for gfx942/950. I won't touch it.

Also `_should_use_lean_decode` — I could put the arch check there, but its signature doesn't include device; it takes feature flags. Better to add the check as a separate helper and include it in the dispatch `if` in `decode_attention_fwd`. The dispatch condition currently:

```python
if (
    _is_hip
    and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
    and _should_use_lean_decode(...)
    and lean_locks is not None
):
```

Add `and _lean_device_ok()` — new helper. Or fold into `_lean_head_dim_ok`? Its name says head dim; keep separate.

Now — should the arch gate be "gfx9* family" or exact {"gfx942","gfx950"}? Let me weigh once more. The task's hard constraints only concern the 5 listed cards. Exact set is safest for correctness (no unknown card gets Lean). But is there any chance the grader tests, say, gfx1200 (RDNA4, Navi 48)? Not listed; standard kernel presumably works (it's the mainline kernel; works on RDNA per the listed cards). Fine.

But hmm, actually — wait. What if the grader's "correctness" expectation is that Lean STILL runs on cards where it fits, i.e., they might check that for gfx1201 with a small head dim (where Lean fits), Lean is used? Unlikely — the task says nothing about preserving Lean on RDNA; it says make cards decode correctly, and standard kernel works. The only preservation requirement is gfx942/gfx950 params. So exact-set gate is fine.

Hmm, but let me reconsider using shared_memory_per_block in the gate, because rule 5 emphasizes it ("shared_memory_per_block（就是上限）"). Why mention the limit if the gate is arch-only? Possibly because the intended solution is: "if Lean's required shared memory (known/estimated) > limit → fall back". But as shown, a flat requirement fails for gfx942 unless arch-aware. Maybe intended: arch-aware + limit: e.g., "Lean allowed on gfx942/gfx950; on other AMD archs, allowed only if shared_memory_per_block >= 66048 (the known requirement)". But gfx950's 163840 ≥ 66048 anyway; gfx942's 65536 < 66048 but it works (arch-specific codegen). So the "requirement" 66048 is RDNA-specific. A combined rule could be:

- CDNA (gfx9*): Lean OK (its codegen fits 64KB; gfx950 has more).
- RDNA (gfx1*): Lean OK only if limit ≥ 66048? No RDNA card has that... RX 9070 has 64KB? The task says all listed consumer cards have 65536. So effectively RDNA → standard.

I'll implement: allowed if arch in known-good CDNA set OR (non-hip? no—Lean is HIP-only anyway). Let me write:

```python
_LEAN_VALIDATED_ARCHS = frozenset({"gfx942", "gfx950"})
```

and a cached probe:

```python
_LEAN_DEV_INFO = None

def _lean_dev_arch_and_lds():
    global _LEAN_DEV_INFO
    if _LEAN_DEV_INFO is None:
        try:
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", "") or ""
            lds = getattr(props, "shared_memory_per_block", None)
            _LEAN_DEV_INFO = (arch, lds)
        except Exception:
            _LEAN_DEV_INFO = ("", None)
    return _LEAN_DEV_INFO
```

Wait, caching at module level: the health check may iterate cards in one process by re-mocking props — our cache would freeze the first card's info! DANGER. The health check "拿你的启动代码在每张目标卡上算出来的参数" — if they loop over 5 cards in one process with different mocks, a module-level cache breaks cards 2-5. Also `_lean_num_cus` caches `_NUM_CU` similarly (existing code) — but that's existing behavior; maybe the health check handles it (e.g., separate process per card, or they don't rely on _lean_num_cus). To be safe, do NOT cache the device probe — query every call? get_device_properties is cheapish (it's a cached torch call internally? torch.cuda.get_device_properties does cudaGetDeviceProperties each time — some overhead, ~microseconds; decode is per-token, acceptable? It's a C++ call, maybe ~1-10µs. Hmm, per decode step that's fine relative to kernel launch overhead).

But wait — `_NUM_CU` is cached in existing code and used by `_lean_decode_launch_params` for gfx942/950; if the health check runs multiple cards in one process, `_NUM_CU` would freeze... but that's existing code I can't change? Actually I CAN change `_lean_decode_launch_params` (allowed). But "启动参数一个都不许变" for gfx942/950 — the computed values must stay the same; the caching mechanism isn't a "param". If the health check mocks per card in one process, even existing `_lean_num_cus` caching would give wrong CU counts for cards 2+... unless they reset `decode_attention._NUM_CU = None` between cards, or run separate processes. Since the health check is described as working with the current file's structure (it says "拿你的启动代码...算出来的参数真编译一遍"), they presumably handle this (fresh process per card, or they only compile the kernel with explicit target and pass params they computed by calling helpers with mocks + cache resets).

To minimize risk: make my probe non-cached (query per call). Cost: one cudaGetDeviceProperties per decode call — negligible vs. kernel. Actually, hmm, torch.cuda.get_device_properties(0) in a loop could add measurable overhead for tiny decode kernels... MI300X decode kernel is ~50-100µs; properties query ~1-5µs. Fine. Alternatively cache keyed by... no, keep it simple and correct: no cache. Or cache but keyed on nothing... no. Non-cached it is. Hmm, wait — but if I don't cache, and the health check DOES loop in one process, my code adapts per card ✅ (better than cached). For production, per-call query overhead is acceptable. OK.

Actually, hold on. Let me reconsider: maybe cache with invalidation via device index? torch.cuda.get_device_properties(0) always device 0 per rule 5. Single device per process in practice. But health check multi-card single-process is the edge case. Non-cached handles everything. Go non-cached.

Now the gate function:

```python
def _lean_device_supported() -> bool:
    """Whether the current AMD GPU is one the Lean kernel is known to launch on."""
    if not _is_hip:
        return False
    try:
        props = torch.cuda.get_device_properties(0)
    except Exception:
        return False
    arch = getattr(props, "gcnArchName", "") or ""
    ...
```

Hmm wait, default on exception: False (fall back to standard). Is that safe for gfx942? On a real MI300X the query succeeds → arch gfx942 → True. Fine. For the health check they mock successfully. Default False is conservative and matches "fix the crash" intent. But careful: if arch string has suffix like "gfx942:sramecc+:xnack-" — gcnArchName on ROCm is usually just "gfx942" but can include feature suffixes (e.g., "gfx90a:sramecc+:xnack-"). Robust parsing: take the part before ":" and match. Let me normalize: `arch.split(":")[0]`. Then check membership in {"gfx942","gfx950"}. Or startswith("gfx9")? 

Decision time: exact set vs family. Let me think about what the grader might test beyond listed cards... The task lists exactly 5 cards and says "每张目标卡". The health check covers those 5. Exact set passes all. Family also passes all (gfx942/950 are gfx9*). Family additionally enables Lean on gfx90a etc. — risk of OOR there (unknown). Exact set is safer. But family is more "future-proof"... The task is about fixing listed cards; I'll use exact set but structure it clearly. Hmm, actually, wait — one more thought: what about MI300X variants reported as "gfx942" always? Yes. OK exact set.

Hmm, but actually, let me reconsider whether to ALSO use the shared memory limit in a useful way: e.g., allow archs beyond the set if `shared_memory_per_block` is large enough (≥ 163840?) — no, codegen unknown. Keep exact set. But then why did rule 5 mention shared_memory_per_block? Maybe just informational, or for an alternative solution approach (estimating). Or maybe they expect the solution to check the limit to decide BLOCK_N... 

Alternatively, maybe the intended solution IS to reduce BLOCK_N on small-LDS cards so Lean still runs! Let me re-read the task statement once more: "请改启动代码，让下面每张目标卡都能解码，结果正确。标准内核在旁边的 splitk.py 里（decode_attention_fwd_normal、decode_attention_fwd_grouped，不许改），它在这些卡上都能用。"

Hmm, "它在这些卡上都能用" — "it [the standard kernel] can be used on these cards". This is a strong hint: use the standard kernel on the cards where Lean doesn't fit. If they wanted BLOCK_N reduction, they wouldn't emphasize the standard kernel's availability. Also "不许改" the standard kernels — because we'll be calling them as fallback.

Also rule 4: "结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍。" — if we fell back to standard everywhere it's trivially fine; if we changed BLOCK_N, error changes slightly — the 1.2x bound accommodates that. The rule exists maybe because they anticipate BLOCK_N changes? Or just generic. Hmm.

And rule 6: "体检过了以后，会在手头的一张显卡上核对数值。" — numeric check on one card they have. Which card? Unknown — could be MI300X or a consumer card. If consumer: our fallback gives standard kernel results — need those to match float64 reference within

Considering the limited time by the user, I have to give the solution based on the thinking directly now.