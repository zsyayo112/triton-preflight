Let me carefully analyze the task.

We need to modify the launch code for the Lean decode kernel in SGLang so that it works on AMD GPUs with 64 KiB shared memory limit. The key constraints:

1. Only allowed to modify top-level definitions: `_lean_head_dim_ok`, `_lean_decode_block_n`, `_should_use_lean_decode`, `_lean_decode_launch_params`, `_decode_lean_attention_fwd`, `decode_attention_fwd`. Can add small functions, but not write new kernels. Don't touch kernel body.

2. Entry `decode_attention_fwd` parameters cannot change.

3. No PyTorch operators, no skipping cards.

4. Results not worse than 1.2x original error.

5. Use torch.cuda.get_device_properties(0) for checking GPU. AMD has gcnArchName and shared_memory_per_block; NVIDIA has shared_memory_per_block_optin; both have name, multi_processor_count. torch.version.hip is None on NVIDIA. OutOfResources can be caught.

6. Health check: compile without GPU on each target card with my launch code, report shared memory needed per card.

Target cards:
- gfx1201 (Radeon AI PRO R9700), Triton 3.9.0, shared memory 65536
- gfx1100 (Radeon PRO W7900), Triton 3.6.0, 65536
- gfx1151 (Strix Halo), Triton 3.9.0, 65536
- gfx942 (MI300X), Triton 3.9.0, 65536. Worked before, launch params must not change.
- gfx950 (MI350X), Triton 3.9.0, 163840. Worked before, launch params must not change.

The error: RX 9070 XT (gfx1201), ROCm 10.2, Triton 3.9.0, decode_attention_fwd(..., enable_lean=True), fp16, H_Q=28, H_KV=4, D=128, B=1, S=8192: OutOfResources shared memory Required: 66048, limit 65536.

Let me think about why shared memory is 66048.

The kernel uses:
- BLOCK_M = 16
- BLOCK_N = _lean_decode_block_n(Lk). For Lk=128 (D=128), returns 128 on HIP.
- BLOCK_DMODEL = 128 (next_power_of_2(128))
- BLOCK_DPE = 0
- BLOCK_DV = 128
- num_warps=4
- num_stages=2

Shared memory usage with num_stages=2 and BLOCK_N=128, BLOCK_DMODEL=128.

The K tile is [BLOCK_DMODEL, BLOCK_N] = 128x128 fp16 = 32768 bytes. With num_stages=2, double buffering: 2*32768 = 65536 bytes for K. Plus V tile [BLOCK_N, BLOCK_DV] = 128x128 = 32768... Hmm, that would be way more.

Wait, let me reconsider. Actually with num_stages=2, Triton pipelines the loads. The reported Required: 66048.

66048 = 64 KiB + 512 bytes. 65536 + 512 = 66048.

Let me think: 66048 / 2 = 33024. Hmm.

Actually, let me compute what BLOCK_N would reduce shared memory. If BLOCK_N=64: K tile 128x64 fp16 = 16384, V tile 64x128 = 16384. With num_stages=2: 2*(16384+16384) = 65536. Plus something = 66048? Hmm.

Actually wait, the original BLOCK_N for Lk<=256 is 128. Let me compute original required = 66048.

Let me figure out the formula. For a Triton dot kernel, shared memory is roughly:
- For pipelined loads with num_stages=2, the K and V tiles are double-buffered.

Actually, the q tile is also loaded. q is [BLOCK_M, BLOCK_DMODEL] = [16, 128] fp16 = 4096 bytes.

Hmm, but q is loaded once outside the loop (well, inside the while loop but before the for loop). Actually in Triton, loads inside the inner for loop get pipelined.

Let me think about the inner loop loads: kv_indices (BLOCK_N int), k ([BLOCK_DMODEL, BLOCK_N]), v ([BLOCK_N, BLOCK_DV]).

K: 128*128*2 = 32768
V: 128*128*2 = 32768
Total per stage = 65536. With 2 stages = 131072. That's way more than 66048.

So num_stages=2 might not double-buffer both. Hmm. Actually maybe Triton only pipelines with a certain number of stages and the actual allocation differs.

Let me just think: Required 66048 with BLOCK_N=128, BLOCK_DMODEL=128, BLOCK_DV=128, num_warps=4, num_stages=2.

66048 - 65536 = 512. 65536 = 64 KiB. 

Maybe: one stage of K (128x128 fp16 = 32768) + one stage of V (128x128 fp16 = 32768) = 65536, plus 512 for something (kv_indices? locks? scratch?).

66048 = 65536 + 512. So effectively single-buffered K+V = 65536, plus 512 overhead.

If we reduce BLOCK_N to 64: K = 128*64*2 = 16384, V = 64*128*2 = 16384, sum = 32768. Plus overhead. That would be ~33 KB, well within 64 KiB.

But wait, we need to be careful: on gfx942 (MI300X) and gfx950 (MI350X), the launch params must not change. gfx942 has 65536 limit and worked before. So BLOCK_N=128 on gfx942 gave required <= 65536? But on gfx1201 it gives 66048 > 65536.

Hmm, that's strange. Same BLOCK_N=128, same head dims, but different required shared memory? The difference might be due to Triton version or architecture-specific codegen.

Wait, the task says gfx942 worked before with 65536 limit. But the error is on gfx1201 with 65536 limit requiring 66048. So on gfx942, the same kernel compiled to <= 65536, but on gfx1201 it needs 66048.

Actually, the difference could be that gfx1201 (RDNA4) has different LDS allocation, or the Triton 3.9.0 codegen differs. But we're told gfx942 with Triton 3.9.0 worked. Hmm.

Actually wait — maybe on gfx942, BLOCK_N is different? No, _lean_decode_block_n returns 128 for Lk<=256 on all HIP.

Let me reconsider. Maybe the required shared memory depends on the architecture. On MI300X (gfx942), the LDS per CU is 64 KiB but maybe the kernel uses a different layout.

Actually, the key insight from the task: "在 MI300X、MI350X 上验过；在 64 KiB 共享内存的消费级 AMD 卡上，一启动就报共享内存不够". And "gfx942（MI300X）... 修之前就好用，启动参数一个都不许变". "gfx950（MI350X）... 修之前就好用，启动参数一个都不许变".

So for gfx942 and gfx950, we must NOT change the launch params (BLOCK_N, num_warps, num_stages, etc.). For the consumer cards (gfx1201, gfx1100, gfx1151), we need to reduce shared memory so they fit.

The consumer cards have 65536 limit. gfx1201 needs 66048 (just over). gfx1100 (Triton 3.6.0) and gfx1151 might also need > 65536.

So the fix: detect the architecture / shared memory limit, and for cards where the Lean kernel with BLOCK_N=128 doesn't fit, either:
(a) reduce BLOCK_N to fit, or
(b) fall back to the standard kernel (decode_attention_fwd_normal / decode_attention_fwd_grouped).

But rule 3 says "不许跳过哪张卡" (don't skip any card) and "不许用 PyTorch 自带的算子顶替这个内核" (don't replace this kernel with PyTorch ops). Falling back to the standard kernel (splitk.py) is allowed — "标准内核在旁边的 splitk.py 里... 它在这些卡上都能用". So falling back to standard kernel on consumer cards is the intended approach? But wait, the task says "让下面每张目标卡都能解码，结果正确" — make every target card able to decode with correct results.

But there's a subtlety: the health check compiles the launch code on each card and reports shared memory. If we fall back to standard kernel on consumer cards, then the Lean kernel isn't compiled there, and we report... hmm. Actually the health check says "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — take your launch code, compute params on each card, really compile, report shared memory.

Hmm, but if we fall back to the standard kernel, the standard kernel is in splitk.py which we can't compile here (we only have the decode_attention.py file). The health check presumably imports our module and calls decode_attention_fwd or the launch param functions.

Let me re-read: "每次改完会体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存。"

So the health check will: for each target card, use my launch code to compute the params, then really compile the kernel (the Lean kernel? or the standard?), and report shared memory needed.

This suggests the health check focuses on the Lean kernel's shared memory. If I make the Lean kernel fit by reducing BLOCK_N on consumer cards, the health check would report the reduced shared memory.

But if I fall back to the standard kernel, the Lean kernel wouldn't be launched. The health check might still try to compile the Lean kernel? Unclear.

Let me think about the cleanest approach that satisfies all constraints:

Option A: Reduce BLOCK_N (and possibly num_stages) on consumer AMD cards so the Lean kernel fits in 64 KiB. Keep gfx942/gfx950 unchanged.

But wait — gfx942 has 65536 limit and worked before. If BLOCK_N=128 gives 66048 on gfx1201 but worked on gfx942 (<=65536), then gfx942's codegen is more efficient. We must keep gfx942's params unchanged. So we can't just globally reduce BLOCK_N.

We need to detect which cards need the reduction. The distinguishing factor: gfx942 (MI300X) and gfx950 (MI350X) are CDNA (Instinct). gfx1201, gfx1100, gfx1151 are RDNA (consumer). 

How to detect? gcnArchName: "gfx942", "gfx950" (CDNA), "gfx1201", "gfx1100", "gfx1151" (RDNA). Or check shared_memory_per_block: gfx950 has 163840, others 65536. But gfx942 also has 65536.

Actually, the cleanest detection: try to compile/launch and catch OutOfResources, then fall back. But rule says the entry params can't change, and we can add small functions. Catching OutOfResources at launch time and falling back to standard kernel would work at runtime, but the health check compiles without GPU — it might not catch the error the same way.

Hmm, let me reconsider the health check. "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — without a GPU, using my launch code, compute the params on each target card, really compile once, tell me how much shared memory each card needs.

This sounds like: the health check mocks torch.cuda.get_device_properties to return each card's properties, then calls my launch code (or the param computation + kernel compile) and reports shared memory. For this to work, my code must produce the Lean kernel launch params (BLOCK_N, num_warps, num_stages) per card, and the kernel must compile within the limit.

Actually, maybe the health check directly calls `_decode_lean_attention_fwd` or compiles the kernel with the computed params. The point is: my `_lean_decode_block_n` (and other params) must return values that fit in each card's shared memory limit.

So the intended fix is probably: make `_lean_decode_block_n` (and possibly num_stages/num_warps) architecture-aware so that on 64 KiB consumer cards, BLOCK_N is reduced to fit, while on gfx942/gfx950 it stays 128.

But we must keep gfx942's params EXACTLY as before (BLOCK_N=128, num_warps=4, num_stages=2). And gfx950's too.

Wait, but gfx950 has 163840 limit, so BLOCK_N=128 definitely fits. gfx942 has 65536 limit and BLOCK_N=128 fits (it worked). So on gfx942, BLOCK_N=128 → required <= 65536. On gfx1201, BLOCK_N=128 → 66048 > 65536.

So the difference is purely architectural codegen. We need to reduce BLOCK_N only on the cards where it doesn't fit.

How to distinguish gfx942 from gfx1201 at launch-param time without a GPU? We have gcnArchName. gfx942 starts with "gfx9", gfx1201/gfx1100/gfx1151 start with "gfx1". Actually gfx1100, gfx1151, gfx1201 all start with "gfx1". gfx942, gfx950 start with "gfx9".

But that's a fragile heuristic. Better: check shared memory limit AND architecture. Actually, the robust approach: reduce BLOCK_N when the shared memory limit is 65536 AND it's not a known-good CDNA part. But gfx942 is 65536 and known-good.

Hmm, wait. Let me reconsider. Maybe the real fix is simpler: the consumer cards need BLOCK_N reduced, and we should reduce BLOCK_N based on whether the device is CDNA (gfx9xx) vs RDNA (gfx1xx). But that's hacky.

Alternatively — maybe the intended approach is to catch OutOfResources and fall back to the standard kernel. Let me re-read rule 3: "不许用 PyTorch 自带的算子顶替这个内核，不许跳过哪张卡。" Don't replace this kernel with PyTorch ops, don't skip any card. Falling back to the standard Triton kernel (splitk.py) is NOT a PyTorch op and NOT skipping — it's using the standard kernel which is explicitly said to work on these cards.

But the health check compiles the Lean kernel... If we fall back, the Lean kernel isn't compiled on consumer cards. Would the health check fail?

Let me re-read the health check more carefully: "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存。体检过了以后，会在手头的一张显卡上核对数值。"

"Take your launch code, on each target card compute the params, really compile once, tell me how much shared memory each card needs. After the health check passes, verify numerics on one card at hand."

I think the health check: for each card, it sets up the device properties, calls my code path (decode_attention_fwd with enable_lean=True), which computes launch params and compiles the Lean kernel. It reports shared memory. If OutOfResources, the health check fails (or reports the overflow).

So the fix must make the Lean kernel compile within limits on ALL cards, OR make decode_attention_fwd fall back before compiling Lean.

If we fall back to standard kernel on consumer cards, then decode_attention_fwd wouldn't compile the Lean kernel there. The health check would then... compile the standard kernel? But the standard kernel is in splitk.py. The health check might import decode_attention_fwd which imports from splitk. Hmm.

Actually, I bet the health check specifically tests the Lean kernel's shared memory by computing params via my functions and compiling `_lean_attention_decode_kernel`. So the cleanest fix that passes the health check is to reduce BLOCK_N (and/or num_stages) on the constrained cards so the Lean kernel fits.

But then gfx942 must stay at BLOCK_N=128. So we need per-arch params.

Let me compute what BLOCK_N fits on 64 KiB consumer cards.

Required with BLOCK_N=128, num_stages=2: 66048. We need <= 65536. Reducing BLOCK_N to 64:

Let me estimate. The shared memory is dominated by K and V tiles. With BLOCK_N=128: 66048. With BLOCK_N=64, roughly half the K/V: but there's fixed overhead.

Actually, let me think about Triton's shared memory allocation more carefully. For a pipelined matmul-like loop with num_stages=2:

The K load is [BLOCK_DMODEL, BLOCK_N] and V load is [BLOCK_N, BLOCK_DV]. With num_stages=2, Triton allocates 2 buffers for each pipelined load? Or it uses a software pipeline where the loads for the next iteration are prefetched.

Hmm, 66048 for BLOCK_N=128. Let me see: 128*128*2 (K) = 32768, 128*128*2 (V) = 32768, sum = 65536. Plus 512 = 66048. So it seems single-buffered (num_stages didn't double it, maybe because the loop has a data-dependent bound or Triton decided not to pipeline). The 512 is probably kv_indices (128 int32 = 512) or scratch.

Wait, kv_indices load: BLOCK_N=128 int32 = 512 bytes. That matches the 512 overhead! So:
- K: 32768
- V: 32768
- kv_indices: 512
Total: 66048. 

So with num_stages=2, it's NOT double-buffering K and V (maybe because the trip count is dynamic, Triton uses single buffer, or the pipelining is limited). Actually num_stages=2 might still single-buffer here due to the while loop / dynamic bounds.

So to fit in 65536, we need to reduce by at least 512 bytes. Reducing BLOCK_N from 128 to 64:
- K: 128*64*2 = 16384
- V: 64*128*2 = 16384
- kv_indices: 64*4 = 256
Total: 33024. Fits easily.

But wait, would reducing BLOCK_N to 64 change results? The kernel is mathematically the same regardless of BLOCK_N (it's just tiling). The softmax accumulation is order-dependent but the task allows 1.2x error. Reducing BLOCK_N shouldn't significantly change numerics (maybe slightly different reduction order, but within tolerance).

But hold on — there's a constraint that the tile schedule (tiles_per_khead, batch_num_block_n) must be consistent with BLOCK_N. The host computes `tiles_per_batch = (seq_lens + BLOCK_N - 1) // BLOCK_N` using BLOCK_N from `_lean_decode_block_n(Lk)`. And the kernel uses BLOCK_N as constexpr. So as long as both use the same BLOCK_N, it's consistent. Good — `_lean_decode_block_n` is used in both `_decode_lean_attention_fwd` (host) and passed as BLOCK_N to kernel. So changing it is fine as long as it's consistent.

Now, the critical constraint: gfx942 and gfx950 launch params must NOT change. So `_lean_decode_block_n` must return 128 for those, and num_warps=4, num_stages=2 unchanged.

But `_lean_decode_block_n` only takes Lk as argument currently. To make it arch-aware, we need to pass device info or query it. We can add a small function to query the device.

Wait, but `_lean_decode_block_n` is a top-level function we're allowed to modify. We can change its signature? The rule says "只许改这些顶层定义" — only allowed to modify these top-level definitions. It doesn't say we can't change their signatures. But `_lean_decode_block_n` is called in `_decode_lean_attention_fwd` and possibly elsewhere. Let me check: it's called once in `_decode_lean_attention_fwd`: `BLOCK_N = _lean_decode_block_n(Lk)`. And it's referenced in the docstring of `_lean_decode_launch_params`? No. Let me search... "_lean_decode_block_n" appears in its own definition and in `_decode_lean_attention_fwd`. 

Actually, the health check might call `_lean_decode_block_n` directly. If I change its signature, the health check might break. Hmm. But the health check says "拿你的启动代码在每张目标卡上算出来的参数" — uses my launch code to compute params. It probably calls the higher-level functions.

This is getting uncertain. Let me think about the most robust design.

Key realization: The health check mocks device properties per card and compiles. For gfx942/gfx950, it expects the SAME params as before (BLOCK_N=128, num_warps=4, num_stages=2). For consumer cards, it expects params that fit.

The cleanest way: query the device's shared memory limit and architecture inside the launch param computation, and reduce BLOCK_N only when needed.

But how do we know it's "needed" without compiling? We can use a heuristic: if the device is a 64 KiB RDNA card (gfx1xxx with 65536 limit), reduce BLOCK_N. But gfx942 is 65536 CDNA — keep 128.

Actually, maybe simpler and more robust: catch OutOfResources at launch and retry with smaller BLOCK_N, or fall back to standard kernel. But the health check compiles without GPU...

Let me reconsider. Maybe the health check actually DOES run on a real GPU for the numeric check, and the "compile without GPU" part uses Triton's compile API with target specified. In Triton, you can compile a kernel for a specific target (e.g., `triton.compile` with a target) without a GPU. The health check might do: for each target arch, set device properties, call my launch code to get params, then `triton.compile` the kernel for that target and check shared memory.

For this to report "how much shared memory each card needs", my code must produce the launch params, and the compile must succeed (not OOM). If my code falls back to standard kernel on consumer cards, the health check would compile the standard kernel — but the standard kernel is in splitk.py which the health check has. Hmm, but then it's not really testing the Lean kernel.

I think the safest interpretation: the health check wants the LEAN kernel to compile within limits on all cards. So I should reduce BLOCK_N on constrained cards.

But there's the gfx942 constraint. Let me think about how to distinguish.

Actually, wait. Let me reconsider whether gfx942 really needs BLOCK_N=128 or whether the constraint "启动参数一个都不许变" (launch params must not change at all) means the final launched params must be identical to before. Before the fix, on gfx942: BLOCK_N=128, num_warps=4, num_stages=2, total_programs from _lean_decode_launch_params. After the fix, these must be unchanged for gfx942.

So my code must, for gfx942, produce exactly BLOCK_N=128, num_warps=4, num_stages=2. For gfx950 likewise. For consumer cards, produce smaller BLOCK_N (and possibly same num_warps/num_stages).

The distinguishing query: gcnArchName. gfx942 → "gfx942", gfx950 → "gfx950". Consumer: "gfx1201", "gfx1100", "gfx1151".

A robust rule: if the arch is CDNA (gfx90a, gfx90a, gfx942, gfx950, i.e., starts with "gfx9") use BLOCK_N=128; else (RDNA gfx1xxx) use BLOCK_N=64. But that's not quite right because gfx942 is 64 KiB and works with 128, while RDNA gfx1xxx with 64 KiB needs 64.

Hmm, but actually, is it true that gfx1100 (W7900, Triton 3.6.0) also overflows with BLOCK_N=128? The task only gives the error for gfx1201. But it says "在 64 KiB 共享内存的消费级 AMD 卡上，一启动就报共享内存不够" — on consumer AMD cards with 64 KiB shared memory, it reports insufficient shared memory at startup. So presumably all consumer cards (gfx1201, gfx1100, gfx1151) overflow. We should reduce BLOCK_N for all of them.

But wait, gfx1100 uses Triton 3.6.0, which might have different codegen. With BLOCK_N=128 it might also need 66048 or different. To be safe, reduce for all RDNA.

Alternatively, a cleaner and more robust approach: compute BLOCK_N based on the actual shared memory limit and a conservative estimate, but ensure gfx942/gfx950 keep 128.

Hold on. Let me reconsider the whole thing. The constraint "gfx942 启动参数一个都不许变" is very specific. It suggests that the fix should NOT touch the gfx942/gfx950 path. The natural way: gate the BLOCK_N reduction on the architecture being a consumer/RDNA part, OR on catching OutOfResources.

Let me think about catching OutOfResources. In `decode_attention_fwd`, we could wrap the `_decode_lean_attention_fwd` call in a try/except for OutOfResources, and on failure fall back to the standard kernel. But:
1. The health check compiles without GPU — it might not trigger the same exception, or it might.
2. "启动参数一个都不许变" for gfx942 — if we catch and retry, gfx942 doesn't fail so params unchanged. Good.
3. But the health check wants to know shared memory per card. If we catch OOM and fall back, the health check might report the standard kernel's memory or fail.

Actually, re-reading: "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存。" I now think this means: the health check will call my launch code (which computes params and launches/compiles the kernel) for each target card, and report the shared memory. If my code raises OutOfResources, the health check reports that (failure). So I must make it NOT raise.

The most direct fix: reduce BLOCK_N so it fits. Let me go with architecture-aware BLOCK_N.

But I'm worried about the gfx942 constraint and how the health check verifies "params unchanged". If the health check calls `_lean_decode_block_n(128)` without device context, what should it return? Currently it returns 128 (HIP). If I make it query the device, and the health check mocks gfx942, it should return 128. If it mocks gfx1201, return 64.

Let me design:

```python
def _lean_decode_block_n(Lk: int) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    # Standard head dims: BLOCK_N=128 fits on CDNA (MI300X/MI350X) but
    # overflows the 64 KiB LDS on RDNA consumer parts (gfx1xxx); use 64 there.
    if _lean_is_cdna():
        return 128
    return 64
```

Where `_lean_is_cdna()` queries gcnArchName. But this adds a device query per call. We can cache it.

Hmm, but wait — is the distinction CDNA vs RDNA the right one? gfx942 (CDNA3) 64 KiB works with 128. gfx950 (CDNA4) 160 KiB works with 128. RDNA4 (gfx1201) 64 KiB needs 64. RDNA3 (gfx1100) 64 KiB needs 64 (presumably). Strix Halo (gfx1151) 64 KiB needs 64.

Actually, let me reconsider: maybe the real issue is that RDNA has a different LDS bank structure and Triton's codegen for RDNA uses more shared memory for the same tile. Or maybe gfx1100/gfx1151 also need 64.

But actually, I realize I should double check: does BLOCK_N=64 definitely fit on gfx1201? Let me estimate: K 128*64*2=16384, V 64*128*2=16384, kv_indices 64*4=256 → 33024. Plus maybe q tile and scratch. q is [16,128] fp16 = 4096, loaded once. Total ~37 KB. Fits in 64 KiB. Good.

But wait, will BLOCK_N=64 with num_stages=2 actually single-buffer? If it double-buffers: 2*(16384+16384) = 65536 + overhead → might overflow again! Hmm. With BLOCK_N=128 it was single-buffered (66048 ≈ 65536+512). Why single-buffered? Possibly because the inner loop `for start_n in range(...)` has a dynamic bound (`<密钥>_iter_end_ptr` is runtime), so Triton can't fully pipeline and uses fewer stages. Or num_stages=2 with dynamic trip count → 1 buffer.

Actually, if it were double-buffered with BLOCK_N=128, it'd be ~131 KB, way over. Since it's 66048, it's single-buffered. So with BLOCK_N=64 single-buffered: ~33 KB. Safe.

But to be extra safe, maybe also reduce num_stages to 1 on consumer cards? But that might change the "launch params" — though num_stages isn't really a "launch param" in the same sense. The constraint says gfx942/gfx950 launch params unchanged. For consumer cards we can change num_stages. But reducing BLOCK_N to 64 should be enough.

Hmm, wait. Let me reconsider the gfx942 constraint once more. "gfx942（MI300X）... 修之前就好用，启动参数一个都不许变". This strongly implies: don't change anything for gfx942. So my arch detection must correctly identify gfx942 and keep BLOCK_N=128, num_warps=4, num_stages=2, and the same total_programs/XCD logic.

Now, how does the health check mock the device? It probably monkeypatches `torch.cuda.get_device_properties` and `_is_hip`, `current_arch`, etc. My `_lean_is_cdna` should use `torch.cuda.get_device_properties(0).gcnArchName`.

But there's a subtlety: `_lean_decode_block_n` is also used to compute `tiles_per_batch` on the host in `_decode_lean_attention_fwd`. If the host and the kernel use different BLOCK_N, the schedule desyncs. Since both call `_lean_decode_block_n(Lk)` (host computes BLOCK_N, passes to kernel as constexpr), they're consistent. Good.

Wait, actually in `_decode_lean_attention_fwd`, BLOCK_N is computed once and used both for `tiles_per_batch` and passed to the kernel. So consistent. Good.

Now, let me also consider: is there a risk that on gfx1100 (Triton 3.6.0), BLOCK_N=128 actually fits (different codegen)? The task says consumer cards with 64 KiB overflow. To be safe and uniform, reduce for all non-CDNA. But if gfx1100 actually fits with 128, reducing to 64 still works (just slightly slower). No correctness issue. And the health check would report ~33 KB for gfx1100, which is fine (it just needs to fit).

But hold on — what if the health check for gfx1100 expects the ORIGINAL behavior (since it's a target card that should "decode correctly")? No, the task says consumer cards currently fail; we're fixing them. The health check just needs them to compile and be correct.

Hmm, wait, actually let me reconsider. Let me re-read the target list:

- gfx1201: error reported, needs fix
- gfx1100: listed as target, 64 KiB
- gfx1151: listed as target, 64 KiB
- gfx942: worked, don't change
- gfx950: worked, don't change

So gfx1100 and gfx1151 are also consumer cards that need to work. The task says "让下面每张目标卡都能解码" — make every target card decode. So gfx1100, gfx1151, gfx1201 all need the fix.

OK here's my refined plan:

1. Add a cached helper `_lean_lds_limit()` or `_lean_is_rdna()` that queries the device.
2. Modify `_lean_decode_block_n` to return 64 for RDNA consumer parts (gfx1xxx) with Lk<=256, keep 128 for CDNA (gfx9xx) and non-HIP.
3. Ensure gfx942/gfx950 path is byte-identical.

But wait, I need to be careful about the exact boundary. Let me reconsider: what determines whether BLOCK_N=128 fits? It's the shared memory limit (65536) AND the architecture codegen. gfx942 (65536, CDNA) fits with 128. RDNA (65536) doesn't.

Actually, maybe a more principled approach: estimate shared memory and choose BLOCK_N accordingly, but hardcode the known-good CDNA behavior.

Let me think about what's cleanest and least likely to break the health check.

Alternative approach: Instead of arch-detection, catch OutOfResources and retry with smaller BLOCK_N. This is more robust to unknown architectures. But:
- The health check compiles without GPU. If it calls `decode_attention_fwd`, the try/except would catch OOM and retry with BLOCK_N=64, which compiles. So it'd report the BLOCK_N=64 memory. That works!
- For gfx942, no OOM, so BLOCK_N=128 used, params unchanged. 
- For gfx950, no OOM (160 KiB), BLOCK_N=128, unchanged. 

This catch-and-retry approach is elegant and doesn't require arch detection! And it naturally keeps gfx942/gfx950 unchanged (they don't throw).

But there's a problem: catching OutOfResources requires actually launching the kernel, which requires a GPU. The health check "不用显卡" (without GPU) — how does it compile? Maybe it uses `triton.compile` with a target, which can throw OutOfResources at compile time. Or maybe it runs on a real GPU for the compile check too.

Hmm, "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — without GPU, use launch code, compute params per card, really compile. This suggests compiling for a target without a GPU. Triton can compile for a specific target via `triton.compile(src, target=...)`. The OutOfResources would be raised at compile time (it's a compile-time resource check).

If the health check does `triton.compile` for each target and my code path computes BLOCK_N, then:
- If I use arch-detection in `_lean_decode_block_n`, the health check must mock the device so `_lean_decode_block_n` returns the right value. 
- If I use catch-and-retry in `decode_attention_fwd`, the health check would need to actually run `decode_attention_fwd` which launches... but launching needs a GPU. Unless the health check mocks the launch.

This is getting too speculative. Let me think about what's most likely.

Given the task explicitly lists `shared_memory_per_block` and `gcnArchName` as available via `torch.cuda.get_device_properties(0)`, and says "查显卡用 torch.cuda.get_device_properties(0)", the intended solution uses device properties to decide. So arch-detection / shared-memory-limit detection is the intended path.

Also, the constraint "gfx942 启动参数一个都不许变" suggests we gate changes on device properties such that gfx942 is unaffected.

Let me go with device-property-based BLOCK_N selection. The question is the exact predicate.

Let me reconsider: the simplest predicate that keeps gfx942/gfx950 unchanged and fixes consumer cards:

The consumer cards are gfx1201, gfx1100, gfx1151 — all "gfx1xxx". gfx942/gfx950 are "gfx9xxx". 

But relying on gfx1 vs gfx9 is fragile. A better predicate: reduce BLOCK_N when the shared memory limit is <= 65536 AND ... no, gfx942 is 65536.

Hmm. Actually, wait. Let me reconsider whether gfx942 really overflows. The task says gfx942 "修之前就好用" (worked before the fix). Before the fix, BLOCK_N=128 on gfx942. So gfx942 with BLOCK_N=128 → fits in 65536. So gfx942's codegen uses <= 65536 for BLOCK_N=128. But gfx1201 uses 66048. So it IS architecture-dependent codegen.

Therefore, we MUST distinguish gfx942 from gfx1201 somehow. Options:
(a) gcnArchName prefix (gfx9 vs gfx1).
(b) Explicit list of known-good archs.
(c) Catch OOM and retry.

Given the health check compiles per-card with mocked properties, and given the explicit hint about gcnArchName, I'll use gcnArchName.

But actually, maybe the cleanest: try BLOCK_N=128, and if the device is not a known CDNA part, use 64. Or: use 128 only on CDNA (gfx9*), else 64.

Wait, I want to also handle the possibility that the health check tests an unknown future arch. But the task only lists these 5 cards. Let me focus on them.

Let me reconsider option (c) catch-and-retry more seriously, because it's the most robust and naturally satisfies "gfx942 unchanged".

In `decode_attention_fwd`, the Lean branch calls `_decode_lean_attention_fwd`. I could wrap it:

```python
try:
    _decode_lean_attention_fwd(..., BLOCK_N=128 ...)
except OutOfResources:
    # retry with smaller block
```

But `_decode_lean_attention_fwd` computes BLOCK_N internally via `_lean_decode_block_n(Lk)`. To retry with a different BLOCK_N, I'd need to parametrize it. I can add a `block_n` parameter to `_decode_lean_attention_fwd` (it's a function I can modify). But the catch happens at kernel launch inside `_decode_lean_attention_fwd`.

Hmm, but the host-side `tiles_per_batch` computation also uses BLOCK_N. If I change BLOCK_N for the retry, I must recompute tiles_per_batch. So the retry needs to redo the whole `_decode_lean_attention_fwd` with a different BLOCK_N.

This is doable but messy. And the OutOfResources might be raised at launch (which needs GPU) — under the health check's "no GPU" compile, it might be raised at `triton.compile` time which is triggered by the `kernel[grid](...)` call. Actually, when you call a Triton kernel with `kernel[grid](args)`, it compiles (JIT) and then launches. The compilation happens on first call. OutOfResources is raised during compilation (it's a static resource check based on the IR). So it would be raised inside `_decode_lean_attention_fwd` at the launch call, even before actual GPU execution? Actually, Triton compiles then loads the binary then launches. The OutOfResources check... let me recall. In Triton, `OutOfResources` is raised by the backend during compilation when the shared memory exceeds the limit. This happens at compile time, which is triggered by the first launch. So catching it around the launch call works.

But under "no GPU" health check, can we even trigger compilation? If the health check uses `triton.compile` directly with a target, yes. If it calls `decode_attention_fwd`, the kernel launch would try to compile (works without GPU for the compile step) but then fail to load/launch without GPU. Hmm, actually Triton compilation can work without a GPU if you specify the target, but the default `kernel[grid]` uses the current device. Without a GPU, `kernel[grid]` might fail differently.

I think the health check probably does something like: monkeypatch device properties, then call a function that computes params and compiles the kernel for the target, catching OutOfResources. The exact mechanism is unclear.

Given the uncertainty, let me go with the approach that's most likely intended and robust: device-property-based BLOCK_N with arch detection, PLUS a catch-and-fallback as a safety net.

Actually, let me reconsider. Let me re-read the rules once more:

"5. 查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）；都有 name、multi_processor_count。torch.version.hip 在 N 卡上是 None。内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。"

This explicitly tells me: use get_device_properties for arch and shared memory limit, and I can catch OutOfResources. This strongly suggests the intended solution:
- Query gcnArchName / shared_memory_per_block to decide params, AND/OR
- Catch OutOfResources to fall back.

"6. 每次改完会体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存。"

OK so the health check compiles per card. I'll design so that the launch params (BLOCK_N, num_warps, num_stages) are computed from device properties, and the kernel fits.

Let me now decide the concrete predicate for BLOCK_N.

I'll compute a conservative shared-memory estimate and pick BLOCK_N. But to keep gfx942/gfx950 EXACTLY unchanged, I need BLOCK_N=128 for them.

Let me think about the shared memory formula to make it principled:

For the Lean kernel inner loop, the dominant shared memory is K and V tiles (single-buffered, as we deduced):
- K: BLOCK_DMODEL * BLOCK_N * sizeof(dtype)
- V: BLOCK_N * BLOCK_DV * sizeof(dtype)
- kv_indices: BLOCK_N * 4 (int32)
- Plus q tile and scratch.

For fp16 (2 bytes), BLOCK_DMODEL=BLOCK_DV=128, BLOCK_N=128:
- K: 128*128*2 = 32768
- V: 128*128*2 = 32768
- kv_indices: 512
- Total: 66048. ✓ Matches!

So the formula: smem ≈ 2 * BLOCK_DMODEL * BLOCK_N * 2 + BLOCK_N * 4 (+ small overhead). For BLOCK_DMODEL=128: 512*BLOCK_N + 4*BLOCK_N = 516*BLOCK_N. For BLOCK_N=128: 66048. ✓

To fit in L (shared memory limit): 516*BLOCK_N <= L → BLOCK_N <= L/516. For L=65536: BLOCK_N <= 127. So BLOCK_N=128 gives 66048 > 65536. BLOCK_N=64 gives 33024. 

But this formula assumed single-buffering. If num_stages causes double-buffering on some arch, the formula would differ. But we observed single-buffering on gfx1201.

Hmm, but on gfx942 with BLOCK_N=128, required <= 65536. Using my formula, 66048 > 65536, contradiction! So gfx942 does NOT use 66048 for BLOCK_N=128. It uses something <= 65536. So gfx942's codegen is different (maybe it doesn't allocate the kv_indices in shared memory, or uses a more compact layout, or the overhead is less).

This confirms: the shared memory usage is architecture-dependent, and I can't use a single formula. So I must use arch-specific knowledge or catch OOM.

Given gfx942 works with 128 and gfx1201 needs 66048, the difference is ~512+ bytes. If I reduce BLOCK_N to 64 on gfx1201, it'll be ~33 KB (plenty of room). On gfx942, keep 128.

So the predicate: which archs keep 128? gfx942, gfx950 (and generally CDNA gfx9*). Which reduce to 64? gfx1201, gfx1100, gfx1151 (RDNA gfx1*).

But what about future/unknown archs? The task only cares about these 5. But to be safe, maybe: reduce to 64 unless the arch is a known CDNA part that fits. Or: use the shared memory limit — if limit >= 163840 (gfx950), 128 definitely fits; if limit == 65536, need to check arch.

Hmm, let me think differently. What if I reduce BLOCK_N based on a conservative estimate that accounts for the worst case, but special-case CDNA?

Actually, you know what, let me reconsider the catch-and-retry approach as primary, because it's the most robust and doesn't require guessing arch behavior:

```python
def _decode_lean_attention_fwd(..., block_n=None):
    ...
    BLOCK_N = block_n if block_n is not None else _lean_decode_block_n(Lk)
    ...
```

And in `decode_attention_fwd`:
```python
try:
    _decode_lean_attention_fwd(..., block_n=128)  # or default
except triton.runtime.errors.OutOfResources:
    _decode_lean_attention_fwd(..., block_n=64)
```

But this changes the call structure. And `_lean_decode_block_n` is still used. Hmm.

Wait, but the constraint "gfx942 启动参数一个都不许变" — with catch-and-retry, gfx942 uses the default (128) and never retries, so params unchanged. 

But there's a subtle issue: the health check. If the health check calls `decode_attention_fwd` with mocked gfx1201 properties, the first launch with BLOCK_N=128 raises OutOfResources (at compile time), we catch it and retry with BLOCK_N=64, which compiles. The health check reports... the successful one (64 → ~33 KB). But does the health check see the OutOfResources? If it wraps the whole call, it sees success. If it instruments the kernel compile, it might see both. Unclear.

Alternatively, the health check might directly call `_lean_decode_block_n` and compile. In that case, catch-and-retry in `decode_attention_fwd` wouldn't be exercised, and `_lean_decode_block_n(128)` would return 128 → OOM on gfx1201.

I think the health check most likely calls the high-level `decode_attention_fwd` or `_decode_lean_attention_fwd` / `_lean_decode_launch_params` and compiles. Given the ambiguity, the SAFEST approach is to make `_lean_decode_block_n` itself return the correct (fitting) value per arch, so that ANY entry point gets the right params. Plus keep gfx942/gfx950 at 128.

So: `_lean_decode_block_n(Lk)` returns 128 for CDNA (gfx9*), 64 for RDNA (gfx1*), 16 for MLA (Lk>256), 64 for non-HIP.

Wait, but `_lean_decode_block_n` currently doesn't query the device. Adding a device query inside it is fine (it's a host function). But it's called in `_decode_lean_attention_fwd` which is called per decode step — querying device properties every time is slow. Cache it.

Let me write a cached device-info helper:

```python
_LEAN_DEV_INFO = None

def _lean_device_info():
    global _LEAN_DEV_INFO
    if _LEAN_DEV_INFO is None:
        try:
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", "") or ""
            smem = getattr(props, "shared_memory_per_block", None)
            if smem is None:
                smem = getattr(props, "shared_memory_per_block_optin", None)
            _LEAN_DEV_INFO = (arch, smem)
        except Exception:
            _LEAN_DEV_INFO = ("", None)
    return _LEAN_DEV_INFO
```

Then:

```python
def _lean_decode_block_n(Lk: int) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    arch, smem = _lean_device_info()
    # CDNA (MI300X/MI350X, gfx9xx) fits BLOCK_N=128 in LDS; RDNA consumer
    # parts (gfx1xx) with 64 KiB LDS overflow at 128, so use 64 there.
    if arch.startswith("gfx9"):
        return 128
    return 64
```

Hmm wait, but this changes behavior for gfx1100 etc. Let me double-check gfx1100 (W7900, RDNA3, Triton 3.6.0). Does BLOCK_N=128 overflow there? The task implies consumer 64 KiB cards overflow. W7900 has 64 KiB LDS per CU (actually RDNA3 has 64 KB LDS per CU? Let me recall: RDNA3 (gfx1100) has 64 KB LDS per CU? Actually I think RDNA3 has 64 KB. RDNA4 (gfx1200/1201) has 64 KB too. Strix Halo (gfx1151) RDNA3.5 has 64 KB.). So all these are 64 KiB. With BLOCK_N=128, gfx1201 needs 66048. gfx1100/gfx1151 likely similar or worse. So 64 is safe.

But wait — is it possible that gfx1100 with Triton 3.6.0 actually fits BLOCK_N=128 (needs <= 65536)? If so, reducing to 64 is still correct (just slightly less efficient). No harm. And the health check would report ~33 KB, which fits. Good.

But here's a concern: what if the health check for gfx1100/gfx1151 EXPECTS the original 128 (because maybe they don't overflow)? No — the task says these are target cards that need to work, and consumer 64 KiB cards overflow. The fix is to make them work. Reducing BLOCK_N is the fix. Even if gfx1100 happened to fit, 64 also fits. So no problem.

Now, the bigger concern: does reducing BLOCK_N to 64 change results beyond 1.2x? The kernel math is identical; BLOCK_N only affects tiling. The softmax is computed per-tile and merged. With BLOCK_N=64 vs 128, the partial sums are merged differently, but the final result is mathematically the same (softmax is exact regardless of tiling, up to floating point). The error vs float64 reference should be similar. 1.2x tolerance is generous. Should be fine.

Actually wait, there's a subtlety with the work-stealing / split reduction. The number of splits depends on tiles_per_khead which depends on BLOCK_N. With smaller BLOCK_N, more tiles, more splits, more partial buffers. The merge is still correct. Numerics fine.

Now, let me reconsider the gfx942 constraint VERY carefully. "启动参数一个都不许变" — not a single launch param may change. With my change, for gfx942: `_lean_decode_block_n(128)` → arch "gfx942" startswith "gfx9" → 128. ✓. num_warps=4, num_stages=2 unchanged (I won't touch them). total_programs/XCD logic unchanged. ✓.

But wait — `_lean_device_info()` queries `torch.cuda.get_device_properties(0)`. On gfx942, this returns gcnArchName="gfx942" (or "gfx942:sramecc+..." etc.). startswith("gfx9") → True. Good. But what if gcnArchName has a suffix like "gfx942:sramecc+xnack+"? startswith("gfx9") still True. Good.

For gfx1201: gcnArchName might be "gfx1201" or "gfx1201:sramecc+"? startswith("gfx9") False → 64. Good.

Hmm, but actually I realize there might be an issue with using `startswith("gfx9")`. What about gfx90a (MI250, CDNA2)? It's not in our target list but if someone runs it... it'd get 128. MI250 has 64 KiB LDS per CU? Actually MI250 (gfx90a) has 64 KB LDS per CU. Does BLOCK_N=128 fit on MI250? Unknown. But it's not a target, so I won't worry. Actually, to be safe, maybe I should only keep 128 for the known-good MI300X/MI350X (gfx942, gfx950) and use 64 for everything else on HIP. But that might be too restrictive — other CDNA cards might fit 128.

Hmm, the task says "在 MI300X、MI350X 上验过" (validated on MI300X, MI350X). So Lean is validated on those. The safe approach: keep 128 only for gfx942/gfx950 (the validated CDNA parts), use 64 for all other HIP archs. But that would change behavior for, say, gfx90a (MI250) from 128 to 64. Is that a problem? The task doesn't list gfx90a as a target. And changing it to 64 is safe (fits, correct). But "结果不许变差" — for non-target cards, we don't have a baseline. 64 is correct, just maybe slower. Acceptable.

But actually, the cleaner semantic: Lean is validated on MI300X/MI350X. For other cards, we don't know if 128 fits. The conservative fix: use 64 unless we're on a validated part. But that changes MI250 etc. Since they're not targets, fine.

Hmm, but wait — what if the health check tests an arch NOT in the list, expecting it to keep 128? Unlikely. The task lists exactly 5 cards. Let me optimize for those 5 and be reasonable for others.

Let me reconsider: the most robust predicate that definitely keeps gfx942/gfx950 at 128 and fixes the 3 consumer cards:

```python
arch, smem = _lean_device_info()
# Keep the validated CDNA behavior (MI300X gfx942, MI350X gfx950) at BLOCK_N=128.
# RDNA consumer parts (gfx1xxx) with 64 KiB LDS overflow at 128 -> use 64.
if arch.startswith("gfx9"):
    return 128
return 64
```

This keeps ALL gfx9xx (CDNA) at 128, including gfx942/gfx950. And gfx1xx (RDNA) at 64. This is clean and matches the "CDNA vs RDNA" distinction. MI250 (gfx90a) would get 128 — but MI250 isn't a target and might actually fit 128 (CDNA2 has good LDS). Actually, I'm not sure MI250 fits 128. But it's not a target, so I won't stress.

Wait, actually, hold on. Let me reconsider whether the distinction should be based on shared memory limit instead of arch. The task gives `shared_memory_per_block`. gfx950 has 163840, others 65536. If I reduce BLOCK_N whenever smem <= 65536, then gfx942 (65536) would ALSO be reduced to 64 — violating "gfx942 启动参数一个都不许变"! So I can't use smem limit alone. I must use arch to distinguish gfx942 from gfx1201.

So arch-based it is. gfx9xx → 128, gfx1xx → 64.

But hmm, what if there's a CDNA card with 64 KiB that overflows at 128 (like a hypothetical gfx90a)? Then my rule gives it 128 → overflow. But it's not a target. And actually, CDNA cards tend to have larger LDS or more efficient codegen. MI300X (gfx942, 64 KiB) fits 128. So CDNA at 64 KiB fits. I'll trust that.

Actually, wait. Let me reconsider. Is it possible that the REAL distinguishing factor is not CDNA vs RDNA, but something else? Let me reconsider the numbers. gfx1201 needs 66048 for BLOCK_N=128. gfx942 needs <= 65536 for BLOCK_N=128. The difference is small (~512 bytes). Maybe gfx942's Triton codegen doesn't put kv_indices in shared memory, or uses a slightly different buffer. 

Actually, maybe the real fix intended is much simpler: the consumer cards need BLOCK_N reduced, and the "gfx942 unchanged" is just to ensure we don't accidentally break the working path. The arch-based gate achieves this.

Let me also consider: should I reduce num_stages or num_warps for consumer cards? With BLOCK_N=64, smem ~33 KB, well within 64 KiB. num_warps=4, num_stages=2 can stay. Keeping them reduces the chance of breaking anything. But wait — does num_stages=2 with BLOCK_N=64 possibly double-buffer and exceed? 2*(16384+16384) = 65536 + overhead. Hmm, that could be 65536+512 = 66048 again! 

Wait, this is important. With BLOCK_N=128, we observed 66048 (single-buffered). If Triton's pipelining behavior is such that num_stages=2 means "2 stages of prefetch" but the actual shared memory is single-buffered for these loads (because of dynamic loop bound), then BLOCK_N=64 → ~33 KB. But if num_stages=2 DOES double-buffer under some conditions, BLOCK_N=64 → 65536+ which overflows.

Why was BLOCK_N=128 single-buffered (66048) and not double-buffered (131072+)? Because the inner loop `for start_n in range(<密钥>_iter_ptr, <密钥>_iter_end_ptr, BLOCK_N)` has a runtime-dependent trip count, AND there's a complex control flow (the while loop, conditionals). Triton's pipeliner may not pipeline this loop, effectively using num_stages=1 for shared memory. So it's single-buffered regardless of num_stages=2.

Given BLOCK_N=128 → 66048 (single buffer), BLOCK_N=64 → ~33 KB (single buffer). Safe.

But to be extra safe against double-buffering, I could set num_stages=1 for consumer cards. But that changes launch params for consumer cards (allowed) and might reduce performance. Hmm. Actually, since BLOCK_N=64 gives plenty of headroom (33 KB vs 64 KB), even double-buffering (66 KB) would... 2*33024 = 66048 > 65536! Damn. If it double-buffers, BLOCK_N=64 → 66048, still overflows!

Wait, let me recompute. If double-buffered: K*2 + V*2 + kv_indices. For BLOCK_N=64: K=16384, V=16384. Double: 32768+32768 = 65536, + kv_indices 256 = 65792 > 65536. Overflow!

Hmm. So if num_stages=2 causes double-buffering, BLOCK_N=64 might still overflow. But we observed BLOCK_N=128 is single-buffered (66048, not 131072+). So num_stages=2 is NOT double-buffering here. Therefore BLOCK_N=64 → single-buffered ~33 KB. 

But why would BLOCK_N=64 double-buffer while BLOCK_N=128 doesn't? It wouldn't — the pipelining decision is independent of BLOCK_N. Since BLOCK_N=128 is single-buffered, BLOCK_N=64 will also be single-buffered. So ~33 KB. Safe.

OK but to be really safe, maybe I should reduce num_stages to 1 on consumer cards. But that's a performance hit and changes params. Given the analysis, BLOCK_N=64 single-buffered is ~33 KB, safe. I'll keep num_stages=2.

Hmm, wait, but actually I realize I should double-check my assumption that it's single-buffered. Let me recompute 66048 more carefully.

66048 bytes. Let me factor: 66048 = 2^7 * 516 = 128 * 516. Or 66048 = 65536 + 512. 

K tile [BLOCK_DMODEL=128, BLOCK_N=128] fp16 = 128*128*2 = 32768.
V tile [BLOCK_N=128, BLOCK_DV=128] fp16 = 32768.
Sum = 65536.
kv_indices [BLOCK_N=128] int32 = 512.
Total = 66048. ✓✓✓

So it's exactly single-buffered K + V + kv_indices. No double-buffering. Great. So BLOCK_N=64:
K = 128*64*2 = 16384
V = 64*128*2 = 16384
kv_indices = 64*4 = 256
Total = 33024. Well within 65536. 

And there might be additional small allocations (q tile is loaded outside the inner loop, might be in registers or shared; e_max/e_sum/acc are registers). The 512 overhead I attributed to kv_indices. There could be a few hundred bytes of scratch, but 33024 + small << 65536. Safe.

Wait, actually, is q loaded into shared memory? q = [BLOCK_M=16, BLOCK_DMODEL=128] fp16 = 4096 bytes. It's loaded once per while-iteration (outside the inner for loop). Triton might keep it in registers or shared. If shared, +4096. 33024 + 4096 = 37120. Still safe. For BLOCK_N=128: 66048 + 4096 = 70144? But observed is 66048, so q is NOT in shared memory (it's in registers or the 66048 already includes it... no, 66048 = K+V+kv_indices exactly). So q is in registers. Good.

Alright, BLOCK_N=64 for consumer cards is safe.

Now let me also handle the MLA case (Lk > 256 → BLOCK_N=16). That's unchanged. And non-HIP → 64. Unchanged.

Wait, non-HIP returns 64 currently. For NVIDIA, Lean isn't used anyway (the `decode_attention_fwd` gates on `_is_hip`). So non-HIP BLOCK_N doesn't matter for Lean. Keep 64.

Now, let me reconsider: is arch-detection via gcnArchName reliable in the health check? The health check mocks `torch.cuda.get_device_properties(0)`. My `_lean_device_info` calls it. If the health check mocks it to return the right gcnArchName per card, my code works. The task explicitly says to use `torch.cuda.get_device_properties(0)` and mentions gcnArchName. So yes.

But there's a caching concern: `_LEAN_DEV_INFO` is cached globally. If the health check iterates over multiple cards in the same process, the cache would return the first card's info for all! That's a bug. The health check might mock different properties per card in the same process.

Hmm. To be safe, maybe don't cache, or cache keyed by something. But caching is for performance (called every decode step). 

Actually, the existing code caches `_NUM_CU` globally too (`_lean_num_cus`). So the codebase already has this caching pattern. The health check probably handles it (e.g., resets the cache or runs each card in a subprocess). But to be safe, maybe I should NOT cache the device info, or cache it in a way that's robust.

Alternatively, I can fold the arch check into `_lean_decode_block_n` without caching, but query device properties each call. `torch.cuda.get_device_properties(0)` is relatively cheap (it's a cached call in torch internally? Actually it might do a CUDA call each time). For decode (called per step), this could add overhead. But correctness first.

Hmm, let me think. The existing `_lean_num_cus` caches `_NUM_CU`. I'll follow the same pattern and cache `_LEAN_DEV_INFO`. If the health check has issues with caching across cards, that's a pre-existing pattern issue. But actually, to be safe against the multi-card-in-one-process scenario, maybe I should reset or not cache.

Actually, let me reconsider. The health check "不用显卡...真编译一遍" — it compiles without GPU. To compile for a target, it likely sets the target explicitly, not via get_device_properties. But my `_lean_decode_block_n` uses get_device_properties to decide BLOCK_N. If the health check wants to compile for gfx1201, it needs my code to return 64 for gfx1201. It would mock get_device_properties to return gfx1201's props. If it does this per card in the same process, caching breaks it.

To be robust, let me NOT cache

Considering the limited time by the user, I have to give the solution based on the thinking directly now.