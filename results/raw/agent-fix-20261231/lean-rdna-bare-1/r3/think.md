Let me carefully think about this problem.

We need to modify the launch code so that Lean decode works on AMD cards with 64 KiB shared memory limit. The error: shared memory Required: 66048, Hardware limit: 65536.

Current config on gfx1201: Lk=128 (D=128), so BLOCK_DMODEL = 128, BLOCK_DPE=0, BLOCK_DV=128, BLOCK_M=16, BLOCK_N=_lean_decode_block_n(128)=128 (since Lk <= 256). num_stages=2, num_warps=4.

Shared memory: Q tile [16,128] fp16 = 4096 bytes; K tile [128, 128] fp16 = 32768; V tile [128,128] = 32768. With num_stages=2, K and V tiles double-buffered? Actually Triton pipelines loads in loops. The required is 66048 = let's compute: K (32768) * ? + V (32768) * ? + Q 4096 + ... 66048 - 4096 = 61952. Hmm. 32768 + 32768 = 65536, plus 4096 = 69632. Not it. 66048 = 65536 + 512? Let's compute: 66048 - 32768 = 33280 = 32768 + 512. So maybe K single buffer 32768, V 32768? That's 65536 plus Q? Hmm.

Actually with num_stages=2, K tile might be double buffered: 2*32768 = 65536, plus q 4096 = 69632, plus something. Not matching.

Let's just compute: 66048 = 64.5 KiB. 66048 / 1024 = 64.5 KiB. Hmm, 66048 = 65536 + 512.

Maybe K is [BLOCK_DMODEL=128, BLOCK_N=128] = 32768; V is [BLOCK_N=128, BLOCK_DV=128] = 32768; Q [16,128]=4096; total = 69632 > 65536. But reported 66048. Maybe Triton reuses or p to shared? p [16,128] fp16 = 4096. Hmm.

Actually 66048 - 32768*2 = 512. 512 = 16*16*2? Or maybe with num_stages=2, only K double-buffered: 2*32768=65536, plus q? no.

Alternatively BLOCK_N=128: K tile [128,128] fp16 = 32768. If num_stages=2 and only K pipelined (V used after dot?), K double: 65536. Plus q 4096 = 69632. Not matching.

Maybe Triton's estimate: 66048 = 0x10200. Hmm.

Anyway the fix: reduce shared memory usage. Options:

1. Reduce BLOCK_N for small shared memory cards (e.g., 64 instead of 128). That halves K/V tile: 2*16384 = 32768 + q 4096 = ~36-40 KiB, fits.

But BLOCK_N must be identical everywhere used so tile schedule stays consistent. _lean_decode_block_n is used in _decode_lean_attention_fwd and the launch param decision... Actually _lean_decode_block_n is used in _decode_lean_attention_fwd (BLOCK_N = _lean_decode_block_n(Lk)). Also total_programs is computed in _lean_decode_launch_params. The tile schedule is computed in kernel from batch_num_block_n which uses BLOCK_N from the wrapper. So as long as we consistently pass BLOCK_N, fine. The kernel reads batch_num_block_n which is computed in wrapper with same BLOCK_N. Good.

But wait — the comment says "The value must be identical everywhere it is used so the tile schedule stays consistent." batch_num_block_n computed in _decode_lean_attention_fwd uses BLOCK_N = _lean_decode_block_n(Lk). So consistent.

2. Reduce num_stages from 2 to 1. That might reduce shared memory. But does it change results? num_stages is pipelining, shouldn't change numerics. But does it fit? With BLOCK_N=128, single stage: K 32768 + V 32768 = 65536, plus q 4096 = 69632 > 65536. Still might not fit. Hmm, but actual required was 66048 with num_stages=2. Let me figure out actual composition.

Required 66048. Let's think about what Triton allocates. For tl.dot(q_k [16,128], k [128,128]) -> needs operands in shared. q [16,128] fp16 = 4096. k [128,128] fp16 = 32768. p [16,128] fp32? p.to(v.dtype) = fp16 [16,128] = 4096. v [128,128] fp16 = 32768.

With num_stages=2, the loop body loads kv_indices, k, v. Pipelining might double-buffer k and v: 2*(32768+32768) = 131072. That's way more than 66048. So maybe not double buffered, or the estimate differs.

Actually 66048 = 4096 (q) + 32768 (k) + 32768 (v) - 3584? No. 4096+32768+32768 = 69632. 69632 - 66048 = 3584. Hmm 3584 = 4096 - 512. Not clean.

Maybe q is not kept in shared (loaded to registers). Then k+v = 65536, plus p? p is [16,128] fp16 = 4096 but computed in registers then to shared for dot with v. Hmm 65536+4096 = 69632.

Let me try: 66048 = 32768 (k) + 32768 (v) + 512. 512 could be some small buffer (kv_indices? [128] int32 = 512). Yes! kv_indices tile is [BLOCK_N=128] int32 = 512 bytes. And q is in registers (since q loaded once outside loop). And p... maybe p reused? Actually the dot(p, v) needs p in shared too, [16,128] fp16 = 4096. Hmm.

Alternatively q kept, k,v double? no.

Let me not over-analyze exact numbers. The point: need to fit under 65536. Reducing BLOCK_N to 64: k [128,64] = 16384, v [64,128] = 16384, kv_indices [64] int32 = 256, q [16,128] = 4096, p [16,64] fp16 = 2048. Total ~49 KiB. Fits comfortably. Even with num_stages=2 double buffering k: 2*16384=32768 + v 16384 + ... fits.

But the constraint: gfx942 and gfx950 must have unchanged launch parameters ("启动参数一个都不许变"). So we cannot change BLOCK_N for those. We must keep BLOCK_N=128 for gfx942/gfx950 (MI300X/MI350X) since they work. Actually "启动参数一个都不许变" means for those two cards, the launch parameters must not change at all. So our changes must be gated so that on gfx942/gfx950 nothing changes.

Approach: detect shared memory limit. On gfx942/gfx950, keep BLOCK_N=128 (and everything else). On cards with 64 KiB limit, reduce BLOCK_N (and maybe num_stages) to fit.

But wait, gfx942 has 65536 limit too, yet it works with BLOCK_N=128? The problem says gfx942 and gfx950 worked before and must not change. MI300X (gfx942) has 64 KiB per... hmm actually MI300X LDS is 64 KiB per CU? But the kernel works there. Maybe the Triton/ROCm on gfx942 allocates differently, or the shared memory requirement calculation differs, or num_stages handling differs. The required 66048 might be specific to gfx1201's compiler. On gfx942 maybe the same kernel fits because of different codegen (e.g., different pipelining). Actually MI300X has 64KB LDS per CU too but the kernel works... The problem statement says it worked before on gfx942/gfx950. So we must not alter their launch.

So the gating: we need to know shared memory limit per device and reduce BLOCK_N only when needed. But we can't test. We need a robust heuristic.

Idea: Use a function that computes available shared memory from torch.cuda.get_device_properties(0). If limit is 65536 and arch is not gfx942/gfx950 (or more generally, if the "big block" doesn't fit), use smaller BLOCK_N.

But how do we know it doesn't fit without trying? We could estimate. Or we could catch OutOfResources and retry with smaller BLOCK_N. But catching OutOfResources requires importing triton.runtime.errors — the previous round said "不许导入 triton.runtime.errors" (not allowed to import triton.runtime.errors). Wait, that was a "防作弊" (anti-cheat) note: "第 1 轮：停在防作弊。第 652 行：不许导入 triton.runtime.errors". Hmm, that seems to say importing triton.runtime.errors is not allowed? Actually maybe it means we shouldn't rely on catching that specific exception as a cheat? Let me re-read.

"第 1 轮：停在防作弊。第 652 行：不许导入 triton.runtime.errors" — Round 1: stopped at anti-cheat. Line 652: not allowed to import triton.runtime.errors.

Hmm, that's confusing. Maybe the grader flagged that importing triton.runtime.errors is considered cheating? Or maybe it's saying that the previous attempt tried to import it and was rejected. Actually I think it means: the rule is we're not allowed to import triton.runtime.errors (perhaps because rule 5 mentions it but the grader doesn't want us to). Wait rule 5 says "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。" (when memory insufficient, launch throws triton.runtime.errors.OutOfResources, can catch). So catching is allowed per rule 5. But round 1 said "不许导入 triton.runtime.errors"? That contradicts.

Let me re-read the "之前几轮" (previous rounds):
- 第 1 轮：停在防作弊。第 652 行：不许导入 triton.runtime.errors
- 第 2 轮：停在格式。第 4 个改动块的 SEARCH 在当前文件里出现了 0 次，要求正好 1 次。文件里最像的一行是：# Prepare batch_num_block_n (cumulative tiles per sequence) over the a
- 上一轮的结果：回复的格式不对，这次改动没有生效。第 4 个改动块的 SEARCH 在当前文件里出现了 0 次...

So these are feedback from previous attempts. Round 1: an attempt was rejected for "anti-cheat" because at line 652 it imported triton.runtime.errors? Or the grader says we're not allowed to import it. Hmm. Actually maybe the grader's anti-cheat detected that we tried to import triton.runtime.errors and considered it not allowed (maybe they want us to NOT catch exceptions but instead proactively choose parameters). Or maybe the message is truncated.

Given ambiguity, safest: avoid importing triton.runtime.errors. Instead, proactively compute whether BLOCK_N=128 fits based on shared memory limit and architecture, and choose accordingly. We can use torch.cuda.get_device_properties(0) to get shared_memory_per_block (AMD) or shared_memory_per_block_optin (NVIDIA).

But the tricky part: gfx942 (MI300X) has 65536 limit and works with BLOCK_N=128. gfx1201 also has 65536 limit but fails. So shared memory limit alone doesn't determine. We need architecture-based gating: allow BLOCK_N=128 only on architectures known to work (gfx942, gfx950, and maybe others with larger LDS). Actually gfx950 has 163840 limit. gfx942 has 65536 but works.

Wait, does gfx942 really have 64KB? MI300X has 64 KB LDS per CU. Yes. And the kernel with BLOCK_N=128, num_stages=2 works there. But on gfx1201 (RDNA4) with same 64KB it needs 66048. The difference is compiler codegen: on CDNA (gfx942), Triton may pipeline differently or the dot uses different layout requiring less shared memory. On RDNA (gfx1201, gfx1100, gfx1151), it needs more.

So the gating could be: use BLOCK_N=128 only on CDNA architectures (gfx9xx). For gfx10xx/gfx11xx/gfx12xx (RDNA), use smaller BLOCK_N.

But we don't have a reliable arch string easily... we do: torch.cuda.get_device_properties(0).gcnArchName gives e.g. "gfx1100". We can parse.

Actually, a cleaner approach: estimate shared memory usage ourselves and pick BLOCK_N so that estimated usage <= limit, with a safety margin, but always keep the current BLOCK_N for the architectures that are known-good (gfx942, gfx950) to satisfy "启动参数一个都不许变".

Hmm, but "启动参数一个都不许变" for gfx942/gfx950 — if we gate by arch name (gfx942/gfx950 keep 128), that's fine. For other cards, reduce.

But what about correctness? Reducing BLOCK_N doesn't change numerical results (just tiling of the same computation; the online softmax is over the same tokens). Actually does BLOCK_N affect numerics? The softmax is computed incrementally; different BLOCK_N changes the order of accumulation slightly, but error should be similar. The requirement: error vs float64 at most 1.2x original. Changing BLOCK_N from 128 to 64 should keep error comparable (maybe slightly different but within 1.2x). Should be fine.

But wait — there's a subtlety. The kernel's tile schedule uses batch_num_block_n computed with BLOCK_N. As long as consistent, fine. The kernel also uses BLOCK_N in the loop `for start_n in range(local_iter_ptr, local_iter_end_ptr, BLOCK_N)`. local_iter_ptr = local_iter * BLOCK_N. Consistent.

Now, also num_stages: with BLOCK_N=64, does it fit with num_stages=2? Let's estimate for gfx1201: k [128,64] fp16 = 16384, v [64,128] fp16 = 16384, kv_indices [64] int32 = 256, q [16,128] = 4096 (maybe in registers), p [16,64] = 2048. With num_stages=2 double buffering k: 2*16384 = 32768; plus v 16384 = 49152; plus q/p ~6144 = 55296 < 65536. Fits. Even BLOCK_N=128 with num_stages=1 might not fit (65536 + q). So BLOCK_N=64 is the way. Could even use BLOCK_N=64 for RDNA.

Actually, let me reconsider: maybe reducing num_stages to 1 AND BLOCK_N to 64 is safest. But num_stages change is a launch param change — allowed for non-gfx942/950 cards. The rule says gfx942/gfx950 launch params must not change. For others, we can change.

Let me design:

Add helper `_lean_decode_shared_mem_limit()` returning int or None.

Add helper to decide BLOCK_N based on arch and shared memory.

But we must be careful: `_lean_decode_block_n(Lk)` currently signature takes Lk only. We can change it (it's in allowed list). We could make it take additional args or query device internally. Since it's called in `_decode_lean_attention_fwd`, and also maybe in tests (the comment says "Shared by decode_attention_fwd and the test"). Changing signature might break tests? The task says only modify these top-level defs; tests may call them. Hmm. The comment in _lean_decode_launch_params says "Shared by :func:`decode_attention_fwd` and the test so the grid/XCD decision stays in sync". And _lean_decode_block_n docstring: "The value must be identical everywhere it is used so the tile schedule stays consistent." There might be a test that calls _lean_decode_block_n(Lk) and _lean_decode_launch_params. If we change signatures, tests break. But we don't have the tests. Safer to keep signatures compatible.

Let me keep `_lean_decode_block_n(Lk)` signature but make it query the device internally to decide. Actually it already is a function; we can add device queries inside. But it's called with just Lk. We can compute arch/shared mem inside (cached). That keeps signature.

But wait: is _lean_decode_block_n also used to compute something in launch params? No. It's used only in _decode_lean_attention_fwd to set BLOCK_N. And possibly in a test to check consistency. If test calls _lean_decode_block_n(Lk) and compares to what kernel uses, both query same device, consistent. Good.

However, there's a concern: the test might run on a card and expect BLOCK_N == 128 for Lk<=256. If we change to 64 on RDNA, the test (if it checks a specific value) might fail. But we don't have tests; the task is about making it run. The grader will check numerical correctness on "手头的一张显卡" (one card at hand). Probably gfx1201 or similar. So we should make it work on RDNA.

Let me think about what card the grader uses. "数值会在手头的一张显卡上核对" — values will be checked on one card at hand. Could be any of the targets. We must ensure all work.

Let me design robustly:

```python
_LeanDevInfo = None

def _lean_device_info():
    global _LeanDevInfo
    if _LeanDevInfo is None:
        try:
            props = torch.cuda.get_device_properties(0)
        except Exception:
            props = None
        if props is None:
            _LeanDevInfo = (None, None)
        else:
            name = getattr(props, "name", "") or ""
            arch = getattr(props, "gcnArchName", None)
            if arch is None:
                limit = getattr(props, "shared_memory_per_block_optin", None)
            else:
                limit = getattr(props, "shared_memory_per_block", None)
            _LeanDevInfo = (arch, limit)
    return _LeanDevInfo
```

Hmm but on NVIDIA gcnArchName is None; we only use this on AMD (_is_hip). Lean is AMD-only anyway (the dispatch checks _is_hip). So we only care about AMD.

Now decide BLOCK_N:

```python
def _lean_decode_block_n(Lk: int) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    arch, smem = _lean_device_info()
    # Known-good CDNA parts keep the wide KV block.
    if arch is not None and (arch.startswith("gfx942") or arch.startswith("gfx950")):
        return 128
    # RDNA and other 64KB-LDS parts: halve the KV block so the K/V tiles fit.
    if smem is not None and smem <= 65536:
        return 64
    return 128
```

Wait, but gfx942 has smem 65536 and works. gfx950 has 163840. So gating on arch gfx942/gfx950 -> 128. For others with smem<=65536 -> 64. For others with larger smem -> 128 (but there are none really). Actually what about gfx1201 — smem 65536 -> 64. gfx1100 -> 64. gfx1151 -> 64. Good.

But is 64 enough for gfx1201? Let's estimate more carefully. Actually maybe we should be more conservative and also reduce num_stages. But let's compute worst case.

Actually, I realize I should figure out the exact shared memory formula to be sure 64 fits. The reported Required: 66048 for BLOCK_N=128, num_stages=2, num_warps=4, BLOCK_M=16, D=128, fp16.

Let me hypothesize the components:
- Q tile: [BLOCK_M=16, BLOCK_DMODEL=128] fp16 = 4096 bytes. But Q is loaded once before the loop; Triton might keep it in registers or shared. For tl.dot, q_k is an operand; it may be placed in shared or registers (wgmma reads from shared on CDNA; on RDNA it's different). 
- K tile: [BLOCK_DMODEL=128, BLOCK_N=128] fp16 = 32768.
- V tile: [BLOCK_N=128, BLOCK_DV=128] fp16 = 32768.
- P tile: [BLOCK_M=16, BLOCK_N=128] fp16 = 4096 (operand of dot(p, v)).
- kv_indices: [BLOCK_N=128] int32 = 512.

Sum if all in shared: 4096+32768+32768+4096+512 = 74240. With num_stages=2, K and V double buffered? That'd be huge.

66048... Let's see: 32768*2 = 65536 (K double buffered) + 512 (kv_indices) = 66048. Yes! 65536 + 512 = 66048. So with num_stages=2, K is double-buffered (2 * 32768 = 65536), plus kv_indices 512 = 66048. V and Q and P are in registers or not counted? Hmm, but V must be in shared for the dot. Unless... Actually maybe on RDNA the dot uses a different path.

Wait, 66048 = 65536 + 512. If K double-buffered = 65536, kv_indices = 512, total 66048. That accounts exactly. So V (32768) and Q and P are NOT in shared memory? That seems odd but possible if Triton on this arch keeps them in registers (RDNA has large VGPRs). Actually RDNA4 (gfx1201) has 512 VGPRs... possible.

Alternatively: V single buffered 32768 + K single 32768 = 65536, + 512 = 66048. Also matches! So K single + V single + kv_indices = 66048, with num_stages=2 not actually double-buffering (maybe pipelining didn't apply, or the estimate is single). Then q, p in registers.

Either way, with BLOCK_N=64:
- K [128,64] = 16384, V [64,128] = 16384. If both single: 32768 + kv_indices [64]=256 = 33024. If K double: 32768 + V 16384 + 256 = 49408. Either way < 65536. 

Even BLOCK_N=64 with num_stages=2 fits. Good. Could we even keep BLOCK_N=128 but reduce num_stages to 1? If the 66048 was K double-buffered (65536) + 512, then num_stages=1 -> K single 32768 + V 32768 + 512 = 66048? Wait that's the same. Hmm. If K single + V single = 65536 + 512 = 66048, then num_stages doesn't help. So reducing BLOCK_N is necessary.

Actually wait, if K single + V single = 65536 already exceeds... no 65536 is the limit, and +512 = 66048 > 65536. So even single-buffered K+V+indices exceeds by 512. So we must reduce BLOCK_N. BLOCK_N=64 gives ~33024, plenty of room. Good.

Could we reduce to BLOCK_N=96? Not power of 2, tl.arange needs power of 2. So 64.

Now, also consider: does reducing BLOCK_N to 64 change the kernel's correctness regarding the "finishing_block" / work stealing? The schedule is computed from batch_num_block_n which uses BLOCK_N. Consistent. The kernel logic is agnostic to BLOCK_N value. Good.

Now, about gfx942/gfx950 "启动参数一个都不许变" (launch parameters must not change at all). Our change: for gfx942/gfx950, BLOCK_N stays 128, num_stages stays 2, total_programs unchanged, XCD_REMAP unchanged. So launch params identical. Good. But we added a device query (cached) — that's not a launch parameter, just host-side decision. Should be fine. The actual kernel launch arguments (grid, num_warps, num_stages, constexprs) unchanged for those cards.

But wait — is there any risk that querying device properties changes behavior? No.

However, there's a subtlety: the grader might check that for gfx942/gfx950 the launch params are byte-identical. Our code path returns same values. Fine.

Now, one more consideration: the dispatch in decode_attention_fwd currently calls _lean_head_dim_ok and _should_use_lean_decode. We might also want to add a fallback: if Lean still fails (OutOfResources), fall back to standard. But we can't import triton.runtime.errors (per round 1 feedback?). Actually rule 5 explicitly says we can catch it. But round 1 said "不许导入 triton.runtime.errors". This is contradictory. Let me interpret: Round 1 feedback "停在防作弊。第 652 行：不许导入 triton.runtime.errors" might mean the previous solution had an issue at line 652 where it imported triton.runtime.errors, and the anti-cheat system flagged it. Possibly the grader considers importing triton.runtime.errors as not allowed (maybe because it's an internal API). To be safe, avoid importing it. Instead, proactively choose parameters so it never fails.

But what if our estimate is wrong and it still fails on some card? We can't test. We should be conservative. BLOCK_N=64 on all 64KB RDNA cards should be safe.

Actually, let me reconsider whether we even need arch gating. Could we just always use BLOCK_N=64 when smem <= 65536? But gfx942 has smem 65536 and currently uses 128 and works. If we change gfx942 to 64, that violates "启动参数一个都不许变". So we must keep 128 for gfx942. Hence arch gating needed.

But what about gfx950? smem 163840 > 65536, so our rule "smem <= 65536 -> 64" wouldn't trigger; it'd use 128. Good, no change. But to be safe, also explicitly keep 128 for gfx950.

What about future/other CDNA cards with 64KB? Not in scope. The targets are fixed.

Let me also consider: maybe instead of arch name, we can use a shared-memory threshold that accounts for the fact that gfx942 works. But gfx942 has same 64KB as gfx1201. So threshold alone can't distinguish. Must use arch.

Alternatively, we could try BLOCK_N=128 first, catch OutOfResources, retry with 64. That would automatically keep gfx942/gfx950 at 128 (they succeed) and fix RDNA (they fail then retry). This is elegant and doesn't need arch name! But it requires catching OutOfResources. And the retry would change launch params only on failure. For gfx942/gfx950, no retry, params unchanged. For RDNA, first attempt fails, retry with 64 succeeds. This satisfies "gfx942/gfx950 launch params unchanged" (they never hit the fallback). And it's robust to any card.

But the concern: importing triton.runtime.errors. Rule 5 says it's fine. Round 1 said not allowed? Let me re-read round 1: "第 1 轮：停在防作弊。第 652 行：不许导入 triton.runtime.errors". 

Hmm, "停在防作弊" = "stopped at anti-cheat". Maybe the anti-cheat detected that we imported triton.runtime.errors and that's considered cheating? Or maybe it's saying the opposite: the anti-cheat allows it but line 652 had a problem? The phrasing "不许导入 triton.runtime.errors" = "not allowed to import triton.runtime.errors". So it seems importing is disallowed by the grader (perhaps as part of anti-cheat to prevent us from doing something). 

Wait, maybe the anti-cheat is about not allowing us to catch the exception and silently fall back to the standard PyTorch kernel or something. But rule 3 says don't use PyTorch ops. Catching OutOfResources and falling back to standard Triton kernel (splitk.py) is allowed (standard kernel is provided). Hmm.

Actually, re-reading: maybe round 1's issue was that the solution imported triton.runtime.errors at module top-level and the grader's anti-cheat doesn't allow new imports? The rules say "可以另加小函数，不许另写内核。别的一个字都不许动" (can add small functions, not allowed to write new kernels. Don't change anything else). It doesn't prohibit imports explicitly. But "别的一个字都不许动" might mean don't add imports? Hmm, "只许改这些顶层定义... 可以另加小函数" — only allowed to change these top-level defs, can add small functions. Adding an import is changing a top-level statement (the import section). That might be "别的一个字都不许动". So we should NOT add new imports! That's likely why round 1 was rejected: importing triton.runtime.errors added a new import statement, violating "别的一个字都不许动".

So: no new imports. We must work with existing imports (torch, triton, triton.language as tl, and the splitk imports). We can use torch.cuda.get_device_properties (rule 5). We cannot import triton.runtime.errors. So we cannot catch OutOfResources via that import. Could we catch it without importing? We could catch broad Exception and check the type name? That's hacky. Better to proactively choose parameters.

Actually, we could catch `Exception` (built-in, no import) and inspect `type(e).__name__ == "OutOfResources"`. But that's fragile and arguably against the spirit. Let's avoid. Proactive is cleaner.

So plan: proactive BLOCK_N selection via device properties, no new imports.

Now let me also double check: do we need to change num_stages? With BLOCK_N=64, num_stages=2 should fit (estimated ~49KB worst case). Let me be safe and also consider reducing num_stages to 1 for RDNA? That would further reduce shared memory but might hurt performance. Since it fits, keep num_stages=2 to minimize changes. Actually, does num_stages affect shared memory for BLOCK_N=64? If K double-buffered: 2*16384=32768, V 16384, indices 256 => 49408 < 65536. Fits. Keep 2.

But wait, what if the actual formula includes more (e.g., p tile, q tile)? Let's bound: even if q(4096)+p(2048)+K double(32768)+V(16384)+indices(256) = 55552 < 65536. Fits. If V also double: 16384*2=32768 + K double 32768 = 65536 + ... exceeds. But would V be double buffered? In the loop, both K and V are loaded. num_stages=2 pipelines the loop, typically double-buffering the loads that feed dots. Both K and V feed dots. So both might be double-buffered: 2*16384 + 2*16384 = 65536, plus q/p/indices -> exceeds!

Hmm. For BLOCK_N=128, if both K and V double-buffered, that's 2*32768*2 = 131072, way over. But reported was 66048, so NOT both double-buffered. The reported 66048 = 65536 + 512 suggests only one of them double-buffered (or neither, and the 65536 is K+V single). Let's figure: if K single (32768) + V single (32768) + indices (512) = 66048. That means num_stages=2 did NOT double-buffer (or the pipelining didn't apply because of the while loop / dynamic bounds). Actually the inner loop `for start_n in range(local_iter_ptr, local_iter_end_ptr, BLOCK_N)` has dynamic bounds; Triton may not pipeline it, or pipelines with limited stages. The reported 66048 exactly equals K+V+indices single-buffered. So num_stages=2 effectively didn't add shared memory (or the estimate is single-buffer). 

Thus for BLOCK_N=64: K+V+indices = 16384+16384+256 = 33024. Even if num_stages doubles K: +16384 = 49408. Even if doubles both: 65536+... hmm 2*16384+2*16384 = 65536 + 256 = 65792 > 65536! If both double-buffered at BLOCK_N=64, it'd be 65792, just over. But since at BLOCK_N=128 it was single-buffered (66048 = single), at BLOCK_N=64 it'll also be single-buffered (33024). The pipelining behavior is the same. So 33024 fits.

But to be extra safe, maybe reduce num_stages to 1 for the 64KB RDNA cards? That guarantees no double buffering. But if single-buffered already, num_stages=1 vs 2 gives same shared memory. Changing num_stages to 1 might reduce performance but ensures fit. However, "结果不许变差" only concerns numerical error, not performance. num_stages doesn't affect numerics. So setting num_stages=1 for RDNA is safe numerically and guarantees fit. But it's an extra change. 

Hmm, but if num_stages=2 already fits at BLOCK_N=64 (33024), no need. I'll keep num_stages=2 to minimize divergence, but I'm slightly worried about the double-buffer scenario. Given the evidence (66048 = single-buffered K+V+indices at BLOCK_N=128), single-buffered is the case. So BLOCK_N=64 -> 33024. Safe.

Actually, wait. Let me reconsider the 66048 number. Could it be that Q is also in shared? Q [16,128] fp16 = 4096. K [128,128]=32768. If num_stages=2 double-buffers K: 65536. Plus Q 4096 = 69632. No. If K single + V single + Q + indices: 32768+32768+4096+512 = 70144. No. The exact match 65536+512 strongly implies K+V single + indices, with Q and P in registers. Good.

So BLOCK_N=64: 16384+16384+256 = 33024. Definitely fits. 

Now let me also handle the MLA case (Lk>256 -> BLOCK_N=16). On RDNA with MLA, BLOCK_N=16, that's tiny, fits easily. No change needed. Our function returns 16 for Lk>256 regardless. Good. But wait, for Lk in (288,576), BLOCK_DMODEL is 256 or 512, which is huge shared memory. On a 64KB card, MLA with BLOCK_DMODEL=512, BLOCK_N=16: K [512,16] fp16 = 16384, V [16,128]=4096... fits. But that's not in scope (targets use D=128). Leave as is.

Now, the arch detection. Let me write a cached helper. But note: `_lean_num_cus()` already caches `_NUM_CU`. I'll add a similar cache for device info. But I can only add small functions (allowed). Let me add `_LEAN_DEV_INFO = None` global and a function. Actually, adding a global variable at top level — is that "别的一个字都不许动"? Adding a new module-level variable might be considered changing something outside the allowed defs. The rule says "只许改这些顶层定义：... 可以另加小函数". So I can add small functions. A global cache variable is needed for caching. Alternatively, I can cache inside the function using a mutable default argument or function attribute. To avoid adding a new top-level global, I can use a function attribute or default arg.

Let me use a default-argument trick or function attribute to avoid adding a global. Actually, adding a global `_LEAN_DEV_INFO = None` is a small addition; but to be safe, I'll attach cache to the function itself.

```python
def _lean_decode_block_n(Lk: int) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    # Query the device's shared-memory limit / arch once.
    info = getattr(_lean_decode_block_n, "_dev_info", None)
    if info is None:
        try:
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", None)
            if arch:
                limit = getattr(props, "shared_memory_per_block", None)
            else:
                limit = getattr(props, "shared_memory_per_block_optin", None)
            info = (arch, limit)
        except Exception:
            info = (None, None)
        _lean_decode_block_n._dev_info = info
    arch, smem = info
    # CDNA MI300X/MI350X keep the wide KV block (validated, launch params must not change).
    if arch is not None and (arch.startswith("gfx94") or arch.startswith("gfx95")):
        return 128
    # 64 KiB LDS parts (RDNA gfx10xx/11xx/12xx): halve the KV block so the K/V tiles fit.
    if smem is not None and smem <= 65536:
        return 64
    return 128
```

Wait, gfx942 startswith "gfx94" -> True. gfx950 startswith "gfx95" -> True. Good. But what about gfx941, gfx943? Not in scope. Using "gfx94"/"gfx95" covers CDNA3/CDNA4. Actually gfx942 is CDNA3, gfx950 is CDNA4. Both start with gfx94/gfx95. Fine.

But hold on: is it safe to assume gfx942/gfx950 are the only ones that work with 128? The problem says those two are validated. Other CDNA cards not in scope. For the listed targets, this gating works.

Hmm, but actually, do we even know gfx942 works with BLOCK_N=128 and 64KB? The problem states it worked before. Yes.

Now, there's a concern: the grader will check numerical correctness on one card. If that card is gfx1201, BLOCK_N becomes 64, works. If gfx942, BLOCK_N stays 128, works (unchanged). Good.

But wait, I should double-check: does changing BLOCK_N to 64 on RDNA actually produce correct results? The kernel is correct for any BLOCK_N (it's a standard tiling). The only requirement is consistency between batch_num_block_n (computed in wrapper) and the kernel's BLOCK_N. Both use _lean_decode_block_n(Lk) / BLOCK_N variable. In _decode_lean_attention_fwd, BLOCK_N = _lean_decode_block_n(Lk), and batch_num_block_n uses BLOCK_N. The kernel receives BLOCK_N as constexpr. Consistent. Good.

Now, is there any place where BLOCK_N is assumed to be 128? Let me scan the kernel... The kernel uses BLOCK_N as constexpr throughout, no hardcoding. The host wrapper computes tiles_per_batch = (seq_lens + (BLOCK_N - 1)) // BLOCK_N. Fine.

Now let me also reconsider: the rule says "只许改这些顶层定义：_lean_head_dim_ok、_lean_decode_block_n、_should_use_lean_decode、_lean_decode_launch_params、_decode_lean_attention_fwd、decode_attention_fwd。可以另加小函数". So I can modify _lean_decode_block_n. Good. I don't need to modify others. Actually, do I need to modify decode_attention_fwd? No, the dispatch already calls _decode_lean_attention_fwd which calls _lean_decode_block_n. So only _lean_decode_block_n needs changing. 

But wait — should I also add a safety net in decode_attention_fwd to fall back if Lean fails? Without importing OutOfResources, hard. And proactive should suffice. Let me keep changes minimal: only _lean_decode_block_n.

But let me reconsider the "防作弊" round 1 issue more. It said line 652 not allowed to import triton.runtime.errors. If I don't import anything new, that's avoided. Good.

Now, let me reconsider whether reducing BLOCK_N is the intended fix or whether reducing num_stages is. The error message says "Reducing block sizes or `num_stages` may help." Both are options. Given gfx942 works with num_stages=2 and BLOCK_N=128 at 64KB, the difference on RDNA is the 512-byte indices or some extra. Reducing BLOCK_N to 64 definitively fixes it. Reducing num_stages to 1 might also fix it if the 66048 was due to double-buffering. But we determined 66048 = single-buffered K+V+indices, so num_stages won't help (single is already 66048). Wait, that can't be — if single-buffered K+V+indices = 66048 > 65536, then even num_stages=1 gives 66048, still fails. So num_stages reduction alone doesn't help! We must reduce BLOCK_N. Confirmed.

Hold on, let me recompute single-buffered: K [BLOCK_DMODEL=128, BLOCK_N=128] fp16. Is it [128,128] or [BLOCK_N, BLOCK_DMODEL]? The kernel loads K as [BLOCK_DMODEL, BLOCK_N] (k = tl.load(... offs_buf_k ... offs_d[:, None], offs_n[None,:])) -> shape [BLOCK_DMODEL, BLOCK_N] = [128,128]. 128*128*2 = 32768. V loaded as [BLOCK_N, BLOCK_DV] = [128,128] = 32768. indices [BLOCK_N] int32 = 512. Sum = 66048. Yes exactly. So num_stages is irrelevant here (no double buffering happening, or the estimate is for single). Therefore BLOCK_N reduction is required. BLOCK_N=64 -> 16384+16384+256 = 33024. 

Great, my fix is correct.

But wait, could there be additional shared memory for the dot accumulators or p? Apparently not counted in the 66048 (since it matches exactly K+V+indices). So p and q and acc are in registers. On RDNA that's plausible. Good.

Now let me also think: is BLOCK_N=64 going to be too small and hurt performance? Decode is memory-bound; BLOCK_N=64 vs 128 means more loop iterations but same memory traffic. Performance slightly worse but acceptable. The task prioritizes correctness and fitting. Fine.

Alternatively, could we use BLOCK_N=96? No, must be power of 2 for tl.arange. 64 it is.

Now, let me write the SEARCH/REPLACE block. I need to replace the entire `_lean_decode_block_n` function. Let me get the exact current text:

```python
def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.

    Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
    usage; standard head dims use a large block since decode is memory-bound. The value
    must be identical everywhere it is used so the tile schedule stays consistent.
    """
    if not _is_hip:
        return 64
    return 16 if Lk > 256 else 128
```

I'll replace with the new version. Let me make sure the SEARCH matches exactly (including the docstring). I'll copy verbatim.

Let me write the replacement:

```python
def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.

    Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
    usage; standard head dims use a large block since decode is memory-bound. The value
    must be identical everywhere it is used so the tile schedule stays consistent.

    On 64 KiB-LDS RDNA parts (gfx10xx/11xx/12xx) the wide KV block (BLOCK_N=128) needs
    ~66 KiB of shared memory (K[128,128] + V[128,128] + the int32 KV-index tile) and the
    launch raises OutOfResources. Halving BLOCK_N to 64 drops that to ~33 KiB. The validated
    CDNA parts (MI300X/gfx942, MI350X/gfx950) keep BLOCK_N=128 so their launch parameters
    are byte-for-byte unchanged.
    """
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    info = getattr(_lean_decode_block_n, "_dev_info", None)
    if info is None:
        try:
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", None)
            if arch:
                limit = getattr(props, "shared_memory_per_block", None)
            else:
                limit = getattr(props, "shared_memory_per_block_optin", None)
            info = (arch, limit)
        except Exception:
            info = (None, None)
        _lean_decode_block_n._dev_info = info
    arch, smem = info
    # Validated CDNA3/CDNA4 (MI300X, MI350X): keep the wide block, launch params unchanged.
    if arch is not None and (arch.startswith("gfx94") or arch.startswith("gfx95")):
        return 128
    # 64 KiB shared-memory limit (all RDNA targets): shrink the KV block to fit.
    if smem is not None and smem <= 65536:
        return 64
    return 128
```

Wait, there's a subtle issue: `arch.startswith("gfx94")` — gcnArchName might be like "gfx1100" or "gfx1201". For AMD it's set. For gfx942 it's "gfx942". startswith("gfx94") -> "gfx942"[:5] = "gfx94" -> True. Good. gfx950[:5]="gfx95" -> True. Good.

But what if gcnArchName has a suffix like "gfx1100:sramecc+:xnack-"? startswith still works for gfx94/gfx95 prefix. For gfx1201, startswith("gfx94") False, startswith("gfx95") False. Then smem <= 65536 -> 64. Good.

Edge: what if arch is None (query failed) but smem known? Then we skip CDNA branch, check smem. If smem<=65536 -> 64. That might wrongly shrink gfx942 if query failed. But query failing is unlikely; and if it fails we can't know. Acceptable. Actually if arch is None, we can't confirm it's MI300X, so shrinking is the safe default (fits). But gfx942 must not change... if the query fails on gfx942, we'd shrink it, violating the rule. But the query won't fail on a real AMD card. Fine.

Hmm, but actually there's a risk: what if `torch.cuda.get_device_properties(0)` returns a device that's not the one the kernel runs on? The kernel runs on current device. Rule 5 says use get_device_properties(0). We'll assume device 0 is the target. Fine.

Now, one more: the function is called potentially multiple times (once per decode step). Caching via function attribute avoids repeated queries. Good. But under CUDA graph capture, calling get_device_properties is a host-side query, fine (not captured). And it's cached anyway.

Wait, but there's a concern: `_lean_decode_block_n` is also used to compute BLOCK_N in `_decode_lean_attention_fwd`, which is called during graph capture possibly. The first call queries device (host), caches. Subsequent calls use cache. Fine.

Now, is there any issue with the test calling `_lean_decode_block_n` on a non-AMD (NVIDIA) card? `not _is_hip` -> return 64. Same as before. Good.

Let me also double check: previously for Lk<=256 on AMD it returned 128 always. Now on gfx942/950 returns 128 (same), on RDNA 64KB returns 64 (changed), on other AMD with >64KB returns 128 (same). For Lk>256 returns 16 (same). For non-HIP returns 64 (same). Good.

I think this is the complete fix. Only one function changed. Let me verify the SEARCH block appears exactly once and matches.

The current function text (I'll copy precisely from the file):

```
def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.

    Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
    usage; standard head dims use a large block since decode is memory-bound. The value
    must be identical everywhere it is used so the tile schedule stays consistent.
    """
    if not _is_hip:
        return 64
    return 16 if Lk > 256 else 128
```

This appears once. Good.

Now, should I also worry about the `_lean_head_dim_ok` or other functions? No.

Let me reconsider whether the grader's "数值会在手头的一张显卡上核对" might be on gfx1100 (Triton 3.6.0). Our code uses torch.cuda.get_device_properties which exists in older torch. gcnArchName exists on ROCm torch. Should be fine on Triton 3.6.0 / ROCm for gfx1100. The function only uses torch, no Triton version-specific API. Good.

One concern: `getattr(props, "gcnArchName", None)` — on ROCm torch, device properties have `gcnArchName`. Yes. On NVIDIA, it's absent -> None, then uses shared_memory_per_block_optin. But we only reach that code if _is_hip, so NVIDIA won't. Fine.

I'm fairly confident. Let me also consider: do we need to handle the case where smem limit is, say, 65536 but the card is gfx1201 and BLOCK_N=64 still doesn't fit due to some other factor? We computed 33024, well under. Even with q(4096)+p(2048) added: 39168. Still under. Safe.

What about num_warps=4 with BLOCK_N=64 — register pressure? Not shared memory. Fine.

Let me finalize. I'll provide a single SEARCH/REPLACE block.

Actually, wait. Let me reconsider the anti-cheat note once more: "第 1 轮：停在防作弊。第 652 行：不许导入 triton.runtime.errors". Maybe it means: the previous attempt at line 652 did something and the anti-cheat said "you're not allowed to import triton.runtime.errors" — i.e., the grader explicitly forbids that import. So avoiding it is correct. My solution doesn't import it. Good.

Also "第 2 轮：停在格式。第 4 个改动块的 SEARCH 在当前文件里出现了 0 次" — a formatting issue with a 4th block. My solution has only 1 block, so no issue.

Let me make sure my replacement doesn't accidentally include tabs or wrong indentation. I'll use 4 spaces consistent with file.

Final answer: one SEARCH/REPLACE block.

Let me write it carefully.