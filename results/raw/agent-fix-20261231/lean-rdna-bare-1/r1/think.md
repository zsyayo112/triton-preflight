We need to make the Lean decode kernel work on cards with 64KB shared memory (gfx1201, gfx1100, gfx1151), while keeping MI300X/MI350X behavior unchanged.

Approach: reduce shared memory usage by lowering BLOCK_N (and maybe num_stages) on 64KB cards, or fall back to standard kernel. The requirement: "不许跳过哪张卡" — can't skip any card. Does falling back to standard kernel count as skipping? "不许跳过哪张卡" likely means every target card must be able to decode — falling back to standard kernel on those cards still decodes correctly. But rule 3 says don't replace with PyTorch ops, don't skip any card. Falling back to the splitk standard kernel is allowed since it works on those cards. But then enable_lean=True effectively ignored... Hmm, "它在这些卡上都能用" — the standard kernel works on these cards. Simplest robust fix: on 64KB cards, reduce BLOCK_N to reduce shared memory, or catch OutOfResources and fall back.

But catching OutOfResources at launch and falling back is tricky with CUDA graph capture, but allowed. However rule says "启动参数一个都不许变" for MI300X/MI350X only. So we can change params on other cards.

Better: compute shared memory requirement and choose BLOCK_N accordingly, or simply gate: use lean only when it fits; else use standard kernel. But the cleanest deterministic approach: estimate LDS usage.

Shared memory in the kernel: K tile [BLOCK_DMODEL, BLOCK_N] and V tile [BLOCK_N, BLOCK_DV], with num_stages=2, plus q [BLOCK_M, BLOCK_DMODEL]. With BLOCK_DMODEL=128, BLOCK_DV=128, BLOCK_N=128: K = 128*128*2 = 32KB, V = 32KB, times 2 stages = 128KB. Hmm but reported Required: 66048 bytes for the failing case. 66048 = 64.5 KB. Let's compute: fp16. BLOCK_M=16, BLOCK_DMODEL=128, BLOCK_N=128, num_stages=2.

Maybe Triton only allocates K/V tiles pipelined: 2 stages * (K 32KB + V 32KB) = 128KB > 66048. Not matching. Let's see 66048: maybe 16*128*2 (q=4KB) + something. 66048 - 4096 = 61952. Hmm.

Actually the error is for the given config H_Q=28, H_KV=4, D=128, S=8192. BLOCK_N=128 (Lk=128 <= 256 → 128). num_stages=2.

Let's compute Triton LDS for AMD: buffers: K tile [BLOCK_DMODEL=128, BLOCK_N=128] fp16 = 32768 B. V tile [128,128] fp16 = 32768. Q [16,128] = 4096. Total without pipelining = 69632. With num_stages=2 maybe only K double-buffered? 66048 = 32768*2 + 512? Hmm.

66048 = 64.5 * 1024 = 66048. 66048 / 2 = 33024 = 32768 + 256. Hmm.

Maybe the compiler allocates K tile (32768) * 2 stages = 65536 plus q in registers... plus 512 = 66048. Actually 66048 - 65536 = 512. So K double buffered: 65536, plus 512 extra (maybe something else). V may not be double buffered or loaded via different path. Anyway.

Goal: fit under 65536 on 64KB cards. We need to reduce. Options:
- num_stages=1: halves K buffering. Could bring it under.
- Reduce BLOCK_N.

But we can't modify the kernel's num_stages? Actually _decode_lean_attention_fwd is allowed to change — num_stages=2 is in the launch there. We can change num_stages per device. That's allowed (we can modify _decode_lean_attention_fwd). And _lean_decode_block_n can return different BLOCK_N based on device.

But we must keep MI300X/MI350X exactly the same: BLOCK_N and num_stages unchanged for those.

Simplest: detect shared memory limit; if <= 65536 (and not MI300X?), reduce. But MI300X also has 65536 limit! gfx942 limit is 65536 too. So we can't just key off shared_memory_per_block. MI300X works with current params at 66048?? Wait MI300X limit is 65536 but the failing case requires 66048. But MI300X "修之前就好用". That's contradictory — same kernel, same D, but on MI300X maybe BLOCK_N differs? No, _lean_decode_block_n returns 128 for Lk=128 on HIP. Hmm.

Wait, maybe on MI300X the LDS usage differs because of different compiler behavior, or the 66048 is gfx1201-specific. Actually the LDS requirement can differ per architecture due to different buffer allocation. The problem states MI300X worked before. But the shared memory limit listed for gfx942 is 65536. If the kernel needed 66048 it would fail there too. So the required amount must differ per arch — gfx1201 needs 66048, MI300X needs less (maybe because of different num_stages pipelining or the compiler). 

This makes static computation hard. Best robust approach: try/except OutOfResources and fall back, OR reduce params on all 64KB-non-Instinct cards.

But "启动参数一个都不许变" for MI300X/MI350X. So we must not change their params. For gfx1201/gfx1100/gfx1151 we can change.

How to distinguish? gcnArchName: gfx1201, gfx1100, gfx1151 vs gfx942, gfx950. We can check arch. RDNA (gfx12xx, gfx11xx) vs CDNA (gfx9xx). Use gcnArchName prefix.

Simplest robust: On RDNA consumer/pro cards with 64KB, use num_stages=1 and smaller BLOCK_N to fit. But we need to be sure it fits. Without hardware, safer to catch OutOfResources and fall back to standard kernel.

Rule 3: "不许跳过哪张卡" - meaning we can't just disable decoding on a card. Falling back to standard kernel still decodes. So catching OutOfResources → standard kernel is acceptable and satisfies "让每张目标卡都能解码，结果正确".

But there's nuance: after a failed launch, CUDA graph capture state? The launch throws before executing. We then call standard kernel. That should be fine on first (non-graph) call. But under graph capture, OutOfResources during capture... Actually the resource check happens at compile/launch time. If it fails during capture, hard. But decode_attention_fwd is called during warmup typically. Let's just implement fallback.

Actually cleaner and more deterministic: reduce shared memory so it fits, avoiding reliance on exceptions. But we can't be certain of the exact requirement. Combining both: try lean, on OutOfResources fall back to standard.

But the fallback needs to call the standard path. Currently after the lean block, there's `return`. We need to restructure so on failure we fall through to standard kernel. Since the lean block is an `if ... return`, we can wrap in try/except and only return on success.

Let me restructure decode_attention_fwd: move the lean attempt into a try, and if OutOfResources, fall through.

But wait — there's a subtlety: the fallback standard kernel requires attn_logits, attn_lse, num_kv_splits etc. which are all available as parameters. Good.

However, is falling back acceptable given "结果不许变差"? Standard kernel is fine.

But also: is it acceptable that enable_lean=True but we ignore it on those cards? The task says the goal is "让下面每张目标卡都能解码，结果正确" and standard kernel works. I think fallback is the intended safe solution. But maybe they'd prefer actually making Lean work by reducing params. Let me reconsider.

The task title: "改启动代码，让下面每张目标卡都能解码". And "标准内核...它在这些卡上都能用". This strongly hints: on cards where Lean can't fit, fall back to standard kernel. That's the intended fix. Because trying to squeeze Lean into 64KB is fragile.

So implement: catch OutOfResources from the lean launch, fall back to standard kernel.

But there's risk: the exception is raised at launch (compilation). Under normal decode, fine. Let me implement robustly.

Now, how to catch: import triton.runtime.errors? We can catch broadly. The error is triton.runtime.errors.OutOfResources. Let me import it. Actually we can `from triton.runtime.errors import OutOfResources`? Not sure of import path. Safer: catch `Exception` but that's too broad. Let me check attribute. The traceback says `triton.runtime.errors.OutOfResources`. We can do:

```
try:
    _lean... 
    return
except Exception as e:
    # fall through
```

But catching all exceptions might mask real bugs and also might not fall through cleanly (partial state). Better to catch specifically. Let me try to get the class.

I'll do a helper that checks. Actually simplest: import at top inside the allowed function? Top-level imports are in splitk import block. Rule says only modify listed functions plus can add small functions. Adding an import statement — is that modifying "别的一个字"? The rule: "只许改这些顶层定义... 可以另加小函数". Adding a top-level import is not listed. Risky. Better to reference triton.runtime.errors lazily.

We can do inside decode_attention_fwd:
```
except Exception:
    ...
```
But to be precise, catch by name. Let me get the exception type via getattr chain inside a helper function.

Let me write:

```
def _lean_out_of_resources_exc():
    try:
        import triton.runtime.errors as _errs
        return _errs.OutOfResources
    except Exception:
        return None
```

Hmm but this is only used in decode_attention_fwd.

Actually simpler: catch OutOfResources specifically if available, else fall through on any exception during lean launch. But falling through on any exception could be dangerous for correctness if lean partially executed. But lean either launches or throws at launch; if it throws OutOfResources, nothing executed. If some other error, we probably shouldn't silently fall back. Let me only catch OutOfResources.

Let me implement the restructure. Current lean block:

```
    if (
        _is_hip
        and _lean_head_dim_ok(...)
        and _should_use_lean_decode(...)
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(...)
        _decode_lean_attention_fwd(...)
        return
```

New:

```
    if (...):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(...)
        try:
            _decode_lean_attention_fwd(...)
            return
        except Exception as _e:
            if not _is_lean_out_of_resources(_e):
                raise
            # Fall through to the standard kernel, which fits in this card's LDS.
```

Where _is_lean_out_of_resources checks isinstance against the class.

But careful: _decode_lean_attention_fwd does locks.zero_() and torch ops (cumsum) before launching kernel. Those don't throw OOR. The kernel launch is the last statement. If it throws, locks already zeroed but that's fine; standard kernel doesn't use locks. Good.

Now also we should proactively avoid launching on cards that would definitely fail? Not necessary; the exception handles it. But repeated exceptions each call could be slow, but acceptable. However, under CUDA graph capture, exceptions during capture are problematic. But warmup runs before capture. Fine.

But wait: is there concern that on these cards Lean is *supposed* to be used and we silently fall back, making the whole exercise pointless? The task just wants correctness and decode working on each card. Falling back satisfies that. And "不许跳过哪张卡" = don't skip decoding on a card. We don't skip; we use standard kernel.

Hold on, reconsider: maybe the intended solution is to reduce BLOCK_N / num_stages to fit and actually use Lean. Let me think which is more robust. Given the LDS requirement varies per arch (MI300X works with 65536 limit though 66048 > 65536 for gfx1201), we cannot reliably compute. The fallback is the only safe cross-card solution. And it satisfies rules. I'll go with fallback but also could reduce params to increase chance Lean works — but that risks changing MI300X behavior. We must not change MI300X/MI350X. Since we key by arch, we could reduce on RDNA only. But if reduction still doesn't fit, we need fallback anyway. Simplest: just fallback. 

Actually, to maximize "use lean where it works", we could attempt lean and fall back. That uses lean wherever it fits (including trying on all 64KB cards). Good enough.

Let me also make sure not to break the case where lean_locks provided but arch is RDNA — we try, get OOR, fall back. Fine.

Now let me write the helper for exception detection. Let me check triton import: file imports `triton` and `triton.language as tl`. The errors module: `triton.runtime.errors`. Access via `triton.runtime.errors.OutOfResources`. But `triton.runtime` might not be auto-imported as attribute. In Triton, `import triton` then `triton.runtime` is typically available because triton/__init__ imports runtime? Not guaranteed. Let me use importlib.

I'll write helper:

```
def _lean_is_out_of_resources(exc: BaseException) -> bool:
    """True if ``exc`` is Triton's shared-memory OutOfResources error.

    Used to fall back to the standard (SplitK) kernel on consumer AMD cards whose
    LDS budget cannot hold the Lean decode kernel's tiles, without changing the
    launch parameters on MI300X/MI350X (which never hit this path).
    """
    try:
        import triton.runtime.errors as _errs  # noqa
    except Exception:
        return False
    oore = getattr(_errs, "OutOfResources", None)
    return oore is not None and isinstance(exc, oore)
```

Wait, but the error message in the task: `triton.runtime.errors.OutOfResources`. Good.

But also note: it might be wrapped. In the traceback it shows triton.runtime.errors.OutOfResources directly raised. Good.

Now restructure decode_attention_fwd. Let me also consider: should we pre-check and skip lean entirely on known-small-LDS cards to avoid the exception cost? The fallback handles correctness; pre-check optional. I'll keep it simple with try/except.

But there's a concern: On these cards every decode step throws and catches — performance but correctness fine. Acceptable.

Actually, we could cache that lean doesn't fit and skip subsequently, but that adds state and complexity. Keep minimal.

Now, one more concern: the exception might occur but leave the stream in bad state? OutOfResources is raised before kernel launch (compile-time resource check), no GPU work queued. Safe.

Let me also double check: could OutOfResources be raised for MI300X? If MI300X worked before, it won't raise, so no change. Good. MI350X has 163840 limit, fine.

Let me write the diff. The lean block:

SEARCH lines:
```
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        _decode_lean_attention_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            total_programs,
            # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
            # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
            sm_scale * k_scale,
            v_scale,
            XCD_REMAP,
            NUM_XCDS,
            lean_Mp,
            lean_Lp,
            lean_Op,
            lean_locks,
            page_size=page_size,
        )
        return
```

REPLACE with try/except version.

Let me construct. I need SEARCH to match exactly. I'll include from `total_programs, XCD_REMAP...` through `return`.

New:
```
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(
                q,
                k_buffer,
                v_buffer,
                o,
                kv_indptr,
                kv_indices,
                total_programs,
                # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
                # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
                sm_scale * k_scale,
                v_scale,
                XCD_REMAP,
                NUM_XCDS,
                lean_Mp,
                lean_Lp,
                lean_Op,
                lean_locks,
                page_size=page_size,
            )
            return
        except Exception as _lean_exc:
            # Consumer AMD cards (RDNA: gfx11xx/gfx12xx, 64 KiB LDS) cannot hold the Lean
            # kernel's KV tiles and raise OutOfResources at launch. Fall through to the
            # standard SplitK kernel, which fits and is correct there. MI300X/MI350X never
            # hit this path, so their launch parameters are untouched.
            if not _lean_is_out_of_resources(_lean_exc):
                raise
```

Now add helper function. Add near other helpers, e.g., after _lean_decode_launch_params or before decode_attention_fwd. I'll add before decode_attention_fwd. But need unique anchor. Add after the `_decode_lean_attention_fwd` function ends (before `def decode_attention_fwd`). The anchor:

```
def decode_attention_fwd(
    q,
```

Insert helper before it. SEARCH that line uniquely? `def decode_attention_fwd(` appears once. Good.

Let me place helper:

```
def _lean_is_out_of_resources(exc: BaseException) -> bool:
    ...


def decode_attention_fwd(
    q,
```

I'll write the SEARCH as the def line plus next line `    q,` to be safe/unique. Actually `def decode_attention_fwd(\n    q,` is unique.

Now double-check rule: only modify listed top-level defs + can add small functions. Adding _lean_is_out_of_resources is a small function - allowed. Good.

Let me verify the try/except: if lean raises non-OOR, we re-raise (preserves behavior). Good.

One concern: The `return` inside try, and except falls through to standard kernel below. After except (not re-raised), execution continues after the `if` block into the `if kv_group_num == 1:` standard path. Good.

Let me make sure indentation of the whole if-block body is consistent (8 spaces). Yes.

I think this is solid. Let me also consider whether catching broad `Exception` then checking could catch e.g. a CUDA error from prior async work misattributed. But we check isinstance OutOfResources; other exceptions re-raised. Fine.

Write final answer.