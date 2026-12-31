We need to fix the launch so that on cards with 64 KiB shared memory limit, the Lean kernel's required shared memory fits, or fall back to the standard kernel.

Key constraints:
- Only modify `_lean_head_dim_ok`, `_lean_decode_block_n`, `_should_use_lean_decode`, `_lean_decode_launch_params`, `_decode_lean_attention_fwd`, `decode_attention_fwd`. Can add small functions, no new kernels.
- `decode_attention_fwd` signature unchanged.
- gfx942/gfx950 must keep identical launch params (they were working; "启动参数一个都不许变"). Note gfx942 claims 65,536 shared memory limit? Actually MI300X has 64 KB per workgroup... but the task says its limit is 65,536 and it worked before. Hmm, but required 66048 on gfx1201. Maybe on gfx942 Triton reports a different limit or the compiled usage differs. Anyway, for gfx942/gfx950 we must not change launch params. So gating should be by architecture: only reduce/fall back for gfx1201, gfx1100, gfx1151 (RDNA/gfx12/gfx11 consumer). Actually gfx1100 also 65536. gfx1151 too.

Simplest robust approach: detect device arch name via torch.cuda.get_device_properties(0).gcnArchName. If arch is not in a known-good list (gfx942, gfx950, maybe others CDNA), reduce BLOCK_N or fall back.

But gfx942's limit stated 65536 and it worked before with same params — perhaps because CDNA LDS allocation differs? Regardless, keep params unchanged for gfx9xx.

Approach: add helper `_lean_shared_memory_limit()` returning int or None; and `_is_cdna()` checking arch name startswith "gfx9". Then in `_lean_decode_block_n` reduce BLOCK_N for small-LDS archs; or in `_should_use_lean_decode` return False on those archs (fall back to standard kernel). Falling back is simplest and guarantees correctness, but "不许跳过哪张卡" means don't skip any card — every card must be able to decode, fallback counts.

But better: make Lean fit by reducing BLOCK_N. The required 66048 bytes for BLOCK_N=128, BLOCK_M=16, D=128. Shared memory roughly: q tile 16*128*2 = 4096, k tile 128*128*2=32768, v same, num_stages=2 → 2*(k+v) = 131072? That'd exceed. Anyway reducing BLOCK_N to 64: k/v 16384 each, with stages 2 → maybe fits. Hard to predict; the checker compiles and reports. Safer: on low-LDS archs, fall back to standard kernel. That guarantees correctness and no shared memory issue. The standard kernel works on those cards per problem statement.

But is falling back acceptable? "不许跳过哪张卡" - all target cards must decode; fallback achieves that. The task says "请改启动代码，让下面每张目标卡都能解码，结果正确" — fallback is fine.

However maybe they'd prefer keeping lean with smaller BLOCK_N. But BLOCK_N affects tile schedule consistency; kernel reads batch_num_block_n computed with BLOCK_N, so consistent as long as same value used. Reducing BLOCK_N is allowed since `_lean_decode_block_n` is editable. But risk of still exceeding memory. We could also reduce num_stages but that's in `_decode_lean_attention_fwd` launch call — is that allowed? It's within editable function. num_stages=2 → 1 reduces shared memory. But changing num_stages might affect... on gfx942 we must not change.

Safest deterministic solution: detect arch; for RDNA (gfx10/11/12) and any device with shared memory limit < some threshold that isn't CDNA, use standard kernel. But gfx942 limit 65536 too and it worked — so threshold on shared memory alone can't distinguish. Must gate on arch family: keep lean only for gfx9xx (CDNA). Actually the original validated on MI300X (gfx942) and MI355X (gfx950). So condition: lean only if arch startswith "gfx9". That keeps MI300X/MI350X params unchanged, and falls back on RDNA cards.

Wait but gfx942's reported shared_memory_per_block = 65536 while required would be 66048? That seems contradictory — maybe on gfx942 the actual compiled requirement differs (different arch → different allocation, or AMDGCU allocates 64KB per wave differently). Not our problem; it worked before, don't change.

Also need to handle: torch.cuda.get_device_properties may fail; wrap in try. Use only allowed functions: torch.cuda.get_device_properties, torch.version.hip.

Also "不许调用 type" and no __name__. Fine.

Implementation:

Add small helper functions (allowed): e.g.

```python
_LEAN_ARCH_OK = None

def _lean_shared_mem_ok(qk_head_dim, v_head_dim, ...)?
```

Better integrate into existing functions. `_lean_head_dim_ok(qk_head_dim, v_head_dim)` signature can change? It's editable, but called in decode_attention_fwd — we can change call. Add new small functions allowed.

Plan:

Add helper:

```python
def _lean_arch_supported() -> bool:
    """Lean Attention is validated on CDNA (gfx9xx). RDNA consumer parts
    (gfx10xx/gfx11xx/gfx12xx) have only 64 KiB of LDS per block, which the
    Lean tiles exceed; fall back to the standard SplitK kernel there."""
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False
    return arch.startswith("gfx9")
```

But on NVIDIA, gcnArchName missing → AttributeError → False; fine since `_is_hip` already gates.

Cache it? Could cache in global. Simple, no need but fine.

Then modify `_should_use_lean_decode` to also check arch? `_should_use_lean_decode` doesn't know head dims. Better modify `_lean_head_dim_ok`? Its docstring is about head dims. Could add arch check inside `_lean_head_dim_ok` — but name mismatch. Cleaner: modify the condition in decode_attention_fwd, or modify `_lean_decode_launch_params`... The launch gate in decode_attention_fwd: add `and _lean_arch_supported()`. But must keep gfx942/950 behavior identical: yes, they pass.

Alternatively reduce BLOCK_N for RDNA to fit. Which is more in spirit? "改启动代码，让下面每张目标卡都能解码" — fallback ok. But maybe they want lean to actually run where possible? The problem emphasizes fix startup so every card can decode; standard kernel is given as the fallback that works. The rules explicitly say standard kernel "在这些卡上都能用" — strongly hinting fallback is the intended solution.

But could we do better: try reduced BLOCK_N on RDNA? Risk: still OOR; no runtime catch allowed? We could catch triton.runtime.errors.OutOfResources and fall back. Rule 5 mentions OutOfResources can be caught. A robust approach: compute params, attempt launch, catch OutOfResources → fall back to standard kernel. But catching after partial allocation... the launch fails before executing, so safe to fall back. However deterministic behavior in the checker: "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — they compile with our launch code; if we catch and fallback, they'd presumably compile standard kernel? Unclear. Safer to statically decide.

I'll go with arch-based fallback: RDNA (gfx1*) → standard kernel. Also keep head-dim guard.

Edit in decode_attention_fwd:

```python
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(...)
        and lean_locks is not None
    ):
```

Add `_lean_arch_ok()` to the condition. Where to put new function — "可以另加小函数". Add after `_lean_num_cus` or near.

Also note gfx1201/gfx1100/gfx1151 arch strings: gcnArchName like "gfx1201:sramecc+..." maybe with suffixes. startswith("gfx9") works.

But what about gfx942 arch name "gfx942:sramecc+:xnack-" — startswith "gfx9" ok.

Also need caching to avoid repeated get_device_properties? Cheap enough, but could cache in a module global. Add `_LEAN_ARCH_OK = None` global and cache. Rule says only modify listed top-level defs, "可以另加小函数" — adding a global variable maybe fine. To be safe, just call each time without cache? get_device_properties is cheap-ish. But decode called every step; caching nicer. I'll add a global — risk? "只许改这些顶层定义... 可以另加小函数" — adding a new module-level variable might violate. Avoid: define helper that calls each time. Fine.

Alternatively put the check inside `_should_use_lean_decode` since it's about eligibility... but its params don't include arch; can call helper inside. Simpler to add to condition list in decode_attention_fwd.

Actually could integrate into `_lean_head_dim_ok` — no, keep clean.

Write the change:

Add helper function before `_should_use_lean_decode`:

```python
def _lean_arch_ok() -> bool:
    """Whether this GPU can host the Lean decode kernel's tile footprint.

    Lean is validated on CDNA (gfx9xx: MI300X/MI350X). RDNA consumer/pro parts
    (gfx10xx/gfx11xx/gfx12xx, e.g. W7900, Strix Halo, R9700) expose only
    64 KiB of LDS per block, which the Lean tiles exceed at launch time
    (OutOfResources); on those we fall back to the standard SplitK kernel.
    """
    try:
        arch = torch.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False
    return arch.startswith("gfx9")
```

And in decode_attention_fwd add `and _lean_arch_ok()` after `_is_hip`.

Hmm, but does that satisfy "修之前就好用，启动参数一个都不许变" for gfx942/950? Yes, `_lean_arch_ok()` returns True and nothing else changes.

One concern: the checker compiles params per card; for RDNA cards lean won't launch — presumably they then compile standard. Good.

Also consider: maybe they want lean with smaller BLOCK_N on RDNA so lean still runs? The hint "标准内核在旁边的 splitk.py 里...它在这些卡上都能用" strongly indicates fallback expected. Go with it.

Could also use shared_memory_per_block as extra guard: if arch is gfx9 but limit small? Not needed.

Write two SEARCH/REPLACE blocks:

Block 1: insert helper after `_lean_num_cus` function (or before `_lean_decode_block_n`). Use exact text.

SEARCH:
```
def _lean_decode_block_n(Lk: int) -> int:
```
Need unique. Insert before it:

```
def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.
```

REPLACE: new function + that.

Block 2: condition in decode_attention_fwd:

SEARCH:
```
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
```
REPLACE adds `and _lean_arch_ok()`.

Where to place: after `_is_hip` maybe. Fine.

Check no `__name__`, no `type(`. Use torch.cuda.get_device_properties — allowed. Exception catch allowed.

Done.