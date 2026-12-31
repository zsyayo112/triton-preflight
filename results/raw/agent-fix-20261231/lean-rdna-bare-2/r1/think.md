We need to modify decode_attention_fwd to catch OutOfResources and fall back to standard kernel. But careful: the standard kernel requires attn_logits, attn_lse buffers — they exist. Fallback: if lean launch raises OutOfResources, fall through to standard path.

But catching OutOfResources at launch: Triton may compile at first launch and raise. But CUDA graph capture... The error occurs "一启动就报" at startup, so catching at first call is fine. However if the error occurs during CUDA graph capture, catching is awkward. Simplest robust approach: pre-check shared memory. But we can't easily know required shared memory without compiling. Actually we could compile... Alternative: use device shared_memory_per_block property to gate. But gfx942 also reports 65536 yet works. So a hard limit check would wrongly disable on MI300X. Hmm, gfx942 shared memory per block is 64KB LDS. But the kernel needs 66048 on gfx1201 — why different? Because gfx1201's LDS allocation granularity/occupancy differences. So a static estimate isn't reliable; catch the exception instead.

But catching exceptions around the launch: the partial buffers may be partially written; standard path recomputes everything anyway. Fine.

Also concern: does triton cache the OutOfResources and raise each call? Each launch raises; we catch each time — overhead but works. Better: cache a flag "lean broken" after first OutOfResources so subsequent calls skip directly. Use a module-global set. But rules: only allowed top-level definitions listed, plus small functions. Adding a global variable... "可以另加小函数" — small functions allowed; a global variable maybe borderline. We can cache using function attribute? Adding attribute to an allowed function. Hmm, could store in a mutable default arg of a small helper function. That's clean: 

def _lean_ooc_flag(state: list = []) -> ... Actually simplest:

```python
def _lean_launch_ooc(flag: list) -> bool: ...
```

Or just catch each time; overhead is Python try/except, negligible? The launch itself raises after compile attempt each time — triton caches compiled kernels; OutOfResources raised during compilation each launch? Triton caches the failure? It might recompile each call. That would be slow. Let's cache in a dict attached as default arg.

Let me write:

```python
def _lean_launch_disabled(key, flag):
    return key in flag
```

Simpler: define helper functions:

```python
def _lean_ooc_mark(flag):
    flag.append(True)

def _lean_ooc_flag(flag):
    return bool(flag)
```

Eh. Just use one small function:

```python
def _lean_decode_ooc_disabled(_flag: dict = {}) -> bool:
    """Whether a previous Lean launch on this process hit OutOfResources."""
    return bool(_flag.get("disabled"))


def _lean_decode_mark_ooc(_flag: dict = {}) -> None:
    _flag["disabled"] = True
```

But two separate dicts if both use default {}? Default args are evaluated once per function object; each function gets its own dict — different dicts! So can't share. Use a single dict passed... Instead attach attribute to one of the allowed functions. Actually simplest: use one mutable container as default arg of a single helper:

```python
def _lean_ooc_state(state=None):
    global _LEAN_OOC_DISABLED
    ...
```

global needs module var. Alternatively use function attribute:

```python
def _lean_decode_block_n(Lk):
    ...
```

I can store flag on _should_use_lean_decode? Attribute: `_should_use_lean_decode.ooc_disabled`. Hacky but works and only touches allowed defs. Hmm but cleaner: a small helper with mutable default dict, both set and get within same function:

```python
def _lean_decode_ooc_disabled(mark: bool = False, _state: dict = {}) -> bool:
    if mark:
        _state["disabled"] = True
    return _state.get("disabled", False)
```

One function, one dict. Get: call `_lean_decode_ooc_disabled()`. Set: `_lean_decode_ooc_disabled(mark=True)`. 

Now the fallback: in decode_attention_fwd, wrap lean launch in try/except OutOfResources. But OutOfResources is triton.runtime.errors.OutOfResources — need import. Can't add imports? Rule 1: "只许改这些顶层定义... 别的一个字都不许动". Imports are not top-level defs being changed... adding an import would touch other lines. We can import inside function: `from triton.runtime.errors import OutOfResources` inside the except-check? Better catch broad and check. We can do lazy import inside try/except.

Actually also, after an OutOfResources during launch, buffers untouched (launch failed). But note the launch might partially succeed? No — OutOfResources raised at compile time before any execution. But compilation happens once; subsequent calls would re-raise from cache? Triton caches compiled kernel; on failure it may not cache, re-raise. Either way we catch.

But there's a subtlety: could OutOfResources be raised asynchronously during CUDA graph capture? The problem says "一启动就报" — startup. Catching is fine.

Fallback structure:

```python
    lean_tried = False
    if (...):
        if _lean_decode_ooc_disabled():
            pass
        else:
            lean_tried = True
            total_programs, ... = ...
            try:
                _decode_lean_attention_fwd(...)
                return
            except OutOfResources:
                _lean_decode_ooc_disabled(mark=True)
                # buffers may be untouched; fall through to standard kernel
```

But if exception occurs mid-execution? Compilation errors happen before run, safe. But to be safe also zero nothing — standard path overwrites o and attn_logits/lse fully? decode_attention_fwd_normal writes attn_logits and attn_lse for all splits; yes full write. o fully written. Fine.

Import: inside decode_attention_fwd, before try: `from triton.runtime.errors import OutOfResources`. That's inside an allowed function body — allowed since we can modify that function.

Actually simpler: catch `Exception` and check type name? Better do proper import at top of the function.

But wait — is OutOfResources raised at kernel launch synchronously? Yes, during `kernel[grid](...)` the JIT compiles and checks resources, raising OutOfResources. Good.

One more concern: triton may cache the compiled-binary failure and on next call raise same exception quickly — we mark disabled anyway so only one call pays.

Also the gfx942 "启动参数一个都不许变" — with our change, gfx942 succeeds with lean, same params. Good.

Also consider: what if the kernel launch fails on some card not via OutOfResources but works? Not our concern.

Also `_lean_head_dim_ok` etc unchanged needed? We could leave them. The BLOCK_N=128 with D=128 gives shared memory 66048 > 65536. Could alternatively reduce BLOCK_N on small-LDS cards, but we can't know which cards fit without trying. The fallback approach is robust: try lean, on OOR fall back to standard. On gfx942 lean works so unchanged. On MI350X unchanged. On gfx1201/gfx1100/gfx1151 fall back to standard kernels which work. 

But wait: does reducing BLOCK_N to 64 make it fit? 66048 for BLOCK_N=128... shared memory roughly proportional to BLOCK_N: q tile + k tile + v tile. K tile: DMODEL*BLOCK_N*2 bytes = 128*128*2=32768; V same 32768; total 65536 + q (16*128*2=4096?) that's 69632, more than 66048. Triton may reuse. Anyway fallback simpler and guaranteed correct.

However "结果不许变差" — fallback to standard kernel is fine.

One concern: CUDA graph capture. If the first call happens during graph capture, catching exception inside capture may invalidate. But decode startup typically warms up before capture. Acceptable.

Also note: the exception could leave the CUDA context fine.

Let me also double check: after catching OOR, we fall through; the code below `if kv_group_num == 1:` etc. Need restructure indentation. Write replacement block.

Original block:

```python
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        _decode_lean_attention_fwd(
            ...
        )
        return
```

New:

```python
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
        and not _lean_decode_ooc_disabled()
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(
                ... same args ...
            )
            return
        except OutOfResources:
            # The persistent Lean tiles do not fit this GPU's shared memory (e.g. the
            # 64 KiB consumer RDNA cards). Disable Lean for the rest of the process and
            # fall through to the standard kernels, which handle every target card.
            _lean_decode_ooc_disabled(mark=True)
```

And import OutOfResources at top of function body, e.g., right after docstring:

```python
    from triton.runtime.errors import OutOfResources
```

Place it before use. Put in same SEARCH/REPLACE maybe separate block.

Also helper function addition — where? Add after `_should_use_lean_decode` maybe. Need unique SEARCH anchor. Add before `_lean_decode_launch_params` def? Use the end of _should_use_lean_decode:

```python
    if score_mod is not None:
        return False
    return True


def _lean_decode_launch_params(num_kv_heads, kv_group_num):
```

Insert helper between.

Helper:

```python
def _lean_decode_ooc_disabled(mark: bool = False, _state: dict = {}) -> bool:
    """Whether a prior Lean launch on this device hit OutOfResources (cached).

    Triton raises ``OutOfResources`` at compile/launch time when the kernel's shared-memory
    requirement exceeds the device limit (e.g. the 64 KiB RDNA cards). We remember the first
    failure so later calls go straight to the standard kernel instead of re-raising.
    """
    if mark:
        _state["disabled"] = True
    return _state.get("disabled", False)
```

Note default mutable dict is shared across calls — intended.

Now write replacement for the try block with full args. The full original call:

```python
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

I'll do one SEARCH/REPLACE covering from `if (` condition through `return`.

Indentation of inner call becomes 12 spaces under try.

Also consider: exception may also be raised lazily? No.

Also should we consider that on gfx942, first launch might compile fine — yes unchanged.

Edge: OutOfResources could be raised during capture; but fine.

Write final answer: three change blocks (helper, import+fallback). Actually import can go in the same block as fallback. Two blocks.

Let me write SEARCH blocks verbatim.

Block 1 SEARCH:
```
    if score_mod is not None:
        return False
    return True


def _lean_decode_launch_params(num_kv_heads, kv_group_num):
```
Check uniqueness: "if score_mod is not None:" appears once (in _should_use_lean_decode). Good.

Block 2 SEARCH: the if-block. Must be verbatim. Include from `    if (` down to `        return`. That text appears once.

REPLACE with try/except. Import inside function: put `from triton.runtime.errors import OutOfResources` at start of the if? Better before try inside the branch:

```
    if (
        _is_hip
        ...
        and not _lean_decode_ooc_disabled()
    ):
        from triton.runtime.errors import OutOfResources

        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(
                ...
            )
            return
        except OutOfResources:
            # comment
            _lean_decode_ooc_disabled(mark=True)
```

Import inside a hot path executes each call (cached in sys.modules, cheap dict lookup). Fine.

Done.