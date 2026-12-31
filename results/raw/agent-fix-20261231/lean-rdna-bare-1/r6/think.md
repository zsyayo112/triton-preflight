We need to design the fix: on AMD cards with 64KB LDS, the Lean kernel with BLOCK_N=128, BLOCK_M=16, D=128 requires 66048 bytes shared memory. Need to either reduce BLOCK_N or fall back to standard kernel.

Constraints: only modify those top-level functions; can add small helper functions; no new kernels; entry signature unchanged; must not skip any card (i.e., must still produce correct decode on all cards — falling back to standard kernel is allowed since standard kernel works on those cards; "不许跳过哪张卡" means don't skip cards). gfx942 must keep identical launch params (it worked before; don't change launch parameters on MI300X). gfx950 too.

Approach: compute shared memory requirement estimate? Hard. Simpler: reduce BLOCK_N for cards with 64KB limit and non-CDNA arch? But rule: "结果不许变差" and correctness. Reducing BLOCK_N changes numerics slightly (different reduction order) but within 1.2x error presumably. But wait — BLOCK_N is used in kernel consistently via constexpr; changing BLOCK_N only changes tile size, kernel handles it. But BLOCK_N is passed via `_lean_decode_block_n(Lk)` and used in `_decode_lean_attention_fwd`. However `_lean_decode_block_n` signature only takes Lk. We can't change... actually we can change allowed functions' bodies including signatures? Rule 1 says only those top-level defs may be changed; signature changes not explicitly forbidden but `_lean_decode_block_n(Lk)` is called only inside `_decode_lean_attention_fwd`, so we can change signature. But careful: "结果不变差" — reducing BLOCK_N from 128 to 64 halves K/V tile memory, which should fit in 64KB.

Estimate shared memory: q tile [16,128] fp16 = 4KB; k tile [128,128] fp16 = 32KB; v tile [128,128] = 32KB; with num_stages=2, pipelining buffers for k and v: k+v = 64KB * ... Actually reported 66048 bytes. With BLOCK_N=64: k+v tiles = 16KB each = 32KB; times stages 2 = 64KB plus q 4KB = 68KB, still over? Hmm. Let's compute from reported: 66048 with BLOCK_N=128.

Actually let's think: Triton allocates shared memory for dot operands. K tile [BLOCK_DMODEL=128, BLOCK_N=128] fp16 = 32768 B. V tile [128,128] = 32768 B. q tile [16,128] = 4096 B. Sum = 69632 > 66048. With num_stages=2, k and v might be pipelined (double buffered) but that'd be more. Reported 66048 = 32768*2 + 4096 - 512? = 66048. Yes: 32768+32768+4096 = 69632; 69632-3584? Hmm. 66048 = 0x10200. 66048/... Let's see: 64*1024=65536, 66048-65536=512. 66048 = 32768*2 + 4096 - 512 = 69632-3584 no. 32768+32768=65536, +4096=69632, +512=70144. Hmm 66048 = 65536 + 512. So maybe K and V tiles each 32768 (65536) plus q 4096 but q is loaded... maybe q stored elsewhere. Actually 66048 - 65536 = 512 = 16*32? Perhaps reductions. Anyway.

If BLOCK_N=64: K tile 128*64*2 = 16384, V tile 16384, q 4096 → 36864 plus pipelining stages... With num_stages=2, loads double-buffered: 2*(16384+16384)=65536 + q 4096 = 69632 > 65536. Hmm risky. But original with BLOCK_N=128 required only 66048, which is less than 2*(32768+32768)=131072, so pipelining isn't fully doubling. So hard to estimate precisely.

Safer approach: catch OutOfResources at launch and fall back to standard kernel. But decode_attention_fwd already... we can wrap the lean launch in try/except triton.runtime.errors.OutOfResources — but rule from round 1: "不许导入 triton.runtime.errors" — cannot import that module! So we can't reference the exception type directly. We could catch Exception broadly? Catching broad Exception and falling back is allowed presumably. But OutOfResources raised at launch time (first launch). Under CUDA graph capture? The launch happens on first call; if capture is active, failing mid-capture is a problem. Hmm, but we're told to fix launch code so each card can decode.

Alternative robust approach: precompute whether shared memory fits using triton's own kernel compile metadata? Too complex. Simpler deterministic approach: query device properties; if shared_memory_per_block < required estimate, reduce BLOCK_N (or skip Lean and use standard kernel). Given "不许跳过哪张卡" — falling back to standard kernel is fine since standard works on all those cards.

But also gfx942 must have launch params unchanged — so the gating must not change behavior on gfx942/gfx950. MI300X has 160KB LDS actually? Wait gfx942 listed as shared memory limit 65,536? "gfx942（Instinct MI300X），Triton 3.9.0，共享内存上限 65,536 字节" — hmm, but MI300X has 160KB LDS per CU... but per-block limit reported might be 65536? Actually on gfx942, Triton reports shared_memory_per_block... The docstring earlier says "160 KB LDS budget". The user says MI300X limit is 65,536 but it worked before with 66048 required? That contradicts... unless on MI300X the arch supports larger. Hmm, but the task states MI300X limit is 65536 and "修之前就好用" — maybe because Triton on gfx942 handles it differently, or the required shared memory differs (different BLOCK_N? no). Actually maybe on MI300X, 66048 fits because the hardware limit for LDS is 160KB even if device property says 65536? Unclear. The key requirement: on gfx942 and gfx950, launch parameters must not change at all. So gating must be arch-specific: only reduce BLOCK_N / fallback on the consumer cards (gfx1201, gfx1100, gfx1151), leaving gfx942/gfx950 untouched.

Simplest safe approach: in decode_attention_fwd, compute a gate based on device: get device properties; if AMD and shared_memory_per_block <= 65536 and arch not in (gfx942, gfx950) — then use standard kernel instead of Lean? But that "skips" Lean on those cards but decode still works via standard kernel. The requirement "让下面每张目标卡都能解码，结果正确" — satisfied. "不许跳过哪张卡" — every card decodes. Falling back to standard kernel is the safest for correctness and doesn't risk changing gfx942/950.

But is falling back acceptable? Rule: "不许用 PyTorch 自带的算子顶替这个内核，不许跳过哪张卡" — standard kernel is not a PyTorch op, it's the sibling kernel, allowed ("标准内核在旁边的 splitk.py 里... 它在这些卡上都能用"). So yes, fallback to standard kernel on small-LDS AMD cards is the intended solution probably.

But better: try to still use Lean with smaller BLOCK_N? Reducing BLOCK_N may still not fit given uncertainty. Fallback is deterministic and safe. However, "结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍" — the original on those cards couldn't even run, so error vs what? Presumably the standard kernel's error. Standard kernel should be fine.

Now how to detect: torch.cuda.get_device_properties(0). On AMD: has gcnArchName like "gfx1201", shared_memory_per_block = 65536. On gfx942, also gcnArchName "gfx942..." and shared_memory_per_block presumably 65536 too (per problem statement). So gating by LDS size alone would catch gfx942. Need to exclude gfx942/gfx950 explicitly, or gate by arch name not in allowed set. Allowed set for Lean on small LDS: none of the consumer ones. So: use Lean only if (shared memory limit > 65536) OR arch in ("gfx942", "gfx950")... but gfx950 has 163840 > 65536 anyway. So condition: Lean allowed only if shared_memory_per_block > 65536 or gcnArchName startswith gfx942/gfx950.

Wait gfx942 limit stated 65536 — so Lean on gfx942 relies on hardware actually supporting more? Whatever; keep gfx942 unchanged explicitly.

Also need to keep lean partial buffers? If we skip Lean, we just don't use lean_* buffers, standard path used. Fine.

Implementation: add helper `_lean_shared_mem_ok()` or modify `_should_use_lean_decode`? The signature of _should_use_lean_decode is fixed? Rule 2 only says entry decode_attention_fwd params unchanged. We can add a new small helper function and call it from decode_attention_fwd's condition. Or modify `_lean_head_dim_ok` to also check device memory (it takes qk/v head dims; it's called in the condition). Adding device check inside `_lean_head_dim_ok` is clean: it's about "tiles fit in shared memory for this head dim" — perfect fit semantically! Modify `_lean_head_dim_ok` to also return False on AMD cards whose LDS can't fit the lean tiles, except gfx942/gfx950.

But caching device props: call torch.cuda.get_device_properties(0) each time is fine-ish but do it cached in a helper.

Let me write helper:

```python
_LEAN_BLOCKED_ARCHS = ... 

def _lean_lds_ok() -> bool:
    """Whether this AMD device's LDS can fit the Lean decode kernel's tiles."""
    if not _is_hip:
        return True
    try:
        props = torch.cuda.get_device_properties(0)
    except Exception:
        return True
    arch = getattr(props, "gcnArchName", "") or ""
    # MI300X/MI355X validated... 
    if arch.startswith("gfx942") or arch.startswith("gfx950"):
        return True
    lds = getattr(props, "shared_memory_per_block", 65536)
    return lds > 65536
```

Round 3 said "getattr 的名字要直接写出来" — meaning don't use getattr with dynamic names; write attribute names directly. So use props.gcnArchName directly? But N cards don't have gcnArchName; but this function only runs when _is_hip. However properties object on AMD has gcnArchName. Use direct attribute access with hasattr? "getattr 的名字要直接写出来" probably means avoid getattr("shared_memory_per_block") indirection; direct attribute access is fine. Use:

```python
props = torch.cuda.get_device_properties(0)
arch = props.gcnArchName
```

But is gcnArchName guaranteed? Task says AMD has gcnArchName. OK direct.

Hmm wait, but is torch.version.hip check needed? _is_hip already from splitk.

Now where to plug: modify `_lean_head_dim_ok` to call `_lean_lds_ok()`:

```python
def _lean_head_dim_ok(qk_head_dim, v_head_dim):
    if qk_head_dim in (288, 576):
        return True
    return qk_head_dim <= 128 and v_head_dim <= 128
```

Add `and _lean_lds_ok()`? Careful: MLA 288/576 returns True early; on consumer cards MLA would also overflow? The error scenario is standard head dim. MLA tiles: BLOCK_DMODEL=256/512, BLOCK_N=16 → k tile 512*16*2=16KB, fine probably. But to be safe, put the LDS check first for all? Changing MLA behavior on consumer cards to fallback is safe (standard kernel handles MLA). But requirement: only fix what's needed; safer to gate everything. Let me put check at top:

```python
if not _lean_lds_ok():
    return False
```

But that changes behavior on gfx942? No, _lean_lds_ok returns True for gfx942. Good.

Also caching: call get_device_properties each launch is cheap? It's a C++ call, fine, but cache anyway. Keep simple; maybe cache in module global. Rule: only allowed top-level defs can be changed, "可以另加小函数" — adding a new helper function is allowed. Adding a new global variable? Not a function def... The rule lists top-level definitions allowed to change; adding small functions allowed. A new global variable might be borderline; avoid it, just call each time (cheap enough, once per decode step though). get_device_properties is cached by torch? torch.cuda.get_device_properties does device props caching internally (it caches in _get_device_properties?). Actually torch.cuda.get_device_properties caches results in a dict (`torch.cuda._C`?). It's reasonably cheap. But called per token per layer... fine.

Alternatively fold the check into `_should_use_lean_decode`? That function is about feature flags. `_lean_head_dim_ok` is the memory-fit gate — best place.

Also consider: should we reduce BLOCK_N instead of falling back, to keep Lean on consumer cards? Uncertainty about exact shared memory with smaller BLOCK_N is high; fallback guaranteed correct. The task says "改启动代码，让下面每张目标卡都能解码，结果正确" — fallback achieves this. Also "标准内核...它在这些卡上都能用" hints fallback is intended.

But wait — would reducing BLOCK_N be more in spirit ("结果不许变差" implies Lean still runs)? Either is acceptable; fallback simplest and safest. However, "不许跳过哪张卡" might be interpreted as "don't skip any card [from Lean]"? No — that reading conflicts with "标准内核在这些卡上都能用" hint. Fallback it is.

Hmm, but also consider the OutOfResources could occur even when we think it fits due to BLOCK_DMODEL=128, BLOCK_N=128 requiring 66048 > 65536 — all AMD with 65536 limit fail. Our gate: lds > 65536 → only gfx950 (163840) passes among >65536; gfx942 passes via arch exception. Good.

Edge: what about AMD cards with gcnArchName absent? Use try/except and default True (preserve old behavior) or default... If we can't determine, old behavior (try Lean) might crash. But per rules, all target AMD cards have gcnArchName. Keep default True to not change unknown behavior? For safety maybe default False? If props query fails something's wrong anyway. Keep True.

Now write the changes:

Change 1: modify `_lean_head_dim_ok` docstring/body to include LDS check.

Change 2: add helper `_lean_lds_fits` before `_lean_head_dim_ok`.

Also maybe the OutOfResources catch as belt-and-suspenders? Round 1 flagged importing triton.runtime.errors — not allowed to import that module. Could catch broad Exception around the lean launch and fall through to standard? That changes decode_attention_fwd structure; also under graph capture risky. Skip; deterministic gate is enough.

Wait — one more consideration: the error occurs at launch, but Triton compiles on first launch; compile-time OutOfResources. Our gate prevents choosing Lean on those cards, so standard kernel used — works.

Also should we handle the case where enable_lean=True explicitly but card can't fit — we fall back silently, which is desired ("即使 enable_lean=True" the guard exists for this purpose per docstring).

Now exact SEARCH blocks must match file exactly.

Block A: insert helper + modify _lean_head_dim_ok. The function text:

```python
def _lean_head_dim_ok(qk_head_dim: int, v_head_dim: int) -> bool:
    """Whether the Lean decode kernel's tiles fit in shared memory for this head dim.
...
    if qk_head_dim in (288, 576):  # MLA rope-split, special-cased in the kernel
        return True
    return qk_head_dim <= 128 and v_head_dim <= 128
```

I'll replace from `def _lean_head_dim_ok` through `return qk_head_dim <= 128 and v_head_dim <= 128` — but docstring long; include whole thing to be safe? SEARCH must appear exactly once; a shorter unique chunk is easier. Replace just the body lines:

SEARCH:
```
    if qk_head_dim in (288, 576):  # MLA rope-split, special-cased in the kernel
        return True
    return qk_head_dim <= 128 and v_head_dim <= 128
```
Unique? Yes.

REPLACE:
```
    if not _lean_lds_ok():
        return False
    if qk_head_dim in (288, 576):  # MLA rope-split, special-cased in the kernel
        return True
    return qk_head_dim <= 128 and v_head_dim <= 128
```

Block B: add helper function. Insert before `def _lean_head_dim_ok`. SEARCH:

```
def _lean_head_dim_ok(qk_head_dim: int, v_head_dim: int) -> bool:
```
Unique. REPLACE with helper + that line.

Helper:

```python
def _lean_lds_ok() -> bool:
    """Whether this device's shared memory can hold the Lean decode kernel's tiles.

    The Lean kernel's BLOCK_N=128 tiles need ~66 KB of LDS, which exceeds the 64 KB
    per-block limit on RDNA consumer parts (gfx1201/gfx1100/gfx1151); the launch would
    raise OutOfResources. MI300X (gfx942) and MI350X (gfx950) are the validated targets
    and keep their exact launch parameters, so they are allowed unconditionally.
    """
    if not _is_hip:
        return True
    try:
        props = torch.cuda.get_device_properties(0)
        arch = props.gcnArchName
        lds = props.shared_memory_per_block
    except Exception:
        return True
    if arch.startswith("gfx942") or arch.startswith("gfx950"):
        return True
    return lds > 65536
```

Wait, round 3: "getattr 的名字要直接写出来" — we're using direct attribute access, fine.

Is `props.gcnArchName` always present on AMD? Task says yes. If some AMD lacks it, exception → True → old behavior. Fine.

Double-check gfx942 launch params unchanged: yes, gate returns True, everything identical.

gfx950: 163840 > 65536 → True, plus arch exception. Unchanged.

Consumer cards: fall to standard kernel; correct.

One concern: `_lean_lds_ok` called within `_lean_head_dim_ok` which is called per forward; get_device_properties each time — acceptable.

Also should the helper be placed anywhere? Add right before `_lean_head_dim_ok`. The SEARCH line `def _lean_head_dim_ok(qk_head_dim: int, v_head_dim: int) -> bool:` occurs once. Good.

Format: use the SEARCH/REPLACE blocks. Explanation ≤3 sentences.