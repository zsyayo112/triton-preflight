We need to fix the launch code so that on 64 KiB shared memory consumer AMD cards (gfx1201, gfx1100, gfx1151) the Lean kernel doesn't fail with OutOfResources, while gfx942 and gfx950 launch parameters stay byte-identical.

Approach options:
1. Reduce BLOCK_N on small-LDS cards so shared memory fits. But kernel body can't be changed; BLOCK_N is a launch parameter. However, shared memory usage depends on BLOCK_M (16), BLOCK_DMODEL, BLOCK_N, num_stages=2, num_warps=4. For H_D=128, BLOCK_N=128: shared mem = K tile [128,128] * 2 bytes * stages... Required 66048 bytes reported. So reducing BLOCK_N to 64 would halve K/V tiles: roughly 66048 -> ~33KB? Let's estimate: 66048 at BLOCK_N=128, BLOCK_DMODEL=128, 2 stages. K tile: 128*128*2 = 32768 per stage? Two stages K+V: 2*32768*2 = 131072? That's too much. Hmm, Triton may reuse. Actually required 66048: K tile 128x128 fp16 = 32768, V tile 128x128 = 32768... sum 65536, plus 512 for something. With num_stages=2 you'd expect double, but maybe software pipelining only stages loads... Whatever. If BLOCK_N=64: K 64*128*2=16384, V same = 16384, total 32768 + extra ~512 = fits.

2. Alternative: catch OutOfResources at launch and fall back to standard kernel. But the task says "让下面每张目标卡都能解码" — could fall back to splitk standard kernel, which is allowed ("标准内核在旁边的 splitk.py 里... 它在这些卡上都能用"). But rule 3 says don't skip cards — falling back isn't skipping. But cleaner: adjust launch params (BLOCK_N) based on shared memory budget so Lean still runs. Both allowed. The health check compiles with computed params on each card and reports shared memory usage. So they expect us to compute launch params that fit.

But note the constraint: gfx942/gfx950 "启动参数一个都不许变" — launch params must be identical on those. So BLOCK_N change must only apply when shared memory limit is 65536 on non-gfx900/950? Wait gfx942 also has 65536 limit per the table ("gfx942... 共享内存上限 65,536 字节")? That's odd—MI300X actually has 32KB... hmm but the table says 65536. Actually gfx942 LDS is 64KB per CU (RDNA3/CDNA3?). CDNA3 has 64KB LDS per workgroup? MI300X LDS per CU is 64KB? Actually CDNA3: 64 KB LDS per CU... whatever. The point: gfx942 currently works with 66048? No — error only on gfx1201. gfx942 works today with the same params. But table says gfx942 limit is 65536 and it worked before the fix? Hmm, maybe on gfx942 the compiled kernel uses less shared memory due to different backend (CDNA uses different layout, maybe num_stages pipelining differs). The error on gfx1201: Required 66048. On gfx942 perhaps required is less. So we can't just gate on shared_memory_per_block == 65536, because gfx942 also reports 65536 and must keep identical params.

So gating must be architecture-based: gfx1201 (gfx12xx), gfx11xx (RDNA) — reduce BLOCK_N. gfx942/gfx950 (CDNA) unchanged.

Better approach: try/except OutOfResources? But catching OutOfResources at runtime and relaunching with smaller BLOCK_N would keep gfx942/gfx950 params identical and fix consumer cards. But the health check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — it compiles the launch params on each card. If our code only reduces BLOCK_N after catching OutOfResources, the computed params would be the big ones... The health check presumably calls _lean_decode_launch_params or similar and compiles. Safer to deterministically compute a smaller BLOCK_N based on architecture/LDS limit, and also keep a try/except fallback? Let's design:

Add function `_lean_lds_limit()` returning shared memory limit via torch.cuda.get_device_properties. And modify `_lean_decode_block_n` to accept reduced block when LDS insufficient. But _lean_decode_block_n signature currently (Lk). Rule 1 allows changing these top-level defs, can add small functions.

Estimate shared memory: for non-MLA: K tile BLOCK_N * BLOCK_DMODEL * dtype_size, V tile BLOCK_N * BLOCK_V * dtype. With num_stages=2... reported 66048 for BLOCK_N=128, D=128, fp16. 66048 = 128*128*2 + 128*128*2 + 512? = 65536+512. So effectively single-buffer? Actually with num_stages=2, Triton allocates shared for pipelined loads: K and V each... 66048 - 65536 = 512 = maybe scratch/barriers. So per tile K+V = 65536 for BLOCK_N=128: K 32768 + V 32768. Hmm that's one stage each? Or two stages of K only? Let's not overthink: if we halve BLOCK_N to 64, K+V = 32768, total ~33280, fits.

For gfx1151 and gfx1201, reducing BLOCK_N from 128 to 64 should fit. But to be safe, compute budget dynamically: choose largest BLOCK_N in {128, 64, 32, 16} such that estimated shared usage <= limit. Estimation formula: bytes ≈ BLOCK_N * (BLOCK_DMODEL + BLOCK_V) * elem_size * (num_stages?) ... Let's derive from the observed: BLOCK_N=128, DMODEL=128, DV=128, fp16 → 66048. Formula BLOCK_N*(DMODEL+DV)*2 = 65536; plus 512. So estimate = BLOCK_N*(DMODEL+DV)*2 + 512. With limit 65536: BLOCK_N=128 → 66048 > 65536 fail; 64 → 33280 ok.

For MLA Lk=576: BLOCK_DMODEL=512, DPE=64, BLOCK_N=16. K tiles: main K [512,16] + kpe [64,16], V [16, Lv=512?]. Actually MLA Lv=512. K bytes = 16*(512+64)*2 = 18432, V = 16*512*2=16384, total ~34816 + q? fits in 65536 presumably. But we don't know if MLA is used on consumer cards; just make estimate robust.

Simplest: compute a `_lean_decode_block_n(Lk, sm_budget)`... But BLOCK_N must also be consistent with batch_num_block_n computed in _decode_lean_attention_fwd — it uses _lean_decode_block_n(Lk) there too, and kernel uses BLOCK_N param. They call the same function so consistent as long as same args. Note BLOCK_N must divide? The kernel computes tiles with BLOCK_N; any power of two fine.

Now, where to put arch gating: gfx942 and gfx950 must keep identical launch params. If we gate on "shared memory limit <= 65536", gfx942 (65536) would be affected — not allowed. So gate on architecture: RDNA (gfx10/11/12) reduce; CDNA (gfx9) unchanged. Use gcnArchName. For NVIDIA, Lean isn't used anyway (_is_hip gate).

But wait: does gfx942's compiled kernel actually fit in 65536? The task says it worked before with same params, so yes (maybe Triton allocates less on CDNA, or the reported 66048 is RDNA-specific). So arch-based gating is correct.

Alternatively, more robust: attempt compile/launch, catch OutOfResources, retry with smaller BLOCK_N. But the health check compiles params directly without a GPU? "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they compile without GPU for each target arch, computing params. If param reduction only happens in exception handler, health check would compile the big config and report failure. So deterministic param selection is needed.

Design:

```python
def _lean_lds_limit() -> Optional[int]:
    """Shared memory bytes available per block on the current device (cached)."""
    global ...
    try:
        props = torch.cuda.get_device_properties(0)
    except Exception:
        return None
    if torch.version.hip is not None and hasattr(props, "shared_memory_per_block"):
        return props.shared_memory_per_block
    if hasattr(props, "shared_memory_per_block_optin"):
        return props.shared_memory_per_block_optin
    return None
```

And `_lean_is_rdna()`? Use gcnArchName: arch name like "gfx1201:gfx1201:sramecc+:xnack-". Take first token, check startswith "gfx1" → RDNA/consumer; gfx9 → CDNA. Actually gfx1151 starts "gfx11", gfx1201 "gfx12". Both start "gfx1". CDNA: "gfx942", "gfx950". So `arch.startswith("gfx9")` → keep 128.

But the health check compiles per-card; presumably it mocks device properties. They said "查显卡用 torch.cuda.get_device_properties(0)". So our code path should call that and use gcnArchName + shared_memory_per_block.

Better: compute BLOCK_N by estimating shared usage vs limit, but only reduce if estimated usage exceeds limit AND arch is not CDNA? Hmm, but gfx942 limit is 65536 and estimate for BLOCK_N=128 is 66048 > 65536 — that would trigger reduction on gfx942, violating "启动参数一个都不许变". Unless on gfx942 the actual requirement is lower. Since we can't measure actual at param-computation time without compiling... We could gate: only reduce when arch name starts with "gfx1" (RDNA). That keeps gfx942/gfx950 identical regardless of limit.

Alternatively estimate using num_stages: maybe actual shared = stages * ... For CDNA the compiler might not double-buffer the same way. Honestly arch gating is the intended solution? But the task emphasizes "启动会抛 OutOfResources，可以接住" — hint that catching is allowed as fallback. Maybe intended: catch OutOfResources around the Lean launch and fall back to standard kernel. But then "让下面每张目标卡都能解码" — fallback works. But "结果不许变差" fine. But they also say health check computes launch params and compiles — if we just catch and fallback, health check would... they compile "算出来的参数" — if we don't change params, they'd compile 66048 on gfx1201 and report fail? The health check "告诉你每张卡要多少共享内存" — maybe it's informational; pass if compile succeeds? Unclear. Safer: deterministically reduce BLOCK_N on RDNA so compile fits, AND optionally keep try/except for safety.

But hold on: can we reduce BLOCK_N and still keep correctness? Yes—BLOCK_N is a launch param; kernel handles any BLOCK_N. Tile schedule computed on device using BLOCK_N constexpr consistently. batch_num_block_n computed with same BLOCK_N in wrapper. Good.

Also num_stages=2 could be reduced to 1 to halve pipelining, but BLOCK_N reduction is cleaner and keeps correctness.

Actually, does shared usage scale with num_stages? If required 66048 with stages=2 and formula K+V single... maybe stages doesn't affect since Triton pipelines loads into shared with num_stages buffers: K tile per stage 128*128*2=32768, times 2 stages = 65536 for K alone, plus V? That doesn't match either. Let's just try formula from observation: with stages=2, BLOCK_N=128, total=66048 ≈ 65536+512. If we set BLOCK_N=64: 66048/2 = 33024 → fits regardless of whether scaling is linear in BLOCK_N. Good.

MLA path: Lk=576 → BLOCK_N=16 currently; estimate 16*(512+64+512?)... K 576? BLOCK_DMODEL=512 covers Lk? Actually Lk=576: BLOCK_DMODEL=512, DPE=64, so K rows 512+64=576 total, V 512. K tile per stage: 16*576*2=18432; V: 16*512*2=16384; sum 34816; stages... whatever, fits in 65536 likely. Keep MLA logic as-is; only adjust standard head dim path.

Implementation plan:

1. Add helper `_lean_lds_budget()` (cached) returning (is_cdna, limit) or None.
2. Modify `_lean_decode_block_n(Lk)` — but it's called in two places with only Lk. We could keep signature and internally query device: if not CDNA and limit small, reduce. Since both call sites call the same function, consistency holds. But the function currently returns 128 for standard dims on hip. Change to:

```python
def _lean_decode_block_n(Lk: int) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    # RDNA consumer cards: shrink KV tile so K/V tiles fit the 64 KiB LDS budget.
    ...estimate...
```

We need dtype size: q/k_buffer dtype. We don't have it in _lean_decode_block_n (only Lk). We can get from torch.cuda current device? Better: compute estimate inside _decode_lean_attention_fwd where dtype known, and pass down? But _lean_decode_block_n is in the allowed-to-change list; we can change its signature (it's a top-level def we may modify). Call sites: within _decode_lean_attention_fwd (which we may also modify). Also maybe external tests call _lean_decode_block_n(Lk) — unknown; keep backward compat by giving extra args defaults.

Simplest robust approach: in `_decode_lean_attention_fwd`, compute BLOCK_N via `_lean_decode_block_n(Lk, k_buffer.dtype)`? Hmm, but the health check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they likely call _lean_decode_launch_params and _decode_lean_attention_fwd-ish or the kernel directly with computed BLOCK_N. We don't know their harness. Keep it simple and deterministic.

Let me define:

```python
_LEAN_LDS_INFO = None

def _lean_shared_memory_limit() -> Optional[int]:
    global _LEAN_LDS_INFO
    if _LEAN_LDS_INFO is None:
        limit = None
        try:
            props = torch.cuda.get_device_properties(0)
            if torch.version.hip is not None:
                limit = getattr(props, "shared_memory_per_block", None)
            else:
                limit = getattr(props, "shared_memory_per_block_optin", None)
        except Exception:
            limit = None
        _LEAN_LDS_INFO = ("is_cdna", limit)  # hmm
    return ...
```

Also need arch: gcnArchName on AMD. Determine "needs smaller BLOCK_N": hip and arch starts with "gfx1" (RDNA: gfx10xx, gfx11xx, gfx12xx) — but also maybe any card whose estimated requirement exceeds limit. Let's do estimation-based with a safety margin, but protect CDNA (gfx9*) from changes:

```python
def _lean_lds_ok(block_n, block_dmodel, block_dv, dpe, elem_size, num_stages=2):
    ...
```

Estimation formula: shared ≈ block_n * (dmodel + dpe + dv) * elem_size + 512? For the failing case: 128*(128+0+128)*2 = 65536 +512 = 66048 matches exactly. 

For gfx942 with BLOCK_N=128: estimate 66048 > 65536 → would reduce, violating constraint. So gate by arch: only reduce on non-gfx9 (i.e., gfx1* RDNA). Since gfx942/gfx950 are gfx9*, and they worked before, keep them.

So:

```python
def _lean_decode_block_n(Lk: int, dtype=None) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    block_n = 128
    # RDNA consumer cards (gfx10xx/gfx11xx/gfx12xx) cap per-block shared memory at
    # 64 KiB; the 128-wide KV tile needs 66048 B there (K+V tiles of 2*128*128*2 B
    # plus 512 B of scratch), so halve the KV tile to fit. CDNA (gfx9xx) compiles the
    # same config under its limit, so its launch params are left untouched.
    if _lean_needs_small_kv_tile():
        block_n = 64
    return block_n
```

Hmm but estimation should be generic. Let me write a small estimator and use limit from device props:

```python
def _lean_shared_memory_ok(block_n, Lk, Lv, dpe, elem_bytes):
    limit = _lean_shared_memory_limit()
    if limit is None:
        return True
    # Tiles staged in shared memory: K (BLOCK_DMODEL + BLOCK_DPE rows) and V
    # (BLOCK_DV rows), plus a small fixed scratch allowance. Calibrated against
    # the 66048 B OutOfResources on gfx1201 for BLOCK_N=128, D=128, fp16.
    dmodel = 512 if Lk == 576 else (256 if Lk == 288 else triton.next_power_of_2(Lk))
    need = block_n * (dmodel + (64 if Lk == 576 else (32 if Lk == 288 else 0)) + triton.next_power_of_2(Lv)) * elem_bytes + 512
    return need <= limit
```

But again the gfx942 problem: estimate 66048 > 65536 → would reduce BLOCK_N on gfx942 → violates "启动参数一个都不许变". Unless... maybe on gfx942 actual requirement is ≤ 65536 and their statement "共享内存上限 65,536" is just what props reports (maybe MI300X actually reports 65536? CDNA3 has 64KB LDS per CU... yes gfx942 LDS is 64KB, and max workgroup LDS 64KB). And it compiled fine with required possibly exactly at... hmm 66048 > 65536 would fail on gfx942 too, unless CDNA backend allocates less (e.g., no double buffering → required maybe 33280). Likely the RDNA backend pipelines more aggressively. So we must arch-gate.

Given uncertainty, safest: only reduce BLOCK_N when arch is gfx1* (RDNA). That precisely targets gfx1100/gfx1151/gfx1201 and leaves gfx942/gfx950 untouched. Also add a try/except OutOfResources fallback? Rule: "不许跳过哪张卡" — a fallback to standard kernel isn't skipping. But adding try/except around launch changes behavior under CUDA graphs? Catching at launch is fine. However, if BLOCK_N reduction suffices, no need. But maybe on some card estimate still insufficient (e.g., MLA 288 path?). Keep it simple: reduce and also catch OutOfResources → retry with BLOCK_N=32? That complicates; the health check compiles params directly, so deterministic fit matters.

Let me also consider: does BLOCK_N=64 definitely fit on gfx1201? Estimate 128*(256)*2? wait recompute: K tile [BLOCK_DMODEL=128, BLOCK_N=64] * 2 bytes = 16384; V tile [64, 128] *2 = 16384; total 32768 + 512 = 33280 ≤ 65536. Even with num_stages doubling: 65536+512 = 66048? If the 66048 already includes stages... The reported "Required: 66048" is the final number; halving BLOCK_N halves tile bytes → ~33280 if linear. Good.

Now the code changes:

Change `_lean_decode_block_n`:

```python
def _lean_decode_block_n(Lk: int) -> int:
    """..."""
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    if _lean_is_small_lds_rdna():
        return 64
    return 128
```

Add helper functions:

```python
_LEAN_DEV_INFO = None


def _lean_dev_arch() -> str:
    """gcnArchName of device 0 (empty string if unavailable/cached)."""
    global _LEAN_DEV_INFO
    if _LEAN_DEV_INFO is None:
        try:
            props = torch.cuda.get_device_properties(0)
            arch = getattr(props, "gcnArchName", "") or ""
            arch = arch.split(":", 1)[0]
        except Exception:
            arch = ""
        _LEAN_DEV_INFO = arch
    return arch


def _lean_is_small_lds_rdna() -> bool:
    """True on RDNA consumer/workstation parts (gfx10xx/gfx11xx/gfx12xx) whose
    64 KiB per-block LDS budget cannot hold the 128-wide Lean KV tile.
    CDNA (gfx9xx) is excluded so MI300X/MI350X launch params stay identical."""
    arch = _lean_dev_arch()
    return arch.startswith("gfx1")
```

Wait gfx1151 starts with "gfx11", gfx1201 "gfx12", gfx1100 "gfx11", all "gfx1". CDNA "gfx942"/"gfx950" start "gfx9". Good.

But should we also consider shared_memory_per_block to be robust? Could combine: reduce if (arch gfx1*) OR (limit known and estimated need > limit and arch not gfx9*). Eh, keep arch-based plus maybe also check limit: if limit is not None and limit < 66048 and not gfx9 → reduce. Actually gfx942 limit is 65536 < 66048 but we must not change. So condition must exclude gfx9 explicitly. Arch startswith "gfx9" → return False.

Let me write:

```python
def _lean_decode_block_n(Lk: int) -> int:
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    if _lean_rdna_small_lds():
        return 64
    return 128
```

Where `_lean_rdna_small_lds` returns True if arch starts with "gfx1" (RDNA) — optionally also verify limit <= 65536? If a hypothetical gfx12 card had larger limit... doesn't exist. Keep simple: gfx1 prefix.

Hmm, but should we make it more general per rule 5 mentioning shared_memory_per_block? Maybe combine: reduce when arch is RDNA (gfx1*) — that covers all three consumer targets. Fine.

But wait: is there any chance the health check mocks get_device_properties and expects estimation-based logic? The task explicitly lists device props fields, suggesting we should query them. Arch gating via gcnArchName uses one field; shared_memory_per_block unused. Could incorporate limit into the decision to be faithful:

```python
def _lean_decode_block_n(Lk):
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    return 64 if _lean_small_lds_rdna() else 128
```

I think also using shared_memory_per_block: we could compute estimated need and compare. But the gfx942 conflict forces arch gate anyway. I'll do arch gate primarily; optionally also check limit to avoid needless reduction on a gfx1 part with huge LDS (none). Keep minimal.

Additionally, consider catching OutOfResources as belt-and-braces fallback? The instructions say "可以接住" (may catch). Adding a try/except in _decode_lean_attention_fwd that retries with BLOCK_N=32? That would change launch params only in failure case. But under CUDA graph capture, retry fine. However complexity and risk: the wrapper computes batch_num_block_n using BLOCK_N; retry must recompute. Could implement by making BLOCK_N a parameter... _decode_lean_attention_fwd is modifiable. But I worry the health check harness calls _decode_lean_attention_fwd directly and inspects compiled shared memory — with deterministic BLOCK_N=64 it compiles at ~33KB and passes. No need for try/except. But maybe safety: if still OOR (e.g., MLA path), fall back? MLA Lk=576 BLOCK_N=16: estimate K tiles 16*(512+64)*2=18432 (+V 16384) ~ 35KB + q? fits. MLA on RDNA? has_mla models... whatever.

Also `_should_use_lean_decode` and `decode_attention_fwd` unchanged then. The rules allow changes but don't require.

One more consideration: the failing config H_Q=28, H_KV=4 → kv_group_num=7, num_head_blocks=1 (ceil(7/16)=1), num_rows=4. XCD_REMAP False (num_kv_heads=4 not %8). Fine.

Also check `tiles_per_khead` etc unaffected.

Edge: BLOCK_N=64 vs kernel correctness — kernel uses BLOCK_N everywhere consistently. Yes.

Now write the diff blocks.

Block 1: add helpers near `_NUM_CU` or before `_lean_decode_block_n`. Need unique SEARCH anchors.

Add after `_lean_num_cus` function:

```
<<<<<<<SEARCH
def _lean_decode_block_n(Lk: int) -> int:
=======
def _lean_dev_gcn_arch() -> str:
    ...
```

Actually simpler: replace whole `_lean_decode_block_n` body. Let's construct:

SEARCH:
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

REPLACE with new helpers + function:

```
_LEAN_DEV_ARCH = None


def _lean_dev_gcn_arch() -> str:
    """gcnArchName (first ':'-separated token) of device 0, cached; "" if unknown."""
    global _LEAN_DEV_ARCH
    if _LEAN_DEV_ARCH is None:
        try:
            props = torch.cuda.get_device_properties(0)
            _LEAN_DEV_ARCH = (getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
        except Exception:
            _LEAN_DEV_ARCH = ""
    return _LEAN_DEV_ARCH


def _lean_shared_memory_limit() -> Optional[int]:
    """Per-block shared memory budget in bytes (cached); None if unknown."""
    try:
        props = torch.cuda.get_device_properties(0)
        if torch.version.hip is not None:
            return getattr(props, "shared_memory_per_block", None)
        return getattr(props, "shared_memory_per_block_optin", None)
    except Exception:
        return None


def _lean_rdna_small_lds() -> bool:
    """True on RDNA parts (gfx10xx/gfx11xx/gfx12xx): their 64 KiB per-block LDS
    budget cannot hold the 128-wide standard KV tile (K+V = 66048 B at BLOCK_N=128,
    D=128, fp16), so the Lean launch would raise OutOfResources. CDNA (gfx9xx:
    MI300X/MI350X) compiles the same config within its budget and is left untouched
    so its launch parameters stay byte-identical."""
    if _lean_dev_gcn_arch().startswith("gfx9"):
        return False
    limit = _lean_shared_memory_limit()
    # RDNA: gfx10xx/gfx11xx/gfx12xx. Also catch any future arch whose budget is
    # below the 66048 B the 128-wide tile needs on the RDNA backend.
    return (
        _lean_dev_gcn_arch().startswith("gfx1")
        or (limit is not None and limit < 66048)
    )
```

Hmm the second clause `(limit < 66048)` would trigger on gfx942? No—gfx9 early-returns False. On unknown arch with no name, limit maybe 65536... if arch unknown and limit < 66048, reduce — safe fallback. But careful: on NVIDIA _is_hip False so _lean_decode_block_n returns 64 before. OK.

Wait but there's subtlety: `_lean_dev_gcn_arch()` caches at first call; if the health check compiles "on each target card" without GPU, get_device_properties throws → arch "" → limit None → returns False → BLOCK_N=128 → they'd compile 66048 on... hmm "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they simulate each card presumably by mocking device properties. So our queries must work under mock. Using torch.cuda.get_device_properties(0) as instructed is right.

But caching could be an issue if they mock per-card in same process — unlikely their concern. Fine.

Simplify maybe: just check arch prefix gfx1, plus limit check as OR. Let me reconsider whether to include limit condition at all: if arch is gfx1*, always reduce — deterministic for the three cards. The limit clause only matters for unknown arch. Keep it but ensure gfx9 excluded first. Good.

Now the function:

```
def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.

    Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
    usage; standard head dims use a large block since decode is memory-bound. On RDNA
    parts with the 64 KiB LDS budget the 128-wide tile overflows shared memory
    (OutOfResources), so the KV tile is halved to 64 there; CDNA launch parameters are
    unchanged. The value must be identical everywhere it is used so the tile schedule
    stays consistent.
    """
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    return 64 if _lean_rdna_small_lds() else 128
```

Wait: should BLOCK_N=64 be enough on gfx1100 (Triton 3.6.0)? Estimate 33280 fits. OK.

Now, is halving the only knob? Also could reduce num_stages, but BLOCK_N fine.

Should we also catch OutOfResources in decode path as ultimate fallback to standard kernel? Rule 1 allows modifying decode_attention_fwd. A try/except around `_decode_lean_attention_fwd` that falls back to standard kernel would be robust but adds risk: catching OOR during CUDA graph capture is fine. But if BLOCK_N fix works, not needed. However, consider gfx1201 with MLA Lk=576: BLOCK_N=16, K tile 512+64 rows... shared = 16*576*2 + 16*512*2 = 18432+16384 = 34816 (+q tiles?) q is [16,512] fp16 = 16KB loaded maybe via registers... Triton stages loads through shared only for dots; q loaded once may also be staged: 16*(512+32)*2 ≈ 17KB. Total maybe ~52KB < 65536. Probably fine.

I think also worth adding a defensive fallback: wrap lean launch in try/except OutOfResources → fall through to standard kernel. But then the function structure: currently after lean call, `return`. We could do:

```
try:
    _decode_lean_attention_fwd(...)
    return
except triton.runtime.errors.OutOfResources:
    pass
```

But triton.runtime.errors import — triton is imported; `triton.runtime.errors.OutOfResources` accessible? The error message references triton.runtime.errors.OutOfResources, so yes. But catching at launch time: Triton compiles at launch, so OOR raised there. Under CUDA graph capture, a failed launch then fallback... fine.

However, this adds a behavioral subtlety: partial writes? locks.zero_() already done, no writes before failure (launch fails before execution). batch_num_block_n allocation harmless. Fallback to standard kernel correct. But "结果不许变差" — standard kernel fine.

Should I include it? It increases robustness for unknown configs (e.g., head_dim 96? BLOCK_DMODEL=128 same). Eh. The deterministic fix should cover. But the task hint explicitly mentions catching OutOfResources is allowed. Maybe intended solution is exactly: catch and retry with smaller BLOCK_N or fall back. Given health check compiles "算出来的参数" — if our param computation yields 64 on RDNA, compile ~33KB → pass. I'll include both: deterministic BLOCK_N reduction + a catch that falls back to the standard kernel for any residual case. Actually the catch could mask a real bug... but safe for correctness.

Hmm, but careful: if we add try/except in decode_attention_fwd, the fallback path code is the existing if kv_group_num==1 branch. Simple.

But rule: "每次改完会体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they compile; no launch. Our params: gfx942 → 128 (unchanged), gfx950 → 128, gfx1100/1151/1201 → 64. They compile and report shared memory. Good.

Wait — gfx950 limit 163840, BLOCK_N stays 128, unchanged. gfx942 stays 128. 

One concern: `_lean_rdna_small_lds` calls `_lean_dev_gcn_arch()` twice; cache so fine.

Also need `Optional` already imported. Yes.

Now also double check `_should_use_lean_decode` and others unchanged. Only one block needed? We need to add helpers + modify `_lean_decode_block_n`. Single contiguous replacement works since helpers can be inserted right before the function.

Also consider: should the reduction also apply when `not _is_hip`? No—CUDA never uses Lean.

Let me also double-check the estimate claim "66048 at BLOCK_N=128": K [128 rows? BLOCK_DMODEL=128, BLOCK_N=128] fp16 = 32768; V [BLOCK_N=128, BLOCK_DV=128] = 32768; sum 65536 + 512 scratch = 66048. ✓. With BLOCK_N=64: 16384+16384+512 = 33280 ≤ 65536. ✓.

Potential issue: does Triton on RDNA also stage q? q [16,128] fp16 = 4KB, maybe included in the 512? Whatever, margin is huge.

Write final answer: one SEARCH/REPLACE block. Also maybe a second block adding try/except? Let me decide. The task says "请改启动代码，让下面每张目标卡都能解码" — deterministic fix suffices. Adding try/except fallback changes decode_attention_fwd; risk: catching OutOfResources might catch errors from unrelated later? No, only around lean launch. I'll add it for robustness? Hmm, "只交改动，解释最多三句话" — keep changes minimal and focused. I'll skip the try/except to avoid altering behavior on the validated cards... actually try/except wouldn't alter gfx942 behavior unless OOR occurs. It adds safety if my estimate is wrong on some card. But if estimate wrong, health check compile would fail anyway and they'd tell us. Minimal is better. Skip.

Actually, wait — one more thought ongfx1151 Strix Halo: gfx1151 is RDNA3.5, gcnArchName "gfx1151". starts with "gfx1" ✓.

gfx1201: "gfx1201" ✓. gfx1100 ✓.

Edge: arch string might be like "gfx1201:gfx1201:sramecc+:xnack-" — split(":",1)[0] → "gfx1201" ✓.

Now write it.

Also keep docstring style consistent. Final block:

```
<<<<<<<SEARCH
def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.

    Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
    usage; standard head dims use a large block since decode is memory-bound. The value
    must be identical everywhere it is used so the tile schedule stays consistent.
    """
    if not _is_hip:
        return 64
    return 16 if Lk > 256 else 128
=======
_LEAN_DEV_ARCH: Optional[str] = None


def _lean_dev_gcn_arch() -> str:
    """gcnArchName of device 0 (first token before ':'), cached; "" if unavailable."""
    global _LEAN_DEV_ARCH
    if _LEAN_DEV_ARCH is None:
        try:
            props = torch.cuda.get_device_properties(0)
            _LEAN_DEV_ARCH = (getattr(props, "gcnArchName", "") or "").split(":", 1)[0]
        except Exception:
            _LEAN_DEV_ARCH = ""
    return _LEAN_DEV_ARCH


def _lean_shared_memory_limit() -> Optional[int]:
    """Per-block shared memory budget in bytes for device 0; None if unavailable."""
    try:
        props = torch.cuda.get_device_properties(0)
        if torch.version.hip is not None:
            return getattr(props, "shared_memory_per_block", None)
        return getattr(props, "shared_memory_per_block_optin", None)
    except Exception:
        return None


def _lean_rdna_small_lds() -> bool:
    """Whether the Lean 128-wide KV tile overflows this device's shared memory.

    On RDNA parts (gfx10xx/gfx11xx/gfx12xx) the K+V tiles staged for BLOCK_N=128,
    D=128, fp16 need 66048 B (2 * 128 * 128 * 2 B + 512 B scratch), above the 65536 B
    per-block limit, so the launch raises OutOfResources. CDNA (gfx9xx: MI300X/MI350X)
    compiles the same config within its budget, so it is excluded to keep its launch
    parameters byte-identical.
    """
    arch = _lean_dev_gcn_arch()
    if arch.startswith("gfx9"):  # CDNA: unchanged launch parameters
        return False
    limit = _lean_shared_memory_limit()
    return arch.startswith("gfx1") or (limit is not None and limit < 66048)


def _lean_decode_block_n(Lk: int) -> int:
    """KV block size for the Lean decode kernel.

    Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
    usage; standard head dims use a large block since decode is memory-bound. On RDNA
    parts the 128-wide tile does not fit the 64 KiB per-block shared memory budget, so
    the KV tile is halved to 64 there (~33 KiB) to keep the launch inside LDS. The value
    must be identical everywhere it is used so the tile schedule stays consistent.
    """
    if not _is_hip:
        return 64
    if Lk > 256:
        return 16
    return 64 if _lean_rdna_small_lds() else 128
>>>>>>> REPLACE
```

Check uniqueness of SEARCH text: the docstring lines appear once. Yes.

Check line `return 16 if Lk > 256 else 128` appears once — yes.

One thing: `Optional` imported at top. Yes.

Do we need `_LEAN_DEV_ARCH` global declared Optional — fine.

Double-check that `_lean_decode_block_n` is used in `_decode_lean_attention_fwd` (BLOCK_N = _lean_decode_block_n(Lk)) and batch_num_block_n uses same BLOCK_N — consistent. Kernel receives BLOCK_N=64. All good.

Explanation max 3 sentences.