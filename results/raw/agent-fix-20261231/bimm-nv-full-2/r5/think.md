We need to provide launch config selection that adapts to shared memory limits, per device, dtype, layout. Must handle: bf16, fp16, fp32; b contiguous or transposed view (stride_bk/stride_bn swapped). Shared memory usage estimate: for fp16/bf16 with BLOCK_M x BLOCK_K and BLOCK_K x BLOCK_N tiles, num_stages: smem = num_stages * (BM*BK + BK*BN) * itemsize. For fp16 config: (128*64 + 64*256)*2 = (8192+16384)*2 = 49152 bytes per stage *3 = 147456. Hmm but error says 106496 for 128x256x64 with 3 stages. Triton likely doesn't allocate full stages... Anyway we need a heuristic to pick configs and catch OutOfResources.

Simplest robust approach: write a helper that computes an estimate of shared memory and picks config, and also try/except OutOfResources with fallback to reduced stages.

Let me design: helper `_smem_limit()` returns limit via torch.cuda.get_device_properties(0). For N: `props.shared_memory_per_block_optin`; for AMD: `props.shared_memory_per_block`. But rule says only use functions that appeared in original file or self-defined or device-info functions. getattr names must be written directly (round 2 feedback). So write:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```

Also gcnArchName mention? Not needed.

Estimate shared memory: stages * (BM*BK + BK*BN) * dtype_size. For fp32, 4 bytes; but Triton uses fp32 for dot? tl.dot with fp32 inputs uses tf32 maybe; shared memory stores loaded tiles in their dtype. fp32 config: 128x32 + 32x128 = 4096+4096=8192 elems *4 =32768 per stage *3 = 98304, under limits. bf16: (128*64+64*128)*2 = 32768 per stage*3=98304. Hmm that's under 101376 already. But actual reported required for fp16 128x256x64 3 stages = 106496. That suggests actual usage less than my naive estimate? 147456 vs 106496. Triton maybe reuses... Actually flatten=True pipelining: stages counted as num_stages-1 buffers? 2 stages: 98304. Not 106496. Whatever. Let's just build config list per dtype with descending smem, and try compile/launch catching OutOfResources.

But rule 6: they compile "the parameters your launch code computes on each card" without GPU. So the config chosen must itself be deterministically correct via the heuristic — i.e., estimate must be reliable, or the fallback must be based on a deterministic estimate rather than catching errors (since health check compiles per card). Catching OutOfResources during health check compile wouldn't happen (no GPU). So we need an estimate accurate enough.

Let's model shared memory as reported by Triton. Known data point: BM=128,BN=256,BK=64, stages=3, fp16, sm89 -> 106496. Let's hypothesize Triton allocates (num_stages) buffers for A and B but maybe... Let's compute: A tile 128*64=8192 el, B 64*256=16384 el; total 24576 el *2B = 49152 per stage. 106496/49152 ≈ 2.167. Hmm.

Maybe Triton pipelines with num_stages meaning but the persistent loop flatten... Alternatively 106496 = 49152*2 + 8192? = 106496. Yes! 98304 + 8192 = 106496. Interesting: maybe (stages)*B + 1*A? Not sure.

Alternatively 106496 = 104*1024 = 106496. Hmm 106496 = 2*53248 = ... Let's factor: 106496/2 = 53248; /2=26624; /2=13312;/2=6656;/2=3328;/2=1664;/2=832;/2=416;/2=208;/2=104;/2=52;/2=26;/2=13. So 106496 = 13 * 8192. 13*8192 = 106496. Yes. So 8192 bytes units: A tile 8192*2=16384 bytes... hmm.

Maybe includes epilogue or TMA barriers. Hard.

Alternative approach: instead of estimating precisely, choose configs conservatively using a formula calibrated with the known data point, and verify against limits with margin. E.g. define smem_estimate = num_stages * (BM*BK + BK*BN) * bytes + slack. For fp16: 3*49152=147456 > 106496 actual. Overestimate is safe (we'd pick a smaller config than needed but still works). Overestimation may reduce performance but "results can't get worse" only about accuracy. Overestimating is safe.

But we must ensure the chosen config for sm80/sm90 remains unchanged! Rule: sm_80 and sm_90 currently work, "启动参数一个都不许变" — not a single launch parameter may change on those cards. So on sm80 and sm90, we must keep exactly the original configs. That means our selection must return original config when the original fits within the limit (by our estimate? no — by actual). On sm80 limit 166912, fp16 original requires 106496 fits. sm90 232448 fits. On sm89/sm86 limit 101376, doesn't fit -> reduce.

So logic: if original config's (estimated or actual) shared memory <= limit, use original. Else reduce.

Use a conservative estimate to decide. For original fp16: estimate 147456 > 166912? No, 147456 <= 166912 → keep original on sm80. Good. sm89: 147456 > 101376 → reduce. bf16 estimate 98304 <= 101376 → keep original on sm89?? But does bf16 original actually fit? Required would be similar scale... bf16 config is 128x128x64 3 stages: estimate 98304, actual maybe ~ (13*4096?)... unknown. Risky. Let's compute actual pattern: maybe actual = num_stages*(A+B)*bytes/... For 128x256 fp16 actual 106496 vs estimate 147456. Ratio 0.722. For 128x128: estimate 98304 * 0.722 ≈ 71000 < 101376. Probably fits. Hmm but uncertain.

Alternative: use the ratio? Too hacky. Better: use try/except at launch to catch OutOfResources, plus estimate for pre-selection. On sm89 with bf16, if the estimate says it fits but actually doesn't, the except catches it and we retry with smaller config. The health check compiles on each card — with the estimate-driven selection, if estimate says fits but compile fails, health check reports failure. Risky.

Safer: make estimate conservative (over-estimate) so anything we pick definitely fits. Use estimate = num_stages*(BM*BK+BK*BN)*elem_bytes (upper bound). Then:

- sm80 (166912): fp16 147456 ≤ 166912 → original kept ✓ (rule satisfied).
- sm90: all fit → original ✓.
- sm89/sm86 (101376): fp16 147456 > limit → shrink. bf16 98304 ≤ 101376 → keep original. fp32 98304 ≤ 101376 → keep original. Is that okay? bf16 original on sm89 — will it compile within 101376? Actual usage: we know 128x256x64x3stages fp16 → 106496. Let's try to figure Triton's formula more.

Triton smem for matmul with pipelining: for each stage it buffers A and B tiles. But maybe with "flatten" and the persistent loop, pipeliner allocates num_stages buffers for loads. 106496 = 26 * 4096. 4096 bytes = 2048 fp16 elements. A tile = 8192 elems = 16384B; B tile=16384 elems=32768B. Per stage 49152B. 106496 = 2*49152 + 8192. So maybe 2 stages of both + 1 extra A buffer? Or num_stages-1 = 2 full stages plus something for the epilogue/bias/scratch 8192? 8192B could be a reduction scratch.

Hypothesis: smem = (num_stages-1)*(A+B) + max(A, ...) + extra? (3-1)*49152=98304, +8192 = 106496 where 8192 = ? A/2? B/4? Hmm.

Alternative hypothesis: smem = num_stages*A + (num_stages-1)*B? = 3*16384+2*32768 = 49152+65536=114688 no.
smem = (num_stages)*A + (num_stages-1)*B? same.
smem = (num_stages-1)*A + num_stages*B = 2*16384+3*32768=131072 no.
smem = 2*(A+B)+8192: matches.

Maybe formula = (num_stages-1)*(A+B) + A? 98304+16384=114688 no. + B/4 =8192? eh.

Try: maybe 106496 includes the "flatten" epilogue conversion buffer C tile: C tile 128x256 fp16 = 65536B — too big. Half? no.

Alternatively the pipeliner may use cp.async with only the loads needing buffering; maybe B is loaded via TMA? sm89 no TMA (that's Hopper). Hmm.

Let's try assuming smem = (num_stages-1)*(A+B) + 8192 where 8192 is something constant-ish like barriers/scratch. For bf16 128x128x64: A=128*64*2=16384, B=64*128*2=16384, sum 32768; (3-1)*32768=65536 +8192 = 73728 < 101376 → fits on sm89. fp32 128x128x32: A=128*32*4=16384,B=32*128*4=16384; same 73728 fits.

So with formula smem=(num_stages-1)*(A+B)+slack, bf16 and fp32 originals fit sm89, only fp16 (128x256) needs reduction. But we can't be sure of slack. Use a conservative estimate with generous margin, e.g. estimate = num_stages*(A+B) (my naive) which is an over-estimate: bf16 gives 98304 ≤ 101376 → keep original. That matches conclusion if actual 73728. Good — both formulas keep bf16 original on sm89.

But if actual bf16 on sm89 exceeds 101376? With formula (stages-1)*(A+B)+8192 = 73728, safe. I think it's fine. Also add try/except OutOfResources fallback for safety on real GPU.

Now for fp16 on sm89/sm86: need config with (naive estimate) ≤ 101376. Options:
- Reduce BLOCK_SIZE_N to 128: A=128*64*2=16384, B=64*128*2=16384, estimate 3*32768=98304 ≤101376. Actual ~73728. 
- Or reduce stages to 2 with N=256: estimate 2*49152=98304; actual (1)*49152+8192=57344 fits. But changing num_stages changes accumulation order? num_stages only affects pipelining, not the K-loop order — tl.dot accumulates in the same order, so bit-identical. Changing BLOCK_N changes nothing about per-element math either. Changing BLOCK_SIZE_K would change accumulation order → must NOT change BLOCK_SIZE_K (accuracy/determinism concerns and "误差最多是原来的 1.2 倍" — changing K blocking changes rounding). So safest: only reduce BLOCK_SIZE_N (128x128x64) or num_stages. Keep BLOCK_SIZE_K=64.

Choose fp16 fallback: BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, stages=3, warps=8. Same as bf16 config. That's simple.

But wait: layout dependence. b transposed view changes strides but not tile sizes; smem same. So why does the task mention two layouts? Possibly because b transposed (stride_bk=1? actually nn.Linear weight is (N,K) contiguous → b = weight.T shape (K,N) with stride (1, K), i.e. column-major). The kernel handles arbitrary strides; smem same. Maybe mention layout to require selection depends on layout... but maybe the intended answer includes adjusting something for layout? Hmm, "启动参数只能由显卡、精度、布局决定" — parameters may depend on device/dtype/layout, not that they must. Layout might matter for swizzling but not smem. I'll include layout in the key anyway for safety? No need. But the health check compiles per card with parameters — layout independent is fine.

Hmm, but maybe there is a subtlety: with b transposed, Triton may choose a different smem layout requiring extra swizzle padding? Not significant. Keep it simple but include b's layout in a comment.

Also should we handle "A_LARGE/B_LARGE int64" — unchanged.

Now design implementation. Add helpers:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block


def _shared_memory_bytes(block_m, block_n, block_k, num_stages, elem_bytes):
    return num_stages * (block_m * block_k + block_k * block_n) * elem_bytes
```

Wait — but rule "不许调用 finfo" (no finfo). Use a dict for element size: {torch.bfloat16:2, torch.float16:2, torch.float32:4}. Or use a.stride element size via `a.element_size()` — that's a tensor method, allowed? It's not a PyTorch operator replacing the kernel. Probably fine but simpler: dict.

Config selection:

```python
def _pick_config(dtype, limit, transposed_b):
    base = _BASE_CONFIGS[dtype]  # original
    if _fits(base, dtype): return base
    # fallback: shrink N (and stages) keeping BLOCK_SIZE_K so K-order unchanged
    ...
```

Order of fallbacks: try (BM,BN,BK,stages) variants in order:
1. original
2. BN halved (128)
3. BN 128, stages 2
4. BN 64, stages 2? etc.

But careful: changing num_stages doesn't change numerics; changing BN doesn't; changing BM doesn't either (each output element's dot over K unchanged). Only BK changes numerics. So fallbacks only touch BM/BN/stages/warps. Good.

But also grid: for matmul_persistent the grid uses META so fine. For bmm, grid computed with config["BLOCK_SIZE_M"]/["BLOCK_SIZE_N"] — must be computed after config selection; it already is.

Also determinism note: changing BLOCK_SIZE_M/N doesn't affect per-element results since each output computed by single program with same K loop. Good.

Now the selection function must be deterministic and depend only on device/dtype(/layout). Implement:

```python
_MATMUL_ELEM_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}


def _base_config(dtype):
    if dtype == torch.bfloat16:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    if dtype == torch.float16:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    if dtype == torch.float32:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    raise ValueError(...)
```

Hmm but bmm raises ValueError with a specific message for unsupported dtype. We can keep that behavior: in bmm, if dtype not in map raise the same message. Let's structure: `_pick_config(dtype, limit)` raises ValueError if dtype unsupported? The bmm error message mentions bmm_batch_invariant. Keep bmm's own check first.

Candidate generation:

```python
def _config_candidates(dtype):
    base = _base_config(dtype)
    candidates = [base]
    for bn in (128, 64):
        for stages in (3, 2, 1):
            cfg = dict(base)
            cfg["BLOCK_SIZE_N"] = bn
            cfg["num_stages"] = stages
            candidates.append(cfg)
    # dedupe
```

Wait for fp16 base BN=256; shrinking to 128 then 64. For bf16/fp32 base BN=128; the loop starts at 128 which equals base but maybe different stages. Fine, dedupe by tuple.

Also maybe shrink BM if needed: add candidates with BM=64 too. Keep list moderate:

candidates order:
- base
- (BN, stages) in [(128,3),(128,2),(64,2),(64,1)]
- plus BM=64 variants: (64,128,3),(64,128,2)...

Let's produce a list programmatically:

```python
def _config_candidates(dtype):
    base = _base_config(dtype)
    seen = set()
    out = []
    def add(cfg):
        key = (cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"], cfg["GROUP_SIZE_M"], cfg["num_stages"], cfg["num_warps"])
        if key in seen: return
        seen.add(key); out.append(cfg)
    add(base)
    for block_m in (base["BLOCK_SIZE_M"], 64):
        for block_n in (base["BLOCK_SIZE_N"], 128, 64):
            for stages in (base["num_stages"], 2, 1):
                cfg = dict(base); cfg["BLOCK_SIZE_M"]=block_m; cfg["BLOCK_SIZE_N"]=block_n; cfg["num_stages"]=stages
                add(cfg)
    return out
```

Hmm order: for fp16 base (128,256,3) first, then (128,256,2), (128,256,1), then (128,128,3)... That prefers reducing stages before shrinking N. Which is better for performance? Reducing N to 128 keeps stages=3 → better pipelining, likely better perf than stages=2 with N=256. Actually for accuracy identical either way. Perf: unknown. Prefer shrinking N first (keeps 3-stage pipeline). Let's order: for block_n in (base_bn, 128, 64): for stages in (base_stages, 2, 1) — with block_m fixed at base. Then if still not fitting, add block_m=64 variants.

Selection:

```python
def _pick_config(dtype, smem_limit):
    elem = _ELEM_BYTES[dtype]
    for cfg in _config_candidates(dtype):
        if _smem_bytes(cfg, elem) <= smem_limit:
            return cfg
    return _config_candidates(dtype)[-1]
```

Check sm80 (166912): fp16 base estimate 147456 ≤ 166912 → base kept ✓ unchanged. sm90 ✓. sm89/86 (101376): fp16 base 147456 > limit; next (128,128,3): 3*(8192+8192)*2 = 98304 ≤ 101376 ✓. bf16 base 98304 ≤ limit → base kept (unchanged, good). fp32 base: 3*(128*32+32*128)*4 = 3*8192*4=98304 ≤ 101376 → kept.

Hmm but does the actual smem for bf16/fp32 base on sm89 fit? Estimated with my formula which is ≥ actual (assuming actual = (stages-1)*(A+B)+8192 = 73728). Fine.

But wait: does the transposed layout change smem? No.

Additionally wrap launches in try/except triton.runtime.errors.OutOfResources → retry with next-smaller candidate. To do that cleanly, generate the candidate list and loop launches. But careful: catching and relaunching is fine since kernel either fails to compile (no side effect) — safe.

Let me restructure _matmul_persistent_triton:

```python
    NUM_SMS = get_device_core_count()
    M, K = a.shape
    K, N = b.shape
    c = torch.empty(...)
    smem_limit = _shared_memory_limit()
    for config in _config_candidates(a.dtype):
        try:
            matmul_kernel_persistent[grid](..., **config)
            return c
        except triton.runtime.errors.OutOfResources:
            continue
    raise ...
```

Hmm, but grid closure defined before; fine. But careful: the "for config" loop with the last candidate raising — if all fail, we should raise the last error. Use:

```python
    last_err = None
    for config in candidates:
        try:
            launch
            return c
        except triton.runtime.errors.OutOfResources as err:
            last_err = err
    raise last_err
```

Does `triton.runtime.errors.OutOfResources` accessible? triton.runtime.errors is a module; `import triton` — does triton.runtime.errors get imported automatically? In Triton, `triton/runtime/errors.py` defines OutOfResources and it's imported by triton.runtime? Likely accessible as triton.runtime.errors.OutOfResources since triton.runtime.__init__ imports things... To be safe, catch by `except triton.runtime.errors.OutOfResources` but that could AttributeError if module not loaded. Alternative: `import triton.runtime.errors`? Rule 1 says only modify those top-level definitions; adding an import line at top might violate "别的一个字都不许动". Hmm. Could do inside function: not allowed to add imports? Adding an import statement inside the function is a change within an allowed definition. But risky? It's fine — allowed to add small functions and modify these. Actually safer: catch broad `Exception`? That could hide real errors. Better: define a helper:

```python
def _is_out_of_resources(err) -> bool:
    return type(err).__name__ == "OutOfResources"
```

and `except Exception as err: if not _is_out_of_resources(err): raise`. Hmm, but getattr restriction was about names; using type(err).__name__ is fine.

Actually `triton.runtime.errors` — I'm fairly confident it's accessible (triton.runtime package __init__ does `from .errors import ...`? In Triton 3.x, triton/runtime/__init__.py has `from .errors import OutOfResources, PtxError`? Let me recall... triton/runtime/errors.py exists; and triton/__init__.py? Many codebases do `from triton.runtime.errors import OutOfResources`. To access via attribute chain, the submodule must be imported. `import triton` triggers triton/__init__ which imports triton.runtime (jit etc.), and triton/runtime/__init__.py imports jit, autotuner... The autotuner module does `from ..runtime import ...`? Hmm. Safer to use the class-name check helper. But also OutOfResources might be raised... fine.

I'll do:

```python
def _is_out_of_resources(err: BaseException) -> bool:
    cls = type(err)
    while cls is not None:
        if cls.__name__ == "OutOfResources":
            return True
        cls = cls.__bases__[0] if cls.__bases__ else None
    return False
```

Simpler: `return type(err).__name__ == "OutOfResources"`. Keep simple with a small loop? Simple is fine.

Now also should the pre-selection use the estimate at all, given the try/except? Yes—health check compiles without GPU, so estimate must pick a fitting config. And the try/except handles mis-estimates.

One more concern: the health check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — meaning they'll run our selection function to get params then compile. Our selection calls torch.cuda.get_device_properties(0)... "不用显卡" — they presumably simulate. Our code uses only the allowed device-info APIs. Fine.

Also note the estimate margin: on sm89 fp16 we pick (128,128,64,stages3) estimate 98304 vs limit 101376 — margin only 3072 bytes by our estimate; actual ~73728. Good.

Now also should we consider that on sm89 the bf16 base at 98304 estimate is close to the 101376 limit — if actual exceeded, the try/except catches and we go to next candidate (128,128,2) then (128,128,1)... those exist in candidate list. Good.

Now write the code changes.

Change block 1: add helper functions after `is_gfx95_supported` (or before `_matmul_persistent_triton`). Insert new defs before `def _matmul_persistent_triton(`.

SEARCH anchor must be unique & verbatim. Use:

```
@triton.jit
def _matmul_persistent_triton(
```
Wait `_matmul_persistent_triton` is not decorated by @triton.jit in the file. Let me check: 

```
def _matmul_persistent_triton(
    a: torch.Tensor,
```

Yes it's a plain function. So anchor:

```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
```

Insert helpers before it.

Helpers:

```python
_MATMUL_ELEM_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}


def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block


def _matmul_config(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return {...}
    ...
    raise ValueError(f"Unsupported dtype {dtype} ...")
```

Hmm for matmul_persistent original code raises KeyError for unsupported dtype (configs[a.dtype]). Changing to ValueError changes behavior slightly; acceptable? Better to keep KeyError-ish? Let's keep a dict `_MATMUL_BASE_CONFIGS` and in _matmul_persistent_triton do `configs = _MATMUL_BASE_CONFIGS` then `if a.dtype not in configs: raise KeyError(a.dtype)`. Eh, simpler: helper returns None for unknown, and callers raise their own errors:

- _matmul_persistent_triton: `base = _matmul_base_config(a.dtype)`; if None: `raise KeyError(a.dtype)`. Hmm original raised `KeyError: torch.float8...` from configs[a.dtype]. Use that.
- bmm: keep its own ValueError check (already there) before calling helper.

Write:

```python
def _matmul_base_config(dtype):
    if dtype == torch.bfloat16:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    if dtype == torch.float16:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    if dtype == torch.float32:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    return None


def _config_smem_bytes(config, dtype):
    elem = _MATMUL_ELEM_BYTES[dtype]
    return (
        config["num_stages"]
        * (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"] + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"])
        * elem
    )


def _config_candidates(dtype, smem_limit):
    base = _matmul_base_config(dtype)
    if base is None:
        return []
    seen = set()
    out = []
    def _add(block_m, block_n, num_stages):
        cfg = dict(base)
        cfg["BLOCK_SIZE_M"] = block_m
        cfg["BLOCK_SIZE_N"] = block_n
        cfg["num_stages"] = num_stages
        key = (block_m, block_n, base["BLOCK_SIZE_K"], base["GROUP_SIZE_M"], num_stages, base["num_warps"])
        if key in seen:
            return
        seen.add(key)
        out.append(cfg)
    for block_n in (base["BLOCK_SIZE_N"], 128, 64):
        for num_stages in (base["num_stages"], 2, 1):
            _add(base["BLOCK_SIZE_M"], block_n, num_stages)
    for block_n in (base["BLOCK_SIZE_N"], 128, 64):
        for num_stages in (base["num_stages"], 2, 1):
            _add(64, block_n, num_stages)
    # keep only what fits, in order
    fitting = [c for c in out if _config_smem_bytes(c, dtype) <= smem_limit]
    if not fitting:
        fitting = [out[-1]]
    return fitting
```

Returning the whole fitting list lets the try/except walk down. Good.

Wait: `def _add` nested inside function — fine.

Note candidate list must not include anything that changes BLOCK_SIZE_K. ✓.

Then _matmul_persistent_triton body: replace configs dict + launch with:

```python
    NUM_SMS = get_device_core_count()
    M, K = a.shape
    K, N = b.shape
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)

    def grid(META):
        return (min(NUM_SMS, triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"]),),)

    candidates = _config_candidates(a.dtype, _shared_memory_limit())
    if not candidates:
        raise ValueError(f"Unsupported dtype {a.dtype} for matmul_persistent.")

    last_error = None
    for config in candidates:
        try:
            matmul_kernel_persistent[grid](..., **config)
            return c
        except Exception as error:
            if not _is_out_of_resources(error):
                raise
            last_error = error
    raise last_error
```

Hmm: `raise last_error` — if candidates nonempty, last_error set. Fine.

For bmm similarly, but grid computed from config — need to compute grid inside the loop using chosen config, and NUM_SMS fixed (unchanged: NUM_SMS = get_device_core_count(), grid = (min(NUM_SMS, num_tiles_total),)). Since BLOCK sizes change, num_tiles_total changes; that's fine (grid isn't a numerics parameter).

Now writing SEARCH blocks that are verbatim. Let's construct.

Block 1: insert helpers. SEARCH:

```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
```

This appears once (the definition). Yes; the call site is `_matmul_persistent_triton(a=a, ...)` different.

REPLACE: helpers + the same def lines.

Block 2: replace the configs dict + launch in _matmul_persistent_triton. SEARCH from `    configs = {` through `    )\n    return c`. Let me copy exactly:

```
    configs = {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float16: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
        torch.float32: {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        },
    }
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
        a,
        b,
        c,  #
        bias,
        M,
        N,
        K,  #
        a.stride(0),
        a.stride(1),  #
        b.stride(0),
        b.stride(1),  #
        c.stride(0),
        c.stride(1),  #
        NUM_SMS=NUM_SMS,  #
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        HAS_BIAS=bias is not None,
        **configs[a.dtype],
    )
    return c
```

That's unique (the bmm one differs). Good.

REPLACE with:

```
    candidates = _config_candidates(a.dtype, _shared_memory_limit())
    if not candidates:
        raise KeyError(a.dtype)

    # print(a.device, b.device, c.device)
    last_error = None
    for config in candidates:
        try:
            matmul_kernel_persistent[grid](
                a,
                b,
                c,  #
                bias,
                M,
                N,
                K,  #
                a.stride(0),
                a.stride(1),  #
                b.stride(0),
                b.stride(1),  #
                c.stride(0),
                c.stride(1),  #
                NUM_SMS=NUM_SMS,  #
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                HAS_BIAS=bias is not None,
                **config,
            )
            return c
        except Exception as error:
            if not _is_out_of_resources(error):
                raise
            last_error = error
    raise last_error
```

Block 3: bmm. SEARCH the config dict through launch. Let me copy from the file:

```
        # Use fixed kernel configuration for determinism
        configs = {
            torch.bfloat16: {
...
        }

        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

        # Grid: limit by NUM_SMS for persistent kernel approach
        num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
            N, config["BLOCK_SIZE_N"]
        )
        num_tiles_total = B * num_tiles_per_batch
        grid = (min(NUM_SMS, num_tiles_total),)

        bmm_kernel_persistent[grid](
            a,
            b,
            c,  #
            B,
            M,
            N,
            K,  #
            a.stride(0),
            a.stride(1),
            a.stride(2),  #
            b.stride(0),
            b.stride(1),
            b.stride(2),  #
            c.stride(0),
            c.stride(1),
            c.stride(2),  #
            NUM_SMS=NUM_SMS,  #
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            **config,
        )

        return c
```

REPLACE:

```
        candidates = _config_candidates(dtype, _shared_memory_limit())
        if not candidates:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(_MATMUL_ELEM_BYTES.keys())}"
            )

        # Grid: limit by NUM_SMS for persistent kernel approach
        last_error = None
        for config in candidates:
            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                N, config["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)

            try:
                bmm_kernel_persistent[grid](
                    a,
                    ...
                    **config,
                )
                return c
            except Exception as error:
                if not _is_out_of_resources(error):
                    raise
                last_error = error

        raise last_error
```

Good.

Note: b transposed layout — nothing changes; but let's double check whether the kernel handles b strides fine — yes.

One consideration: sm_86 (3090) limit stated 101376 — actually 3090 has 100KB optin (102400?) but whatever, use given.

Also `_shared_memory_limit` for AMD uses shared_memory_per_block.

Potential issue: health check "不用显卡" — our helpers call torch.cuda.get_device_properties(0) which needs a GPU; they said they'd simulate per card. Fine.

Also should the estimate maybe add a small safety margin? The estimate num_stages*(A+B)*elem is already ≥ Triton's actual in the known case. Keep.

Let me double check fp32 config on sm89: BLOCK_K=32, estimate 98304 ≤ 101376 → keep original. Actual: (3-1)*(16384+16384)+8192=73728. Fits. ✓

fp16 on sm89: pick (128,128,64,stages3,warps8): same as bf16. ✓

Everything good. Also note determinism: BLOCK sizes don't change per-element accumulation. ✓

Write the answer concisely with the three blocks.

For `_is_out_of_resources`, define:

```python
def _is_out_of_resources(error: BaseException) -> bool:
    return type(error).__name__ == "OutOfResources"
```

Good.

Also `_MATMUL_ELEM_BYTES` referenced in bmm error message — defined at module level in helpers block.

Let me write final blocks carefully with exact indentation (4 spaces inside functions; bmm body is nested inside `if a.ndim == 3 ...` so 8 spaces).

Check bmm SEARCH exact text including `        config = configs.get(dtype)`. Yes.

Now the helper insertion REPLACE must reproduce the def lines.