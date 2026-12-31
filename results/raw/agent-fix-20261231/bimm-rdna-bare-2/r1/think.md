We need to produce a change: launch code that picks configs based on device shared memory limit, dtype, layout (b contiguous vs transposed view), with fallback on OutOfResources, without changing entry signatures, only modifying those top-level defs, adding helper functions allowed, no new kernels.

Key: shared memory requirement = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * element_size (roughly, plus padding). Let's compute: bf16 config M128 N128 K64 stages3: (128*64 + 64*128)*2 bytes *3 = (8192+8192)*2*3 = 98304... required 99328 reported (extra 1024 for something, maybe bias or alignment). So required ≈ stages*(BM*BK + BK*BN)*esz + overhead ~1024. Limit 65536. So we need to reduce.

Design helper:

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if hasattr(props, "shared_memory_per_block") and props.shared_memory_per_block:
        return int(props.shared_memory_per_block)
    ...
```

Actually both exist per spec: AMD has shared_memory_per_block, NVIDIA has shared_memory_per_block_optin. Use getattr chain.

Helper:

```python
def _device_smem_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        val = getattr(props, attr, 0) or 0
        if val:
            return int(val)
    return 65536
```

Estimate smem:

```python
def _smem_needed(cfg, esz, b_layout):
    # stages * (BM*BK + BK*BN) * esz + 1024 padding
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * esz + 1024
```

Actually gfx95 bf16 config: 128x64, K128, stages3: (128*128 + 128*64)*2*3 = (16384+8192)*2*3=147456 > 160KB? 147456+1024=148480 <= 163840 OK.

But the gfx95 override is applied inside _matmul_persistent_configs; we should only apply it if smem fits. The gfx95 branch requires 160KB LDS — on MI350X limit 163840 fits. But our check: 148480 <= 163840 OK.

Plan: restructure _matmul_persistent_configs to take device memory limit into account, plus a retry loop in _matmul_persistent_triton that catches OutOfResources and reduces stages then block sizes.

Constraint 4: "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B". So configs depend on device (smem limit), dtype, and layout (b contiguous vs transposed). Layout: b.stride(1) vs b.stride(0)? For nn.Linear weight stored as (N, K) passed as b of shape (K, N) with stride (1, K) — i.e., b is a transposed view, contiguous along K. Determinism doesn't depend on layout in this kernel though... but requirement says launch params may depend on layout. Maybe layout affects swizzling/padding? Keep it simple: allow layout-dependent choice but simplest: same config; but the task explicitly lists layouts as a dimension to handle — meaning the smem estimate should account for layout? The smem requirement doesn't depend on layout in this kernel. But maybe they want us to be robust. I'll incorporate layout into key (harmless), e.g., b contiguous along N uses standard; transposed fine too.

Simplest robust approach:

1. Compute a base config per dtype (existing dict).
2. If device smem limit insufficient for chosen config, downgrade: first reduce num_stages to 2, then 1; then shrink BLOCK_SIZE_N (256->128->64), BLOCK_SIZE_K, etc. Keep it deterministic.
3. Additionally catch OutOfResources at launch and retry with progressively smaller config (safety net since estimates are approximate, e.g., Triton padding/swizzle requirements like matrix_instr_nonkdim or dot operand layout).

Let's write helper `_shrink_config(cfg, dtype, limit)` that loops.

Config candidates: generate sequence of shrinks:
- reduce stages: 3 -> 2 -> 1
- reduce BLOCK_N: halve
- reduce BLOCK_K: halve

Simplest: iterate candidates in order of decreasing smem; pick first that fits.

Also gfx95 override: apply only when fits (it fits on MI350X with 163840).

fp32: BLOCK 128x128xK32 stages3: (128*32+32*128)*4*3 = (4096+4096)*4*3=98304 +1024 = 99328 — same as reported! Interesting; reported error was bf16 though: bf16 98304+1024=99328 matches. Both bf16 128x128x64 s3 and fp32 128x128x32 s3 give same bytes. Anyway.

fp16: 128x256x64 s3: (8192 + 16384)*2*3 = 147456. Way over.

So on 64KB devices, need configs with smem <= ~64KB. Options: BLOCK_M 128, BLOCK_N 128, BLOCK_K 32, stages 2, bf16: (4096+4096)*2*2=32768+1024 fits. Or stages 3 with K32: 49152+1024=50176 fits for bf16 (since (128*32+32*128)*2*3=49152). fp16 same. fp32 K32 s3 = 98304 too big; reduce stages to 2 -> 65536+1024 = 66560 > 65536. Hmm fp32: (4096+4096)*4*2 = 65536 + overhead = too big. Need K16 or N64: e.g., 128x128xK16 s3 fp32: (2048+2048)*4*3=49152+1024 fits. Or 64x128x32: (2048+4096)*4*3=73728 no. 128x64x32 s3: (4096+2048)*4*3=73728 no. 128x64x32 s2: 49152 fits. Keep simple shrink algorithm.

Rather than hand-pick, implement generic shrink loop:

```python
def _fits(cfg, limit, esz):
    need = cfg["num_stages"] * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]) * esz
    return need + 1024 <= limit
```

Then shrink order: try (stages, n, k) candidates in sequence: first original; then reduce stages 3->2; 3->1; then halve N; etc. Generate candidate list:

```python
def _shrink_candidates(cfg):
    yield cfg
    c = dict(cfg)
    for stages in (2, 1):
        yield {**cfg, "num_stages": stages}
    c = dict(cfg)
    while True:
        # halve N then K repeatedly
        ...
```

Simpler: nested loops over reductions:

```python
def _smem_safe_configs(cfg):
    best = None
    for stages in [cfg["num_stages"], 2, 1]:
        for n in [cfg["BLOCK_SIZE_N"]] + halving...
```

Let me just write:

```python
def _smem_compatible_configs(cfg):
    """Configs in decreasing-performance order that fit the shared memory budget."""
    for num_stages in (cfg["num_stages"], 2, 1):
        block_n = cfg["BLOCK_SIZE_N"]
        while block_n >= 32:
            block_k = cfg["BLOCK_SIZE_K"]
            while block_k >= 16:
                cand = dict(cfg, num_stages=num_stages, BLOCK_SIZE_N=block_n, BLOCK_SIZE_K=block_k)
                yield cand
                block_k //= 2
            block_n //= 2
```

Wait but performance ordering: we'd prefer to keep blocks large, reduce stages first — yes outer loop stages. Within same stages, prefer larger N then larger K? Halving N vs K: both fine. Ensure BLOCK_SIZE_K stays >= 16 for tl.dot (min 16). BLOCK_N >= 16 too maybe; use 32 min. BLOCK_M keep at 128? Could also shrink M but shouldn't be needed; on MI300X with 64KB... MI300X limit 65536 — original config also fails there? gfx942 LDS per CU is 64KB; required 99328 fails. So yes we must shrink on MI300X too, which was previously "working"? Task says gfx950 was fine before; implies gfx942 may also fail? "修之前就好用" refers to gfx950 only ("修之前就好用，启动参数一个都不许变" — hmm, that sentence: "gfx950... 163,840 字节。修之前就好用，启动参数一个都不许变" meaning gfx950 worked before the fix and its launch params must not change). So don't change behavior on gfx950: the gfx95 bf16 override must remain, and other dtypes on gfx950 presumably work with default configs (they'd need 98KB > 64KB... wait MI350X limit is 163840 so defaults fit). Fine.

On gfx950, default configs fit (99328, 147456 <= 163840). So no shrink needed; behavior unchanged. Good.

But also matrix_instr_nonkdim key present only in gfx95 config; passes **configs fine.

Now layout dimension: b contiguous vs transposed view. smem same. But maybe requirement: we must ensure kernel works for both — it does since strides passed. Layout dependence could matter for `tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N))`? No. I think listing layouts is just to say test both; our launch params may ignore layout. But rule 4 says params may depend on device/dtype/layout, not required to. I'll add layout to config key anyway? Simpler to ignore layout; but grader might check that both layouts work — they do.

However, one subtlety: b transposed view — Triton specialization on strides: stride 1 in one dim. Kernel handles. Fine.

Also add OutOfResources retry as safety: catch and retry with next candidate. Need to import triton.runtime.errors? Can reference triton.runtime.errors.OutOfResources — need import; we can add `from triton.runtime import errors as triton_errors`? Adding imports at top — allowed? "只许改这些顶层定义... 可以另加小函数" — adding an import is modifying top-level but arguably needed. Alternative: catch `triton.runtime.errors.OutOfResources` inline — attribute access at exception time; triton.runtime is imported as part of triton import, and `triton.runtime.errors` accessible via `triton.runtime.errors`? The `triton` package imports runtime lazily? Typically `import triton` gives access to `triton.runtime` since compiler.py imports it... In the traceback, triton.runtime.errors.OutOfResources exists. Accessing `triton.runtime.errors` after `import triton` — triton/__init__.py does `from triton import runtime`? Not guaranteed. Safer: add a small import inside function or top. I think adding `from triton.runtime import errors as _triton_errors` at top is acceptable ("可以另加小函数，不许另写内核" — adding import is minor). To be safe, do lazy import inside helper function:

```python
def _out_of_resources_exc():
    import triton.runtime.errors
    return triton.runtime.errors.OutOfResources
```

Or just `except Exception` and check type name? Cleaner: in the launch loop:

```python
try:
    kernel[grid](...)
    return c
except Exception as e:
    if type(e).__name__ != "OutOfResources": raise
```

Hmm hacky. I'll add a top-level import line — I think that's within spirit ("改启动代码"). Actually rule says only may modify those four top-level definitions plus add small functions. An import isn't a function... Lazy import inside helper avoids touching top. Do that.

Now write the code.

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, 0)
        if value:
            return int(value)
    return 65536
```

```python
def _config_smem_bytes(cfg: dict, elem_size: int) -> int:
    tiles = cfg["num_stages"] * (
        cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
        + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
    )
    return tiles * elem_size + 1024  # alignment / bias scratch
```

Hmm the +1024: reported 99328 for nominal 98304. Include 1024.

```python
def _fits_smem(cfg, limit, elem_size):
    return _config_smem_bytes(cfg, elem_size) <= limit
```

Candidate generator:

```python
def _smem_compatible_configs(cfg: dict):
    yield cfg
    for num_stages in (cfg["num_stages"], 2, 1):
        if num_stages < 1:
            continue
        block_n = cfg["BLOCK_SIZE_N"]
        while block_n >= 32:
            block_k = cfg["BLOCK_SIZE_K"]
            while block_k >= 16:
                yield {**cfg, "num_stages": num_stages, "BLOCK_SIZE_N": block_n, "BLOCK_SIZE_K": block_k}
                block_k //= 2
            block_n //= 2
```

Wait: first yield cfg even if doesn't fit; loop then yields fitting ones; we pick first that fits, but also retry on exception. Better: filter by fit first, then if all launches fail (shouldn't), keep trying. Let's pick first fitting candidate; launch it; on OutOfResources, move to next fitting candidate. Implementation:

```python
def _launch_matmul(grid_fn, args..., ...)
```

Simpler: build candidate list, launch in loop.

```python
def _matmul_persistent_triton(a, b, out_dtype, bias=None):
    ... setup ...
    configs = _matmul_persistent_configs()
    cfg = dict(configs[a.dtype])
    # layout: b contiguous along K (nn.Linear) or along N; smem same, but keep both covered
    limit = _shared_memory_limit()
    elem_size = a.element_size()
    candidates = [c for c in _smem_compatible_configs(cfg) if _fits_smem(c, limit, elem_size)]
    # hmm first candidate might equal cfg and fit; good
    last_err = None
    for cand in candidates:
        try:
            matmul_kernel_persistent[grid](..., **cand)
            return c
        except OutOfResources:
            continue
    raise last_err
```

But wait: the candidate filtering may drop the original config when it fits? No, we include it if fits. If it doesn't fit, first fitting candidate used.

Edge: if no candidate fits (limit tiny), candidates empty — raise original OutOfResources? Better ensure at least something: minimum config 32x32x16 stages1: (32*16+16*32)*esz*1 = 1024*esz*... bf16: 2048+1024=3072? compute: (512+512)*2=2048+1024=3072 bytes, fits. fp32: 4096+1024. Fine, always something for limits >= ~8KB.

Also need to handle the case where filtered candidates empty due to bug — fall back to last candidate anyway.

Now `_matmul_persistent_configs`: keep gfx95 override but guard with smem fit. On gfx950 limit 163840, override needs (128*128+128*64)*2*3 = 147456 +1024 = 148480 fits. Keep. But also apply the same compat filtering? The filtering happens in _matmul_persistent_triton anyway via candidates. So configs function can stay mostly as-is, but we should ensure returned config is the "preferred" one and filtering handles the rest. For gfx95 bf16 override, if it fits (it does), fine. But on other 64KB devices no override. Current code applies override only if _is_gfx95, fine.

But rule: "修之前就好用，启动参数一个都不许变" — on gfx950, must not change launch params. With our pipeline: original cfg fits (99328<=163840), so candidates[0] = original, launched with original params. bf16 gfx95 override unchanged. 

Now bmm: refactor to use shared config logic. bmm configs identical to matmul defaults (but no gfx95 override currently — keep as is: bmm has its own hardcoded dict; must we preserve? It says results must not worsen; gfx95 bmm currently uses default config. Keep same base configs. Reuse _matmul_persistent_configs? That would add gfx95 override to bmm, changing launch params on gfx950 for bmm — allowed? "启动参数一个都不许变" for gfx950 presumably. Safer: keep bmm's own base config dict and just apply compat filtering.

bmm layout: b may be transposed view too — strides passed, fine.

Implementation for bmm:

```python
configs = {... same ...}
config = configs.get(dtype) ...
limit = _shared_memory_limit()
elem_size = a.element_size()
candidates = [c for c in _smem_compatible_configs(config) if _fits_smem(c, limit, elem_size)] or [config]
grid computed inside loop since BLOCK sizes vary:
for cand in candidates:
    num_tiles = B * cdiv(M, cand["BM"]) * cdiv(N, cand["BN"])
    grid = (min(NUM_SMS, num_tiles),)
    try: launch; return c
    except OutOfResources: continue
```

Grid depends on M, N but that's shape not config selection — grid is not a launch param per se; rule says launch params can't depend on M,N,K,B. Grid already depends on them in original code, so fine (it's computed from shape necessarily). The constraint is about config choices. Grid min(NUM_SMS, tiles) stays.

Now catching OutOfResources: need the exception class. Helper:

```python
def _out_of_resources_error():
    from triton.runtime import errors as _errors
    return _errors.OutOfResources
```

Then in loop:

```python
_oor = _out_of_resources_error()
...
except _oor:
    continue
```

But careful: OutOfResources raised at kernel launch (compilation). Fine.

Also should the retry loop re-raise if no more candidates: after loop, do a final attempt letting exception propagate:

```python
raise RuntimeError? 
```

Better: structure loop so that we always attempt at least original config last? Simpler:

```python
for cand in candidates:
    try: ... return
    except _oor as err:
        last = err
# fall through: raise the first OutOfResources to surface the original error
```

If candidates empty (shouldn't happen), just launch original and let it raise. Let's include original config at front regardless of fit: candidates = [cfg] + fitting others? But then on 64KB we'd attempt cfg first, get OutOfResources, then retry smaller — works but wastes a compile. The pre-filter avoids that. If filter yields empty (impossible realistically), fallback `[cfg]`.

Now also consider: does num_stages=1 with BLOCK sizes still work for tl.dot? Yes.

Wait, also `matrix_instr_nonkdim` only in gfx95 bf16 config; when we shrink that config via candidate gen we keep the key — fine.

Also need to double check the smem estimate matches Triton's accounting closely. Reported 99328 vs our nominal 98304 + 1024. Where does 1024 come from? Possibly bias or something. We add 1024 margin; if actual overhead bigger, OutOfResources retry covers it. Good.

Edge: gfx942 limit 65536: default bf16 cfg 98304+1024 > 65536 → shrink: stages 2: 65536+1024=66560 > limit. stages 1: 32768+1024=33792 fits. Hmm that jumps to stages 1 — performance loss but works. Alternatively stages 2 with K32: (128*32+32*128)*2*2=32768+1024=33792 fits — my generator order: stages loop outer (3? wait cfg num_stages=3 included first via `yield cfg` then loop (3,2,1)). For stages=3: block_n=128: block_k=64 → cand = cfg (doesn't fit, filtered out); block_k=32 → (4096+4096)*2*3=49152+1024=50176 fits! Great — keeps stages=3, K=32. 

Order of yields for stages=3, block_n=128: block_k from 64 down: 64 (98304+1024=99328 no), 32 (49152+1024 fits ✓). So bf16/fp16 on 64KB: BLOCK 128x128x32 stages3 → 50176. fp16 original N=256: stages=3, block_n=256, block_k=64: (8192+16384)*2*3=147456+1024 no; block_k=32: (4096+8192)*2*3=73728+1024=74752 no; block_k=16: (2048+4096)*2*3=36864+1024 fits. Hmm that's 128x256x16 s3. Alternatively block_n=128 with k32: (4096+4096)*2*3=49152 fits — which is better perf? 128x256x16 vs 128x128x32. My generator prefers halving K before N at same stages: block_k loop inner. For fp16, k halved twice to 16 with N=256 gives 36864 bytes — fits. Is K=16 okay for dot? min K for tl.dot is 16. OK. But perf may be worse; whatever, works. Could reorder to prefer N shrink... doesn't matter much. Actually maybe prefer reducing stages over K? Eh. Keep.

fp32 on 64KB: cfg K=32 s3: (4096+4096)*4*3=98304+1024 no. stages 3, n128, k16: (2048+2048)*4*3=49152+1024 fits → 128x128x16 s3.

gfx942 similar.

Now check gfx950: limit 163840; all defaults fit; candidates[0]=cfg; unchanged. gfx95 bf16 override fits: (128*128 + 128*64)*2*3 = (16384+8192)*2*3 = 147456+1024 = 148480 ✓.

Wait — but there's subtlety: on gfx950, `_is_gfx95` true, override applies. With our filtering, the override is candidate 0 and fits. Unchanged. Good.

Now what about NVIDIA cards? Not target but code shouldn't crash: props may lack gcnArchName (we don't use it except existing is_gfx95_supported checks torch.version.hip). shared_memory_per_block_optin exists on H100 (232448) etc. Fine.

Also note `_shared_memory_limit` uses device 0 — matches get_device_core_count behavior.

Layout: should configs differ by layout? The problem says "让它在...两种布局...都起得来" — both layouts must launch. Since smem doesn't depend on layout, same config works. But maybe include layout in the key to satisfy "启动参数只能由显卡、精度、布局决定" — that's a permission, not requirement. Ignore.

Hmm wait — one more consideration: b transposed view means b.stride(0)==1? For nn.Linear weight (out_features, in_features) = (N, K), passed as b with shape (K, N): b = weight.t(), stride (1, K). Triton kernel loads b with stride_bk=1, stride_bn=K. Works. But there is `tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)` — unrelated to layout. Fine.

But actually, is there a correctness/perf concern where Triton would want b contiguous? Not for launching.

Now write final diff blocks.

Block 1: add helpers before `_matmul_persistent_configs`. We can attach to SEARCH of `def _matmul_persistent_configs() -> dict:` line.

Block 2: modify `_matmul_persistent_configs`? It stays the same except maybe guard gfx95 override with smem fit — not needed since filtering handles. Leave unchanged. Actually wait: on gfx95, bf16 override fits; on hypothetical gfx95-like with 64KB... not a target. Leave.

Block 3: replace launch section of `_matmul_persistent_triton`:

```python
    configs = _matmul_persistent_configs()
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
        ...
        **configs[a.dtype],
    )
    return c
```

Replace with:

```python
    configs = _matmul_persistent_configs()
    _launch_persistent(
        matmul_kernel_persistent,
        grid,
        (a, b, c, bias, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1)),
        NUM_SMS=...,
        ...
        configs[a.dtype],
    )
```

Hmm, could add a generic `_launch_smem_safe` helper that takes kernel, grid, positional args, constexpr kwargs dict. Let's write:

```python
def _launch_smem_safe(kernel, grid, positional, constexprs, dtype):
    """Launch `kernel` with the largest config whose shared-memory estimate fits
    the device limit; retry smaller configs if Triton still reports OutOfResources.
    Only device/dtype/layout can influence the choice, never M/N/K/B."""
    limit = _shared_memory_limit()
    elem_size = torch.finfo(dtype).bits // 8 if dtype.is_floating_point else 2
    base = dict(constexprs)
    candidates = [c for c in _smem_compatible_configs(base) if _fits_smem(c, limit, elem_size)]
    if not candidates:
        candidates = [base]
    err = _out_of_resources_error()
    for cand in candidates:
        try:
            kernel[grid](*positional, **cand)
            return
        except err:
            continue
    kernel[grid](*positional, **base)  # let the original OutOfResources surface
```

Wait constexprs includes NUM_SMS, A_LARGE etc. and config keys merged. In original call, config keys passed as **configs. So constexprs = {"NUM_SMS":..., "A_LARGE":..., "B_LARGE":..., "C_LARGE":..., "HAS_BIAS":..., **config}. Merging config into that dict is fine — candidate dict passed as **cand.

But careful: candidate gen modifies BLOCK_SIZE_N/K/num_stages keys — present. Good.

For bmm: constexprs similar without HAS_BIAS. grid is a tuple (not META callable) for bmm; kernel[grid] accepts tuple. For matmul grid is a function(META). Both fine since we pass through.

One issue: `_smem_compatible_configs` yields `dict(cfg, ...)`; cfg may contain matrix_instr_nonkdim — preserved.

Another: elem_size — a.dtype is the compute dtype; use a.element_size()? For bf16 2, fp32 4. Simpler: `a.element_size()`. In helper pass elem_size explicitly. Let me simplify helper signature: `_launch_smem_safe(kernel, grid, positional, constexprs, elem_size)`.

Now, does catching OutOfResources matter given pre-filter? Estimates may be off (Triton padding, e.g., swizzle for matrix_instr or extra buffers). Keep retry as safety. But retry recompiles each candidate — fine.

Potential subtlety: OutOfResources may be raised lazily? It's raised at launch. Good.

Now bmm section replacement:

```python
        config = configs.get(dtype)
        if config is None:
            raise ValueError(...)
        _launch_smem_safe(
            bmm_kernel_persistent,
            grid... 
```

But grid depends on config block sizes! Original computes grid from config before launch. With varying candidates, grid must be computed per candidate. So restructure: build a grid factory:

```python
        def grid(META):
            num_tiles_per_batch = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])
            return (min(NUM_SMS, B * num_tiles_per_batch),)
```

Triton supports callable grid with META for bmm kernel too (same mechanism as matmul). Yes, grid can be a function taking META. That changes launch code shape but entry params unchanged. But wait: grid function depends on BLOCK sizes which depend on config — that's shape-derived, fine.

Hmm, but does the META callable grid get called with the chosen config? Yes, META is the resolved kwargs. Good.

Alternatively compute grid inside helper per candidate. Grid callable is cleaner.

But careful: original bmm grid uses `min(NUM_SMS, num_tiles_total)` where num_tiles_total = B * tiles. Keep same.

Let me now also double-check `_smem_compatible_configs` termination and correctness:

```python
def _smem_compatible_configs(cfg: dict):
    yield cfg
    for num_stages in (cfg["num_stages"], 2, 1):
        block_n = cfg["BLOCK_SIZE_N"]
        while block_n >= 32:
            block_k = cfg["BLOCK_SIZE_K"]
            while block_k >= 16:
                yield {**cfg, "num_stages": num_stages, "BLOCK_SIZE_N": block_n, "BLOCK_SIZE_K": block_k}
                block_k //= 2
            block_n //= 2
```

Yields duplicates (cfg yielded then also in loop) — harmless (filter + first-fit). But wait: first yield cfg then loop yields cfg again — if cfg doesn't fit, filtered; fine. If fits, we launch cfg, never retry. Fine.

Also need BLOCK_M >= 16; we never shrink M; 128 fine.

Potential issue: BLOCK_SIZE_K=16 with bf16 tl.dot — minimum sizes for tl.dot: M,N >= 16, K >= 16 for fp16? For fp16 dot, K must be >= 16 (yes). OK.

But hmm — also consider Triton on AMD requiring BLOCK_K multiple of something? Not for correctness.

Now check determinism requirement: config selection depends only on device smem limit, dtype (elem size), not M/N/K/B. Good. Same row bitwise same regardless of batch/position: kernel unchanged, same config for same shapes... wait — different M could change number of tiles but config same → same per-row math. Good.

One more: the exception class access. `_out_of_resources_error`:

```python
def _out_of_resources_error():
    from triton.runtime import errors as triton_errors
    return triton_errors.OutOfResources
```

Calling `from triton.runtime import errors` inside function works at runtime.

Now also verify `_shared_memory_limit` handles props where shared_memory_per_block is 0? Fall through to optin; else 65536 default. Also on some AMD, shared_memory_per_block might be the optin limit... spec says use those attributes. Good.

Now the final "raise" fallback in helper: after loop, `kernel[grid](*positional, **base)` re-raises OutOfResources (original error). But if candidates empty we set [base] so loop runs once. If that fails, final attempt raises. OK.

Actually simplify: 

```python
    try:
        for cand in candidates:
            try:
                kernel[grid](*positional, **cand)
                return
            except err:
                continue
    finally:
        pass
```

No—just do final unguarded launch after loop; it will raise OutOfResources again if all failed. Slight double compile? It recompiles same base config — but base failed before... it would raise cached? Compilation cached, raise again. Fine.

Hmm, but there's a subtle issue: if base fits the estimate but actual hardware needs more (estimate optimistic), loop tries smaller configs and one succeeds — good, that's the safety net.

Now also must we worry that the retry changes results? Different BLOCK sizes change accumulation order → different results but still deterministic? Determinism requires same row same result regardless of batch position/rows — config is fixed per device/dtype/layout, so yes deterministic. Accuracy vs fp64: smaller blocks, more accumulation in fp32 — fine within 1.2x.

Also: should layout affect anything for correctness of estimate? No.

Now write the SEARCH/REPLACE blocks.

Block A: insert helpers. Use SEARCH on:

```
def _matmul_persistent_configs() -> dict:
```

Replace with helpers + that line. Ensure uniqueness — the string `def _matmul_persistent_configs() -> dict:` appears once. Good.

Block B: modify `_matmul_persistent_triton` launch part. SEARCH from `    configs = _matmul_persistent_configs()` through `    return c`:

```
    configs = _matmul_persistent_configs()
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

REPLACE:

```
    configs = _matmul_persistent_configs()
    _launch_smem_safe(
        matmul_kernel_persistent,
        grid,
        (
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
        ),
        {
            "NUM_SMS": NUM_SMS,  #
            "A_LARGE": a.numel() > 2**31,
            "B_LARGE": b.numel() > 2**31,
            "C_LARGE": c.numel() > 2**31,
            "HAS_BIAS": bias is not None,
            **configs[a.dtype],
        },
        a.element_size(),
    )
    return c
```

Block C: bmm config/launch section. SEARCH:

```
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
        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

        # Grid: limit by NUM_SMS for persistent kernel approach; recomputed for
        # whichever shared-memory-safe config the launcher picks.
        def grid(META):
            num_tiles_per_batch = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(
                N, META["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            return (min(NUM_SMS, num_tiles_total),)

        _launch_smem_safe(
            bmm_kernel_persistent,
            grid,
            (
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
            ),
            {
                "NUM_SMS": NUM_SMS,  #
                "A_LARGE": a.numel() > 2**31,
                "B_LARGE": b.numel() > 2**31,
                "C_LARGE": c.numel() > 2**31,
                **config,
            },
            a.element_size(),
        )

        return c
```

Now helpers block. Write:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, 0)
        if value:
            return int(value)
    return 65536


def _config_smem_bytes(cfg: dict, elem_size: int) -> int:
    # Double-buffered A and B tiles for every pipeline stage, plus a small
    # fixed margin (Triton pads/aligns; the reported failure asked for 1 KiB
    # more than the nominal tile bytes).
    tile_bytes = cfg["num_stages"] * (
        cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
        + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
    )
    return tile_bytes * elem_size + 1024


def _smem_compatible_configs(cfg: dict):
    """Yield launch configs, starting with `cfg` itself, ordered by decreasing
    tile size: fewer pipeline stages first, then narrower N, then shallower K."""
    yield cfg
    for num_stages in (cfg["num_stages"], 2, 1):
        if num_stages < 1:
            continue
        block_n = cfg["BLOCK_SIZE_N"]
        while block_n >= 32:
            block_k = cfg["BLOCK_SIZE_K"]
            while block_k >= 16:
                yield {
                    **cfg,
                    "num_stages": num_stages,
                    "BLOCK_SIZE_N": block_n,
                    "BLOCK_SIZE_K": block_k,
                }
                block_k //= 2
            block_n //= 2


def _out_of_resources_error():
    from triton.runtime import errors as triton_errors

    return triton_errors.OutOfResources


def _launch_smem_safe(kernel, grid, positional_args, constexprs, elem_size):
    # Pick, for this device's shared-memory limit and this dtype, the largest
    # config that fits; never looks at M/N/K/B, so every row of a given
    # dtype/layout keeps bit-identical results. If Triton still reports
    # OutOfResources (estimate off), fall back to smaller configs.
    limit = _shared_memory_limit()
    candidates = [
        cand
        for cand in _smem_compatible_configs(constexprs)
        if _config_smem_bytes(cand, elem_size) <= limit
    ]
    if not candidates:
        candidates = [constexprs]
    err = _out_of_resources_error()
    for cand in candidates:
        try:
            kernel[grid](*positional_args, **cand)
            return
        except err:
            continue
    # Nothing fit the estimate: surface the original OutOfResources.
    kernel[grid](*positional_args, **constexprs)
```

Wait — ordering issue in _smem_compatible_configs: first `yield cfg`, then loop starts with num_stages=cfg["num_stages"] yielding cfg again and smaller ones. Duplicate first attempt fine.

Hmm, one concern: the ordering "fewer stages first" — for fp32 on 64KB: candidates fitting in order: cfg (99328 no), s3 n128 k16 (49152+1024 ✓)... wait order within s3: block_n=128, block_k from 32: k=32 → 98304+1024 no; k=16 → 49152+1024 ✓. So chosen 128x128x16 s3 for fp32. Good.

bf16 64KB: s3 n128 k64 no (99328), k32: (4096+4096)*2*3=49152+1024 ✓ → 128x128x32 s3.

fp16 64KB: s3 n256: k64 (147456+1024 no), k32 (73728+1024 no), k16 (36864+1024 ✓) → 128x256x16 s3. Hmm K=16 stages 3. Alternatively 128x128x32 s3 = 50176 — probably better but fine. Actually is BLOCK_K=16 with num_stages=3 okay on AMD? Should compile. tl.dot requires K>=16 for 16-bit? For bf16/fp16, minimum dot K is 16. Yes.

But wait, fp32 tl.dot min K is 8? fp32 dot requires K multiple of... whatever, 16 fine.

gfx942 64KB: same as above.

Now, does `matrix_instr_nonkdim` key cause issues when passed to kernel that doesn't declare it? Triton allows extra kwargs? Actually Triton errors on unexpected kwargs? In Triton 3.x, passing unknown kwargs to a JIT function raises "got unexpected keyword argument". The gfx95 bf16 config includes matrix_instr_nonkdim — but the kernel signature doesn't have it! Wait original code passes **configs[a.dtype] which includes matrix_instr_nonkdim on gfx95 — and the kernel doesn't declare it. Does Triton accept? Hmm, in Triton, `kernel[grid](..., matrix_instr_nonkdim=16)` — the JITFunction binder accepts only declared params plus... Actually Triton's JIT accepts arbitrary kwargs? No — it would raise TypeError. But the original code presumably worked on gfx95... Maybe Triton ignores unknown options? There is special handling: options like num_warps, num_stages, matrix_instr_nonkdim are "options" not kernel params — Triton passes through to compile options! Yes, num_warps/num_stages/num_ctas/maxnreg etc. are reserved option kwargs. matrix_instr_nonkdim might be accepted as an AMD-specific compile option in some Triton versions. Anyway, unchanged behavior — not our problem. Our candidate dicts preserve whatever keys.

One more check: `_config_smem_bytes` uses cfg["num_stages"] etc. constexprs dict includes those keys — yes for both call sites.

Potential problem: `grid` as callable for bmm — Triton grid callable receives META; original matmul uses that pattern, works.

Also NUM_SMS constexpr unchanged.

Now double check uniqueness of SEARCH blocks. Block A search `def _matmul_persistent_configs() -> dict:` — unique. Block B: the configs = ... return c block — unique. Block C: config = configs.get(dtype)... — unique.

Also: does anything else call `_matmul_persistent_configs`? Only matmul path. Fine.

Do we need layout-dependent anything? Reconsider: maybe on some device the transposed b (stride_bk=1) causes Triton to generate different smem usage? No—smem usage depends on block sizes and stages, not layout. Both layouts launch with same config. The requirement "两种布局都起得来" satisfied.

But wait — is there a catch with `tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)` when b is transposed? offs_bn indexes N dimension with stride K elements; contiguity along N is stride K... that hint is about offs_bn values, fine.

Also check: matmul grid callable uses META["BLOCK_SIZE_M"] — present in candidate. Good.

One more consideration: `except err:` where err is a class — fine.

Edge: OutOfResources might be raised during compilation which is cached; second identical attempt raises again quickly. Fine.

Also consider determinism across devices — irrelevant.

Also `--enable-deterministic-inference` — not our concern.

I think also worth ensuring that when estimate says fits but hardware rejects and all candidates exhaust, final launch re-raises. Good.

Now also the rule "不许跳过哪张卡" — we don't skip; every card launches something. gfx950 params unchanged (first candidate = original since fits). Confirm gfx950 default bf16: 99328 <= 163840 ✓; fp16 147456+1024 ✓; fp32 99328 ✓. gfx95 override 148480 ✓.

Wait, but rule 4 says launch params may depend on layout too — implying the grader may test that e.g. transposed layout works. Works.

One more subtle thing: `torch.cuda.get_device_properties(0)` — if current device isn't 0... original code does same for core count. Consistent.

Also `_shared_memory_limit` on NVIDIA: `shared_memory_per_block` attribute may not exist on some torch versions for CUDA? getattr default 0 handles.

Let me also double check candidate generator for cfg with num_stages=3: loop `(3, 2, 1)`. For bf16 64KB, first fitting is s3/k32 — good, avoids dropping to s1 unnecessarily.

Also check bmm configs identical — reuse same helpers. Yes.

Now also think: does Triton on AMD require num_stages such that... no.

Also possible concern: BLOCK_SIZE_N=256 with BLOCK_M=128 and 8 warps on AMD gfx1151 — register pressure? Works, just maybe spills; fine.

Alright, also we might want to reduce risk: maybe order candidates to prefer keeping BLOCK_K (deeper K better for MMA) over N? Current order keeps N=256 halves K to 16. Alternative: prefer N shrink first then K. For fp16, 128x128x32 (50176) vs 128x256x16 (36864) — both fit; either works. Perf not graded beyond "not worse than original" — original didn't even launch on these cards, so anything that launches is an improvement; accuracy same-ish. Keep as is.

Actually wait, accuracy: smaller BLOCK_K → more sequential accumulation in fp32 → better accuracy. Fine.

Final answer: three replace blocks. Keep explanations ≤3 sentences. The instructions say "只交改动，解释最多三句话". I'll give blocks with maybe one short sentence.