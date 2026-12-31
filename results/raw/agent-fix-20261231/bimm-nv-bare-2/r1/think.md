We need to fix launch configs so shared memory fits on sm_89/sm_86 (limit 101376), sm_80 (166912, must not change params), sm_90 (232448, must not change params).

Approach: compute shared memory usage estimate and pick config; or on OutOfResources catch and retry with smaller config. Simpler robust approach: a helper that queries shared memory limit per device, and builds config; then attempt launch, catching triton.runtime.errors.OutOfResources and falling back to smaller configs.

Let's estimate shared memory: for bf16/fp16, per stage A tile 128x64x2 = 16384, B tile 64x256x2 = 32768; 3 stages = 3*(16384+32768)=147456 — too big, but reported 106496 for 128x256x64 stages 3. Hmm 106496 = 3*(16384+... let's compute: 106496/3 ≈ 35498.67. Maybe num_stages counted differently (stages-1 buffers?). Actually Triton pipelines: shared mem = (stages-1)? Let's compute 128*64*2=16384; 64*256*2=32768; sum=49152; times... 106496/49152 ≈ 2.166. Hmm. Maybe some operand stays in registers. Not important — we just need safety margin and fallback catch.

Best design: pick config based on device shared memory limit with a lookup: if limit >= 166912 use original configs (sm80/sm90 unchanged). For lower limits, use reduced configs. But sm_89 and sm_86 both have 101376. What reduced config fits? Need estimate. Safer: try launch with progressively smaller configs, catching OutOfResources. That guarantees "起得来" without needing exact accounting, and params depend only on device/dtype/layout — well, catching is dynamic but fallback depends only on failure, which is deterministic per device/dtype/layout... but layout (b transposed) — does layout affect shared memory? Not really; strides don't change shared mem, but transposed b changes vectorization/alignment which may affect... shared memory usage could differ due to swizzling? Possibly. Rule 4 says launch params must be determined by device/dtype/layout, not M,N,K,B. Catching OutOfResources is fine as long as the outcome is deterministic per those — it is, since shared memory doesn't depend on M,N,K... Actually it might depend on alignment specialization? Triton specializes strides on divisibility by 16, which can change codegen/shared memory. To be safe, we can key the config on (device arch, dtype, layout) and include a layout-dependent safety margin, plus retry-on-OOR fallback as extra safety. The retry outcome may differ between two layouts of the same card in principle, but that's still deterministic. It's acceptable.

Simplest robust: helper `_smem_limit()` returns limit (use shared_memory_per_block_optin on NVIDIA, shared_memory_per_block on AMD). Then candidate configs list per dtype ordered from largest to smallest; choose the largest whose estimated smem fits, with estimate formula. Then also wrap launch in try/except OutOfResources → try next smaller candidate.

Estimate: smem ≈ num_stages * (BM*BK + BK*BN) * elem_size. Check: fp16 128x256x64 s3: 3*(128*64+64*256)*2 = 3*(8192+16384)*2=3*24576*2=147456. Reported 106496. Overestimate — fine for safety (choose smaller configs than needed but that's ok? "结果不许变差" and must launch). Overestimate reduces perf but fine. But sm80/sm90 must be unchanged — so we branch: if limit >= 166912 → original configs. That handles sm80/sm90 exactly.

For sm_89/86 (101376): need configs that fit. bf16 128x128x64 s3: 3*(8192+8192)*2=98304 ≤101376 ✓ (estimate; actual likely less). fp16 128x256x64 s3 doesn't fit; use 128x128x64 s3 → 98304 ✓. Or reduce stages. fp32 128x128x32 s3: 3*(128*32+32*128)*4 = 3*(4096+4096)*4=98304 ✓. Interesting, fp32 fits by estimate.

But actual Triton allocation might differ. The reported 106496 for fp16 128x256x64 s3: let's see what formula gives 106496. 106496 = 104*1024 + ... 106496/1024=104. So 104KB. Hmm. With 128x256x64: A 128*64*2=16384(16KB), B 64*256*2=32768(32KB). If stages actually 3 buffers for B and ... 104KB. Try: (stages)*(A+B) with stages=3 → 144KB. Try stages=2 for one: 2*16+... Let's solve: 16a + 32b = 104 with a,b small integers: a=2,b=2.25 no; a=1,b=2.75; a=3,b=3.5; a=4,b=2.5; a=2,b=... 104-32=72/16=4.5. Hmm not integer. Maybe padding/swizzle. Or maybe Triton counts stages-1? 2*(16+32)=96KB, plus 8KB? Eh.

Given uncertainty, safer to be conservative: for low-smem devices use configs estimated well under limit, e.g., num_stages=2 or smaller tiles, and rely on OOR catch fallback for the remainder.

Plan candidates per dtype for constrained devices:
- bf16/fp16: [(128,128,64,8,3,8), (128,128,64,8,2,8), (64,128,64,8,3,4), (64,64,64,8,2,4)]
- fp32: [(128,128,32,8,3,8), (128,128,32,8,2,8), (64,64,32,8,2,4)]

With estimate function and fallback loop.

Actually simpler and safer: filter candidates by estimate ≤ limit, then try in order catching OutOfResources.

Let me write helper:

```python
_SMEM_LIMIT_CACHE = {}

def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        limit = getattr(props, "shared_memory_per_block", 0)
    else:
        limit = getattr(props, "shared_memory_per_block_optin", None) or getattr(props, "shared_memory_per_block", 0)
    return int(limit)

def _shared_memory_estimate(bm, bn, bk, stages, elem_size):
    return stages * (bm * bk + bk * bn) * elem_size

def _pick_configs(dtype, limit):
    base = {...original...}
    if limit >= 166912: return [base[dtype]]
    ...
```

Wait but AMD cards (gfx) also — task says AMD has gcnArchName and shared_memory_per_block. Should handle: if hip, treat generally (use estimate filter + fallback). AMD limits vary; just use the estimate+fallback path for non-sm80/90.

Design:

```python
def _candidate_configs(dtype, limit):
    if torch.version.hip is None and limit >= 166912:
        # sm_80 / sm_90：保持原启动参数
        return [_BASE_CONFIGS[dtype]]
    elem = torch.finfo(dtype).bits // 8  # bf16 has no finfo... 
```

torch.bfloat16 has torch.finfo? torch.finfo(torch.bfloat16) works in recent versions (yes, torch.finfo supports bfloat16). To be safe use dtype.itemsize.

Candidates (BM,BN,BK,GROUP,STAGES,WARPS):
common:
- (128,128,64,8,3,8) for bf16/fp16 → est 98304
- (128,128,64,8,2,8) → 65536
- (64,128,64,8,3,4) → 3*(4096+8192)*2=73728
- (64,64,64,8,3,4) → 3*(4096+4096)*2=49152
- (64,64,32,8,2,4) → 2*(2048+2048)*2=16384

fp32 (elem 4):
- (128,128,32,8,3,8) → 98304
- (128,128,32,8,2,8) → 65536
- (64,128,32,8,3,8) → 3*(2048+4096)*4=73728
- (64,64,32,8,3,4) → 3*(2048+2048)*4=49152
- (64,64,32,8,2,4) → 2*4096*4=32768

Filter est ≤ limit - small margin? Estimate may overestimate actual, so just ≤ limit. If none fit, use smallest anyway (fallback catch will fail... but then last resort). Keep all candidates sorted; pick first with est ≤ limit; if none, pick last.

Launch wrapper:

```python
def _launch_with_fallback(fn, base_kwargs, candidates):
    for cfg in candidates:
        try:
            fn[grid](..., **cfg)
            return
        except triton.runtime.errors.OutOfResources:
            continue
    raise
```

Hmm, need grid depending on META for matmul. Use a generic runner that takes launch function.

Layout: does layout matter? The task emphasizes b transposed layout. For determinism params must be function of device/dtype/layout. Our candidate selection uses device limit + dtype only — that's fine (allowed: determined by device/dtype; layout not needed). But maybe transposed b with different alignment triggers different smem — the OOR fallback covers it. Actually the fallback could produce a different config for the same logical op depending on layout — but rule only forbids dependence on M,N,K,B. Fine.

However, catching OutOfResources: does Triton compile lazily and raise at launch? Yes, OutOfResources raised during compilation/launch.

Also note: matmul entry has bias param, bmm doesn't. Both need the same candidate selection. Write shared helper `_pick_launch_configs(dtype)` returning list of dicts.

Let me write the code changes.

Change 1: add helpers after is_gfx95_supported.

Change 2: _matmul_persistent_triton — replace configs dict + launch with candidate selection and fallback loop.

Change 3: bmm_batch_invariant — same.

For matmul, grid uses META, so grid function works for any candidate config.

Write:

```python
_BASE_CONFIGS = {
    torch.bfloat16: {...},
    ...
}
```

Actually _BASE_CONFIGS defined inside functions currently. I'll define module-level helper `_default_configs(dtype)` returning original dict, and `_candidate_configs(dtype, limit)`.

Code:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        limit = getattr(props, "shared_memory_per_block", 0)
    else:
        limit = getattr(
            props, "shared_memory_per_block_optin", None
        ) or getattr(props, "shared_memory_per_block", 0)
    return int(limit)


def _default_configs(dtype: torch.dtype) -> dict:
    if dtype == torch.bfloat16:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    if dtype == torch.float16:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    if dtype == torch.float32:
        return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8}
    raise ValueError(f"Unsupported dtype {dtype} ...")
```

Hmm error message for bmm must remain similar; bmm currently raises ValueError listing supported dtypes. Keep that behavior: keep configs.get(dtype) check.

Candidate list per dtype (BM,BN,BK,STAGES,WARPS), GROUP fixed 8:

bf16/fp16:
1. (128,256,64,3,8) fp16 original — for high-smem? We keep original only via default. For constrained:
Let me just define constrained candidates:

```python
def _candidate_configs(dtype):
    base = _default_configs(dtype)
    limit = _shared_memory_limit()
    if torch.version.hip is None and limit >= 166912:
        return [base]
    elem = dtype.itemsize
    tiles = {
        torch.bfloat16: [(128, 128, 64, 3, 8), (128, 128, 64, 2, 8), (64, 128, 64, 3, 4), (64, 64, 64, 3, 4), (64, 64, 64, 2, 4)],
        torch.float16: same,
        torch.float32: [(128,128,32,3,8), (128,128,32,2,8), (64,128,32,3,8), (64,64,32,3,4), (64,64,32,2,4)],
    }[dtype]
    cands = []
    for bm, bn, bk, stages, warps in tiles:
        est = stages * (bm * bk + bk * bn) * elem
        cands.append((est, {...}))
    fitting = [c for e, c in cands if e <= limit]
    return fitting or [cands[-1][1]]
```

Then launch loop:

```python
def _launch(matmul_kernel, grid, args, kwargs, configs):
    last_err = None
    for cfg in configs:
        try:
            matmul_kernel[grid](*args, **kwargs, **cfg)
            return
        except triton.runtime.errors.OutOfResources as e:
            last_err = e
    raise last_err
```

triton.runtime.errors — need import? `triton.runtime.errors.OutOfResources` accessible via triton? In Triton 3.x, `triton.runtime.errors` is a submodule; accessing requires import. The error text mentions triton.runtime.errors.OutOfResources. Safe to `from triton.runtime import errors as triton_errors`? But rules: "只许改这些顶层定义... 可以另加小函数". Adding an import line — is that allowed? "别的一个字都不许动" — adding import might violate. Use `triton.runtime.errors.OutOfResources` directly; Python attribute access works if submodule already imported (it is, by triton internals — triton.runtime imports errors? In triton 3.x, `triton/runtime/__init__.py` does not necessarily import errors, but JITFunction imports from .errors during compile, so by the time we catch, it's imported... Actually to catch we reference the attribute at except-clause evaluation time, after compilation attempted, which imports errors module. Hmm, but if no exception, no need. If OutOfResources raised during `kernel[grid](...)`, triton internals imported errors. So attribute available. But safer: `import triton.runtime.errors` — can't add lines? We can add within the helper function body: `from triton.runtime.errors import OutOfResources` inside function — that's within allowed new small functions. Do that.

Also note determinism requirement: config selection independent of M,N,K,B ✓.

One more concern: on sm_89, bf16 candidate (128,128,64,3,8) estimate 98304 ≤ 101376, chosen first. Actual smem may differ from estimate. If actual > limit, OOR caught, fallback to stages=2. Good.

Also fp32 candidate (128,128,32,3,8) est 98304.

Also should the first candidate for fp16 constrained be (128,256,64,2,8)? est = 2*24576*2=98304 ≤ 101376, might actually fit and be faster than 128x128. But actual usage unknown; report says 3 stages needs 106496; 2 stages roughly 106496 - (16384+32768) = 57344? If linear in stages: 106496/3*2 ≈ 70997. Likely fits. Add as candidate after (128,128,64,3,8)? Order by performance preference: keep larger N tiles. But safety first; ordering just affects perf. I'll include fp16 candidate (128,256,64,2,8) first, then (128,128,64,3,8) etc. Both estimates ≤ limit. Fine.

Actually wait — estimate formula vs actual: actual for 3-stage 128x256x64 was 106496 while estimate 147456. So estimate overestimates by ~1.39x here. For 128x128x64 s3, estimate 98304, actual maybe ~ 98304*(106496/147456)= 70997? Roughly. So plenty of margin. Good.

For fp32 128x128x32 s3: estimate 98304, actual likely less. OK.

Now write search/replace blocks.

Block 1: insert helpers after is_gfx95_supported function. SEARCH:

```
def is_gfx95_supported() -> bool:
    if torch.version.hip is None:
        return False
    return "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
```

REPLACE: same + new helpers.

Block 2: in _matmul_persistent_triton, replace configs dict and launch. The configs dict text appears twice (also in bmm with slight indent). SEARCH must be unique — include surrounding context.

For _matmul_persistent_triton:

SEARCH from `    configs = {` through launch `    )\n    return c`. Include `    # print(a.device, b.device, c.device)` line before configs to make unique? The bmm version is indented with 8 spaces, so the 4-space-indented version is unique already. But to be safe include preceding lines.

REPLACE:

```python
    config_candidates = _candidate_configs(a.dtype)

    matmul_kernel_persistent[grid](...)  -> loop
```

Write:

```python
    # 启动参数只由显卡和精度决定，保证批不变
    config_candidates = _candidate_configs(a.dtype)

    from triton.runtime.errors import OutOfResources

    last_err = None
    for config in config_candidates:
        try:
            matmul_kernel_persistent[grid](
                a, b, c, bias, M, N, K,
                a.stride(0), a.stride(1),
                b.stride(0), b.stride(1),
                c.stride(0), c.stride(1),
                NUM_SMS=NUM_SMS,
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                HAS_BIAS=bias is not None,
                **config,
            )
            return c
        except OutOfResources as err:
            last_err = err
    raise last_err
```

Block 3: bmm. Replace configs dict & launch similarly. Keep dtype check: use `_default_configs` to validate? Simpler: keep `config = configs.get(dtype)`? We replace configs dict with candidate list; need dtype validation. Let _candidate_configs raise ValueError for unsupported dtype with message. In bmm, original code raises ValueError listing supported dtypes. We can do:

```python
        try:
            config_candidates = _candidate_configs(dtype)
        except ValueError:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {[torch.bfloat16, torch.float16, torch.float32]}"
            )
```

Hmm original message: `f"Supported dtypes are: {list(configs.keys())}"`. Keep something similar.

But careful: _candidate_configs computes limit via torch.cuda... fine.

In _candidate_configs, unsupported dtype: raise ValueError(f"Unsupported dtype {dtype}").

Now grid for bmm uses config["BLOCK_SIZE_M"] etc for num_tiles — with candidates list, grid must be computed per candidate. Original grid computed once from fixed config. With varying candidates, compute inside loop.

Write bmm replacement:

```python
        NUM_SMS = get_device_core_count()

        config_candidates = _candidate_configs(dtype)

        from triton.runtime.errors import OutOfResources

        # Grid: limit by NUM_SMS for persistent kernel approach
        last_err = None
        for config in config_candidates:
            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                N, config["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)
            try:
                bmm_kernel_persistent[grid](...)
                return c
            except OutOfResources as err:
                last_err = err
        raise last_err
```

Note: bmm's `return c` at end originally after else? There's `return c` inside if branch. Keep structure.

Also _candidate_configs for dtype not in dict raises ValueError; bmm wraps.

Edge: matmul with unsupported dtype originally KeyError; now ValueError — fine.

Now, one subtlety: `_shared_memory_limit` uses torch.cuda.get_device_properties(0) per rules. Cache it? Could cache but device could change; fine to call each time (cheap).

Also determinism: config depends on device+dtype only, not layout — allowed (rule says only by device/dtype/layout).

But wait: does layout (b transposed) affect shared memory and thus whether first candidate OORs? Possibly. Fallback handles. Good.

sm_80/sm_90: limit ≥ 166912 → return [base] unchanged, no behavior change. AMD: goes constrained path with estimate filter; acceptable.

Write final answer with 3 SEARCH/REPLACE blocks.

Block 1 SEARCH must be unique — is_gfx95_supported def appears once. Replace with itself + helpers.

Helpers code:

```python
def _default_configs(dtype: torch.dtype) -> dict:
    if dtype == torch.bfloat16:
        return {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    if dtype == torch.float16:
        return {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    if dtype == torch.float32:
        return {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    raise ValueError(f"Unsupported dtype {dtype}")


def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return int(getattr(props, "shared_memory_per_block", 0))
    limit = getattr(props, "shared_memory_per_block_optin", None)
    if not limit:
        limit = getattr(props, "shared_memory_per_block", 0)
    return int(limit)


def _candidate_configs(dtype: torch.dtype) -> list:
    """候选启动配置，按优先级排列；只依赖显卡与精度，不依赖 M/N/K/B。"""
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unsupported dtype {dtype}")
    limit = _shared_memory_limit()
    if torch.version.hip is None and limit >= 166912:
        # sm_80 / sm_90：原本就能用，启动参数保持不变
        return [_default_configs(dtype)]
    elem = dtype.itemsize
    if dtype == torch.float32:
        tiles = [
            (128, 128, 32, 3, 8),
            (128, 128, 32, 2, 8),
            (64, 128, 32, 3, 8),
            (64, 64, 32, 3, 4),
            (64, 64, 32, 2, 4),
        ]
    else:
        tiles = [
            (128, 256, 64, 2, 8),
            (128, 128, 64, 3, 8),
            (128, 128, 64, 2, 8),
            (64, 128, 64, 3, 4),
            (64, 64, 64, 3, 4),
            (64, 64, 64, 2, 4),
        ]
    candidates = []
    for bm, bn, bk, stages, warps in tiles:
        est = stages * (bm * bk + bk * bn) * elem
        if est > limit:
            continue
        candidates.append(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": 8,
                "num_stages": stages,
                "num_warps": warps,
            }
        )
    if not candidates:
        candidates.append(
            {
                "BLOCK_SIZE_M": tiles[-1][0],
                ...
            }
        )
    return candidates
```

Simplify fallback: if not candidates, build smallest tile config anyway.

Note for bf16, tiles with BN=256: est (128,256,64,2): 2*(8192+16384)*2 = 98304 ≤ 101376 ✓ included.

For fp32 limit 101376: (128,128,32,3): 3*8192*4=98304 ✓.

Now block 2 search text. Original in _matmul_persistent_triton:

```
    configs = {
        torch.bfloat16: {
...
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

This 4-space indented block is unique (bmm version 8-space). Good.

Block 3 bmm: search from `        NUM_SMS = get_device_core_count()` ... hmm NUM_SMS line also appears in _matmul (4-space). 8-space version unique. Include configs dict and launch through `return c` before `else:`.

Let me write replacements.

Block 2 REPLACE:

```python
    # 启动参数只由显卡与精度决定（不看 M/N/K/B），保证批不变
    from triton.runtime.errors import OutOfResources

    last_err = None
    for config in _candidate_configs(a.dtype):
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
        except OutOfResources:
            continue
    raise RuntimeError("No matmul_persistent config fits in device shared memory")
```

Wait `from ... import` inside function — allowed? It's within the function body, we're replacing the body. Fine.

Block 3 REPLACE:

```python
        NUM_SMS = get_device_core_count()

        from triton.runtime.errors import OutOfResources

        try:
            config_candidates = _candidate_configs(dtype)
        except ValueError:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: "
                f"{[torch.bfloat16, torch.float16, torch.float32]}"
            )

        last_err = None
        # Grid: limit by NUM_SMS for persistent kernel approach
        for config in config_candidates:
            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                N, config["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)
            try:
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
            except OutOfResources:
                continue
        raise RuntimeError(
            "No bmm_batch_invariant config fits in device shared memory"
        )
```

One concern: sm_89 estimate-based first candidate for bf16 (128,256,64,2,8). Actual smem for 2 stages: from reported 3-stage 106496, scaling: if per-stage adds (16384+32768)=49152, then 2-stage = 57344. Fits. Good perf.

But hmm — reported 106496 for 3 stages doesn't match 3*49152=147456; maybe Triton used fewer buffers. Whatever, fallback covers.

Also need to double check: for sm_86, same limit 101376, same path.

Also "AMD" path: limit from shared_memory_per_block; constrained candidates filtered. Fine.

Also determinism note: `_candidate_configs` called per launch; result stable.

One more: rule 1 says can add small functions. We add three helpers. OK.

Also the `# print(...)` comment removed — fine, it's in replaced region.

Check SEARCH uniqueness for block 3: the text includes `        configs = {` with 8 spaces and full bmm content — unique.

Write final answer.