We need to design a shared-memory-aware config selection. Constraint: only modify those four top-level defs, can add small helpers, no new kernels, entry signatures unchanged. Config must depend only on device, dtype, layout — not M,N,K,B. Must fit in 65536 bytes LDS.

We need to estimate shared memory usage of the persistent kernel. With num_stages=3, shared memory = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * sizeof(dtype)... Actually Triton pipelines both a and b loads through shared memory. So LDS ≈ num_stages * (BM*BK + BK*BN) * elem_size.

Check failing case: bf16, BM=128, BN=128, BK=64, stages=3: 3*(128*64 + 64*128)*2 = 3*(8192+8192)*2 = 3*16384*2 = 98304. Plus ~1024 overhead → 99328. Matches the error. Good, formula confirmed (plus 1024 bytes extra maybe for something). So LDS = stages*(BM*BK+BK*BN)*esize + 1024.

fp16 config: BM=128,BN=256,BK=64,stages=3: 3*(8192+16384)*2 = 3*24576*2=147456. Way over.
fp32: BM=128,BN=128,BK=32,stages=3: 3*(4096+4096)*4 = 3*8192*4=98304. Over.

So need to fit into 65536 - reserve. Use limit = shared_memory_per_block (65536). Available = limit - 1024 (or safety margin).

Design: for each dtype, candidate configs list ordered from best (largest tiles) to safest; pick first that fits, computed from device limit.

gfx950 has 163840, so original configs fine there.

Also must ensure num_warps etc. Layout: b transposed view changes strides but not LDS usage — same shared memory. So layout only matters maybe for coalescing, but requirement says config may depend on layout; doesn't require it. But wait: does layout affect anything for correctness of shared memory? No. But maybe for b transposed (stride_bk = N... nn.Linear weight is (N,K) so b is (K,N) view transposed, stride_bk=1, stride_bn=K). Doesn't affect LDS. So we can ignore layout, but the task explicitly mentions it — perhaps just to say it must work. Fine.

Also the "matrix_instr_nonkdim": 16 extra key for gfx950 bf16 config — keep.

Also need OutOfResources fallback: catch triton.runtime.errors.OutOfResources and retry with reduced config. Add a retry with smaller num_stages / smaller BK.

Determinism: fixed config per (device,dtype,layout) — fine.

Precision: reducing BK slightly changes accumulation order → error changes. K accumulation: tl.dot accumulates in fp32 over k_tiles; changing BLOCK_SIZE_K changes summation order within dot? tl.dot internally does the K-dim reduction; with BK=64 vs 32 the order of adding partial products differs → result differs but error vs float64 reference should be comparable (fp32 accumulate). The requirement error ≤ 1.2x of original — likely fine since accumulation is fp32 either way. Reducing BLOCK_SIZE_N/M doesn't change numerics. Reducing num_stages doesn't change numerics (pipelining). So prefer reducing num_stages first, then BK? Reducing BK changes split-K order... Actually with BK smaller, each tl.dot sums fewer terms, but the accumulator adds sequentially — order changes. Error magnitude similar; fp32 accumulation error is tiny either way. Safer: reduce num_stages and reduce BLOCK_SIZE_K in steps of powers of 2? Let's build candidate ladder.

Simplest robust approach: compute LDS for a config, and shrink. Write helper:

def _smem_bytes(cfg, elem_size):
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * elem_size

Wait, does Triton also store the accumulator in shared? No, registers. Bias load not via shared. So formula holds, plus small overhead (1024 observed). Use margin of 2048.

Candidate generation: take base config, generate fallbacks by reducing num_stages (3→2→1) then reducing block sizes. But keep it simple and deterministic.

Let me define per-dtype ordered candidates for 64KB:

bf16 base: BM=128, BN=128, BK=64, stages=3 → 99328. Reduce stages: 2 → 65536+... 2*16384*2=65536 exactly + overhead → still over (65536 limit, overhead 1024 → fail). stages=1 → 32768, fits but slow. Alternatively BK=32, stages=2: 2*(8192+... BM*BK=128*32=4096, BK*BN=32*128=4096) = 2*8192*2=32768, fits nicely. Or BM=64,BN=128,BK=64,stages=3: 3*(4096+8192)*2=73728 over. BM=64,BN=64,BK=64,stages=3: 3*8192*2=49152 fits.

Rather than hand-tune, write generic shrinker:

def _fits(cfg, limit, elem):
    return _smem(cfg, elem) + 1024 <= limit

def _pick_config(cfg, limit, elem):
    if fits: return
    # try lowering num_stages
    for stages in (cfg stages -1 ... 1): ...
    # then shrink BK by half until 32, and BN/BM by halving.

Simplest ladder: generate list of candidate configs by successive shrink operations, pick first that fits:

candidates:
1. base
2. stages-1 (while >1)
3. shrink BK to BK//2 (keep stages) — changes numerics slightly
Hmm. Order preference: reducing num_stages doesn't change numerics → try first. For bf16 base 99328: stages 2 → 66560 >65536, stages 1 → 33792 fits but perf bad. Maybe better to shrink BK first? Numerics change though. Error tolerance 1.2x — fp32 accumulation, fine either way.

Let me handcraft per-dtype safe configs to be safe and performant:

For 64KB, bf16: BM=128, BN=64, BK=64, stages=3: 3*(8192+4096)*2 = 73728 over. BM=64,BN=128: same 73728. BM=64,BN=64,BK=64,s3: 49152 ok. Or BM=128,BN=128,BK=32,s2: 2*8192*2=32768 ok. Or BM=128,BN=128,BK=64,s1: 33792 ok.

Hmm what about stages=2 with BK=48? Non-power-of-2 BK bad.

Choose: bf16 → BM=64, BN=128, BK=64, stages=2: 2*(4096+8192)*2=49152 ok. Or keep M=128: BM=128,BN=64,BK=64,s2: 2*(8192+4096)*2 = 49152 ok.

fp16 base BM=128,BN=256,BK=64,s3 = 147456. Need ≤ ~64512. Options: BM=64,BN=128,BK=64,s2: 2*(4096+8192)*2=49152 ok. Or BM=128,BN=128,BK=32,s2=32768.

fp32 base BM=128,BN=128,BK=32,s3=98304. Need: BM=128,BN=128,BK=32,s2: 2*8192*4=65536 exactly +overhead → fail. s2 with BK=16? dot needs K≥16 for fp32? tl.dot supports K=16 min? For fp32 dot, minimum dims 16x16x16. BK=16, s2: 2*(128*16+16*128)*4=2*4096*4=32768 ok. Or BM=64,BN=128,BK=32,s2: 2*(2048+4096)*4=49152 ok. Or BM=128,BN=64,BK=32,s2 same 49152. Or s1: 32768 with full tiles.

Simpler: write a generic shrink function and also catch OutOfResources with progressive retry, halving num_stages/BLOCK sizes until fits. Let's write:

def _shared_memory_bytes(cfg, elem_bytes):
    return (
        cfg["num_stages"]
        * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"])
        * elem_bytes
    )

def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None) or getattr(props, "shared_memory_per_block_optin", None)
    return int(limit)

def _fit_config(cfg, limit, elem_bytes, extra=2048):
    # progressively shrink
    ...

Implement shrink sequence: try (stages, bk_mult, block_mult) combos in an order: first reduce num_stages to 2, 1; then reduce BK (÷2), then reduce BLOCK_N (÷2), BLOCK_M (÷2). Actually let's just generate a list of candidates by trying stages in [orig, orig-1, ..., 1]? But for bf16 99328, stages=1 gives 33792 which fits but wasteful; meanwhile BK halving with stages=3 gives 3*(4096+4096)*2=49152 fits and keeps 3 stages. Which is better perf? Probably BK=32 with 3 stages beats BK=64 with 1 stage. Order: shrink BK first, then stages? But BK shrink changes numerics. The rule says error ≤1.2x vs float64 — fine.

Let me just produce final safe configs per dtype explicitly with a generic verification, plus retry fallback. Deterministic and simple:

def _matmul_persistent_configs() -> dict:
    base = {...original...}
    if _is_gfx95: override bf16 as before (128,64,128,s3 → smem 3*(128*128+128*64)*2 = 3*(16384+8192)*2=147456 ≤ 163840-2048 ok)
    limit = _device_shared_memory_limit()
    for dtype, cfg in base.items():
        if _shared_bytes(cfg, esize) + 2048 > limit: cfg = _shrink(cfg, ...)
    return

_shrink: candidates ordered:
1. stages-1
2. BK//2 (with original stages)
3. both
4. BN//2 ...
Simplify: iterate over shrink factors:

def _shrink_config(cfg, limit, elem):
    best = None
    # enumerate: num_stages in range(cfg stages,0,-1), bk in [BK, BK//2, BK//4], bn in [BN, BN//2, BN//4], bm similar
    That's 3*3*3*3=81 combos; pick the one that fits with largest "area"? Deterministic tie-break. Overkill but fine? Keep simpler ladder.

I'll write explicit ladder:

def _shrink_for_shared_memory(cfg, limit_bytes, elem_bytes):
    if _fits(cfg, limit, elem): return cfg
    for stages in (2, 1):  # try lower stages first (no numeric change)
        cand = {**cfg, "num_stages": stages}
        if fits: return cand
    for bk_div in (2, 4):
        cand = {**cfg, "BLOCK_SIZE_K": cfg["BLOCK_SIZE_K"]//bk_div, "num_stages": 3}
        if fits: return cand
    ... then shrink N and M ...
    raise

Check each dtype with limit 65536, margin 2048 (usable 63488):

bf16: base s3 99328+? fit check uses computed bytes only; let me include margin. base 99328 > 63488. stages=2: 65536 > 63488 fail. stages=1: 32768 fits → chosen. Hmm, 1 stage is bad perf. Better ordering: BK halving before dropping to 1 stage? Order: stages in (2,), then BK halving with stages 2 then 3... Let me design better: candidate list:

[(s3, bk), (s2, bk), (s3, bk/2), (s2, bk/2), (s1,bk), (s3, bk/2, bn/2)...]

For bf16: s3 99328 fail; s2 65536 fail (limit 65536, need ≤63488 — actually 65536 > 63488 fail, and also > limit-1024); s3 bk/2=32: 3*(4096+4096)*2=49152 fits ✓. Good: BM128 BN128 BK32 s3.

fp16: base s3 147456 fail; s2 98304 fail; s3 bk/2=32: 3*(4096+8192)*2=73728 fail; s2 bk/2: 2*12288*2=49152 fits ✓. BM128 BN256 BK32 s2 → 49152 ok.

fp32: base s3 98304 fail; s2 65536 fail; s3 bk/2=16: 3*(2048+2048)*4=49152 fits ✓. BK=16 for fp32 dot — allowed? tl.dot requires K≥16 for all. fp32 dot on AMD may decompose. BK=16 fine.

Alternatively for fp32 maybe shrink BN better, but fine.

But is BK=16 going to hurt? acceptable. Also could shrink BN instead: s3 BN/2=64: 3*(4096+2048)*4=73728 fail; s2 BN/2: 2*6144*4=49152 fits. Meh, either.

Now margin: is 1024 overhead enough? Observed required 99328 vs formula 98304 → overhead 1024. To be safe use margin 2048. With candidates above, chosen configs have bytes 49152, well under. Also stages=2 bf16 would be 65536 which is > limit anyway. Good.

Additionally catch OutOfResources at launch and retry with a smaller config (e.g., shrink stages to 1 and BK/2) as a belt-and-braces. Add to both entries.

Also gfx95 (163840): limit 163840, all original configs fit, so no change — gfx950 keeps working (bf16 override 147456+2048 ≤163840 ok; fp16 147456 ok; fp32 98304 ok). Good.

Layout dependence: not needed for LDS; but the problem says launch params may depend on layout. It doesn't require using layout. But maybe mention? Just don't use it. Actually wait — maybe they intend something: b transposed view means stride_bk=1 (K contiguous)? For nn.Linear weight (out_features, in_features) = (N, K), b = weight.t() → shape (K,N), strides (1, K). So b is K-major, i.e., b[k,n] contiguous along k. The kernel loads b tile (BK, BN) with stride_bk=1, stride_bn=K — loads strided along n. This affects performance but not shared memory. So no functional difference. Fine.

But hold on — does Triton's shared memory allocation depend on strides? No, block shapes fixed. So config depends only on dtype+device. Acceptable ("只能由显卡、精度、布局决定" — it's a permission not obligation).

Now implement. Also bmm uses its own configs dict — same selection needed. I'll factor: make _matmul_persistent_configs return dict and have bmm use it (bmm's configs identical to _matmul_persistent_configs base, except gfx95 override? Original bmm configs don't have gfx95 override). Hmm, changing bmm to use _matmul_persistent_configs would change gfx95 bf16 config for bmm — gfx950 was "fine before". Changing config might change numerics? bf16 gfx95 config BK=128 vs 64 changes accumulation order → results differ but still within tolerance presumably. Safer: keep bmm's own dict but run through same shrinker.

Plan edits:

Edit 1: add helper functions before _matmul_persistent_configs (can add small functions). Add:

def _device_shared_memory_limit() -> int: ...
def _config_shared_memory_bytes(cfg, elem_bytes) -> int: ...
def _fit_config_to_shared_memory(cfg, elem_bytes, limit=None) -> dict: ...
def _elem_bytes(dtype) ...

Edit 2: _matmul_persistent_configs: after building (and gfx95 override), apply fitting loop over all dtypes.

Edit 3: _matmul_persistent_triton: wrap launch with try/except OutOfResources retry with reduced config.

Edit 4: bmm: replace inline configs dict usage with the shared fitting logic; wrap launch similarly.

Let me write code.

Helper:

def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        val = getattr(props, attr, None)
        if val:
            return int(val)
    return 65536

def _smem_bytes(config: dict, elem_bytes: int) -> int:
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * elem_bytes
    )

def _fits_smem(config, elem_bytes, limit) -> bool:
    return _smem_bytes(config, elem_bytes) + 2048 <= limit

def _shrink_for_shared_memory(config, elem_bytes, limit) -> dict:
    if _fits_smem(config, elem_bytes, limit):
        return dict(config)
    base_stages = config["num_stages"]
    for stages in range(base_stages, 0, -1):
        cand = {**config, "num_stages": stages}
        if _fits_smem(...): return cand
    # halve K then N then M with original stages
    for key in ("BLOCK_SIZE_K", "BLOCK_SIZE_N", "BLOCK_SIZE_M"):
        for _ in range(3):
            cand = {**config, key: max(config[key] // 2, 16), "num_stages": ...}
Hmm careful ordering. Let me write straightforward ladder:

    candidates:
    - stages from base-1 down to 1 (keep blocks)
    - stages=2, BK/2; stages=2, BK/4 ...
    
Simplify implementation: nested loops over (stages_desc, bk_div) etc:

def _shrink_for_shared_memory(config, elem_bytes, limit):
    if fits: return
    for bk_div in (1, 2, 4):
        for stages in range(min(config["num_stages"], 3), 0, -1):
            for bn_div in (1, 2, 4):
                for bm_div in (1, 2, 4):
                    cand = {...}
                    if fits: return cand
    raise RuntimeError

Order: prefer keeping full blocks and stages, shrink BK first? Earlier I decided for bf16: (bk_div1, s3) fail, (bk_div1, s2) fail(65536+2048>65536), then (bk_div2, s3)=49152 fits. Good. fp16: (1,s3) fail,(1,s2) 98304 fail,(2,s3) 73728 fail,(2,s2) 49152 fits. fp32: (1,s3) 98304 fail,(1,s2) 65536 fail (65536+2048 > 65536), (2,s3): BK=16 → 3*(2048+2048)*4=49152 fits. Good.

But min block sizes: BK//4=16 for fp32 base 32 → 8 < 16, clamp min 16? tl.dot min K is 16. Clamp at 16? BK base 32, /4 = 8 → clamp to 16? Just clamp max(...,16) for all: BM,BN min 16, BK min 16. Fine.

Wait for fp32, BK/2=16 ok.

Also matrix_instr_nonkdim key for gfx95 — keep dict as is; our shrink copies all keys, fine. On gfx95 limit is 163840 so no shrink happens anyway.

Elem bytes: config dtype → torch.finfo? Use a.dtype.itemsize. a.dtype == b.dtype; out dtype may differ but shared memory uses inputs. Use a.itemsize.

Now the launch retry: wrap in try/except triton.runtime.errors.OutOfResources; on failure, compute a conservative config (e.g., _shrink further: stages=1, BK=32→? ) and retry once. Simple:

try:
    launch(**configs[a.dtype])
except triton.runtime.errors.OutOfResources:
    cfg = {**configs[a.dtype], "num_stages": 1, "BLOCK_SIZE_K": min(configs[a.dtype]["BLOCK_SIZE_K"], 32), "BLOCK_SIZE_N": ..., ...}
    launch again.

Maybe just retry with num_stages=1 and half blocks. Keep small.

Since both entries need it, define helper `_launch_with_smem_fallback(launch_fn, config, elem_bytes)`? Simpler: define a helper that returns a "last resort" config:

def _last_resort_config(config):
    return {
        **config,
        "BLOCK_SIZE_M": min(config["BLOCK_SIZE_M"], 64),
        "BLOCK_SIZE_N": min(config["BLOCK_SIZE_N"], 64),
        "BLOCK_SIZE_K": min(config["BLOCK_SIZE_K"], 32),
        "num_stages": 1,
    }

smem worst: 1*(64*32+32*64)*4 = 16384 fp32. Fits anywhere.

Now write the edits.

Edit A: insert helpers after `_is_gfx95 = is_gfx95_supported()` or right before `_matmul_persistent_configs`. SEARCH block: the def _matmul_persistent_configs header line? Must be unique. Use:

def _matmul_persistent_configs() -> dict:
    configs = {

as SEARCH and prepend helpers.

Edit B: inside _matmul_persistent_configs, after gfx95 block, add fitting loop. SEARCH:

    if _is_gfx95:
        ...
        }
    return configs

Need exact text. The block:

    if _is_gfx95:
        # Measured on MI350X: ...
        configs[torch.bfloat16] = {
            ...
        }
    return configs

I'll SEARCH from "    return configs" — but that string may appear... only once in file? _matmul_persistent_configs has "return configs"; bmm has "config = configs.get(dtype)". "    return configs" appears once. But to be safe include preceding lines. SEARCH:

            "matrix_instr_nonkdim": 16,
        }
    return configs

REPLACE:

            "matrix_instr_nonkdim": 16,
        }

    limit = _shared_memory_limit()
    for dtype, config in configs.items():
        configs[dtype] = _shrink_for_shared_memory(config, a_dtype?...)

Wait elem bytes depends on dtype: torch.bfloat16→2, float16→2, float32→4. Use torch.finfo(dtype).bits // 8. torch.finfo(torch.bfloat16).bits works? I think yes (bf16 has finfo). Use getattr(torch.finfo(dtype), "bits", 16)//8. Simpler: {torch.bfloat16:2,...}[dtype] or dtype.itemsize — torch dtypes have .itemsize in recent versions (torch.float32.itemsize exists? torch.empty(0, dtype).element_size()). Use `torch.finfo(dtype).bits // 8`? For safety: `dtype.itemsize` — torch.dtype.itemsize exists since 1.10? Actually `torch.float32.itemsize` exists (returns 4). Yes, torch.dtype has itemsize attribute. Use that.

Edit C: in _matmul_persistent_triton, wrap launch:

    matmul_kernel_persistent[grid](
        ...
        **configs[a.dtype],
    )
    return c

Replace with try/except:

    config = configs[a.dtype]
    try:
        _launch_matmul(grid, config, ...)
    except OutOfResources:
        _launch with last resort

Need to duplicate the call args. Write:

    try:
        matmul_kernel_persistent[grid](
            a, b, c, bias, M, N, K, ..., **config)
    except triton.runtime.errors.OutOfResources:
        matmul_kernel_persistent[grid](
            ..., **_last_resort_config(config))

That's verbose but fine. Alternatively define <密钥> closure `_launch(cfg)`. Since we can add small functions but a nested def inside _matmul_persistent_triton is fine too (it's within allowed def). Let me write:

    config = configs[a.dtype]

    def _launch(kernel_config):
        matmul_kernel_persistent[grid](
            a, b, c, bias, M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            NUM_SMS=NUM_SMS,
            A_LARGE=..., B_LARGE=..., C_LARGE=...,
            HAS_BIAS=bias is not None,
            **kernel_config,
        )

    try:
        _launch(config)
    except triton.runtime.errors.OutOfResources:
        _launch(_last_resort_config(config))
    return c

Edit D: bmm — replace the configs dict with one built from the same base but without gfx95 override? Original bmm configs identical to base. Use:

        configs = _matmul_persistent_configs()
        config = configs.get(dtype)

But that brings gfx95 bf16 override to bmm on gfx950 — changes gfx950 bmm config from before. "修之前就好用" for gfx950 — it worked; changing config could alter numerics. The tolerance is 1.2x, likely fine, but safer to keep bmm configs separate and just shrink. Define helper `_base_bmm_configs()`? Or just shrink the inline dict:

        config = configs.get(dtype) ... then config = _shrink_for_shared_memory(config, dtype.itemsize)

Simplest: keep dict, after getting config, apply shrink, then try/except.

SEARCH in bmm:

        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

REPLACE: same plus shrink:

        config = configs.get(dtype)
        if config is None:
            raise ValueError(...)
        config = _shrink_for_shared_memory(config, dtype.itemsize, _shared_memory_limit())

Then wrap launch in try/except:

SEARCH:

        bmm_kernel_persistent[grid](
            ...
            **config,
        )

        return c

Replace with try/except.

Now _shrink_for_shared_memory signature: (config, elem_bytes, limit). Let me write helpers:

def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, None)
        if value:
            return int(value)
    return 65536


def _smem_bytes(config: dict, elem_bytes: int) -> int:
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * elem_bytes
    )


def _fits_smem(config: dict, elem_bytes: int, limit: int) -> bool:
    # 1 KB observed fixed overhead; keep a little more margin.
    return _smem_bytes(config, elem_bytes) + 2048 <= limit


def _shrink_for_shared_memory(config: dict, elem_bytes: int, limit: int | None = None) -> dict:
    if limit is None:
        limit = _shared_memory_limit()
    if _fits_smem(config, elem_bytes, limit):
        return dict(config)
    for bk_div in (1, 2, 4):
        for stages in range(min(config["num_stages"], 3), 0, -1):
            for bn_div in (1, 2, 4):
                for bm_div in (1, 2, 4):
                    candidate = dict(config)
                    candidate["num_stages"] = stages
                    candidate["BLOCK_SIZE_K"] = max(config["BLOCK_SIZE_K"] // bk_div, 16)
                    candidate["BLOCK_SIZE_N"] = max(config["BLOCK_SIZE_N"] // bn_div, 16)
                    candidate["BLOCK_SIZE_M"] = max(config["BLOCK_SIZE_M"] // bm_div, 16)
                    if _fits_smem(candidate, elem_bytes, limit):
                        return candidate
    raise RuntimeError(
        f"Cannot fit matmul config into {limit} bytes of shared memory: {config}"
    )


def _last_resort_matmul_config(config: dict) -> dict:
    return {
        **config,
        "BLOCK_SIZE_M": min(config["BLOCK_SIZE_M"], 64),
        "BLOCK_SIZE_N": min(config["BLOCK_SIZE_N"], 64),
        "BLOCK_SIZE_K": min(config["BLOCK_SIZE_K"], 32),
        "num_stages": 1,
    }

Wait ordering concern: bk_div outer loop means we halve BK before dropping stages. For bf16: bk_div=1: stages 3 → 99328 fail; stages 2 → 65536+2048=67584 > 65536 fail; stages 1 → 33792? 1*(8192+8192)*2=32768, +2048 fits → chosen with stages=1! That's bad — dropping to 1 stage before halving BK. Hmm my loop order: bk_div outer, stages middle. For bk_div=1, stages goes 3,2,1 → stages=1 fits at 32768. So bf16 gets BK=64, stages=1. Is that okay? Performance-wise 1 stage no pipelining, slow. Prefer BK halving first: put stages inner? Order candidates by preference: I want (s3, bk/2) before (s1, bk). So loop order: bk_div outer, then bn_div, then stages? Let's think: desired preference order roughly: keep tiles big, keep stages ≥2.

Preference list: 
1. s3 full
2. s2 full
3. s3 bk/2
4. s2 bk/2
5. s1 full
6. s3 bk/4...

Hmm. Simpler: enumerate explicit ordered candidate list:

    candidates = []
    for bk_div in (1, 2, 4):
        for stages in (3, 2, 1):  # but base stages may be 3 always
            ...
This gives (bk1,s3),(bk1,s2),(bk1,s1),(bk2,s3),(bk2,s2)... For bf16: (bk1,s3) fail, (bk1,s2) 65536 fail, (bk1,s1) 32768 fits → stages=1 again. Still.

To prefer bk/2 over s1, order: (bk1,s3),(bk1,s2),(bk2,s3),(bk2,s2),(bk1,s1),(bk2,s2)... getting complicated. Alternatively restrict stages min to 2 in first pass, then allow 1:

Pass 1: stages in (min(base,3), ..., 2), bk_div (1,2,4), bn/bm 1.
Pass 2: everything with stages=1, then shrinks.

bf16: (s3,bk1) fail, (s2,bk1) 65536 fail, (s3,bk2)=49152 fits ✓. 
fp16: (s3,bk1) fail,(s2,bk1) 98304 fail,(s3,bk2)=73728 fail,(s2,bk2)=49152 fits ✓.
fp32: (s3,bk1) 98304 fail,(s2,bk1) 65536 fail,(s3,bk2=16)=49152 fits ✓.

Good, no 1-stage configs. Implement:

    for stages in range(min(config["num_stages"], 3), 1, -1):  # 3, 2
        for bk_div in (1, 2, 4):
            if not fits: try also bn/bm shrinks?
Hmm but what if limit tiny — fallback pass with bn/bm and stages=1.

Write:

    def _candidate(stages, bk_div, bn_div, bm_div): ...
    for stages in range(min(config["num_stages"], 3), 1, -1):
        for bk_div in (1, 2, 4):
            cand = _candidate(stages, bk_div, 1, 1)
            if fits: return cand
    # then shrink N and M with stages >= 2
    for stages in ...:
      for bn_div in (2,4):
        for bk_div in (1,2,4):
           ...
    # last: stages=1 with everything
    ...

This is getting long. Keep moderately simple but correct. Let me write final helper:

def _shrink_for_shared_memory(config, elem_bytes, limit=None):
    if limit is None:
        limit = _shared_memory_limit()
    if _fits_smem(config, elem_bytes, limit):
        return dict(config)

    def _make(stages, bk_div, bn_div, bm_div):
        candidate = dict(config)
        candidate["num_stages"] = stages
        candidate["BLOCK_SIZE_K"] = max(config["BLOCK_SIZE_K"] // bk_div, 16)
        candidate["BLOCK_SIZE_N"] = max(config["BLOCK_SIZE_N"] // bn_div, 16)
        candidate["BLOCK_SIZE_M"] = max(config["BLOCK_SIZE_M"] // bm_div, 16)
        return candidate

    max_stages = min(config["num_stages"], 3)
    # Prefer keeping the K pipeline: shrink BLOCK_SIZE_K first, keeping >=2 stages.
    for stages in range(max_stages, 1, -1):
        for bk_div in (1, 2, 4):
            candidate = _make(stages, bk_div, 1, 1)
            if _fits_smem(candidate, elem_bytes, limit):
                return candidate
    # Then shrink the N tile, still pipelined.
    for stages in range(max_stages, 1, -1):
        for bn_div in (2, 4):
            for bk_div in (1, 2, 4):
                candidate = _make(stages, bk_div, bn_div, 1)
                if _fits_smem(candidate, elem_bytes, limit):
                    return candidate
    # Last resort: single stage, smaller tiles.
    for bk_div in (1, 2, 4):
        for bn_div in (1, 2, 4):
            for bm_div in (1, 2, 4):
                candidate = _make(1, bk_div, bn_div, bm_div)
                if _fits_smem(candidate, elem_bytes, limit):
                    return candidate
    raise RuntimeError(...)

Good.

Note: on gfx95 bf16 override with matrix_instr_nonkdim — shrink only happens if doesn't fit; 147456+2048 ≤163840 fits, untouched. 

Edge: does `num_stages` affect only a/b pipelining? Yes.

Now also consider: for fp16 chosen (s2, BK=32, BM=128, BN=256): smem = 2*(128*32+32*256)*2 = 2*(4096+8192)*2 = 49152. Plus 1024 overhead → 50176 < 65536 ✓.

bf16 chosen (s3, BK=32, BM128 BN128): 3*8192*2=49152 ✓.

fp32 chosen (s3, BK=16, BM128 BN128): 3*(2048+2048)*4=49152 ✓. BK=16 fp32 dot: tl.dot min shape 16x16x16 — okay. On CDNA fp32 dot may use FMA (no MFMA for fp32? there is for fp32? typically emulated). Should compile.

Alternatively for fp32, prefer BN shrink over BK=16? BK=16 might be slow but correct. Fine.

Now determinism: config fixed per dtype+device — same for all M,N,K → row results bitwise identical regardless of batching? Batch-invariance: each row's dot product computed with same BK split → same order. Persistent grid may vary with M,N but per-row accumulation order independent of scheduling. Yes.

Now write edits with exact SEARCH text.

Edit 1: insert helpers before `_matmul_persistent_configs`. SEARCH:

def _matmul_persistent_configs() -> dict:
    configs = {

Unique? "_matmul_persistent_configs() -> dict" appears once. Good.

Edit 2: end of _matmul_persistent_configs. SEARCH:

            "matrix_instr_nonkdim": 16,
        }
    return configs

Unique — "matrix_instr_nonkdim" appears once. Good.

REPLACE adds fitting loop:

            "matrix_instr_nonkdim": 16,
        }

    limit = _shared_memory_limit()
    for dtype, config in configs.items():
        configs[dtype] = _shrink_for_shared_memory(config, dtype.itemsize, limit)
    return configs

Wait — does torch.bfloat16 have .itemsize? torch.bfloat16.itemsize — I believe torch dtypes expose `.itemsize` (e.g., torch.float16.itemsize == 2). Yes, added long ago. Safe alternative: torch.finfo(dtype).bits // 8 — finfo(bfloat16) works. Use `torch.finfo(dtype).bits // 8`? Hmm finfo for bf16: torch.finfo(torch.bfloat16).bits = 16. Yes works. I'll use dtype.itemsize — it's documented? Actually `torch.dtype.itemsize` isn't in old docs but exists. To be safe use `torch.finfo(dtype).bits // 8`. I'll use that.

Edit 3: launch in _matmul_persistent_triton. SEARCH:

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

REPLACE with _launch closure + try/except.

Edit 4: bmm config shrink. SEARCH:

        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

REPLACE adding:
        config = _shrink_for_shared_memory(
            config, torch.finfo(dtype).bits // 8, _shared_memory_limit()
        )

Edit 5: bmm launch try/except. SEARCH:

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

REPLACE with closure + try/except.

One concern: bmm's grid computed from config["BLOCK_SIZE_M"] before shrink? Order in file: config obtained, then num_tiles_per_batch computed from config, then grid, then launch. If I shrink config right after getting it (edit 4), grid uses shrunk values — consistent. Good.

Also the OutOfResources exception type: triton.runtime.errors.OutOfResources. Access via triton.runtime.errors.OutOfResources — is triton.runtime imported by `import triton`? Usually yes. Safer: `except Exception`? No — catch specifically; use getattr fallback:

_EXC = getattr(triton.runtime, "errors", None)
Could just catch `triton.runtime.errors.OutOfResources`. `import triton` imports triton.runtime? In Triton 3.x, `triton/__init__.py` does `from triton.runtime import ...`? It imports JITFunction etc. I believe triton.runtime is accessible after import triton (triton.runtime.errors commonly accessed). To be safe, do:

try:
    _launch(config)
except triton.runtime.errors.OutOfResources:
    ...

Alternatively catch broad and re-raise if not OOR — overkill. I'll trust it; widely used pattern. Hmm, in Triton 3.6, `triton/__init__.py` includes `from triton.runtime import jit` ... and `triton/runtime/__init__.py` imports errors? Not sure errors submodule is auto-imported. triton.runtime.errors is imported by triton.compiler etc. Since compilation happens, it's loaded. Fine.

Also note: the OutOfResources may be raised at kernel launch (compile) time — yes, as in traceback.

Now, the fallback `_last_resort_matmul_config`: with stages=1, does Triton still allocate smem for dot? Yes operands still go through smem but 1 stage. 64*32+32*64=4096 elems *4 bytes = 16KB fp32. Fits.

Write the final answer with 5 edit blocks (maybe combine 1&2? They're separate locations; separate blocks fine).

Also double-check `_shrink_for_shared_memory` handles config with extra keys (matrix_instr_nonkdim) — dict copy preserves.

One more: on gfx95, limit 163840; bf16 override smem 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 147456; +2048 = 149504 ≤ 163840 ✓ fits, unchanged. fp16 147456 same ✓. fp32 98304 ✓. So gfx950 behavior identical. 

Also check limit retrieval: AMD props.shared_memory_per_block = 65536; NVIDIA shared_memory_per_block may exist too (49152 for optin default?). Rule says N cards have shared_memory_per_block_optin; but AMD has shared_memory_per_block and N cards... H100 has shared_memory_per_block = 49152? Actually device prop "shared_memory_per_block" exists on CUDA as sharedMemPerBlock (default 49152). My getattr order checks shared_memory_per_block first — on NVIDIA that would give the default 49152 not optin. The task says use shared_memory_per_block_optin on N cards. torch props: for CUDA it exposes `shared_memory_per_block_optin`? Hmm, torch.cuda.get_device_properties exposes attributes like `shared_memory_per_block`? Let me recall: torch _CudaDeviceProperties has attributes: name, major, minor, total_memory, multi_processor_count, ... and newer torch added `L2_cache_size`, `registry`, etc. Not sure shared_memory_per_block exists in torch properties. The task statement says AMD has shared_memory_per_block and N cards have shared_memory_per_block_optin. But torch may not expose either by default... The task explicitly says these are available. Follow the task: check both attrs. Order: on AMD, shared_memory_per_block exists; on N, shared_memory_per_block_optin. If a platform has both, which to prefer? For NVIDIA, prefer optin (larger). Let me order: prefer "shared_memory_per_block_optin" if present else "shared_memory_per_block"? On AMD, does shared_memory_per_block_optin exist? Probably not. On N, shared_memory_per_block (49152 default) < optin. Preferring optin is safe for both. But if N card reports optin... fine. Use:

    for attr in ("shared_memory_per_block_optin", "shared_memory_per_block"):

Good.

Also hip check not needed.

Now compose final answer. Keep explanation ≤3 sentences... The instructions: "只交改动，解释最多三句话" and response format wants only edit blocks. I'll add maybe one short note. Keep minimal.

Write code carefully.

Helper block:

def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block_optin", "shared_memory_per_block"):
        value = getattr(props, attr, None)
        if value:
            return int(value)
    return 65536


def _smem_bytes(config: dict, elem_bytes: int) -> int:
    # The persistent kernel stages both A and B tiles through shared memory.
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * elem_bytes
    )


def _fits_smem(config: dict, elem_bytes: int, limit: int) -> bool:
    # ~1 KiB of fixed overhead observed on gfx1151; keep extra margin.
    return _smem_bytes(config, elem_bytes) + 2048 <= limit


def _shrink_for_shared_memory(config, elem_bytes, limit=None):
    ...


def _last_resort_matmul_config(config):
    ...

Note about layout: mention nothing.

Edit 3 replace:

    configs = _matmul_persistent_configs()
    config = configs[a.dtype]

    def _launch(kernel_config: dict):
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
            **kernel_config,
        )

    try:
        _launch(config)
    except triton.runtime.errors.OutOfResources:
        _launch(_last_resort_matmul_config(config))
    return c

Edit 5 similar for bmm:

        def _launch(kernel_config: dict):
            bmm_kernel_persistent[grid](
                ...
                **kernel_config,
            )

        try:
            _launch(config)
        except triton.runtime.errors.OutOfResources:
            _launch(_last_resort_matmul_config(config))

        return c

Indentation: inside `if a.ndim == 3...` block (8 spaces). Good.

Double check SEARCH uniqueness for edit 4 block text — the ValueError text unique. Yes.

For edit 2, note the gfx95 block ends with:

            "num_warps": 8,
            "matrix_instr_nonkdim": 16,
        }
    return configs

Use SEARCH "            \"matrix_instr_nonkdim\": 16,\n        }\n    return configs" — unique.

Everything good. Final answer: 5 edit blocks plus maybe one sentence.