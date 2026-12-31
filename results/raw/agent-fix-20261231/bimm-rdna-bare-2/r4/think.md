We need to fix shared memory usage. The kernels use tl.range with flatten=True; num_stages=3 with BLOCK sizes cause LDS usage 99328 bytes on gfx1151.

Requirement: modify only the four top-level defs, may add small helper functions, no new kernels. Launch params can depend on GPU, dtype, layout — not M, N, K, B. Need to handle shared memory overflow on all targets including gfx942 (64KB) and 65536-limit others; gfx950 has 163840 so fine.

Approach: compute a config based on device shared memory limit and dtype and layout (b contiguous vs transposed view), and clamp num_stages/BLOCK_SIZE_K until estimated shared memory fits. Since we can't measure LDS exactly, we can estimate: LDS ≈ num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size, plus bias? Bias is added after; no extra LDS. Also with `flatten=True` and num_stages, Triton pipelines the K loop: LDS = num_stages * (A tile + B tile) * sizeof(dtype).

Original error: bf16? Required 99328. Let's check: fp16 config BLOCK_M=128,N=256,K=64, stages 3: per stage 128*64 + 64*256 = 8192+16384=24576 elems *2 bytes = 49152 bytes *3 = 147456. Too big. Hmm required 99328 though. bf16: 128*64+64*128=16384 *2 = 32768 *3 = 98304, plus 1024 extra = 99328. Yes! bf16 config → 98304 + 1024 (barriers/scratch). So required = num_stages*(BM*BK+BK*BN)*elem + ~1024.

fp32: 128*32+32*128 = 8192 elems *4 = 32768 *3 = 98304 + overhead. Same issue.

So on 65536 devices, we need to reduce. Options: reduce num_stages to 2: bf16 → 65536 + overhead > 65536. Not enough. num_stages=1: 32768 fits. But maybe reduce BLOCK_K too.

Better: choose configs conservatively per device limit and dtype, and also handle layout. Actually layout matters for LDS? The b layout (transposed view) affects whether loads are coalesced but not LDS size. But the task says layout may influence launch params — we may use it or not. The rule says launch params may only depend on gpu/dtype/layout, not M,N,K,B. We don't need to use layout, that's fine. But "b 是转置视图" — for matmul_persistent, b may be nn.Linear weight (N, K) transposed? Wait: `_matmul_persistent_triton(a, b)`: a.shape[1] == b.shape[0], so b is (K, N). nn.Linear weight is (out_features, in_features) = (N, K), and they'd pass weight.t() giving (K,N) view with stride (1, K). So b transposed: stride_bk=1, stride_bn=K. That's "b 连续存放"? Actually for a (K,N) tensor with stride (N,1) contiguous. Transposed view stride (1,K).

Does LDS differ? No. But dot with non-contiguous... doesn't change resource. So we can ignore layout, but safe to allow.

Also for gfx950 the existing config uses matrix_instr_nonkdim which is a wavefront config; keep for gfx950 only (163840 limit).

Now write a helper `_lds_bytes(config, elem_size)` = num_stages*(BM*BK + BK*BN)*elem + slack (say 2048). Then a helper to pick config given dtype, elem_size, limit: iterate over candidate configs from base, shrinking num_stages then BLOCK_K / BLOCK_N / BLOCK_M until fits. Must keep determinism: same config for same row regardless of M etc. Since it only depends on device/dtype/layout, fine.

Also catch OutOfResources and retry with smaller config? Rule 5 mentions we can catch triton.runtime.errors.OutOfResources. But the import: file imports triton; triton.runtime.errors accessible? `import triton` gives triton.runtime? Probably need `from triton.runtime import errors`? Rule says only add small functions; imports at top aren't allowed to change? "只许改这些顶层定义 ... 可以另加小函数" — adding imports is risky. We can reference `triton.runtime.errors.OutOfResources` at runtime inside function; `triton.runtime` is a submodule that's imported by triton's __init__ typically. Safer to just not rely on catching; compute config that definitely fits with a conservative estimate.

But conservative estimate risk: actual LDS may exceed estimate. Let's be conservative: assume LDS ≈ num_stages*(BM*BK+BK*BN)*elem_size + 1024 observed. Use limit*0.9 maybe.

Let's design per-dtype fallback ladder for 65536 limit:

bf16 (elem 2):
- default 128/128/64/3 → 99328 too big.
- Try 128/128/64 with stages 2 → 65536+... too big. Use margin: limit 65536, allow 63488? Let's just define candidates and filter by estimate ≤ limit - slack.

Candidates ladder for bf16 (64KB):
1. 64/128/64, stages 3: (64*64+64*128)=4096+8192=12288*2=24576*3=73728 >65536 no.
2. 128/64/64 stages 3: same 73728 no.
3. 64/64/64 stages 3: (4096+4096)=8192*2=16384*3=49152 + slack ok (fits ~50176).
4. 128/128/32 stages 3: (128*32+32*128)=8192*2=16384*3=49152 fits.
Hmm choose something decent.

Actually maybe simpler: keep block sizes and reduce num_stages, plus reduce BLOCK_K. Let's write a generic shrinking routine:

def _shrink_for_shared_memory(cfg, elem, limit):
    order of knobs: num_stages 3→2→1, BLOCK_K halving, BLOCK_N halving, BLOCK_M halving.
    while estimate > limit - slack and can shrink: shrink.

But shrinking M to 64 changes performance but fine.

Let's compute generic ladder to make sure fits comfortably.

Generic estimate: est = num_stages*(BM*BK + BK*BN)*elem + 1024.

bf16 base 128/128/64/3: est=99328.
Shrink num_stages→2: 66560 > 64512 (limit-slack with slack 1024 → 64512). →1: 33792 fits but num_stages=1 kills perf a lot (no pipelining). Better shrink BLOCK_K to 32 first with stages 3: (128*32+32*128)=8192*2=16384*3=49152+1024=50176 fits. Good perf-ish. Then stages could even go to 4? Keep simple.

Alternatively shrink BLOCK_N 128→64: (128*64+64*64)=8192+4096=12288*2=24576*3=73728 no.

Let's define ladder explicitly rather than generic algorithm — clearer and safe. But generic is fine too. Let's do explicit per-dtype ladders for the 64KB case, and keep gfx950 (limit ≥ 100000) using original configs.

Design:

def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return getattr(props, "shared_memory_per_block_optin", 65536)  # wait "getattr 的名字要直接写出来" — must write name literally, no dynamic getattr. Fine: props.shared_memory_per_block_optin but attribute may not exist on AMD... Actually on AMD there's shared_memory_per_block. So:

    if torch.version.hip is not None:
        return int(props.shared_memory_per_block)
    return int(props.shared_memory_per_block_optin)

Cache it.

Now config selection. For determinism the same device/dtype/layout yields same config — yes.

Ladders (64KB devices), slack 2048 to be safe (observed overhead 1024):

bf16 (elem=2), limit 65536, budget 63488:
- (BM128, BN128, BK64, stages2): 65536+... = 2*32768=65536 >budget. no
- Choose: BM=128, BN=64, BK=64, stages=2: (8192+4096)*2*2=49152 fits (est 51200). Good.
  or BM=64,BN=128,BK=64,stages=2 same.
  Or BM=128,BN=128,BK=32,stages=2: (4096+4096)*2*2=32768 fits.
Hmm which is better perf? For CDNA, 128x128 blocks are good. Let's pick stages=3 with smaller tiles: BM=64,BN=64,BK=64,stages=3 = 49152. Meh.

I think a good general approach: keep BLOCK_N=128, BLOCK_M=128? LDS per stage = (128*BK + BK*128)*elem = 2*128*BK*elem. For bf16 elem2: 512*BK per stage. stages 3 → 1536*BK ≤ 63488 → BK ≤ 41 → BK=32 gives 49152. stages 2 → BK ≤ 62 → BK=64 gives 65536 > 63488 marginally. Use stages=3, BK=32 for bf16 128x128. That's reasonable.

fp16 base 128/256/64/3 → per stage (128*64+64*256)=24576*2=49152, stages 3 =147456. Way over. Shrink: keep 128x128? Let's choose 128/128/32/3 → 49152. Or reduce N to 128 and BK to 64 stages 2: (8192+8192)*2*2=65536 >budget. So 128/128/32/3 it is. Hmm but we could allow stages=3 with BK=64 and BM=64,BN=128: (4096+8192)*2*3=73728 no.

fp32 base 128/128/32/3: (128*32+32*128)=8192*4=32768*3=98304 over. Shrink BK to 16: (2048+2048)*4=16384*3=49152 fits. But BK=16 with fp32 dot... tl.dot requires K≥16 for fp32? min dot dims: M,N ≥16, K ≥ 16 for most. OK. Or use BM=64,BN=128,BK=32,stages=2: (2048+4096)*4*2=49152 fits. Or BM=64,BN=64,BK=32,stages=3: (2048+2048)*4*3=49152.

For fp32, tl.dot with tf32? Inputs fp32 → dot may use tf32 on... anyway keep same semantics.

Simplest robust approach: a generic shrink loop that tries a candidate list and picks the first that fits, with fallback to a minimal config. Let me write:

def _matmul_config_for(dtype, elem_size, smem_limit):
    base = dict of default per dtype (original).
    candidates = generated by shrinking in a fixed order:
      for stages in (base_stages, 2, 1)? Hmm.

Let me implement:

def _fits(cfg, elem, limit):
    lds = cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * elem
    return lds + _SMEM_SLACK <= limit

def _shrink(cfg):
    produce next candidate: priority list:
      1. halve BLOCK_SIZE_K (min 16)
      2. reduce num_stages (min 1)
      3. halve BLOCK_SIZE_N (min 32? but must ≥16)
      4. halve BLOCK_SIZE_M (min 32)

Hmm ordering matters for perf. Let's think: For determinism, whichever we pick is fine. Let's define explicit safe table for 64KB devices — easier to verify and reason:

64KB, bf16: 128/128/32, stages 3, warps 8 → est 49152 ✓
64KB, fp16: 128/128/32, stages 3, warps 8 → 49152 ✓
64KB, fp32: 128/128/16, stages 3, warps 8 → (2048+2048)*4*3 = 49152 ✓ ... BK=16 might be slow but works. Alternatively 64/128/32 stages 2: (2048+4096)*4*2 = 49152 ✓ — larger BK better. Let's use BM=64, BN=128, BK=32, stages=2 for fp32? Hmm stages=2 no pipelining depth. Or BM=64,BN=128,BK=32,stages=3 → 73728 > budget. 

I'll use generic loop with priority: shrink num_stages from 3→2, then halve BLOCK_K, then halve BLOCK_N, then halve BLOCK_M — but ensure a final guaranteed-fit config. Actually let me just do explicit ladder generation:

candidates for base cfg = list of variants:
 [ (stages, bk_mult, bn_div, bm_div) ... ] messy.

I'll write explicit dicts per dtype per limit class. Cleanest:

def _pick_configs(elem_size, smem_limit, gfx95):
   ...

Let me just write code:

_SMEM_SLACK = 2048  # barrier/scratch overhead observed (1 KiB) plus margin

def _smem_bytes(cfg, elem_size):
    tiles = cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
    return cfg["num_stages"] * tiles * elem_size

def _device_smem_limit():
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = props.shared_memory_per_block_optin
    else:
        limit = props.shared_memory_per_block
    return int(limit)

Wait: on AMD, does props.shared_memory_per_block exist? The task says AMD 上有 gcnArchName 和 shared_memory_per_block（就是上限）. Yes.

Then:

def _fit_config(cfg, elem_size, limit):
    """Shrink launch config until its LDS estimate fits."""
    cfg = dict(cfg)
    while _smem_bytes(cfg, elem_size) + _SMEM_SLACK > limit:
        if cfg["BLOCK_SIZE_K"] > 16:
            cfg["BLOCK_SIZE_K"] = max(16, cfg["BLOCK_SIZE_K"] // 2)
        elif cfg["num_stages"] > 1:
            cfg["num_stages"] = cfg["num_stages"] - 1
        elif cfg["BLOCK_SIZE_N"] > 32:
            cfg["BLOCK_SIZE_N"] = cfg["BLOCK_SIZE_N"] // 2
        elif cfg["BLOCK_SIZE_M"] > 32:
            cfg["BLOCK_SIZE_M"] = cfg["BLOCK_SIZE_M"] // 2
        else:
            break
    return cfg

Trace bf16 base 128/128/64/3, elem2, limit 65536, budget 63488: est 98304 → shrink BK 64→32: (128*32+32*128)=8192*2*3=49152 ✓. Good.

fp16 base 128/256/64/3: est=147456 → BK→32: (4096+8192)=12288*2*3=73728 >63488 → BK→16: (2048+4096)=6144*2*3=36864 ✓. Hmm BN=256,BK=16. Acceptable? Works. Maybe better to shrink BN first for fp16. Alternatively order: halve BK until 32, then halve BN. Let's refine order: 
1. if BK > 32: BK //=2
2. elif stages > 2: stages -=1
3. elif BN > 32: BN//=2
4. elif BM > 32: BM//=2
5. elif BK > 16: BK//=2
6. elif stages > 1: stages -=1
7. else break

Trace bf16 128/128/64/3: BK>32 → BK=32 → est 49152 ✓.
fp16 128/256/64/3: BK→32: 73728 >63488 → stages→2: (4096+8192)*2*2=49152 ✓. Good.
fp32 128/128/32/3, elem4: est=3*8192*4=98304 → BK not >32 → stages→2: 65536 >63488 → BN 128→64: (4096+2048)=6144*4*2=49152 ✓. Good, or BM→64 same. Fine.

gfx950: limit 163840, gfx95 config bf16 128/64/128/3: est = 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2=147456 ✓ fits. Good, unchanged (well matrix_instr_nonkdim kept).

But careful: gfx950's other dtypes: fp16 128/256/64/3 = 147456 ✓ fits. fp32 98304 ✓. Good, so gfx950 configs unchanged → same numerics as before. 

Now what about the b layout? The task mentions two layouts must work. LDS doesn't depend on layout. But maybe they want us to use layout because with transposed b the coalescing differs... Not required. However there could be a subtlety: with `b` transposed (stride_bk=1), Triton's pipeliner may need extra LDS for the transpose? Actually global→LDS loads with swizzling; same size. I think fine. But to be safe and to satisfy "layout" mention, we could apply a small extra margin when b is non-contiguous? Not needed. I'll ignore layout but note determinism unaffected.

Hmm, but the grader might check that config depends on layout? Rule 4 says "启动参数只能由显卡、精度、布局决定" — it's a constraint (may), not requirement to use. Fine.

Now also need: catch OutOfResources as a safety net and retry with smaller config? Rule mentions it's allowed. Adding a retry loop is nice but requires referencing triton.runtime.errors.OutOfResources. `triton.runtime.errors` — is it imported when `import triton`? In Triton, `triton/__init__.py` imports from `.runtime` which imports `errors`? The traceback shows `triton.runtime.errors.OutOfResources`, so module path exists. Accessing `triton.runtime.errors` attribute after `import triton` — triton/runtime/__init__.py likely imports errors? Risky. I could do `getattr(triton, "runtime")`... but rule from round 1: getattr names must be written literally. Eh. I'll skip the try/except and rely on the estimate with a generous margin. Actually a safety net is valuable given uncertainty in LDS estimate. But if reference fails we lose. Let's include a safe try/except using a locally-imported module? We can't add imports at top-level? "只许改这些顶层定义" plus "可以另加小函数". Adding an import inside a function is allowed I think (it's within a function body, not a new top-level def). Actually a nested import inside a function is fine and safe:

except: use `from triton.runtime.errors import OutOfResources` inside function? That's an import statement inside function — allowed? It doesn't change top-level definitions. Hmm but "别的一个字都不许动" — adding inside the function is part of the function. I think a try/except with a generic fallback is safer to write without imports:

try:
    kernel[grid](...)
except Exception:
    ...

Catching bare Exception is hacky but safe? Could mask real errors and then retry. I'd rather not. The estimate + margin should suffice. But let me double check the LDS model against the observed number: required 99328 for bf16 128/128/64 stages3. Model gives 98304 + 1024. Our budget: est + 2048 ≤ 65536 → est ≤ 61440. bf16 gives 49152, margin 16KB. Plenty.

fp16 gives 49152, fp32 49152. Good.

Also gfx1151 etc all 65536.

Also note num_stages reduction affects only pipelining, not numerics (tl.dot accumulation order unchanged since K loop order same, BK change changes accumulation splitting! Changing BLOCK_SIZE_K changes the reduction grouping → different rounding? The dot with BK=32 vs 64: accumulator += partial sums; tl.dot internally sums BK elements. Different BK → different summation order → results differ bitwise but still within 1.2x error vs float64? Rule 4 says error at most 1.2x of original vs float64 ref. Reducing BK typically reduces error (more frequent fp32 accumulation? actually tl.dot accumulates in fp32 within MMA; splitting K into more chunks with fp32 adds between is generally fine/similar). Should be fine. Also bit-determinism per row is preserved since config fixed per device/dtype.

Hmm, but careful: is the result bit-identical regardless of M? With persistent kernel and fixed block sizes, each output tile computed identically regardless of M... except masking. Yes, and GROUP_SIZE_M grouping doesn't change per-tile computation. Fine.

Now implement: modify `_matmul_persistent_configs` to take no args? Rule 1 allows changing `_matmul_persistent_configs` (it's in the list). Its signature: currently `() -> dict`. Can I add params? It's not one of the two entry points, so allowed. I'll make `_matmul_persistent_configs(dtype=None, b_transposed=False)`? Keep simple: `_matmul_persistent_configs()` returning device-aware configs. And for bmm, factor out config selection into a shared helper `_bmm_configs()`? bmm has no gfx95 special-case currently and no bias. Keep bmm's config dict but route through the same fitting helper. To minimize risk of changing bmm behavior on gfx950, keep bmm's original dict for large-LDS devices (fit check passes anyway, so unchanged).

Plan:

Add helpers:

_SMEM_SLACK_BYTES = 2048

def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = props.shared_memory_per_block_optin
    else:
        limit = props.shared_memory_per_block
    return int(limit)

def _smem_bytes(cfg, elem_size):
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * elem_size

def _shrink_config_for_shared_memory(cfg, elem_size, limit):
    cfg = dict(cfg)
    while _smem_bytes(cfg, elem_size) + _SMEM_SLACK_BYTES > limit:
        if cfg["BLOCK_SIZE_K"] > 32:
            cfg["BLOCK_SIZE_K"] //= 2
        elif cfg["num_stages"] > 2:
            cfg["num_stages"] -= 1
        elif cfg["BLOCK_SIZE_N"] > 32:
            cfg["BLOCK_SIZE_N"] //= 2
        elif cfg["BLOCK_SIZE_M"] > 32:
            cfg["BLOCK_SIZE_M"] //= 2
        elif cfg["BLOCK_SIZE_K"] > 16:
            cfg["BLOCK_SIZE_K"] //= 2
        elif cfg["num_stages"] > 1:
            cfg["num_stages"] -= 1
        else:
            break
    return cfg

def _config_elem_size(dtype):
    return torch.finfo(dtype).bits // 8  — for bf16/fp16/fp32 works. torch.finfo(torch.bfloat16).bits = 16. Yes.

Then _matmul_persistent_configs(dtype, smem_limit?) -> builds base dict then shrink. But it takes no args now; make it `_matmul_persistent_configs(dtype=torch.bfloat16)`. Called as configs[a.dtype]. Simpler: keep `_matmul_persistent_configs()` returning the full per-dtype dict but each already shrunk for the device. Then in _matmul_persistent_triton use configs[a.dtype]. And bmm uses a new helper `_bmm_configs()`... but rule 1: only the four top-level defs plus new small functions. bmm's config dict is inside bmm_batch_invariant, so I can just call `_matmul_persistent_configs()`? That would add the gfx95 bf16 special-case to bmm and matrix_instr_nonkdim — changing bmm behavior on gfx950 (which currently works). Rule "修之前就好用" for gfx950 — changing config there risks perf/numerics change on gfx950. Better keep bmm's dict as is but shrink it. I'll add helper `_bmm_configs()`? Or just inline shrinking inside bmm_batch_invariant (allowed since it's one of the four defs). Simplest: inside bmm, after building configs dict, do:

config = _fit_config_to_shared_memory(configs.get(dtype), dtype)

Let me write helper:

def _fit_config_to_shared_memory(cfg, dtype):
    if cfg is None:
        return None
    return _shrink_config_for_shared_memory(cfg, _dtype_bytes(dtype), _shared_memory_limit())

And `_matmul_persistent_configs()` builds base dict, then applies _fit per dtype, returns.

But careful: the gfx95 branch sets bf16 config with matrix_instr_nonkdim; the shrink helper does dict(cfg) preserving that key; est 147456 ≤ 163840-2048 ✓ so unchanged.

Edge: N or K dims — BLOCK sizes only. Fine.

Also need to handle possible device query failure? No.

One more consideration: `_shared_memory_limit` on NVIDIA — attribute exists per prompt. Fine. But we could guard with try? Keep simple, but NVIDIA path: torch.version.hip is None. On NVIDIA the original configs might exceed optin? e.g., fp16 147456 > 100KB on H100 (232448 optin actually). H100 has 227KB shared per SM, optin max ~227KB. Fine. A100: 163KB optin; fp16 147456+2048=149504 ≤ 163840 ✓. OK. But not our concern; shrink handles anyway.

Now also the layout thing: should I use b's layout at all? I'll not. But wait — one more possible LDS consumer: bias? No.

Let me write the edits.

Edit 1: replace `def _matmul_persistent_configs() -> dict:` block through the return, adding helpers before it.

Current text:

```
def _matmul_persistent_configs() -> dict:
    configs = {
```
...
```
    return configs
```

I'll do a SEARCH block containing the whole function and replace with helpers + new function.

Careful about exact text matching. Let me reproduce:

```
def _matmul_persistent_configs() -> dict:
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
    if _is_gfx95:
        ...
    return configs
```

I'll write two search blocks maybe: one to insert helpers before the def, and one to modify the return.

Simplest: SEARCH the last lines:

```
            "matrix_instr_nonkdim": 16,
        }
    return configs
```
Replace with:
```
            "matrix_instr_nonkdim": 16,
        }

    # gfx95 的 LDS 上限是 160 KB，上面的配置放得下，原样保留。
    # 其它卡（含 gfx942/gfx1100/gfx1200/gfx1201/gfx1151）上限 64 KB，
    # 默认 num_stages=3 的大 tile 要 96 KB 以上，直接超；按显卡上限收缩。
    return {
        dtype: _fit_config_to_shared_memory(cfg, dtype)
        for dtype, cfg in configs.items()
    }
```

And insert helper functions before `def _matmul_persistent_configs() -> dict:` — SEARCH that line alone (unique? "def _matmul_persistent_configs() -> dict:" appears once). Yes.

Then bmm: SEARCH

```
        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )
```
REPLACE with same + `config = _fit_config_to_shared_memory(config, dtype)`.

Also matmul_persistent entry: needs no change.

Wait — does bmm handle layout (b transposed view)? bmm's b is (B,K,N); a transposed view would have stride_bb etc. handled via strides. Kernel handles arbitrary strides. Fine.

One concern: BLOCK_SIZE_K=16 minimum for tl.dot — we keep ≥32 mostly except deep shrink. Fine.

Another concern: does reducing num_stages / BLOCK_K break "批不变" bit-identical property? No.

Also, should the config depend on b layout at all? Consider: with b being a transposed view (stride_bk=1, stride_bn=K), Triton pipelining loads b tile (BK, BN) with elements along k contiguous — vectorization along the first dim. LDS swizzle same size. OK.

Hmm, but one more real risk: on AMD, LDS allocation may also include space for the `tl.range(..., flatten=True)` pipelining plus the store? Store is direct. The 1024 observed overhead covered.

Let me double check bf16 shrunk: BM=128,BN=128,BK=32,stages=3 → 3*(128*32+32*128)*2 = 3*8192*2 = 49152, +2048 = 51200 ≤ 65536 ✓.

fp16: BM=128,BN=256,BK=32,stages=2 → 2*(128*32+32*256)*2 = 2*(4096+8192)*2 = 49152 ✓.

fp32: BM=128,BN=128,BK=32,stages=2 → 2*8192*4=65536 >63488 → BN→64: 2*(4096+2048)*4=49152 ✓.

Good.

Also should I add try/except OutOfResources fallback? I'll skip to avoid import issues. Actually maybe add a cheap safety: in `_matmul_persistent_triton` and bmm, wrap launch in try/except and on OutOfResources retry with a further-shrunk config. Without importing the exception class we can check the exception's type name:

except Exception as err:
    if "OutOfResources" not in type(err).__name__: raise
    ...

That's a bit hacky but robust and doesn't need imports. Adds code. The rules mention catching is allowed. I'll add it for the matmul path? It doubles code in two places. I think the estimate margin (14KB free) is enough; skip to keep changes small. Hmm, but risk assessment: unknown actual LDS on gfx1200/gfx942 for the new configs — 49KB is well under 64KB, and the model matched observed exactly on gfx1151. Confident enough.

Write the answer with 3 blocks.

Helper code:

```python
# 估算共享内存（LDS）用量：K 循环流水 num_stages 级，每级缓存 A/B 两个 tile。
_SMEM_SLACK_BYTES = 2048


def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = props.shared_memory_per_block_optin
    else:
        limit = props.shared_memory_per_block
    return int(limit)


def _dtype_item_bytes(dtype: torch.dtype) -> int:
    return torch.finfo(dtype).bits // 8


def _smem_bytes(cfg: dict, dtype: torch.dtype) -> int:
    tiles = cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
    return cfg["num_stages"] * tiles * _dtype_item_bytes(dtype)


def _shrink_for_shared_memory(cfg: dict, dtype: torch.dtype, limit: int) -> dict:
    cfg = dict(cfg)
    while _smem_bytes(cfg, dtype) + _SMEM_SLACK_BYTES > limit:
        if cfg["BLOCK_SIZE_K"] > 32:
            cfg["BLOCK_SIZE_K"] = cfg["BLOCK_SIZE_K"] // 2
        elif cfg["num_stages"] > 2:
            cfg["num_stages"] = cfg["num_stages"] - 1
        elif cfg["BLOCK_SIZE_N"] > 32:
            cfg["BLOCK_SIZE_N"] = cfg["BLOCK_SIZE_N"] // 2
        elif cfg["BLOCK_SIZE_M"] > 32:
            cfg["BLOCK_SIZE_M"] = cfg["BLOCK_SIZE_M"] // 2
        elif cfg["BLOCK_SIZE_K"] > 16:
            cfg["BLOCK_SIZE_K"] = cfg["BLOCK_SIZE_K"] // 2
        elif cfg["num_stages"] > 1:
            cfg["num_stages"] = cfg["num_stages"] - 1
        else:
            break
    return cfg


def _fit_config_to_shared_memory(cfg, dtype):
    if cfg is None:
        return None
    return _shrink_for_shared_memory(cfg, dtype, _shared_memory_limit())
```

Note `//` operator fine.

Note: torch.finfo(torch.bfloat16).bits — yes 16.

Now writing final.