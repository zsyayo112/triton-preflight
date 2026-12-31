We need to fix shared memory usage. The kernels use num_stages pipelining; shared memory required ≈ num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * dtype_size. For fp32 with BM=128, BN=128, BK=32, stages=3: 3*(128*32+32*128)*4 = 3*8192*4 = 98304 bytes plus bias/extra ≈ 99328. That matches the reported 99328. Need ≤65536.

We need to pick configs per (dtype, layout) and per device shared memory limit. We can't use torch.finfo (banned). We can compute element size from dtype without finfo: use a dict mapping dtype->bytes, or use a.itemsize? Actually torch tensors have .element_size() method but we don't have a tensor of dtype necessarily... we do have `a` tensor in _matmul_persistent_triton, so a.element_size() works. But in bmm we have a too. Actually simpler: hardcode bytes per dtype: bf16/fp16 = 2, fp32 = 4. Use `torch.tensor([], dtype=...).element_size()`? That's torch API, allowed? Rule says only functions that appeared in original file, ones you define yourself, and device-query functions. Hmm, that's about "只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数" — meaning we should avoid new torch APIs? Safer: use plain dict {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}.

Design: a function `_smem_bytes(config, elem_bytes)` computing shared memory estimate. Triton's actual LDS usage for this kernel with pipelining: stages buffers for a and b tiles. Estimate = num_stages * (BM*BK + BK*BN) * elem_bytes. For fp16 config BM=128,BN=256,BK=64,stages=3: 3*(8192+16384)*2 = 3*24576*2 = 147456 > 65536. So need reduce.

We must keep results bit-identical regardless of row grouping? Actually determinism requires the same output for a row regardless of M — block sizes affect reduction? Split-K not used; K loop order fixed by BLOCK_SIZE_K. Changing BLOCK_SIZE_K changes accumulation order → different results from fp64 reference possibly slightly, but requirement is error ≤1.2x original. Changing BLOCK_K from 64 to 32 changes accumulation grouping: tl.dot accumulates within block in some order; error likely similar. Keep BLOCK_K unchanged to be safe, reduce num_stages and/or BLOCK_M/BLOCK_N.

Actually reducing BLOCK_M/BLOCK_N doesn't change per-row accumulation order (K loop order unchanged). Reducing num_stages doesn't change numerics at all (just pipelining). So safest: reduce num_stages first, then BLOCK_M/BLOCK_N if needed.

Compute limits: 65536 bytes LDS for CDNA. Triton also uses some extra LDS for output reduction? For tl.dot on gfx, accumulator lives in VGPRs typically; but on CDNA with mfma, accumulators in registers. LDS = pipelined operand buffers. The reported 99328 vs computed 98304: difference 1024 bytes. Hmm, maybe extra for bias or something. Let's be conservative: estimate = num_stages*(BM*BK+BK*BN)*elem + slack (e.g., 2048 or a fraction). Actually 99328 = 98304 + 1024. Let's use required = num_stages*(...)*elem + 1024? Risky for other configs. Better use safety margin like + 2048 and require ≤ limit - some margin. Actually let's just compute and leave margin of ~2KB... but if real usage exceeds estimate we get OutOfResources. We can catch OutOfResources and retry with smaller config — rule 5 mentions we can catch it. That's a good robust fallback: try configs, catch OutOfResources, shrink stages/blocks, retry. And cache per (dtype, layout, device) key.

But careful: catching OutOfResources during real launch and retrying keeps determinism since the chosen config depends only on device/dtype/layout.

Plan:

Add helper functions:
- `_smem_limit()`: from torch.cuda.get_device_properties(0), use getattr(shared_memory_per_block) or shared_memory_per_block_optin.
- `_elem_bytes(dtype)` dict.
- `_smem_estimate(cfg, elem_bytes)` = num_stages*(BM*BK + BK*BN)*elem + 1024? Let's think: maybe Triton allocates separate buffers per stage for A and B, plus for the MMA on CDNA... Use estimate and then catch OOR fallback.

- `_pick_config(dtype, b_transposed)`: base configs from _matmul_persistent_configs(), then scale down: while estimate > limit: reduce num_stages (3→2→1), then reduce BLOCK_M/BLOCK_N to 64, then BLOCK_K... but reducing BLOCK_K changes numerics. Rule allows error up to 1.2x of original; halving BLOCK_K might increase error? Generally smaller BLOCK_K accumulation is fine (more sequential adds of smaller dots... actually each tl.dot of BK=32 internally sums in fp32 anyway). Error vs fp64 reference: with BLOCK_K smaller, more outer iterations each with fp32 accumulate — actually likely *better* or same. But the risk is "结果不许变差" measured. Keep BLOCK_K unchanged if possible.

Let's compute for 64KB limit each dtype/layout, layout only affects strides not smem... but rule says params can depend on layout. Layout doesn't affect smem, so no need.

fp32: BM=128,BN=128,BK=32,stages=3, elem=4 → 98304. stages=2 → 65536 exactly = limit, not allowed (must be ≤ limit? 65536 is the hardware limit, so required ≤65536 works? The error said Required 99328 > 65536. If required == 65536 probably OK but tight). Better stages=2 with BN=64: 2*(128*32+32*64)*4 = 2*(4096+2048)*4 = 2*6144*4=49152. Good. Or stages=2, BM=64,BN=128: 2*(2048+4096)*4=49152 too.

fp16: BM=128,BN=256,BK=64,stages=3,elem=2 → 147456. stages=2 → 98304 > 64K. stages=1 → 49152 ok. Or stages=2 with BN=128: 2*(8192+8192)*2=65536 exactly; with BN=64: 2*(8192+4096)*2=49152.

bf16: BM=128,BN=128,BK=64,stages=3 → 3*(8192+8192)*2=98304 → matches roughly? Reported 99328 was for... whichever. stages=2 → 65536 exactly. Hmm.

Better: on gfx950 (163840 limit) keep original configs. On 65536 devices, use a "safe" ladder.

Also note gfx950's special bf16 config: BM=128,BN=64,BK=128,stages=3 → 3*(16384+8192)*2 = 147456 ≤163840 ok.

Design of config selection:

```python
_MATMUL_ELEMS = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}

def _smem_bytes(cfg, elem):
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * elem
```

Hmm, does the actual estimate 99328 fit for the fp32 config? 98304 + 1024. My estimate underestimates by 1024. So add safety margin. What is that 1024? Possibly the bias load buffer, or scratch. Could be padding for alignment. I'll add a margin parameter, e.g., + 4096 bytes and also require ≤ limit. Or use a factor 1.1. Let's use `+ 2048`.

Actually a cleaner approach: define candidate ladder and pick the first that fits with margin; plus OutOfResources retry loop that walks down the ladder. That guarantees runtime success regardless of estimate accuracy. The 体检 compiles for real on each card and reports smem — so estimates need not be perfect but should choose good configs. The health check "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they simulate device props presumably by monkeypatching? They just compile with the chosen params. So we should pick params that compile on 65536 limit. If we rely on catching OOR at runtime, the health check might compile the first candidate and see failure? Unclear. Safer: make the estimate conservative so the first candidate always fits.

Let's implement a robust ladder:

For a given base config (dtype-dependent), generate ordered candidates by reducing: first num_stages 3→2→1, then BLOCK_M 128→64, then BLOCK_N 256/128→128→64. Choose the first whose estimate + margin ≤ limit; if none, smallest (BM=64,BN=64,BK, stages=1).

Compute for 65536 limit, margin 2048 → budget 63488.

fp32 base (128,128,32,3): est 98304 no. stages=2: 65536 >63488 no. stages=1: 32768 yes. Hmm, that loses pipelining. Alternative ordering: reduce BLOCK_N before stages. For fp32: BN=64: stages=3 → 3*(4096+2048)*4=73728 >63488; BN=64,stages=2 → 49152 ✓. That's better perf-wise than stages=1 with BN=128? Probably. Let's design ladder order: try in order: (stages 3,4 default) → reduce BLOCK_M to 64 → reduce BLOCK_N to 64 → reduce num_stages to 2 → num_stages 1.

Let's just compute candidates:

bf16 base (128,128,64,3): 
- (128,128,64,3)=98304 no
- (64,128,64,3)= 3*(4096+8192)*2=73728 no
- (64,64,64,3)=3*(4096+4096)*2=49152 ✓ → good, but small tiles.
Alternatively (128,64,64,3)=3*(8192+4096)*2=73728 no; (128,64,64,2)=49152 ✓. Hmm which is better perf? Hard to say. I'd prefer keeping BLOCK_M=128 (good for wide N) with stages=2 and BN=64: 49152. Or BM=128,BN=128,stages=2 = 65536 exactly — over budget with margin but real requirement likely 65536+1024 = 66560 > 65536 → fails. So no.

Simplest reasonable: prefer reducing num_stages first to 2, then to 1, then reducing blocks. Let's list what each dtype gets under "stages then blocks" with budget 63488:

bf16 (128,128,64): stages2 = 65536 no; stages1 = 32768 ✓. Perf: no pipelining is bad.

Hmm. Trade-off. Let me instead consider a combined ladder ordered by preference list of explicit configs per dtype for the 64KB case. I'll hardcode a "small LDS" config table per dtype for devices with limit ≤ 65536 (well, when the base doesn't fit):

bf16: BM=128, BN=64, BK=64, stages=2 → 49152. 
fp16: BM=128, BN=128, BK=64, stages=2 → 65536 ✗; BN=64 stages=2 → 49152 ✓. Or BM=64,BN=128,BK=64,stages=2 = 49152.
fp32: BM=128, BN=64, BK=32, stages=2 → 2*(4096+2048)*4 = 49152 ✓. Or BK=32,BM=128,BN=128,stages=1=32768.

Also could try stages=3 with tiny blocks: bf16 (64,64,64,3)=49152 ✓.

I think a generic algorithm is cleaner and defensible. Let's do: candidates generated in order:
1. base config
2. base with num_stages reduced (3→2)
3. base with BLOCK_M halved
4. base with BLOCK_N halved
5. (2 then 3), (2 then 4), (2 then 3 then 4) ...
6. num_stages=1 variants

Simpler: iterate over a list of (bm_scale, bn_scale, stages) in a fixed preference order.

Let me define:

```python
def _fit_config(cfg, budget, elem):
    for bm, bn, st in _LADDER:  # preference order
        cand = dict(cfg); cand["BLOCK_SIZE_M"]=cfg["BLOCK_SIZE_M"]*bm; ...
```

Ladder order (multipliers):
(1,1,3), (1,1,2), (1,1,1), (1, 1/2, 3), (1, 1/2, 2), (1/2, 1, 3), (1/2,1,2), (1/2,1/2,3), (1/2,1,1), (1,1/2,1)... getting messy but fine — just generate all combos and sort by a key that prefers keeping big blocks and stages.

Alternative: sort candidate list by (num_stages==1, -stages?...). Let's define sort key = (stages==1, -min(bm_scale,bn_scale)... hmm.

Let me simply define an explicit ordered ladder list of (bm_div, bn_div, stages):

LADDER = [(1,1,None), (1,1,2), (1,2,None), (1,1,1), (1,2,2), (2,1,None), (2,1,2), (2,2,None), (2,2,2), (2,2,1), (1,2,1), (2,4,1), (4,4,1)]

where None means keep cfg value, and 2/4 means divide by that.

Check bf16 base(128,128,64,3,elem2): budget 63488.
- (1,1,3): 98304 no
- (1,1,2): 65536 no
- (1,2,3): (128,64): 3*(8192+4096)*2=73728 no
- (1,1,1): 32768 ✓ → chosen. Meh, stages=1.

I'd rather prefer (1,2,2)=49152 over (1,1,1). Reorder: put bn-div-2 with stages 2 before stages=1:

LADDER = [(1,1,None=keep 3), (1,1,2), (1,2,None), (1,2,2), (1,1,1), (2,1,None), (2,1,2), (2,2,None), (2,2,2), (1,4,None), (1,2,1), (1,4,2), (2,2,1), (4,4,1)]

bf16: (1,1,3)=98304✗, (1,1,2)=65536✗, (1,2,3)=73728✗, (1,2,2)=49152✓ → BM128,BN64,stages2. Good.
fp16 base (128,256,64,3): (1,1,3)=147456✗,(1,1,2)=98304✗,(1,2,3)=(128,128):3*(8192+8192)*2=98304✗,(1,2,2)=65536✗,(1,1,1)=49152✓ → hmm, before that maybe (2,2,3): (64,128): 3*(4096+8192)*2=73728✗. Let's include (1,4,2): (128,64,st2)=49152 ✓ which is nicer than stages=1 with BN=128? Probably keep pipelining. Order: ..., (1,4,3): (128,64,3)= 3*(8192+4096)*2=73728 ✗; (1,4,2)=49152 ✓.

So fp16 → BM128,BN64,BK64,stages2 = 49152.
fp32 base (128,128,32,3): (1,1,3)=98304✗,(1,1,2)=65536✗,(1,2,3)=(128,64,32):3*(4096+2048)*4=73728✗,(1,2,2)=49152✓.

All three get 49152 on 64KB devices. Nice and uniform. Good.

Could we do better with a config at ~63000? e.g., bf16 (128,64,64,st2)=49152; (128,128,64) st2 = 65536 exactly +1024 over. Not available. Fine.

Now the estimate margin: I use budget = limit - 2048. The real requirement was estimate+1024. With margin 2048 we cover it. But for other configs the extra might be larger. Plus runtime OOR fallback: catch triton.runtime.errors.OutOfResources and retry with next ladder entry (or progressively smaller). To catch, need access to error class: `triton.runtime.errors.OutOfResources` — triton is imported in file, so `triton.runtime.errors.OutOfResources` accessible (triton.runtime is imported by triton.compiler presumably; `import triton` gives access to triton.runtime? The traceback shows triton.runtime.errors.OutOfResources; `import triton` usually imports triton.runtime). Safe: use getattr chain and catch Exception broadly checking name? Simpler: wrap with try/except Exception and check "shared memory" or "OutOfResources" in str(e). Let's do:

```python
def _is_out_of_resources(err):
    return type(err).__name__ == "OutOfResources" or "out of resource" in str(err)
```

That avoids attribute issues.

Fallback retry loop: build ordered candidate list; pick first that fits budget; then launch; if OOR raised, advance index and retry (deterministic since sequence is fixed given device/dtype/layout).

Now caching: per (device key, dtype, layout). Use a module-level dict keyed by (gcnArchName/name, shared memory limit, dtype, transposed flag). Actually simpler: key by (device_limit, num_sms?, dtype, transposed). But the chosen config only depends on dtype & limit (and gfx95 special base). Cache anyway for speed.

Now gfx950: limit 163840, bf16 special config (128,64,128,st3): est 3*(16384+8192)*2 = 147456 ≤ 163840-2048 ✓ → keeps as-is. Good, "修之前就好用" preserved. Others on gfx950: base configs bf16 (128,128,64,3)=98304 ✓ fits, fp16 (128,256,64,3)=147456 ✓ fits (≤161792), fp32 (128,128,32,3)=98304 ✓. Good — no change on MI350X.

Now, also should we include num_warps in estimate? On CDNA, LDS is only operand buffers; num_warps doesn't change LDS. Fine.

Layout dependency: b transposed (stride_bk=1, stride_bn=K) vs contiguous (stride_bk=N, stride_bn=1). Triton's LDS layout/swizzle may differ; for transposed B loads, Triton may need different buffering. To be safe, we can add extra margin when layout differs, e.g., extra 4096 margin? Hmm, that could push (1,2,2) candidates... 49152+2048+4096 = 51200 ≤ 65536 fine. Doesn't change selection here. But it allows us to legitimately "make params depend on layout". Actually simpler: keep a small extra margin for transposed b. It's fine either way; the rule says params *may* depend on layout, not must. I'll include layout in the cache key and add a modest extra margin for the strided/transposed case (conservative), without changing the picked configs on these targets. Actually adding complexity risks nothing. I'll do it.

Hmm but careful: if extra margin changes nothing, maybe skip. I'll include it—it's cheap.

Now implement.

Helper functions (new small functions allowed):

```python
_MATMUL_ELEM_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}

_LDS_LADDER = (
    (1, 1, None), (1, 1, 2), (1, 2, None), (1, 4, None), (1, 2, 2),
    (1, 1, 1), (2, 1, None), (2, 1, 2), (2, 2, None), (2, 2, 2),
    (1, 4, 2), (2, 4, None), (1, 8, None), (2, 2, 1), (4, 4, 1),
)
```

Wait order matters. Let's define order explicitly:

1. (1,1,keep)   base
2. (1,1,2)
3. (1,2,keep)
4. (1,2,2)
5. (1,4,keep)
6. (1,4,2)
7. (1,1,1)
8. (2,1,keep)
9. (2,1,2)
10. (2,2,keep)
11. (2,2,2)
12. (2,2,1)
13. (1,4,1)
14. (4,4,1)

Check bf16: 1✗(98304),2✗(65536>63488),3✗(73728),4✓ 49152 → (128,64,64,st2). Good.
fp16: 1✗147456,2✗98304,3✗(128,128,64,3)=98304✗,4=65536✗,5 (128,64,64,3)=73728✗,6 (128,64,64,2)=49152✓.
fp32: 1✗98304,2=65536✗,3 (128,64,32,3)=73728✗,4=49152✓.

Good.

Now code:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, None)
        if value:
            return int(value)
    return 65536
```

Hmm rule 5 says AMD has shared_memory_per_block; NV has optin. getattr fine (props attribute access, not a function). OK.

```python
def _matmul_lds_bytes(cfg: dict, elem_bytes: int) -> int:
    return (
        cfg["num_stages"]
        * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"])
        * elem_bytes
    )
```

```python
def _matmul_candidates(base: dict, budget: int, elem_bytes: int) -> list:
    out = []
    for bm_div, bn_div, stages in _LDS_LADDER:
        cand = dict(base)
        cand["BLOCK_SIZE_M"] = max(base["BLOCK_SIZE_M"] // bm_div, 16)
        cand["BLOCK_SIZE_N"] = max(base["BLOCK_SIZE_N"] // bn_div, 16)
        if stages is not None:
            cand["num_stages"] = stages
        out.append(cand)
    # dedupe, keep order, first that fits, else all
    ...
```

Return list ordered with fitting ones first? For fallback we want: first the first fitting one, then continue down the ladder (smaller). Let's return the full ordered list; selection at runtime: iterate, pick first that fits budget AND fits actual (retry on OOR). Since ladder is ordered by preference but not strictly decreasing smem, a later entry may be bigger. For retry, just take the next index that fits budget.

Simplify: function returns list of candidates filtered to those that fit budget (in ladder order), plus if empty, the last 2 entries regardless. Then runtime picks candidates[0], and on OOR tries candidates[i+1] (each fits estimate).

Now the launcher:

```python
def _matmul_persistent_launch(a, b, bias, out_dtype, ...):
```

Hmm, I need to restructure _matmul_persistent_triton to use a shared config-picking + launch-with-retry helper for both matmul and bmm. Since bmm kernel takes extra args, write a generic runner:

```python
def _run_persistent(matmul_fn, grid_fn, args, kw, base_cfg, elem_bytes, extra_margin):
    ...
```

Let me write:

```python
def _pick_matmul_configs(dtype: torch.dtype, b_transposed: bool) -> list:
    key = (dtype, bool(b_transposed))
    cached = _CONFIG_CACHE.get(key)
    if cached is not None:
        return cached
    base = _matmul_persistent_configs()[dtype]  (raise ValueError if missing)
    limit = _shared_memory_limit()
    elem = _MATMUL_ELEM_BYTES.get(dtype, 4)
    margin = 2048 + (4096 if b_transposed else 0)
    cands = _matmul_candidates(base, limit - margin, elem)
    _CONFIG_CACHE[key] = cands
    return cands
```

Wait but cache key should also include device (arch). If someone switches devices... include device name in key: `torch.cuda.get_device_properties(0).gcnArchName` maybe not present on NV. Use `str(getattr(props,'gcnArchName','')) + name + limit`. Simpler: key = (device_limit, dtype, transposed) plus arch string via getattr with default. I'll compute a device tag string.

Hmm, keep it simple but correct: 

```python
def _device_tag() -> str:
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", None) or getattr(props, "name", "")
    return f"{arch}:{_shared_memory_limit()}"
```

Now the launch with retry:

```python
def _launch_with_lds_fallback(launch, candidates):
    last_err = None
    for i, cfg in enumerate(candidates):
        try:
            launch(cfg)
            return
        except Exception as err:
            if not _is_out_of_resources(err):
                raise
            last_err = err
    raise last_err
```

Careful: launch failures after partial execution — OutOfResources happens at compile/launch time before execution, so retry is safe.

Now write the two entries.

_matmul_persistent_triton: replace config selection and launch.

```python
    configs = _matmul_persistent_configs()
    matmul_kernel_persistent[grid](...)
```
→

```python
    candidates = _pick_matmul_configs(a.dtype, b.stride(0) == 1 and b.stride(1) != b.stride(0) ... )
```

How to detect transposed view? b for nn.Linear weight: shape (K, N)? In this code b.shape = (K, N) and strides: for nn.Linear weight stored as (N, K) contiguous, transposed → b has stride(0)=1, stride(1)=N (i.e., non-contiguous, K-major). Detect: `b.stride(0) == 1 and b.stride(1) != 1` → transposed-ish. Let's define layout tag as a small string: "b_col" if b.stride(0)==1 and b.stride(1)!=b.stride(0)... Simpler: `_b_layout(b) = "k_major" if b.stride(0) == 1 else "n_major"`. Fine.

Now writing launch closure for matmul:

```python
    def _launch(cfg):
        matmul_kernel_persistent[grid](
            a, b, c, bias, M, N, K,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
            NUM_SMS=NUM_SMS, A_LARGE=..., B_LARGE=..., C_LARGE=..., HAS_BIAS=..., **cfg,
        )
```

Note grid uses META["BLOCK_SIZE_M"], fine with varying cfg.

For bmm: config dict replaced by candidate list; dtype check preserved (raise ValueError for unsupported dtype). _matmul_persistent_configs() returns only 3 dtypes, so for bmm keep the check: if dtype not in _MATMUL_ELEM_BYTES... actually keep existing behavior: build from _matmul_persistent_configs() keys. Let's have _pick_matmul_configs raise ValueError with the same message style? For bmm, the original raises ValueError "Unsupported dtype ... Supported dtypes are ...". Keep that check in bmm before calling picker.

Also `_matmul_persistent_configs()` for gfx95 returns matrix_instr_nonkdim key — pass through as part of cfg (dict(cfg) copies it). Fine.

Now grid for bmm computed from config["BLOCK_SIZE_M"]/["BLOCK_SIZE_N"] — must be computed per candidate. So restructure: compute inside launch closure using cfg.

Let me write full replacement blocks.

Block 1: add helpers after `_is_gfx95 = is_gfx95_supported()`? The rule says only modify those four top-level defs and may add small functions. Adding helpers right after `_matmul_persistent_configs` region is fine. I'll insert helpers before `def _matmul_persistent_configs`.

Let me now write code carefully.

```python
_MATMUL_ELEM_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}

# (BLOCK_SIZE_M 除以几, BLOCK_SIZE_N 除以几, num_stages 改成几；None 表示沿用原值)。
# 顺序即优先级：先降流水级数，再降 tile，最后才动 K（不动，避免改变累加顺序）。
_LDS_LADDER = (
    (1, 1, None),
    (1, 1, 2),
    (1, 2, None),
    (1, 2, 2),
    (1, 4, None),
    (1, 4, 2),
    (1, 1, 1),
    (2, 1, None),
    (2, 1, 2),
    (2, 2, None),
    (2, 2, 2),
    (2, 2, 1),
    (1, 4, 1),
    (4, 4, 1),
)

_LDS_SLACK = 2048
_LDS_TRANSPOSED_SLACK = 4096

_matmul_config_cache: dict = {}


def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, 0)
        if value:
            return int(value)
    return 65536


def _device_tag() -> str:
    props = torch.cuda.get_device_properties(0)
    arch = getattr(props, "gcnArchName", None) or getattr(props, "name", "")
    return str(arch) + ":" + str(_shared_memory_limit())


def _matmul_lds_bytes(cfg: dict, elem_bytes: int) -> int:
    return (
        cfg["num_stages"]
        * (
            cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
            + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
        )
        * elem_bytes
    )


def _matmul_lds_candidates(base: dict, budget: int, elem_bytes: int) -> list:
    candidates = []
    seen = set()
    for bm_div, bn_div, stages in _LDS_LADDER:
        cfg = dict(base)
        cfg["BLOCK_SIZE_M"] = max(base["BLOCK_SIZE_M"] // bm_div, 16)
        cfg["BLOCK_SIZE_N"] = max(base["BLOCK_SIZE_N"] // bn_div, 16)
        if stages is not None:
            cfg["num_stages"] = stages
        key = (cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["num_stages"])
        if key in seen:
            continue
        seen.add(key)
        candidates.append(cfg)
    fits = [c for c in candidates if _matmul_lds_bytes(c, elem_bytes) <= budget]
    if fits:
        return fits
    return candidates[-3:] if len(candidates) >= 3 else candidates
```

Hmm: if nothing fits (shouldn't happen), return smallest ones. But candidates[-3:] are (2,2,1) etc. Fine.

But wait: for the retry loop we also want candidates that might exceed budget? No, first-fit within budget is fine; if actual usage exceeds budget despite estimate, retrying further down ladder helps.

```python
def _is_out_of_resources(err: BaseException) -> bool:
    if type(err).__name__ == "OutOfResources":
        return True
    return "out of resource" in str(err).lower()


def _launch_within_lds(launch, candidates) -> None:
    last_err = None
    for index, cfg in enumerate(candidates):
        try:
            launch(cfg)
            return
        except Exception as err:
            if not _is_out_of_resources(err):
                raise
            last_err = err
            if index + 1 < len(candidates):
                continue
    raise last_err


def _matmul_configs_for(dtype: torch.dtype, b_layout: str) -> list:
    key = (_device_tag(), dtype, b_layout)
    cached = _matmul_config_cache.get(key)
    if cached is not None:
        return cached
    base = _matmul_persistent_configs()[dtype]
    elem_bytes = _MATMUL_ELEM_BYTES.get(dtype, 4)
    slack = _LDS_SLACK + (_LDS_TRANSPOSED_SLACK if b_layout == "b_k_major" else 0)
    candidates = _matmul_lds_candidates(base, _shared_memory_limit() - slack, elem_bytes)
    _matmul_config_cache[key] = candidates
    return candidates
```

Note `_matmul_persistent_configs()[dtype]` KeyError for unsupported dtype → bmm handles its own ValueError first.

Now _matmul_persistent_triton body replacement:

Replace from `    configs = _matmul_persistent_configs()` through the launch call.

```python
    b_layout = "b_k_major" if b.stride(0) == 1 and b.stride(1) != 1 else "b_n_major"
    candidates = _matmul_configs_for(a.dtype, b_layout)

    def _launch(cfg):
        matmul_kernel_persistent[grid](
            a,
            b,
            c,
            bias,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            NUM_SMS=NUM_SMS,
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            HAS_BIAS=bias is not None,
            **cfg,
        )

    _launch_within_lds(_launch, candidates)
    return c
```

For bmm: replace config dict with picker. Keep dtype validation.

```python
        if dtype not in _matmul_persistent_configs():
            raise ValueError(...)
        b_layout = "b_k_major" if b.stride(1) == 1 and b.stride(2) != 1 else "b_n_major"
        candidates = _matmul_configs_for(dtype, b_layout)

        def _launch(cfg):
            num_tiles_per_batch = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"])
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)
            bmm_kernel_persistent[grid](...)
        _launch_within_lds(_launch, candidates)
```

For b, layout: b is (B, K, N); transposed view means stride(1)==1 (K contiguous) and stride(2)!=1.

Careful with closure over M,N,B etc — fine.

Note: `configs` variable name removed; ensure no leftover references.

Also `dtype not in _matmul_persistent_configs()` — the dict keys are torch dtypes; fine. But original message lists configs.keys(). Keep.

Now also `_matmul_persistent_configs` itself — should I change it? Not necessary; the picker adjusts. But maybe add a docstring note. Keep unchanged to minimize risk. Actually the task says I may modify it; no need.

One concern: the health-check compiles "算出来的参数" per card without a GPU — they probably monkeypatch torch.cuda.get_device_properties. Our code calls torch.cuda.get_device_properties(0) in _device_tag and _shared_memory_limit — that's allowed ("查显卡信息的几个函数"). If they mock, fine.

Also potential issue: catching Exception broadly during launch — Triton compile errors (not OOR) re-raised. Good.

Another concern: `_launch_within_lds` — if a launch raises OutOfResources, does partial state corrupt? No.

Also should the estimate include the extra 1024? Slack 2048 covers.

Double-check numbers with the real reported config: fp32 default (128,128,32,3) → we computed 98304 vs reported 99328 (=98304+1024). Our chosen fp32 (128,64,32,2): est 49152, real ≈ 50176 ≤ 65536 ✓.

Let me also double check bf16 choice (128,64,64,st2): est 2*(128*64 + 64*64)*2 = 2*(8192+4096)*2 = 49152 ✓ real ~50176.

gfx950: bf16 special base (128,64,128,3, matrix_instr_nonkdim=16): est 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2=147456; budget 163840-2048=161792 ✓ first candidate kept → unchanged behavior. 

fp16 on gfx950: base (128,256,64,3) est 147456 ≤161792 ✓ unchanged. fp32: 98304 ✓ unchanged. Good.

gfx1151 etc: all get the reduced ones.

MI300X gfx942 with 65536: previously it "worked"? The problem says gfx950 修之前就好用. For gfx942 with 64KB the original configs would OOR too... but they listed it as target. Our fix handles it.

One more: does the kernel's LDS also include space for the accumulator on some backends? On CDNA, mfma accumulators in registers. Fine, and we have retry fallback anyway.

Now write the SEARCH/REPLACE blocks with exact text from the file.

Block A: insert helpers — anchor on:

```
def _matmul_persistent_configs() -> dict:
```
preceded by blank line. I'll SEARCH:

```
def _matmul_persistent_configs() -> dict:
    configs = {
```
and REPLACE with helpers + that.

Block B: SEARCH the config+launch part of _matmul_persistent_triton:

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

Block C: bmm section from `        # Use fixed kernel configuration for determinism` through the launch and `return c`.

Let me write block C search text exactly:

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
            ...
            **config,
        )

        return c
```

I'll include the whole thing.

Note: in bmm, `_matmul_persistent_configs()` base for bmm dtypes are the same defaults. Good.

Write it out.