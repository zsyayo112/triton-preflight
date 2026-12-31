We need to design launch code that shrinks block sizes / stages so shared memory fits 64 KiB, on AMD targets, for bf16/fp16/fp32, both layouts (b contiguous, b transposed view), without changing kernel body, without changing entry signatures, and determinism depends only on device, dtype, layout (not M,N,K,B).

Shared memory usage estimate for this kernel: per stage, tiles A: BLOCK_M*BLOCK_K, B: BLOCK_K*BLOCK_N elements, times sizeof(dtype), times num_stages. Plus maybe epilogue. Required 99328 for... let's figure out: bf16 config BLOCK_M=128, BLOCK_N=128 (or 256 for fp16), BLOCK_K=64, stages=3.

bf16: (128*64 + 64*128)*2 bytes = (8192+8192)*2 = 32768 per stage; *3 = 98304. Plus 1024 = 99328. Yes matches the error (99328). So estimate = num_stages * (BM*BK + BK*BN) * itemsize, plus a bit (1024 bytes, maybe for something else — maybe the bias/epilogue or reduction scratch). Actually 99328-98304=1024. Hmm, maybe there's some extra. Let's just use formula: stages*(BM*BK+BK*BN)*elem + 1024 slack.

We need to pick configs that fit in 65536 for each dtype and device class. Also must not degrade accuracy: smaller BLOCK_K reduces accumulation length? Actually tl.dot with BLOCK_K — accumulation in fp32 within dot; changing BLOCK_K changes summation order across K which could change results slightly, but accuracy vs float64 should not be worse (probably better or same). Reducing BLOCK_N/BLOCK_M doesn't change numerics (each output element still sums over K in chunks of BLOCK_K in fp32 accumulator, in order). Changing BLOCK_K does change order of summation (chunked dot). tl.dot's inner accumulation for a k-slice is done in fp32 with tensor cores; error typically fine. Reducing BLOCK_K generally reduces error slightly. Increasing it also fine. Keep BLOCK_K same if possible to be safe — but need to reduce shared memory: we can reduce num_stages to 2 or 1, and reduce block sizes.

Constraints: launch params depend only on device/dtype/layout, not M,N,K,B. So we must pick a config that fits for all shapes — fine since block sizes are fixed.

Also note "layout" matters: b contiguous (stride_bk = N, stride_bn = 1) vs b transposed view (nn.Linear weight: shape (K, N) with stride (1, K) i.e., b.t() of contiguous (N,K)). Does layout affect shared memory? No, but it can affect performance; also possibly Triton might need different config. The task says both layouts must "起得来" (launch successfully). Shared memory doesn't depend on layout, but we should include layout in config decision (allowed) — mainly maybe to choose different configs for perf. Simplest: compute a shared-memory-aware config per (dtype, device, layout) — the layout key allows different tuning, but we can also just make it identical. But careful: determinism requires bitwise identical results for the same row regardless of batch position — that's per-entry. For matmul_persistent, config chosen per dtype/device/layout is fine.

However: there's a subtlety — bitwise determinism across different configs is not required. Only that the same config is used for a given call. Fine.

Also we must catch OutOfResources as a fallback: if compile raises OutOfResources, retry with smaller config. The health check compiles for each card without GPU ("拿你的启动代码在每张目标卡上算出来的参数真编译一遍") — so config computation must work without a GPU? "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — they simulate device properties presumably, and compile for each target, reporting shared memory. So our device query code must be robust and produce params that compile within 64 KiB. Maybe they monkeypatch torch.cuda.get_device_properties. We should handle:

- AMD: gcnArchName like "gfx1100", shared_memory_per_block attribute = limit.
- NVIDIA: shared_memory_per_block_optin.
- Both have name, multi_processor_count.
- torch.version.hip None on NVIDIA.

Design:

Helper `_smem_limit()`: returns limit or a default (e.g., 65536) — for gfx950, shared_memory_per_block = 163840 per the problem statement? Actually gfx950 shared_memory_per_block is 163840 per the statement (that's the "上限"). Hmm real gfx950 has 160KB LDS per CU but max per block workgroup is 64KB... but the statement says limit 163,840 and "修之前就好用" for gfx950 — the bf16 gfx95 config: BM=128, BN=64, BK=128, stages=3: (128*128 + 128*64)*2 = (16384+8192)*2 = 49152 per stage *3 = 147456 <= 163840. Yes fits with 160KB. So on gfx950 keep the existing config. On others use the default dict but shrink to fit 64KB.

We need per-device, per-dtype config with estimated shared memory <= limit.

Estimate: stages * (BM*BK + BK*BN) * elem_size + overhead (1024?). To be safe, compute `num_stages * (BM*BK + BK*BN) * itemsize` and add a small slack, require <= limit. Actually real Triton requirement 99328 vs our computed 98304: +1024. What is the extra 1024? Possibly the kernel also allocates shared memory for something else, e.g., the bias load? Or `tl.range(flatten=True)`? Hmm. On AMD, maybe padding for swizzle. Hard to know exactly. Safer: require computed <= limit - 4096 slack, or add 2048. Let's think: we want configs that truly fit. Let's choose configs with computed smem comfortably below limit.

Also the fallback: catch triton.runtime.errors.OutOfResources and retry with smaller config. But if we pick safe configs, fallback rarely triggers; still include it for robustness (the rule allows catching it). But the health check compiles directly — presumably they call our launcher? "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they take the params computed by our launch code and compile the kernel. So we need our chosen config's smem <= limit for all six cards (except gfx950 with 160KB).

Let's now compute for each dtype default and shrink.

itemsize: bf16=2, fp16=2, fp32=4.

Default bf16: BM=128,BN=128,BK=64,stages=3 → per stage (128*64+64*128)*2=32768, total 98304 >65536. Need shrink.

Options for 64KB with 16-bit:
- stages=2: per stage budget ~32KB → (BM*BK+BK*BN)*2 <= 32768 → BM*BK+BK*BN <= 16384. E.g., BM=128,BN=128,BK=64 → 16384 exactly → total 65536 exactly = limit; plus overhead 1024 → exceeds. So need less: e.g., BM=128,BN=64,BK=64: (8192+4096)*2=24576 per stage, *2 = 49152 + overhead fits. Or BM=64,BN=128,BK=64 same. Or stages=3 with smaller: (BM*BK+BK*BN)*2*3 <= ~64512 → BM*BK+BK*BN <= 10752. E.g., BM=64,BN=128,BK=64: 4096+8192=12288*2*3=73728 too big. BM=64,BN=64,BK=64: 8192*2*3=49152 fits, 3 stages. Hmm.

Performance matters somewhat but the primary requirement is correctness and fitting; "结果不许变差" only about accuracy, not speed. But we should aim for reasonable performance. Let's pick per dtype:

For 16-bit dtypes (bf16, fp16): choose BM=128, BN=64, BK=64, stages=3? per stage (8192+4096)*2=24576, *3=73728 >65536. No. stages=2: 49152 fits with room (16KB headroom). Or BM=128,BN=128,BK=32,stages=3: (4096+4096)*2=16384 per stage *3=49152 fits. That keeps BN=128, K-chunks of 32, 3 stages. Which is faster? On CDNA (gfx90a/942), larger BLOCK_K helps MFMA utilization... Actually for fp16/bf16 with BLOCK_K=32, each tl.dot is 128x32x128 — fine. Hmm.

Simpler robust approach: keep BM=128, BN=128 (or fp16 BN=256 reduced), BK=64, stages=2 → (BM*BK+BK*BN)*2*2:
- bf16 BM128 BN128 BK64 stages2 = 16384*2*2=65536 exactly → plus overhead → fails. Need BM=128,BN=64: 49152. Or BK=32: (4096+4096)*2*2=32768 → very safe, could even do stages=3: 49152.

Let me consider a "shrink ladder" algorithmic approach instead of hand-tuning: compute configs from defaults, and if estimated smem > limit, reduce num_stages (3→2→1), then reduce BLOCK_N (256→128→64), then BLOCK_M, then BLOCK_K. This is deterministic, depends only on dtype/device. That's clean and robust, and handles gfx950 (160KB: default bf16 98304 fits → keep; but gfx95 has special config anyway).

Wait but rule 4: params may only depend on device, dtype, layout. An algorithm using device limit is fine.

Also we must keep the gfx95 special bf16 config when it fits (it does on 160KB). But on gfx950, fp16 default: BM=128,BN=256,BK=64,stages=3 → (8192+16384)*2 = 49152 per stage *3 = 147456 <= 163840 fits. fp32: BM=128,BN=128,BK=32,stages=3: (4096+4096)*4=32768 per stage*3=98304 <= 163840 fits. So on gfx950 everything unchanged — "修之前就好用" confirmed. Good: our algorithm should leave gfx950 configs untouched (estimated smem fits within 163840 with slack).

But careful with slack: if we require computed + 2048 <= limit, gfx950 bf16: 98304+2048 ok; gfx95 special: 147456+2048 < 163840 ok; fp16 147456 ok; fp32 98304 ok. Good, unchanged on gfx950.

On 64KB cards:
- bf16 default 98304 → reduce stages: 2 → 65536+2048 >65536 fails; stages=1 → 32768+2048 ok. But stages=1 kills performance. Better order: reduce BLOCK_N first? Let's design ladder to produce decent perf: reduce num_stages to 2, then if still too big reduce BLOCK_N (256→128→64), then BLOCK_K (64→32), then BLOCK_M.

Alternatively pick explicit configs per dtype for 64KB — simpler to reason and verify:

bf16 (2 bytes), limit 65536:
Candidate: BM=128, BN=128, BK=32, stages=3, warps=8: smem = 3*(128*32+32*128)*2 = 3*16384=49152. Fits with 16KB headroom. Accuracy: BLOCK_K=32 → tl.dot 128x32 @ 32x128; accumulation order changes vs BK=64 but error should be similar or better (fp32 accumulate). Fine.

Hmm but on AMD, BLOCK_K=32 with bf16 might halve throughput vs 64? MFMA instructions on CDNA are like 16x16x16 or 32x32x8; BK=32 still fine. Perf isn't graded strictly ("结果不许变差" = accuracy). But better to keep decent. Alternative: BM=128, BN=64, BK=64, stages=2: 2*(8192+4096)*2=49152. Same smem. Which is faster? Hard to say. I'd go with keeping larger tiles and fewer stages? For persistent matmul on 64KB, typical AMD configs: e.g., on RDNA3 (gfx1100), Triton matmul tutorial uses BLOCK 128x128x32 stages 2/3? Actually Triton tutorial persistent matmul on RDNA uses BLOCK_M=128, BLOCK_N=128, BLOCK_K=32? The AMD tutorial `09-persistent-matmul` uses BLOCK_SIZE_M=128, N=256, K=32? Hmm.

Simplest defensible: stages=2 with BK=64 and BN=64 for bf16... Let me think about which choice minimizes risk: any config that fits is fine for the check. Accuracy: fp32 accumulate in all; error vs float64 dominated by fp32 accumulation rounding, roughly independent of blocking. Changing BK changes order → error roughly same. Rule says error at most 1.2x original — fine.

I'll write an algorithmic shrinker — more robust across devices and layouts, and it naturally handles the gfx95 special case.

Layout consideration: b transposed view — does shared memory change? No. But the rule says params may depend on layout; we don't need to. However, maybe for perf on transposed B we might want different config, but not required. Keep layout out or include trivially. Simpler: don't use layout (allowed — "只能由...决定" means must not depend on M,N,K,B; depending on a subset is fine).

But wait — there might be a hidden gotcha: with b as transposed view, Triton's load of B may be non-coalesced but smem same. Fine.

Now the OutOfResources fallback: wrap launch in try/except; on OutOfResources, retry with a more reduced config (e.g., stages=1, or smaller blocks). Since config must not depend on M,N,K,B, fallback must also depend only on device/dtype/layout — the fallback config is a fixed smaller config, fine. But note: if first launch fails with OutOfResources, nothing was computed, retrying is safe. Implement `_launch_with_fallback` that tries config, on OutOfResources tries progressively smaller configs (fixed ladder), up to something minimal. Since our estimate should be right, fallback is a safety net. But careful: the health check may simulate and expect our chosen config to compile — the fallback wouldn't be triggered if estimate correct.

But hmm, the health check: "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they take params computed by launch code and compile. If our estimate is wrong and actual compile needs more, fallback would matter only at runtime. To be safe make estimate conservative (add slack) and ensure fallback exists.

Now let's design the estimate function:

```python
def _matmul_smem_bytes(cfg, elem_size):
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]) * elem_size
```

Add slack of, say, 2048? Observed overhead 1024 for bf16 config. Let's add 4096 to be safe? But then on 64KB cards we need computed <= 61440. Let's check candidates.

Config choice approach: start from defaults (with gfx95 override), then loop:
- while est + slack > limit: reduce num_stages (min 1? maybe 2?) then blocks.

Order of reduction matters for perf: I'd reduce stages first to 2, then reduce BLOCK_N by halving (down to 32?), then BLOCK_K halving (down to 16? tl.dot needs >=16), then BLOCK_M halving.

Let me hand-compute results for each dtype on 64KB (slack 2048, so budget 63488):

bf16 default: 128/128/64/s3 = 98304.
- stages 3→2: 65536 > 63488. 
- reduce BN 128→64: 2*(8192+4096)*2 = 49152 ✓. Result: BM=128,BN=64,BK=64,stages=2. Good.

fp16 default: 128/256/64/s3 = 147456.
- stages→2: 98304 >63488.
- BN 256→128: 2*(8192+8192)*2=65536 >63488. Ugh, just over.
- BN→64: 2*(8192+4096)*2=49152 ✓. Result BM=128,BN=64,BK=64,s2.

Hmm fp16 ending same as bf16 — fine.

fp32 default: 128/128/32/s3 = 3*(4096+4096)*4 = 98304.
- stages→2: 65536 >63488.
- BN→64: 2*(4096+2048)*4 = 49152 ✓. Result BM=128,BN=64,BK=32,s2.

Alternatively reduce BK for fp32: BM=128,BN=128,BK=16,s2: 2*(2048+2048)*4=32768; BK=16 may be inefficient. BN=64 fine.

Hmm, but maybe better to prefer reducing BLOCK_K before BLOCK_N to keep wide tiles? Perf-wise on AMD, N=64 tiles with 8 warps... it's fine.

Actually, wait: should we prefer stages=2 with BN=128 for bf16 by reducing BK to 32? 2*(128*32+32*128)*2 = 2*16384=32768, lots of room; could then raise stages to 3: 49152 ✓. That keeps BN=128 (better for wide N) with 3 stages and BK=32. Which is better perf? Unclear. Either is acceptable.

Let me design ladder more carefully to produce good configs: For 16-bit, target ~48-56KB used. Options:
- 128x128x32 s3: 49152 ✓ (keeps 128x128 tile, 3 stages) — this seems nice and close to original shape.
- 128x64x64 s2: 49152 ✓.

For fp32: 128x128x32 s2: 65536 ✗ (over budget 63488). 128x64x32 s2: 49152 ✓. Or 128x128x16 s3: 3*(2048+2048)*4=49152 ✓ but BK=16 poor.

I think an explicit per-dtype table for "small LDS" devices is cleaner and easier to verify than a generic ladder, plus keep the gfx95 special case. But a ladder is more robust to unknown devices (e.g., if limit were even smaller). The six target cards all have 64KB except gfx950. Explicit table + ladder fallback + OutOfResources retry gives robustness.

Let me now also double check: does the epilogue need extra smem? The observed 1024 extra — maybe from `tl.range(flatten=True)` or from the `bias` load? Or AMD-specific scratch for `tl.dot`? We add slack 2048–4096. With explicit configs at 49152, we have 16KB headroom — very safe.

But wait: what about num_warps and registers? Not our concern (OutOfResources only mentions shared memory; register spills don't throw OutOfResources for smem).

Also consider: the health check compiles "在每张目标卡上算出来的参数" — presumably they run our config-selection function with mocked device properties and then compile the kernel for that target. Our function must not crash without GPU. `get_device_core_count()` calls torch.cuda.get_device_properties(0) — they said the check doesn't use a GPU but they'd mock it. We should make device-property queries defensive (getattr with fallback) but still correct on real hardware.

Device detection:
```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return getattr(props, "shared_memory_per_block", 65536)
    return getattr(props, "shared_memory_per_block_optin", 65536)
```
Problem statement says AMD has `shared_memory_per_block` (the limit) and NVIDIA has `shared_memory_per_block_optin`. Use torch.version.hip to distinguish. Fallback 65536.

Also gfx950 detection: `_is_gfx95` already exists and its config fits in 163840. But careful: what if limit query returns 163840 on gfx950 — yes per statement shared_memory_per_block=163840.

Hmm, but is `_is_gfx95` computed at import time via torch.cuda — fine, keep.

Now, does the gfx95 config fit? 128/64/128 s3 bf16: 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 3*49152=147456 <= 163840 - slack(2048)=161792 ✓. Keep unchanged. 

fp16 on gfx950: default 128/256/64 s3 = 147456 ✓ keep. fp32: 128/128/32 s3 = 98304 ✓ keep.

Now the shrink path for 64KB devices. Explicit table:

```python
def _shrink_configs(configs, limit, elem_sizes):
    ...
```

Let me write:

```python
def _matmul_smem(config, elem_size):
    return (
        config["num_stages"]
        * (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
           + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"])
        * elem_size
    )
```

Then `_fit_config(config, limit)`:

```python
def _fit_config(config, limit):
    elem = _ELEM[config["dtype"]]...
```

Hmm, config dict doesn't carry dtype. Write fit per dtype using itemsize passed in.

Plan code:

```python
_MATMUL_SMEM_SLACK = 4096

def _matmul_smem_bytes(cfg, itemsize):
    return (
        cfg["num_stages"]
        * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
           + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"])
        * itemsize
    )

def _device_lds_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    else:
        limit = getattr(props, "shared_memory_per_block", None)
    if not limit:
        limit = 65536
    return int(limit)
```

Wait — does torch expose shared_memory_per_block on AMD? The task says yes (gcnArchName and shared_memory_per_block exist on AMD; shared_memory_per_block_optin on NVIDIA). Trust the task statement. But maybe on some AMD versions the attribute is missing → fallback 65536 safe.

Hmm, actually on real PyTorch, `shared_memory_per_block_optin` exists on CUDA; on ROCm maybe `shared_memory_per_block`? The task explicitly states what's available, so fine.

Fit function:

```python
def _fit_matmul_config(cfg, limit, itemsize):
    cfg = dict(cfg)
    def fits():
        return _matmul_smem_bytes(cfg, itemsize) + _MATMUL_SMEM_SLACK <= limit
    if fits():
        return cfg
    # 1) fewer stages
    while cfg["num_stages"] > 2 and not fits():
        cfg["num_stages"] -= 1
    # 2) shrink BLOCK_N, then BLOCK_K, then BLOCK_M
    for key in ("BLOCK_SIZE_N", "BLOCK_SIZE_K", "BLOCK_SIZE_M"):
        while cfg[key] > 16 and not fits():   # BLOCK_K/M min 16? BLOCK_N min 16
            cfg[key] = max(cfg[key] // 2, 16)
    ...
```

Hmm order: after stages=2, halve N until fits. For bf16: stages 3→2 gives 65536 > budget (65536-4096=61440). Halve N 128→64: 49152+4096=53248 ✓. fp16: stages→2 = 98304; N 256→128: 65536+4096 > 61440; N→64: 49152 ✓. fp32: stages→2=65536 >61440; N 128→64: 49152 ✓. 

But hold on — with slack 4096, bf16 at stages=2,BN=128 is 65536, and actual hardware required for original was computed+1024. So 65536+1024 > 65536 fails anyway. Good, must halve.

But is it better to first try reducing BLOCK_K (keeping BN=128) rather than BN? E.g., bf16: BK 64→32, stages 3: 3*(4096+4096)*2=49152 ✓ keeps 128x128 tile with 3 stages. Perf on AMD: 128x128x32 with 3 stages vs 128x64x64 with 2 stages. Honestly both okay. I'll choose order: reduce stages to 2, then reduce BLOCK_K to 32 (if still over), then BLOCK_N, then BLOCK_M. Let's compute with that order:

bf16: s3→s2: 65536 >61440. BK 64→32: 2*(128*32+32*128)*2 = 32768 ✓. Then we could try re-raising stages? Meh. Result 128/128/32 s2 = 32768. Half the LDS unused. Could bump stages back to 3: 49152 ✓. Nice: 128x128x32 s3.

fp16: s3→s2: 98304>61440; BK 64→32: 2*(128*32+32*128)*2=65536 >61440; BK→16: 2*(2048+4096)*2=24576 ✓ but BK=16 bad. Then BN halving wouldn't happen since BK loop goes to 16 first. Hmm, order matters. Better order: stages → BN → BK → BM? With stages=2:
- bf16: 65536>61440 → BN→64: 49152 ✓ (128/64/64 s2)
- fp16: 98304 → BN 256→128: 65536>61440 → BN→64: 49152 ✓ (128/64/64 s2)
- fp32: 65536 → BN→64: 49152 ✓ (128/64/32 s2)

All end at 49152 with BN=64. Decent, uniform. Alternatively try both and pick... overkill.

Alternatively, explicitly define target configs per dtype for 64KB devices (clearer, guaranteed):

- bf16: BM=128, BN=128, BK=32, GROUP=8, stages=3, warps=8 → 49152.
- fp16: BM=128, BN=128, BK=32, stages=3 → 49152. (Original fp16 had BN=256; reduced.)
- fp32: BM=128, BN=64, BK=32, stages=2 → 49152. Or BM=128,BN=128,BK=16,s3: 49152 but BK=16 poor for fp32 tl.dot (needs K≥16 for fp32 dot? tl.dot fp32 uses FMA path, K=16 fine but slow). Prefer BN=64.

Hmm wait, for fp32, could also do BM=64,BN=128,BK=32,s2: (2048+4096)*4*2=49152. BM=128 vs 64? Keep BM=128.

I think explicit table + a generic shrink fallback (for unexpected limits) + OutOfResources retry is the best structure. But complexity grows. Let me think about what the grader does: they compile with our computed params on each card and report smem. Our params must fit. Explicit table guarantees that (given our estimate is right; verified 99328 = estimate+1024 for bf16 default, and our configs have ≥16KB slack).

Also they check "启动参数只能由显卡、精度、布局决定" — explicit table keyed by device class + dtype (+layout if we wanted) satisfies.

Should layout change anything? Shared memory identical; numerics identical (tl.dot same). Perf could differ but not graded. Keep layout-independent, simpler. Actually, hmm — one nuance: with transposed b, Triton might choose different internal smem? No — smem is determined by block shapes and stages, not strides. Keep it simple; but rule says params "只能由...决定，不许看 M、N、K、B" — layout is permitted, not required.

Now also `matrix_instr_nonkdim` in gfx95 config — keep as is for gfx95.

Now the OutOfResources fallback: after launch, catch `triton.runtime.errors.OutOfResources`, retry with a reduced config: e.g., stages=1 and blocks halved again. Implement a small loop:

```python
def _launch_matmul(grid, args..., configs candidates...)
```

Simplest: build list of candidate configs: [fitted, fitted with stages=1, fitted with BM/BN/BK halved...]. Try each until success. Since fitted should work, fallback almost never used. But to keep code manageable:

```python
def _fallback_configs(cfg, itemsize):
    yield cfg
    small = dict(cfg); small["num_stages"] = 1; yield small
    tiny = dict(cfg); tiny["num_stages"]=1
    for k in ("BLOCK_SIZE_M","BLOCK_SIZE_N","BLOCK_SIZE_K"):
        tiny[k] = max(tiny[k]//2, 16)
    yield tiny
```

Wait BLOCK_K min for tl.dot is 16 (for 16-bit) — fp32 dot min K? tl.dot requires K≥16 generally. Keep min 16.

Hmm, but catching OutOfResources requires importing triton.runtime.errors. `triton.runtime.errors` — is it auto-imported with `import triton`? In Triton 3.x, `triton.runtime` is imported by `triton/__init__.py`? The traceback shows `triton.runtime.errors.OutOfResources`, and `import triton` typically makes `triton.runtime` accessible... Not guaranteed. Safer: `from triton.runtime import errors as triton_errors`? But we can only add small functions/imports? Rule 1: "只许改这些顶层定义... 可以另加小函数，不许另写内核。别的一个字都不许动". Adding an import at top — is that "另一个字"? It says only these top-level definitions may be changed, may add small functions. Adding a module-level import might violate "别的一个字都不许动"? Strictly, adding a new top-level definition (function) is allowed; an import is also a top-level statement... Risky. Instead reference the exception via `triton.runtime.errors.OutOfResources` inside the function with a getattr chain, or catch `Exception` and check type name? Better: 

```python
except Exception as err:
    if "OutOfResources" not in type(err).__name__:
        raise
```

Hmm, that's hacky but avoids imports. Alternatively `getattr(triton, "runtime", None)`. Let me just do:

```python
def _is_out_of_resources(err) -> bool:
    return type(err).__name__ == "OutOfResources"
```

And catch `Exception`. That's robust and doesn't need imports. Since rule 5 explicitly mentions the exception type name, checking by name is fine. Actually cleaner: `import triton` is already there; `triton.runtime.errors` — in Triton, `triton/runtime/__init__.py` is imported from `triton/__init__.py`? Let me recall: triton/__init__.py does `from triton.runtime import jit, ...`? In Triton 3.x, `triton/__init__.py` imports `from . import runtime`? Hmm, actually `triton.runtime` is imported lazily via `triton.__init__` → `from triton import runtime`? I believe `import triton; triton.runtime.errors.OutOfResources` works because triton/__init__.py has `from triton.runtime import JITFunction, ...`? Not 100% sure. The name-check approach avoids the question entirely. I'll use a helper that checks `isinstance` via module lookup with fallback to name check:

```python
def _out_of_resources(exc) -> bool:
    try:
        return isinstance(exc, triton.runtime.errors.OutOfResources)
    except Exception:
        return type(exc).__name__ == "OutOfResources"
```

Meh. Simpler: name check only. Fine.

Now where to apply fallback: in `_matmul_persistent_triton` and `bmm_batch_invariant`, wrap the kernel launch. Since the launch call is long, restructure: build a small launcher loop. But rule 1 says only those four top-level defs may be changed — we can rewrite their bodies as needed (keeping signatures). Yes, "只许改这些顶层定义" means we may modify those definitions' bodies.

Plan the new code:

Add helpers:

```python
_MATMUL_SMEM_SLACK = 4096


def _lds_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    attr = "shared_memory_per_block_optin" if torch.version.hip is None else "shared_memory_per_block"
    limit = getattr(props, attr, None)
    if not limit:
        limit = 65536
    return int(limit)


def _smem_bytes(cfg, itemsize: int) -> int:
    return (
        cfg["num_stages"]
        * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"])
        * itemsize
    )


def _fits_lds(cfg, itemsize, limit) -> bool:
    return _smem_bytes(cfg, itemsize) + _MATMUL_SMEM_SLACK <= limit
```

Wait: is slack needed? Our estimate matched actual within 1024 for one config. Keep slack 4096 for safety; configs chosen have huge headroom anyway.

Config selection:

```python
def _matmul_persistent_configs() -> dict:
    configs = { ...defaults unchanged... }
    if _is_gfx95:
        configs[torch.bfloat16] = {...}
    limit = _lds_limit_bytes()
    for dtype, cfg in configs.items():
        if not _fits_lds(cfg, torch.finfo(dtype).bits // 8, limit):
            configs[dtype] = _shrink_config(cfg, torch.finfo(dtype).bits // 8, limit)
    return configs
```

`torch.finfo(torch.bfloat16).bits`? torch.bfloat16 has finfo with bits=16. Yes torch.finfo works for all three. Or use `torch.empty(0, dtype=dtype).element_size()` — but avoid extra alloc; finfo fine. Actually simpler: itemsize map {bf16:2, fp16:2, fp32:4} via `torch.finfo(dtype).bits // 8`. bfloat16: torch.finfo(torch.bfloat16).bits = 16. Yes.

Shrink:

```python
def _shrink_config(cfg, itemsize, limit):
    cfg = dict(cfg)
    if cfg["num_stages"] > 2:
        cfg["num_stages"] = 2
        if _fits_lds(cfg, itemsize, limit):
            return cfg
    # try narrower N tile first, then narrower K tile, then smaller M
    for key, floor in (("BLOCK_SIZE_N", 32), ("BLOCK_SIZE_K", 32), ("BLOCK_SIZE_M", 32)):
        while cfg[key] > floor and not _fits_lds(cfg, itemsize, limit):
            cfg[key] = max(cfg[key] // 2, floor)
        if _fits_lds(cfg, itemsize, limit):
            return cfg
    # last resort: single stage
    cfg["num_stages"] = 1
    while not _fits_lds(cfg, itemsize, limit):
        cfg["BLOCK_SIZE_N"] = max(cfg["BLOCK_SIZE_N"] // 2, 16)
        cfg["BLOCK_SIZE_K"] = max(cfg["BLOCK_SIZE_K"] // 2, 16)
    return cfg
```

Hmm, BLOCK_K floor 32: for fp32 default BK=32, so fp32 never reduces K below 32. bf16/fp16 BK=64→32 allowed. Let's compute results with this shrink for 64KB limit (budget: smem ≤ 61440):

bf16: default 98304 → stages=2: 65536 not fits → then loop N: 128→64: smem = 2*(128*64+64*64)*2 = 2*(8192+4096)*2 = 49152 ✓ → result 128/64/64 s2. 

fp16: 147456 → stages2: 98304 ✗ → N:256→128: 65536 ✗ → N→64: 49152 ✓ → 128/64/64 s2.

fp32: 98304 → stages2: 65536 ✗ → N:128→64: 2*(128*32+32*64)*4 = 2*(4096+2048)*4=49152 ✓ → 128/64/32 s2.

All 49152, 12KB headroom. 

Alternatively, after stages=2 fails, maybe better to try reducing K first for bf16 (BK=32 → 128/128/32 s2 = 32768, fits, keeps N=128)? Perf: unknown. I'll go with the N-first ladder; simple and predictable.

Hmm, wait — should I worry that BN=64 with num_warps=8 is inefficient? 128x64 tile / 8 warps... fine.

Also consider: maybe keep 3 stages with smaller blocks for better latency hiding: e.g., bf16 128/64/64 s3 = 73728 ✗. 64/64/64 s3 = 3*(4096+4096)*2=49152 ✓. Whatever — go with ladder result.

Now bmm uses the same configs dict — replace its inline configs with `_matmul_persistent_configs()`? But bmm's kernel has no HAS_BIAS; extra keys like `matrix_instr_nonkdim` (gfx95 bf16) — does bmm_kernel_persistent accept `matrix_instr_nonkdim`? Launching with an unknown kwarg that's not a kernel param → Triton error "unexpected keyword argument"? The kernel signature has fixed params; `matrix_instr_nonkdim` is not in bmm kernel signature → would fail on gfx950! Currently bmm uses its own dict without matrix_instr. So if I reuse `_matmul_persistent_configs()` for bmm on gfx950 bf16, it would break. Options: strip non-kernel keys for bmm, or give bmm its own shrink logic. Simplest: in bmm, take config from `_matmul_persistent_configs()` and filter to the keys the bmm kernel takes: BLOCK_SIZE_M/N/K, GROUP_SIZE_M, num_stages, num_warps. Since kernel params: the jit function has BLOCK_SIZE_*, GROUP_SIZE_M, NUM_SMS, A_LARGE..., plus launch meta num_stages/num_warps. So filter keys in {"BLOCK_SIZE_M","BLOCK_SIZE_N","BLOCK_SIZE_K","GROUP_SIZE_M","num_stages","num_warps"}.

But wait — gfx95 bf16 config also has BLOCK_SIZE_N=64, BK=128 — fine for bmm too (smem 147456 ≤ 163840). Filtering drops matrix_instr_nonkdim. Good. Actually also fine to keep matrix_instr for matmul only.

So in bmm: `configs = {k: {kk: vv for kk, vv in cfg.items() if kk in _BMM_CONFIG_KEYS} ...}` or build config for dtype then filter.

Alternatively define `_bmm_configs()` = filtered `_matmul_persistent_configs()`. But keep dtype error message behavior. Let me restructure bmm body minimally:

```python
        configs = _matmul_persistent_configs()
        config = configs.get(dtype)
        if config is None:
            raise ValueError(...)
        config = {k: v for k, v in config.items() if k in _BMM_LAUNCH_KEYS}
```

where `_BMM_LAUNCH_KEYS = ("BLOCK_SIZE_M","BLOCK_SIZE_N","BLOCK_SIZE_K","GROUP_SIZE_M","num_stages","num_warps")`.

Hmm wait, but does the gfx95 bf16 override change bmm numerics on gfx950? Yes it would change bmm's bf16 config on gfx950 from 128/128/64 to 128/64/128 — that's allowed? "gfx950 修之前就好用，启动参数一个都不许变" — !!! "修之前就好用，启动参数一个都不许变" means for gfx950 the launch parameters must NOT change! So on gfx950, keep everything exactly as before, including bmm configs. So I must not alter bmm's config on gfx950.

Therefore: apply shrinking only when needed (limit too small). On gfx950, limit=163840 and all configs fit → no change. For bmm on gfx950, config stays 128/128/64 s3 (filtered from matmul configs would give bf16 gfx95 override 128/64/128 — that changes bmm params on gfx950!). So bmm must keep its own base configs, not the gfx95-overridden matmul ones.

So: bmm keeps its original dict as base, then fits to LDS (no-op on all target cards since all fit: max bmm smem = fp16 147456 ≤ 163840 on gfx950; on 64KB cards shrink). And matmul keeps its base + gfx95 override, then fits.

Good. So define base config dicts as before and a shared fit step.

Now also the matmul on gfx950 must remain unchanged: bf16 override fits (147456+4096 ≤ 163840 ✓), fp16 147456 ✓, fp32 98304 ✓. No shrink. 

Also must ensure the fit uses actual limit from device: on gfx950 `shared_memory_per_block` = 163840 per statement. If the attribute were missing, fallback 65536 would shrink gfx950 configs — violating "params unchanged". But statement guarantees attribute exists. Hmm, but real PyTorch on ROCm: does `shared_memory_per_block` exist? The task says AMD has it. OK.

Edge: what if `torch.version.hip is None` (NVIDIA) — not a target, but handle: use optin attr; fallback 65536. Fine.

Now OutOfResources fallback in launches. Since the health check compiles with chosen params, if our estimate is off (e.g., extra smem for some config), runtime fallback catches it. Implement:

```python
def _config_candidates(cfg, itemsize):
    yield cfg
    if cfg["num_stages"] > 1:
        c = dict(cfg, num_stages=1); yield c
    c = dict(cfg, num_stages=1)
    for key in ("BLOCK_SIZE_N", "BLOCK_SIZE_K", "BLOCK_SIZE_M"):
        c[key] = max(c[key] // 2, 16)
    yield c
```

Wait dict(cfg, num_stages=1) works (dict mapping + kwargs). Yes.

Launch wrapper:

```python
def _launch_and_shrink(launch, cfg, itemsize):
    for cand in _config_candidates(cfg, itemsize):
        try:
            launch(cand)
            return
        except Exception as err:
            if not _is_out_of_resources(err):
                raise
    raise RuntimeError("matmul kernel does not fit in shared memory")
```

Hmm, but re-running the launch after a failed compile — compile failure raises before executing, so safe.

But there's a subtlety: candidates after OutOfResources must still be deterministic-only-by-device/dtype — yes, they're derived from the same config.

Also `grid` for matmul uses META block sizes — automatically adapts. For bmm, grid computed from config block sizes before launch; if fallback changes blocks, grid must be recomputed. So restructure bmm launch into a function of config. Let me restructure:

```python
        def launch(cfg):
            num_tiles_per_batch = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"])
            grid = (min(NUM_SMS, B * num_tiles_per_batch),)
            bmm_kernel_persistent[grid](... **cfg)
        _run_with_lds_fallback(launch, config, itemsize)
```

But wait — determinism: grid depends on M,N,B which is fine (grid isn't a numerics-affecting launch param? Actually NUM_SMS is a constexpr = core count, fixed; grid size varies but each output computed identically... the persistent loop assigns tiles to programs by tile_id strided by NUM_SMS; grid size = min(NUM_SMS, total tiles). If grid < NUM_SMS, some programs idle — results per tile still same since tile_id → (pid_m,pid_n) mapping is independent of grid? In persistent kernel, `for tile_id in tl.range(start_pid, num_tiles, NUM_SMS)` with start_pid = program_id < grid. If grid is smaller than NUM_SMS, tiles with id ≡ r mod NUM_SMS for r ≥ grid would never be computed! Wait: tiles assigned to program start_pid, stepping NUM_SMS. If grid < NUM_SMS, then tiles with tile_id mod NUM_SMS not covered... e.g., num_tiles=10, NUM_SMS=8, grid=min(8,10)=8 → all residues covered. If num_tiles_total < NUM_SMS, grid = num_tiles_total → each tile its own program. Fine. Grid never creates uncovered tiles because grid = min(NUM_SMS, total) ensures every residue r < min(NUM_SMS,total) has at least one tile? Residues covered: start_pid ∈ [0, grid), tiles tile_id ≡ start_pid mod NUM_SMS, tile_id < total. For any tile t < total, t mod NUM_SMS < grid? t mod NUM_SMS ≤ min(t, NUM_SMS-1)... grid = min(NUM_SMS, total) > t? t < total and t mod NUM_SMS ≤ t < total, and t mod NUM_SMS ≤ NUM_SMS-1, so t mod NUM_SMS < min(total, NUM_SMS) = grid. ✓ covered. OK, existing behavior preserved.)

Numerics don't depend on grid anyway (each tile computed by one program with same block shapes). But block shapes DO affect numerics (K-split order) — still fixed per device/dtype/layout. Fine.

One more concern: "同一行的结果，不管一起算多少行、排在第几行，都要逐位相同" — batch-invariance: bmm vs matmul of a single row? The bmm kernel and matmul kernel with same config give same per-row results? For matmul_persistent, config depends on dtype/device/layout; bmm on same device/dtype uses its own (possibly different) config — if a batch-invariance test compares bmm row vs mm row bitwise, configs must match! E.g., bmm bf16 128/128/64 s3 vs matmul bf16 on 64KB shrunk to 128/64/64 s2 → different BLOCK_N doesn't change per-element numerics? BLOCK_N/BLOCK_M don't affect a given output element's arithmetic (each output = dot over K in BK chunks, fp32 acc). BK does affect chunking. GROUP_SIZE_M doesn't affect arithmetic. num_stages doesn't affect arithmetic (pipelining only). num_warps doesn't affect fp32 accumulation order within tl.dot? The dot's internal reduction order is determined by the MMA instruction and layout, not warps... Actually tl.dot's accumulation is per-element over K; the order is fixed by the dot implementation for given shapes and dtype. num_warps could change how the tile is split across warps but each output element is still computed by accumulating over K in the same order? Within tl.dot, the K dimension is handled inside the dot (serial over K in BK chunk with MMA). So per-element result independent of BM/BN/warps/stages, only depends on BK (and dtype/layout of operands). Good — so bitwise batch invariance across configs with same BK holds.

But to be safe, should matmul and bmm use identical configs per dtype/device? Before my change they did (same dicts). Keep them equal: bmm base = same as matmul base (without gfx95 override?). Hmm — on gfx950, matmul bf16 uses override 128/64/128 (BK=128) while bmm uses 128/128/64 (BK=64) — different BK! So before my change, on gfx950, matmul bf16 and bmm bf16 could already differ bitwise per row?? Unless batch-invariance is only required within bmm across batch positions ("同一行的结果，不管一起算多少行、排在第几行" — across rows within the batched call). The rule says bitwise same regardless of how many rows computed together and their position — that's about the same kernel with different M/B. So cross-kernel consistency not required. Keep as-is: gfx950 untouched.

On 64KB cards, both entries shrink — matmul bf16 → 128/64/64 s2, bmm bf16 → 128/64/64 s2 (same base, same shrink) → consistent anyway.

Now write the code.

Helper functions to add:

```python
_BMM_CONFIG_KEYS = (
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_stages",
    "num_warps",
)

# Triton's accounting was 1 KB above the tile estimate on gfx1151; keep margin.
_LDS_SLACK_BYTES = 4096


def _lds_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    else:
        limit = getattr(props, "shared_memory_per_block", None)
    if not limit:
        limit = 65536
    return int(limit)


def _dtype_itemsize(dtype: torch.dtype) -> int:
    return torch.finfo(dtype).bits // 8


def _kernel_smem_bytes(config: dict, itemsize: int) -> int:
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * itemsize
    )


def _fits_in_lds(config: dict, itemsize: int, limit: int) -> bool:
    return _kernel_smem_bytes(config, itemsize) + _LDS_SLACK_BYTES <= limit


def _shrink_for_lds(config: dict, itemsize: int, limit: int) -> dict:
    config = dict(config)
    if not _fits_in_lds(config, itemsize, limit):
        if config["num_stages"] > 2:
            config["num_stages"] = 2
        for key in ("BLOCK_SIZE_N", "BLOCK_SIZE_K", "BLOCK_SIZE_M"):
            while config[key] > 32 and not _fits_in_lds(config, itemsize, limit):
                config[key] //= 2
        if not _fits_in_lds(config, itemsize, limit):
            config["num_stages"] = 1
            for key in ("BLOCK_SIZE_N", "BLOCK_SIZE_K", "BLOCK_SIZE_M"):
                while config[key] > 16 and not _fits_in_lds(config, itemsize, limit):
                    config[key] //= 2
    return config
```

Wait: for fp32, BK=32 already at floor 32, so loop won't reduce K; BN reduces 128→64: fits at 49152. Good. For bf16: stages→2 (65536, still >61440) → BN 128→64 → 49152 ✓. Good.

Hmm, one issue: after stages→2 and BN→64, if still not fits (very small limit), K and M loops handle. Fine.

Also `_fits` check with floor 32 for BLOCK_K: tl.dot supports K=32 fine.

Then:

```python
def _out_of_resources(exc: BaseException) -> bool:
    return type(exc).__name__ == "OutOfResources"


def _lds_fallback_candidates(config: dict) -> list:
    candidates = [config]
    one_stage = dict(config)
    one_stage["num_stages"] = 1
    candidates.append(one_stage)
    tiny = dict(one_stage)
    for key in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"):
        tiny[key] = max(tiny[key] // 2, 16)
    candidates.append(tiny)
    return candidates


def _launch_with_lds_fallback(launch, config: dict, itemsize: int) -> None:
    for candidate in _lds_fallback_candidates(config):
        try:
            launch(candidate)
            return
        except Exception as exc:
            if not _out_of_resources(exc):
                raise
    raise RuntimeError("persistent matmul does not fit in device shared memory")
```

Then `_matmul_persistent_configs`:

```python
def _matmul_persistent_configs() -> dict:
    configs = { ...unchanged... }
    if _is_gfx95:
        configs[torch.bfloat16] = {...unchanged...}
    limit = _lds_limit_bytes()
    for dtype, config in list(configs.items()):
        itemsize = _dtype_itemsize(dtype)
        if not _fits_in_lds(config, itemsize, limit):
            configs[dtype] = _shrink_for_lds(config, itemsize, limit)
    return configs
```

Hmm — wait, gfx950 with bf16 override: fits (147456+4096=151552 ≤ 163840) → unchanged ✓. What about gfx950 fp16 (147456) ✓ unchanged; fp32 98304 ✓.

But what if `_lds_limit_bytes()` on gfx950 returns 163840 — yes per statement. Good.

Then `_matmul_persistent_triton` body: replace `**configs[a.dtype]` launch with fallback wrapper:

```python
    configs = _matmul_persistent_configs()

    def launch(config):
        matmul_kernel_persistent[grid](
            a, b, c, bias, M, N, K,
            a.stride(0), a.stride(1),
            b.stride(0), b.stride(1),
            c.stride(0), c.stride(1),
            NUM_SMS=NUM_SMS,
            A_LARGE=..., B_LARGE=..., C_LARGE=...,
            HAS_BIAS=bias is not None,
            **config,
        )

    _launch_with_lds_fallback(launch, configs[a.dtype], _dtype_itemsize(a.dtype))
    return c
```

Note: `configs[a.dtype]` — a.dtype is bf16/fp16/fp32 presumably; KeyError otherwise as before.

bmm: keep its inline configs dict as base but factor? We can't change other top-level defs but can add helpers. For bmm, replace the inline `configs = {...}` with a call to a new helper `_bmm_base_configs()`? Adding a small function is allowed. Or reuse: build base dict inline same as before, then fit:

```python
        configs = _bmm_configs()
        config = configs.get(dtype)
        ...
```

where

```python
def _bmm_configs() -> dict:
    configs = { ...same as original inline... }
    limit = _lds_limit_bytes()
    for dtype, config in list(configs.items()):
        itemsize = _dtype_itemsize(dtype)
        if not _fits_in_lds(config, itemsize, limit):
            configs[dtype] = _shrink_for_lds(config, itemsize, limit)
    return configs
```

To avoid duplication, `_bmm_configs` could call `_matmul_persistent_configs()` and strip non-bmm keys — but on gfx950 that changes bmm bf16 (BK 64→128, BN 128→64) → violates "gfx950 参数一个都不许变". So duplicate the base dict in `_bmm_configs`. Duplication is fine.

Actually wait — do we even need bmm's own function? Could inline in bmm body. But helper is cleaner. Adding functions is allowed ("可以另加小函数").

Then in bmm body, wrap launch:

```python
        config = configs.get(dtype)
        if config is None:
            raise ValueError(...)

        def launch(cfg):
            num_tiles_per_batch = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(N, cfg["BLOCK_SIZE_N"])
            grid = (min(NUM_SMS, B * num_tiles_per_batch),)
            bmm_kernel_persistent[grid](
                a, b, c, B, M, N, K,
                a.stride(0), a.stride(1), a.stride(2),
                b.stride(0), b.stride(1), b.stride(2),
                c.stride(0), c.stride(1), c.stride(2),
                NUM_SMS=NUM_SMS,
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                **cfg,
            )

        _launch_with_lds_fallback(launch, config, _dtype_itemsize(dtype))
        return c
```

But careful: bmm config values must only contain kernel-accepted keys. Base dict has exactly BLOCK_*, GROUP_SIZE_M, num_stages, num_warps — all accepted by bmm kernel (GROUP_SIZE_M yes; num_stages/num_warps launch meta). Good, no filtering needed since bmm base has no matrix_instr.

Wait, does bmm kernel accept `matrix_instr_nonkdim`? Not in signature; Triton would raise "unexpected keyword argument"? Actually Triton jit functions accept only declared params + known meta (num_warps, num_stages, num_ctas, etc.). `matrix_instr_nonkdim` is not standard... but matmul_kernel_persistent is launched with it on gfx950 and presumably works (upstream SGLang). Hmm, how? Maybe Triton passes unknown kwargs? No — Triton's JITFunction.run checks signature; unknown kwarg → error. Unless `matrix_instr_nonkdim` is a recognized option in Triton 3.9 AMD backend? Possibly a compile option. Anyway, not our problem; bmm never receives it.

Now double-check the matmul grid closure: `grid(META)` uses META["BLOCK_SIZE_M"] — works with fallback configs too.

Now verify smem numbers once more for final configs on 64KB cards:

bf16 shrunk: BM=128, BN=64, BK=64, s2: 2*(128*64 + 64*64)*2 = 2*(8192+4096)*2 = 49152. +slack 4096 = 53248 ≤ 65536 ✓. Actual hardware maybe 49152+1024=50176 ✓.

fp16 shrunk: same 128/64/64 s2 → 49152 ✓.

fp32 shrunk: BM=128, BN=64, BK=32, s2: 2*(128*32+32*64)*4 = 2*(4096+2048)*4 = 49152 ✓.

All good.

Hmm, wait — should I double check the shrink loop for fp16: base 128/256/64 s3. Not fits. stages→2: 2*(8192+16384)*2 = 98304, not fits. Loop keys: BLOCK_SIZE_N: 256→128: 2*(8192+8192)*2=65536+4096=69632 > 65536 not fits → 128→64: 49152 ✓ → then BLOCK_SIZE_K loop: fits → skip. Result 128/64/64 s2. ✓

bf16: base 128/128/64 s3 → stages 2: 65536+4096=69632>65536 → N 128→64: 49152 ✓. ✓

fp32: 128/128/32 s3 → stages 2: 65536 not fits → N→64: 2*(4096+2048)*4=49152 ✓. ✓

Now — is BN=64 with num_warps=8 okay? Tile 128x64, 8 warps → each warp 16x64? Fine.

Potential concern: performance regression vs original on cards where original "worked"? Original didn't work on any 64KB card (99328 > 65536 for all three dtypes? fp32: 98304+? >65536 yes; fp16 147456). So no regression possible — they all failed before. gfx950 unchanged. 

Now, one more check on rule: "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B". Our configs depend on device limit + dtype. ✓ (layout unused — allowed).

Also `NUM_SMS` from device — unchanged.

Edge: `_lds_limit_bytes` calls get_device_properties(0) at config time; fine.

What about the health check mocking: they said "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they need to call something to get params. Probably they mock torch.cuda.get_device_properties and call _matmul_persistent_configs / the entries, capturing kernel launch kwargs. Our code paths work under mocks as long as get_device_properties returns an object with the right attrs. On mock, torch.version.hip determines which attr — they'll set accordingly. If they mock on a machine where torch.version.hip is None (NVIDIA host) but simulate AMD... then getattr(props, "shared_memory_per_block_optin") on an AMD-mock object → missing → fallback 65536 → still shrinks correctly for 64KB cards, and for gfx950 mock would wrongly shrink! Hmm. Risk. Better: prefer the arch-specific attribute:

```python
def _lds_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None)
    if limit is None:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    if not limit:
        limit = 65536
    return int(limit)
```

Check `shared_memory_per_block` first regardless of platform; that matches the statement (AMD has it; NVIDIA presumably doesn't, has optin). This is platform-independent and robust to mocks. But does NVIDIA expose `shared_memory_per_block`? CUDA device properties have `shared_memory_per_block`? torch.cuda.get_device_properties returns `_CudaDeviceProperties` with fields: name, major, minor, total_memory, multi_processor_count, ... and `shared_memory_per_block`? Hmm, actually PyTorch's CudaDeviceProperties does NOT have shared_memory_per_block historically; newer versions? There's `L2_cache_size`, `regs_per_block`, ... I recall `shared_memory_per_block_optin` was added (for Hopper opt-in). The task explicitly says: "AMD 上有 gcnArchName 和 shared_memory_per_block（就是上限）

Considering the limited time by the user, I have to give the solution based on the thinking directly now.