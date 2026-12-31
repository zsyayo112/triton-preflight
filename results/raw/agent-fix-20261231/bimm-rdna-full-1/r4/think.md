Let me design the fix.

The task: modify `_matmul_persistent_configs`, `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. Only these top-level definitions can be changed. Can add small helper functions. Cannot write new kernels.

The issue: on AMD GPUs with 64 KiB shared memory, the default configs need too much shared memory. Need to reduce block sizes / num_stages so it fits.

The constraint: launch params can only depend on GPU, dtype, layout — not on M, N, K, B. So we need a shared memory estimation based on block sizes and stages.

Shared memory usage for this kernel: roughly
- A tile: BLOCK_SIZE_M * BLOCK_SIZE_K * dtype_size * num_stages
- B tile: BLOCK_SIZE_N * BLOCK_SIZE_K * dtype_size * num_stages
- Plus maybe C store staging, plus the `flatten=True` pipelining.

Let me estimate. For bf16 default: BM=128, BN=128, BK=64, stages=3. That's (128*64 + 128*64) * 2 * 3 = (8192+8192)*2*3 = 98304. Plus something = 99328 as in the error (99328 - 98304 = 1024). So the estimate matches: (BM*BK + BN*BK) * elem_size * num_stages + 1024 or so.

Actually the error said Required: 99328 for bf16 (the first config hit? Actually matmul_persistent is called; the error traceback line 243 matmul_kernel_persistent). Let's compute: 99328 = 98304 + 1024. Hmm 98304 for bf16 128x128x64 stages3. Yes.

So shared memory formula ≈ (BLOCK_SIZE_M + BLOCK_SIZE_N) * BLOCK_SIZE_K * itemsize * num_stages + small overhead.

We need to pick configs that fit under 65536 (and 163840 for gfx950 which already works).

We need to guarantee it fits for all target cards (all 65536 except gfx950 which has 163840). Also we should keep gfx950 working with its measured config (must not change launch params for gfx950? "修之前就好用，启动参数一个都不许变" — meaning for gfx950 don't change? Actually it says gfx950 works before; launch params must not change... hmm. Let me re-read.

"gfx950（Instinct MI350X），Triton 3.9.0，共享内存上限 163,840 字节。修之前就好用，启动参数一个都不许变"

I think this means: gfx950 already works, don't change its launch params. Actually "启动参数一个都不许变" might be a general constraint: the launch params (grid, strides etc.) can't change? Hmm. Actually it probably means: on gfx950, it already works, so the fix must not change gfx950's behavior/params. Hmm, ambiguous.

Wait, re-reading: the phrase is attached to gfx950 line. I think it means on gfx950 it works fine, and we must not change the launch params there (i.e., keep the measured bf16 config). But we also need the fix to be robust.

Actually the constraint 4 says: "启动参数只能由显卡、精度、布局决定" — launch params can only depend on GPU, dtype, layout. And rule: gfx950 works before, don't change launch params. So we should keep gfx950 configs exactly as they are, and only reduce for the 65536 cards.

Hmm, but actually maybe simpler: reduce num_stages / block sizes only when needed based on shared memory budget. Let me design.

The plan:
1. Add helper to get shared memory limit from device properties.
2. Add helper to estimate shared memory for a config.
3. Add a config selection that, given dtype and layout (b contiguous vs transposed view — but layout affects strides, not shared memory; actually layout affects performance but the kernel is the same. Wait, why does layout matter? The task says "两种布局（b 连续存放；b 是转置视图）". Layout is a parameter allowed to influence launch config. But does it affect shared memory? Probably not. But maybe the b transposed affects the load pattern... Actually the shared memory usage is same. So layout may not matter for shared memory. But rule 4 says params can depend on layout. We may or may not use it.

Hmm, wait — maybe the point is that for the transposed view, `b.stride(0)` and `b.stride(1)` are swapped. The kernel handles it. Shared memory is the same. So layout doesn't change shared memory estimate. But we might keep it as a factor. Let's not overthink; we can just make the estimate independent of layout, that's allowed (params can depend on GPU/dtype/layout, but doesn't have to use all).

Actually wait, re-reading rule 4: "所以启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B。" This means: because results must be batch-invariant, the launch params can only be determined by GPU/dtype/layout, and must not look at M, N, K, B. So we must not use M/N/K/B to choose config. Fine.

So the key: choose config based on GPU's shared memory limit and dtype. We must ensure it fits.

Let me design a config selection function.

For each dtype, we have a "preferred" config (the measured one for gfx950, and defaults for others). On cards with 65536, we need to shrink.

Let me compute shared memory for defaults:
- bf16/fp16: BM=128, BN=128 or 256, BK=64, stages=3.
  - bf16 128/128/64/3: (128+128)*64*2*3 = 98304. Too big.
  - fp16 128/256/64/3: (128+256)*64*2*3 = 147456. Too big.
  - fp32 128/128/32/3: (128+128)*32*4*3 = 98304. Too big.

So all defaults exceed 65536. Need to shrink.

Approach: reduce num_stages first, then block sizes. We want to keep accuracy (error <= 1.2x). Reducing block sizes or stages doesn't hurt accuracy (dot is still fp32 accumulate). So we can shrink freely.

Let me design a search: start from preferred config, and reduce (stages, then BK, then BN/BM) until shared memory estimate fits budget. But the estimate must be conservative to guarantee fit. Since the actual required is estimate + 1024 (overhead), we should subtract a safety margin.

Let me define budget = shared_memory_limit - safety (e.g., 2048 or 4096). Then find config where estimate <= budget.

Estimate formula: (BM + BN) * BK * itemsize * num_stages. Add overhead maybe.

Actually let me reconsider: for fp32, is the dot done in fp32? tl.dot with fp32 inputs — Triton may use FMA. The shared memory for A and B tiles: BM*BK*4 and BN*BK*4, times stages. Yes.

Let me just pick safe configs directly rather than searching, to be robust and simple. But searching is more general. Let me do a deterministic reduction.

Design helper `_shared_memory_bytes(block_m, block_n, block_k, num_stages, itemsize)`:
```
return (block_m + block_n) * block_k * num_stages * itemsize
```

Then `_fit_config(config, itemsize, budget)`: reduce num_stages from 3 down to 1, and if still too big, reduce BLOCK_SIZE_N then BLOCK_SIZE_K then BLOCK_SIZE_M, doubling-down. But we must keep BLOCK sizes powers of 2 and >= 16 for dot.

Actually simpler: define a ladder of candidate configs per dtype and pick the first that fits. But the preferred gfx950 config must be preserved on gfx950.

Let me structure:

```
def _matmul_persistent_configs() -> dict:
    # base preferred configs (unchanged from original for reference)
    ...
    # If gfx950, keep as is (already fits 160KB).
    # Otherwise, shrink to fit the device's shared memory.
```

But `_matmul_persistent_configs()` takes no args, so it can't know the device limit unless it queries. It can query device properties itself. Let's have it query the shared memory limit.

Wait, but the function currently returns configs used by `_matmul_persistent_triton`. We can modify it to query device and shrink. But we also need the same for bmm which has its own inline configs. We should refactor bmm to use a shared config function.

Let me create a helper that returns the config for a given dtype given the device's shared memory budget.

Let me write:

```
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return getattr(props, "shared_memory_per_block_optin", 0)  # NVIDIA
    return getattr(props, "shared_memory_per_block", 0)  # AMD
```

Wait rule 3 (round 3): "getattr 的名字要直接写出来" — the name in getattr must be written directly. So `getattr(props, "shared_memory_per_block")` — the string "shared_memory_per_block" is a literal, that's fine? Actually "getattr 的名字要直接写出来" means don't do `getattr(props, some_var)`, write the attribute name as a literal string. Using `getattr(props, "shared_memory_per_block")` with a literal is fine. But actually we can just use `props.shared_memory_per_block` directly. But the attribute may not exist on NVIDIA. Let me use direct attribute access with hasattr check, or getattr with literal.

Hmm, "查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName 和 shared_memory_per_block；N 卡上有 shared_memory_per_block_optin". So we can branch on torch.version.hip.

Let me write:
```
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```
Direct attribute access. Good, avoids getattr.

Now the config fitting. Let me think about what configs to use.

We want to maximize performance but fit. Let me define a function that shrinks a config to fit a budget.

```
def _shrink_config_for_shared_memory(config, itemsize, budget):
    # Try reducing num_stages, then block sizes.
    best = None
    for stages in (config["num_stages"], 2, 1):
        ...
```

Actually, let me think about which reductions keep accuracy. All fine. Let me just do a greedy: reduce num_stages to 2, then 1; if still too big, halve BLOCK_SIZE_N; then halve BLOCK_SIZE_K; etc. But we want to keep reasonable.

Let me compute for bf16 with budget ~63488 (65536 - 2048):
- stages=3: (128+128)*64*2*3 = 98304 > budget.
- stages=2: 65536 > 63488? 65536 > 63488 yes slightly over. Hmm (256)*64*2*2 = 65536. Budget 63488. Over by 2048.
- stages=1: 32768. Fits.

Hmm stages=1 hurts performance. Let me reduce BK instead.
- stages=2, BK=32: (256)*32*2*2 = 32768. Fits with room. Could increase BN.
- Actually let's try stages=2, BM=128, BN=128, BK=64 -> 65536, just over budget of 63488. If budget is 65536 exactly (no safety), 65536 fits? The hardware limit is 65536, and required must be <= 65536. But there's the +1024 overhead. So actual required = estimate + 1024. So we need estimate <= 64512.

Let me reconsider the overhead. The error: Required 99328, estimate (BM+BN)*BK*stages*itemsize = 256*64*3*2 = 98304. Diff = 1024. So overhead ~1024. Let me use a safety margin of 2048 to be safe (covers 1024 overhead + some slack). Actually let me use budget = limit - 2048.

For 65536: budget = 63488.

bf16 options:
- 128/128/64/stages2 = 65536 > 63488. No.
- 128/128/32/stages3 = 256*32*3*2 = 49152. Fits. 
- 128/128/64/stages2 = 65536 no.
- 64/128/64/stages2 = 192*64*2*2=49152 fits.
- 128/64/64/stages3 = 192*64*3*2 = 73728 no.

Hmm. Let me think what gives good perf. For bf16, maybe 128/128/32/stages3 = 49152, or 128/256/32/stages2 = 384*32*2*2=49152.

Actually, let me reconsider — maybe I'm overcomplicating. Let me just reduce num_stages and block sizes via a deterministic search that picks the largest config (by some priority) that fits.

Let me define the search over a set of candidate configs. But to keep it clean, let me do algorithmic shrinking.

Algorithm:
```
def _fit_to_shared_memory(cfg, itemsize, budget):
    cfg = dict(cfg)
    def smem(c):
        return (c["BLOCK_SIZE_M"] + c["BLOCK_SIZE_N"]) * c["BLOCK_SIZE_K"] * c["num_stages"] * itemsize
    # Reduce num_stages first
    while cfg["num_stages"] > 1 and smem(cfg) > budget:
        cfg["num_stages"] -= 1
    # If still too big, reduce BLOCK_SIZE_N then BLOCK_SIZE_K then BLOCK_SIZE_M (halving)
    ...
```

But halving might go below dot minimum (16). Let me set minimum 16.

Hmm, but this greedy might not produce the best. But correctness first. Let me make it produce a reasonable config.

Actually, let me reconsider the whole approach. Maybe simplest and most robust: hardcode a set of "safe" configs per dtype for the 64KB cards, chosen to fit comfortably, and keep the measured gfx950 config for gfx950. Since there are only 6 target cards all with 64KB (except gfx950), and dtype x layout, we can just pick safe configs.

But rule says params can depend on GPU/dtype/layout. We could key on the shared memory limit: if limit <= 65536 use safe configs, else use preferred. That's robust and simple. But it might be too coarse if a future card has e.g. 100KB. But targets are fixed. Still, let me make it adaptive via the fit function so it's general and the health-check (which compiles for each card) passes.

The health check: "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存". So they'll run our config selection per target card and compile. So our selection must produce configs that fit each card. Adaptive fit function is good.

Let me make the fit function robust and also keep gfx950's config unchanged.

Wait, but if gfx950 has 163840 budget, the fit function would keep the original config (since it fits). Let me check gfx950 bf16 config: BM=128, BN=64, BK=128, stages=3, itemsize=2. smem = (128+64)*128*3*2 = 192*128*3*2 = 147456. Budget = 163840 - 2048 = 161792. 147456 < 161792. Fits, so kept. Good. And matrix_instr_nonkdim=16 is an extra key; we keep it.

But wait — does matrix_instr_nonkdim affect shared memory? No. But it's a valid Triton option for gfx950. On other cards it might not be valid? Actually matrix_instr_nonkdim is an AMD-specific option. On gfx1100 etc. it might be ignored or cause issues. The original only sets it for gfx950. So we keep it only for gfx950.

Hmm, but if I use a generic fit function, I need to preserve the gfx950 special config including matrix_instr_nonkdim. Let me handle gfx950 separately: if _is_gfx95, return the original measured configs (for bf16) and defaults for others (which fit in 160KB? let me check fp16 default on gfx950: 128/256/64/stages3 = 384*64*3*2 = 147456 < 161792 fits. fp32: 128/128/32/stages3 itemsize4 = 256*32*3*4 = 98304 fits.). So gfx950 keeps original behavior entirely. Good — matches "启动参数一个都不许变" for gfx950.

Wait, but actually the instruction "修之前就好用，启动参数一个都不许变" — I now interpret as: gfx950 worked before, don't change its launch params. So keep gfx950 path identical. Good.

For the 64KB cards, we shrink.

Now, does the shrink need to consider layout? Layout (b contiguous vs transposed) — shared memory is the same. So no. But maybe for transposed b, we might want different BLOCK sizes for perf? Not required. Keep it simple: ignore layout for config (allowed).

Hold on, wait. Let me reconsider whether layout affects anything. Actually the task explicitly mentions two layouts as a requirement: "两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来". So both layouts must work. Since shared memory is layout-independent, our fit works for both. Good. We don't need to branch on layout. But rule 4 allows it. Fine.

Now let me also handle the bmm config. bmm has inline configs identical to matmul defaults. I'll refactor to use a shared helper `_bmm_configs()` or reuse `_matmul_persistent_configs`-like logic. But bmm configs don't have the gfx950 special case originally. Should I add gfx950 special for bmm? Originally bmm used the plain defaults for all. To "not change launch params" on gfx950 for bmm... the instruction about not changing params was specifically about gfx950 matmul? Hmm. Actually the task says both entries must be fixed. For bmm on gfx950, original config is bf16 128/128/64/stages3 = 98304 which fits in 163840. So it worked. If I apply the generic fit with gfx950 budget, 98304 fits, so it stays 128/128/64/stages3. Good, unchanged. So for bmm I can use a generic config function that returns defaults then shrinks to fit; on gfx950 it returns defaults (unchanged), on 64KB cards it shrinks.

But wait, for matmul on gfx950, bf16 has the special measured config. For bmm on gfx950, there's no special config originally, so keep defaults. So matmul and bmm have different "preferred" base configs for bf16 on gfx950. Let me keep them separate: `_matmul_persistent_configs` keeps the gfx950 special; bmm uses a separate config builder without the special.

Let me design:

```
def _preferred_matmul_configs() -> dict:
    # original preferred configs (before shrinking), including gfx950 bf16 special
    ...

def _preferred_bmm_configs() -> dict:
    # original bmm configs (no gfx950 special)
    ...

def _shrink_configs_for_shared_memory(configs, itemsize_map, budget):
    # returns new configs shrunk to fit budget
```

Hmm, itemsize depends on dtype. Let me just pass dtype->config dict and shrink each by its itemsize.

Let me write a single shrink function:

```
def _shrink_config_for_shared_memory(config, itemsize, budget):
    config = dict(config)
    def _smem(c):
        return (c["BLOCK_SIZE_M"] + c["BLOCK_SIZE_N"]) * c["BLOCK_SIZE_K"] * c["num_stages"] * itemsize
    # First, drop pipeline stages.
    while config["num_stages"] > 1 and _smem(config) > budget:
        config["num_stages"] -= 1
    # Then, shrink the tile until it fits (keep >= 16 for tl.dot).
    while _smem(config) > budget:
        if config["BLOCK_SIZE_N"] > 16:
            config["BLOCK_SIZE_N"] //= 2
        elif config["BLOCK_SIZE_K"] > 16:
            config["BLOCK_SIZE_K"] //= 2
        elif config["BLOCK_SIZE_M"] > 16:
            config["BLOCK_SIZE_M"] //= 2
        else:
            break
    return config
```

Wait, but reducing num_stages to 1 first then shrinking might over-shrink. Let me think about order. Actually maybe better to shrink block sizes before dropping stages? Hmm. For performance, num_stages matters for latency hiding. But on AMD, num_stages also matters. Let me think.

Actually, let me reconsider. For bf16 128/128/64 on 64KB:
- Option A: stages=1, keep 128/128/64: smem = 256*64*1*2 = 32768. Fits. But stages=1 means no pipelining → slower.
- Option B: stages=2, BK=32: 256*32*2*2 = 32768. Fits, keeps 2 stages.
- Option C: stages=2, BN=64: 192*64*2*2 = 49152. Fits.

Hmm which is better? Hard to say. Let me try to maximize stages first while keeping blocks, then shrink blocks. Actually let me reconsider the order to preserve the most important dims.

Let me try a different strategy: iterate over a prioritized list of (stages, BN, BK, BM) reductions. This is getting complex.

Alternative: Let me just enumerate candidate configs and pick the one with the largest "tile area * stages" product that fits, or just pick a known-good safe config.

Given the health check compiles and reports shared memory, and numeric check on one GPU, I think a reasonable safe config is fine. Let me pick safe configs that comfortably fit and are reasonable for perf.

Let me define per-dtype safe configs for budget 65536 (target the 5 AMD cards):

For bf16 (itemsize 2), budget ~63488:
- Want BM=128, BN=128, BK=64, stages=2 → 65536 > 63488. Just barely over. If I use budget = 65536 - 1024 = 64512, still 65536 > 64512. Over.
- BM=128, BN=128, BK=32, stages=3 → 256*32*3*2 = 49152. Fits. Keep 3 stages. 
- Or BM=128, BN=64, BK=64, stages=3 → 192*64*3*2 = 73728 > budget. No.
- Or BM=64, BN=128, BK=64, stages=3 → same 73728. No.

Hmm. Let me reconsider: maybe reduce to BK=32 stages=3. 49152. Good, comfortable.

Actually, wait, maybe I should reconsider the shared memory model. On AMD (CDNA), the LDS usage for a matmul with software pipelining: each stage buffers A tile (BM x BK) and B tile (BK x BN). With num_stages stages, that's num_stages * (BM*BK + BK*BN) * itemsize. Plus possibly the accumulator is in registers/VGPR not LDS. Plus the output store might buffer. The +1024 overhead observed.

But also, there might be additional LDS for the "flatten" or for swizzling. Let me keep a safety margin.

Let me reconsider: is the model (BM+BN)*BK*stages*itemsize correct? For bf16 128/128/64/3: (128+128)*64*3*2 = 98304. Observed required 99328. 99328-98304 = 1024. Yes matches. Good model.

So budget for compile: estimate + 1024 <= 65536 → estimate <= 64512. Let me use budget = limit - 1024 - small_margin. Use limit - 2048 = 63488 to be safe. Actually the overhead might vary. Let me use limit - 4096 for safety? That reduces available. Hmm, but we want to fit. Let me use a margin of 2048.

Actually, let me reconsider: the +1024 might be fixed overhead (e.g., for barriers / scratch). Let me use budget = limit - 2048. For 65536 → 63488.

Now pick configs that fit in 63488:

bf16 (2 bytes):
- 128/128/64/2 = 65536 > 63488. No.
- 128/128/32/3 = 49152. Yes.
- 128/128/64/1 = 32768. Yes but 1 stage.
- 64/128/64/2 = 49152. Yes.
- 128/64/64/2 = 49152. Yes.

I'll go with a shrink function. Let me make the shrink prefer keeping stages high and reduce BK first? Let me think about what the shrink function should do to land on a good config.

Let me design shrink to reduce in this order: first reduce num_stages from 3→2→1 only if needed after trying block reduction? This is tricky.

Let me just do: try to fit by reducing num_stages to 2, if still too big reduce BK by half, then if still too big reduce num_stages to 1, then reduce BN, etc. Too fiddly.

Simplest robust approach: enumerate a small ladder and pick the first that fits, where ladder is ordered by preference (largest tile first). Let me define candidate configs per dtype explicitly. This is clear and the health check will verify.

But the gfx950 must keep its exact config. So:

```
def _matmul_persistent_configs() -> dict:
    if _is_gfx95:
        # unchanged measured configs
        return { bf16: special, fp16: default, fp32: default }
    # 64KB cards: use safe configs
    return _safe_matmul_configs()
```

But wait, what if a non-gfx95 AMD card has larger shared memory (none in targets, but)? The safe configs still work (just maybe suboptimal). And NVIDIA cards? The task only lists AMD targets, but the code might run on NVIDIA in principle. The original configs: do they fit on NVIDIA? NVIDIA typically has up to 227KB (Hopper) or 100KB (A100) or 48KB (older). Actually the original SGLang code presumably works on NVIDIA. But our targets are AMD. The health check is on target cards (all AMD). But to be safe, the fit function should use the actual device limit.

Hmm, but if I hardcode "if gfx95 else safe", then on NVIDIA it'd use safe configs which might be suboptimal but work. Actually NVIDIA shared memory per block optin can be large. Let me instead make it adaptive: compute budget from device limit, shrink preferred configs to fit. On gfx950, preferred fits → unchanged. On NVIDIA with big smem, preferred might fit → unchanged (good, preserves NVIDIA behavior). On 64KB AMD, shrinks.

This adaptive approach is best and preserves behavior on cards where it already fits. Let me go with adaptive shrink.

But the concern: on gfx950, does the preferred bf16 config (128/64/128/3 + matrix_instr_nonkdim) fit? Yes (147456 < 161792). So unchanged. Good. On gfx950 fp16/fp32 defaults fit. Good. So gfx950 fully unchanged. 

On NVIDIA: depends on limit. If limit large, preferred fits, unchanged. If limit small (e.g., 48KB), shrinks. But we don't have NVIDIA targets, so fine. Actually wait, the health check "在每张目标卡上" — target cards are the 6 AMD ones. So NVIDIA not tested. But rule 5 mentions NVIDIA properties, so code should handle it. Adaptive handles it.

Now the shrink function must be deterministic and not depend on M/N/K/B. It depends on device limit (GPU) and dtype (itemsize) and the preferred config. Good. Layout not used — fine.

Let me now also double check: the shrink reduces num_stages and block sizes. Does reducing block sizes below certain threshold break tl.dot? tl.dot needs M,N >= 16 and K >= 16 for fp16/bf16 (and K>=16 or 32 for fp32? Actually tl.dot min K is 16). Let me keep >= 16. Our shrink won't go that low for these.

Let me trace shrink for bf16 (itemsize 2), budget 63488, preferred 128/128/64/3:
smem = 98304 > 63488.
My shrink order: Let me decide. I'll reduce num_stages first while >1 and too big:
- stages 3→2: smem = 256*64*2*2 = 65536 > 63488. Still too big.
- stages 2→1: smem = 32768 <= 63488. Stop.
Result: 128/128/64/1. smem 32768. Fits but 1 stage.

Hmm 1 stage might be slow. Alternatively reduce BK. Let me change order: reduce stages to 2 first (always try), then if too big reduce BK, then reduce stages to 1, then reduce BN/BM.

Actually, let me reconsider what's better for perf on AMD. Honestly, for the purposes of this task (make it launch and not degrade accuracy), any fitting config is acceptable as long as error <= 1.2x. Reducing stages/blocks doesn't change the mathematical result much (still fp32 accumulate, just different tiling → actually different tiling CAN change floating point results! Because accumulation order changes). Wait — batch invariance: "同一行的结果，不管一起算多少行、排在第几行，都要逐位相同". The kernel accumulates over K in a fixed order within a tile (ki loop). Changing BLOCK_SIZE_K changes the order of accumulation over K → changes the floating point result! But it's still deterministic (same for all rows/batches) because the K-loop order is the same regardless of M/N/B. So batch-invariance holds (same K reduction order for every output element). And accuracy vs float64: changing BK slightly changes rounding but error stays ~same magnitude. 1.2x tolerance should be fine.

But wait, does changing BLOCK_SIZE_K change accumulation order? The accumulator is fp32, and tl.dot(a, b, accumulator) accumulates. With BK=64 vs BK=32, the partial sums are grouped differently. The final result differs in last bits. But error vs float64 reference is dominated by fp32 rounding, similar magnitude. Should be within 1.2x. Probably fine.

However, to be safe about "结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍", maybe I should minimize changes to BLOCK_SIZE_K to keep accumulation order similar? Actually the "original" error is with the default config. If I change BK, the error changes. Is it worse? Possibly slightly. 1.2x gives some room. Let me not worry too much but prefer configs that keep BK reasonably large.

Hmm, actually, reducing num_stages does NOT change the accumulation order (the K loop still processes BK elements per dot, just fewer pipeline stages). So reducing num_stages keeps numerical result identical to original (same BK). That's safest for accuracy! Reducing BK changes results. So prefer reducing num_stages over reducing BK.

But num_stages=1 might be slow. Trade-off. Given the accuracy constraint is the hard requirement and perf is secondary ("结果不许变差" is about accuracy, not speed), reducing stages is safest. But wait, will num_stages=1 even work / be acceptable? It should compile and run. Let me consider: maybe reduce to stages=2 with smaller BK to keep perf while fitting, but that changes numerics.

Let me reconsider the accuracy. The reference is float64. The kernel computes in fp32 accumulation. The error vs float64 is ~ fp32 epsilon * sqrt(K) roughly. Changing BK from 64 to 32 changes the order but the error magnitude is essentially the same (still fp32 accumulation). So 1.2x is very likely satisfied. I think reducing BK is fine numerically.

But to be safe and simple, let me reduce num_stages first (numerics unchanged), and only reduce blocks if stages=1 still doesn't fit. For our configs, stages=1 always fits (32768 for bf16). So we'd always get stages=1. Is stages=1 acceptable performance-wise? The task doesn't require performance, only that it launches and accuracy holds. But "结果不许变差" — does slower count as "变差"? No, 变差 refers to error (误差). So perf isn't graded, only launches + accuracy. 

But wait, re-reading: "结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍。" Yes, it's about error. So reducing stages (numerics identical) is perfectly safe. 

But hold on — is num_stages=1 going to be too slow to be useful? The task is about making the service start. Performance optimization is not required. But a thoughtful engineer might want decent perf. However, given constraints, correctness/simplicity wins. But let me try to get stages=2 if possible by modest block reduction, to balance.

Hmm, let me reconsider. Actually, maybe a better approach: reduce num_stages to 2, and if it doesn't fit, reduce BLOCK_SIZE_N (not K) to fit, keeping stages=2 and BK=64. Reducing BN changes the N tiling but NOT the K accumulation order → numerics unchanged! Because each output element's K-reduction is independent of how N is tiled. So reducing BN or BM keeps numerics identical. Only reducing BK changes K-reduction order.

So strategy: reduce num_stages, then reduce BN, then BM, keep BK fixed (to preserve numerics). Only reduce BK as last resort.

For bf16 128/128/64/3, budget 63488:
- Reduce stages 3→2: 65536 > 63488. 
- Reduce BN 128→64: (128+64)*64*2*2 = 192*64*2*2 = 49152 <= 63488. Fits!
Result: 128/64/64/2. smem 49152. stages=2, BN=64. Numerics unchanged (BK=64). 

For fp16 128/256/64/3:
- stages→2: (384)*64*2*2 = 98304 > budget.
- BN 256→128: (256)*64*2*2 = 65536 > 63488. Still over by 2048.
- BN 128→64: (192)*64*2*2 = 49152. Fits.
Result: 128/64/64/2. Hmm BN=64 small. Alternatively reduce BK? But we want preserve numerics. Or reduce stages to 1 with BN=128: 256*64*1*2=32768. Or keep BN=128 stages=2 BK=32: 256*32*2*2=32768 (changes numerics). 

Hmm, 128/64/64/2 for fp16 — BN=64 might be slow but works. Alternatively, let me allow reducing BM too. For fp16, maybe 64/128/64/2: (192)*64*2*2 = 49152. Same smem. 

Let me reconsider the reduction order to get a more square tile. Maybe reduce the larger of BM/BN first. For fp16 BM=128 BN=256, reduce BN to 128 → 128/128/64/2 = 65536, still over budget by 2048. Then reduce BM to 64 → 64/128/64/2 = 49152. Or reduce stages to 1 → 128/128/64/1 = 32768.

This is getting complicated. Let me step back.

Given that performance isn't graded and only launch + accuracy matter, and reducing num_stages preserves numerics exactly, the simplest safe solution: reduce num_stages until it fits, then if still not fit (won't happen here), reduce blocks. This gives stages possibly =1 or 2.

For all our defaults with stages reduction:
- bf16 128/128/64/3 → stages2=65536>63488 → stages1=32768 fits. → 128/128/64/1.
- fp16 128/256/64/3 → stages2=98304>budget → stages1=49152 fits. → 128/256/64/1. smem=384*64*1*2=49152. Fits!
- fp32 128/128/32/3 itemsize4 → stages2 = 256*32*2*4=65536>63488 → stages1=32768 fits. → 128/128/32/1.

All fit with stages=1 or 2, no block reduction, numerics preserved. 

But stages=1 performance is poor. Is that acceptable? The task says make it start; perf not graded. But a "good" solution might aim for stages=2. Let me aim for stages=2 by also shrinking blocks a bit, while preserving BK (numerics). Let me do: reduce stages to 2 first (cap at 2, don't go to 1 unless necessary), then reduce BN/BM to fit, keep BK. Only if stages=1 needed... 

Hmm, let me just try to get stages=2 with block reduction, preserving BK:

Algorithm v2:
```
def _fit(config, itemsize, budget):
    config = dict(config)
    def smem(c): return (c["BLOCK_SIZE_M"]+c["BLOCK_SIZE_N"])*c["BLOCK_SIZE_K"]*c["num_stages"]*itemsize
    if smem(config) <= budget:
        return config
    # cap stages at 2 (keep 2 for pipelining) 
    config["num_stages"] = min(config["num_stages"], 2)
    if smem(config) <= budget:
        return config
    # shrink N then M (keep BK to preserve K-reduction order / numerics)
    while smem(config) > budget:
        if config["BLOCK_SIZE_N"] > 32:
            config["BLOCK_SIZE_N"] //= 2
        elif config["BLOCK_SIZE_M"] > 32:
            config["BLOCK_SIZE_M"] //= 2
        elif config["BLOCK_SIZE_K"] > 32:
            config["BLOCK_SIZE_K"] //= 2
        else:
            config["num_stages"] = 1
            if smem(config) <= budget:
                break
            else:
                break  # give up
    return config
```

Trace bf16 128/128/64/3, budget 63488:
- smem=98304>budget.
- stages=min(3,2)=2: smem=65536>budget.
- shrink: BN 128>32 → BN=64: (192)*64*2*2=49152<=budget. stop.
Result 128/64/64/2. 

Trace fp16 128/256/64/3:
- smem=147456>budget.
- stages=2: 98304>budget.
- shrink BN 256>32 →128: (256)*64*2*2=65536>budget.
- BN 128>32 →64: (192)*64*2*2=49152<=budget. stop.
Result 128/64/64/2. Hmm BN=64. Could we do 64/128/64/2 instead? Same smem. Which is better? For nn.Linear, N is often large, M (tokens) can be small. Hard to say. Let me instead reduce M first when M>N? This is overengineering.

Actually, maybe reduce stages to 1 is fine and simpler, giving bigger tiles. Let me reconsider: is there any downside to stages=1 for correctness? No. Performance: the persistent kernel with stages=1 will be slower but functional. Since the grader only checks launch + accuracy, stages=1 is acceptable. But it feels unsatisfying.

Let me reconsider the actual shared memory budget. Maybe I'm being too conservative with the 2048 margin. The observed overhead was 1024. If I use budget = limit - 1024 = 64512:
- bf16 stages2 128/128/64 = 65536 > 64512. Still over.
- So stages2 with 128/128 doesn't fit even with 1024 margin. Need block reduction or stages=1.

What if the overhead isn't always 1024? To be safe keep margin. Let me keep margin 2048.

Alternatively, maybe I can use a config like 128/128/32/3 for bf16 (smem 49152) which keeps stages=3 and BK=32. But BK=32 changes numerics vs original BK=64. Error likely still within 1.2x. Hmm.

I think I'm overthinking performance. Let me prioritize: (1) it must compile/launch on all cards, (2) accuracy within 1.2x. Both satisfied by reducing stages (numerics identical). Let me go with a clean approach that reduces stages first, then blocks, and produce reasonable configs. I'll cap the minimum block at 16 and keep it simple.

Actually, you know what, let me reconsider — maybe the cleanest is to reduce num_stages and block sizes via the shrink, and just accept whatever fits. Let me make the shrink reduce stages first (to 1), and only reduce blocks if stages=1 still too big. This guarantees numerics preserved (BK unchanged) in almost all cases, and is simple.

But stages=1 for all → maybe too slow but acceptable. Hmm, but let me reconsider: does num_stages=1 with the persistent flattened loop even work well? It should. 

Wait, actually, I realize there might be a subtlety: with `tl.range(..., flatten=True)` and num_stages, the pipelining. num_stages=1 means no multi-buffering. It works.

Let me reconsider whether reducing num_stages truly preserves numerics. The accumulation `accumulator = tl.dot(a, b, accumulator)` over k_tiles. With different num_stages, the compiler might reorder? No — num_stages is a pipelining hint for loads, doesn't change the mathematical order of the dot accumulation. The k_tiles loop is sequential. So numerics identical. Good.

Decision: shrink by reducing num_stages first (down to 1), then reduce BLOCK_SIZE_N, BLOCK_SIZE_M, BLOCK_SIZE_K (each halved, min 16) if still too big. This preserves numerics in the common case.

But I worry stages=1 is too slow and a reviewer might consider it "变差". But 变差 explicitly = error. OK.

Hmm, let me reconsider once more. Let me look at what gives a good balance AND preserves numerics: reduce stages to 2, then reduce BN/BM (not BK). This keeps BK (numerics) and gives 2-stage pipelining. Only fall to stages=1 or BK reduction if absolutely needed. For our cases, stages=2 + BN reduction fits. Let me go with that — it's a better engineering choice and still preserves numerics (BK unchanged).

Let me finalize the shrink:
```
def _shrink_config_for_shared_memory(config, itemsize, budget):
    config = dict(config)

    def _shared_memory(cfg):
        return (
            (cfg["BLOCK_SIZE_M"] + cfg["BLOCK_SIZE_N"])
            * cfg["BLOCK_SIZE_K"]
            * cfg["num_stages"]
            * itemsize
        )

    if _shared_memory(config) <= budget:
        return config

    # Keep two pipeline stages for latency hiding; BLOCK_SIZE_K is left alone
    # whenever possible so the K-reduction order (and thus the numerics) is
    # unchanged from the upstream config.
    if config["num_stages"] > 2:
        config["num_stages"] = 2
    if _shared_memory(config) <= budget:
        return config

    # Shrink the output tile (M/N) before touching K or the stage count.
    while _shared_memory(config) > budget:
        if config["BLOCK_SIZE_N"] > 32:
            config["BLOCK_SIZE_N"] //= 2
        elif config["BLOCK_SIZE_M"] > 32:
            config["BLOCK_SIZE_M"] //= 2
        elif config["num_stages"] > 1:
            config["num_stages"] -= 1
        elif config["BLOCK_SIZE_K"] > 32:
            config["BLOCK_SIZE_K"] //= 2
        else:
            break
    return config
```

Wait, but if BN and BM both hit 32 and still too big, we reduce stages then BK. For our cases BN reduction alone suffices.

Trace bf16: stages→2 (65536>budget), then BN 128→64 (49152<=budget). Result 128/64/64/2. Good.
Trace fp16 128/256/64: stages→2 (98304>budget), BN 256→128 (65536>budget), BN 128→64 (49152<=budget). Result 128/64/64/2. 
Trace fp32 128/128/32 itemsize4: smem=98304>budget. stages→2: 65536>budget. BN 128→64: (192)*32*2*4 = 49152<=budget. Result 128/64/32/2. Good, BK=32 unchanged.

All preserve BK. 

Now, is 128/64/64/2 good enough? It fits comfortably (49152 < 63488). We even have room to increase something. Could increase BK? No, keep. Could increase BN back? It's at the fit boundary. Fine.

Hmm, but maybe we can use the leftover budget. 49152 vs 63488 — 14KB unused. Could bump stages to 3 with BN=64? (192)*64*3*2 = 73728 > budget. No. Bump BM to 256? (256+64)*64*2*2 = 81920 > budget. No. So it's fine.

Actually, wait — maybe better to reduce BM instead of BN for these, to keep BN larger (N often bigger). But not important. Let me keep as is. Actually, let me reconsider: for fp16 the original had BN=256 (larger N tile). Reducing to 64 is a big drop. Maybe reduce BM to 64 and keep BN=128: 64/128/64/2 = (192)*64*2*2 = 49152. Same smem, keeps BN=128. Might be better for large-N workloads. Hmm. 

Let me change shrink order: reduce the dimension that's larger first? Or reduce BM first? For matmul, typically we want BLOCK_M to cover tokens. Ugh, no clear answer. Let me just reduce BN first (as coded). It's fine.

Actually, let me reconsider — maybe I should reduce both more gradually. But let me not overengineer. The configs fit and preserve numerics. Good enough.

Now, the gfx950 case: budget = 163840 - 2048 = 161792. Preferred bf16 128/64/128/3 smem = (192)*128*3*2 = 147456 <= 161792 → returned unchanged (with matrix_instr_nonkdim). Good. fp16 128/256/64/3 smem=147456 <= budget → unchanged. fp32 128/128/32/3 itemsize4 smem = 256*32*3*4 = 98304 → unchanged. So gfx950 fully preserves original launch params. 

Now I need the itemsize. Use `torch.empty(0, dtype=dtype).element_size()`? Or `torch.finfo`? Rule round 1: "不许调用 finfo". So don't use torch.finfo. Use `torch.empty((), dtype=dtype).element_size()` or `dtype.itemsize`. Actually `torch.bfloat16.itemsize`? Does dtype have itemsize? `torch.empty(1, dtype=dtype).element_size()` works. Or `torch.finfo` forbidden. Let me use `a.element_size()` from the tensor, but the config function doesn't have a tensor. Hmm. `_matmul_persistent_configs()` has no tensor. But I can compute itemsize from dtype via `torch.empty(0, dtype=dtype).element_size()`. Wait, can I use torch.empty in the config function? It doesn't need a GPU. `torch.empty(0, dtype=torch.bfloat16).element_size()` → 2. Works on CPU. But allocating might need device? No, default CPU. Fine. Actually even simpler: `torch.empty((), dtype=dtype).element_size()`. Or use a dict mapping. Let me use `torch.empty(0, dtype=dtype).element_size()`. Hmm, but is creating a tensor "using PyTorch operators to replace the kernel"? No, it's just for metadata. Allowed. Rule 3 forbids replacing the kernel with PyTorch ops, not forbids torch.empty for sizing.

Actually, to avoid any tensor creation, I could use `torch.finfo` — forbidden. Or `torch.empty`. Let me use a small helper with `torch.empty(0, dtype=dtype).element_size()`. Wait, but the health check "不用显卡" (without GPU) — creating a CPU tensor is fine.

Hmm, but actually there's a subtlety: `torch.empty(0, dtype=...)` — element_size works. Let me verify: `torch.empty(0, dtype=torch.float32).element_size()` → 4. Yes.

Alternatively, I can get itemsize from the input tensor `a` in `_matmul_persistent_triton` (a.element_size()) and pass it. But `_matmul_persistent_configs()` is called without args and is a top-level def I can modify signature? Rule 1 says I can only change these top-level definitions; I can change their signatures? It says "只许改这些顶层定义" — I can modify them. But "入口 matmul_persistent、bmm_batch_invariant 的参数不许变" — only the two entry points' params are fixed. `_matmul_persistent_configs` and `_matmul_persistent_triton` params can change? To be safe, let me not change `_matmul_persistent_triton`'s signature (it's called by matmul_persistent). Actually I can add helper functions. Let me keep `_matmul_persistent_configs()` signature and compute itemsize inside via dtype.

Let me use `torch.empty(0, dtype=dtype).element_size()` inside. Actually, cleaner: define a helper `_dtype_itemsize(dtype)`.

Wait, round 3 said "getattr 的名字要直接写出来" — about getattr. Not relevant here.

Let me also reconsider: do I even need itemsize, or can I estimate shared memory in elements? The block sizes * stages gives elements; multiply by itemsize for bytes. Need itemsize. Yes.

Now let me also handle the device shared memory limit helper. Let me write:
```
def _shared_memory_budget() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = props.shared_memory_per_block_optin
    else:
        limit = props.shared_memory_per_block
    # Leave headroom for the kernel's fixed LDS overhead (barriers / scratch).
    return max(limit - 2048, 0)
```

Wait, on AMD, is the attribute `shared_memory_per_block`? The task says yes. On NVIDIA `shared_memory_per_block_optin`. Good.

But what if limit is 0 or missing? Use getattr fallback? Rule says write name directly. Let me just access directly; the task guarantees these attributes exist on target cards. But to be safe for non-target, maybe use getattr with literal. Round 3 said getattr name must be literal — `getattr(props, "shared_memory_per_block", 0)` uses literal, OK. But direct access is cleaner. Let me use direct but wrapped: since targets have them, direct access fine. But if some card lacks it, crash. The health check is on targets. Let me use direct access for clarity, but I'll guard with a try? No, keep simple. Actually, let me use getattr with literal string and default, to be safe AND satisfy "name written directly":
```
if torch.version.hip is None:
    limit = getattr(props, "shared_memory_per_block_optin", 0)
else:
    limit = getattr(props, "shared_memory_per_block", 0)
```
The names are literal strings → satisfies rule 3. Good. If limit is 0 (unexpected), budget = max(0-2048,0)=0 → shrink to minimum. Hmm that might break. But targets have proper limits. Let me set a fallback: if limit == 0, assume 65536? Actually, let me not overthink; targets are guaranteed. But defensive: if limit <= 0, use a conservative default. Let me do:
```
if limit <= 0:
    limit = 65536
```
Hmm, but that changes behavior. Let me just trust the attributes. Actually, to be safe for the health check (which uses target cards with proper attributes), direct getattr with default 0 then if 0 fallback to 65536. Fine.

Wait, actually the health check compiles "在每张目标卡上算出来的参数" — it uses our code to compute params per target card, then compiles. So our `_shared_memory_budget()` will be called with real target properties. Good.

Now let me restructure the code.

New helper functions (allowed to add):
1. `_shared_memory_budget() -> int`
2. `_dtype_itemsize(dtype) -> int`
3. `_shrink_config_for_shared_memory(config, itemsize, budget) -> dict`
4. Maybe `_shrink_configs_for_shared_memory(configs: dict) -> dict` that applies to all dtypes.

Then modify:
- `_matmul_persistent_configs()`: build preferred configs (with gfx950 special), then shrink to budget.
- `_matmul_persistent_triton`: use `_matmul_persistent_configs()` (unchanged call), but maybe catch OutOfResources? The task says "可以接住" OutOfResources. But if our config always fits, we don't need to catch. But as a safety net, maybe catch and retry with smaller? That adds complexity. Since our fit guarantees fit, no need. But to be robust, maybe catch and fall back to a minimal config. Hmm. The task says "内存不够时启动会抛 OutOfResources，可以接住" — optional. I'll rely on the fit. But maybe add a fallback catch for safety? Let me keep it clean: rely on fit. Actually, adding a try/except that on OutOfResources retries with a more-shrunk config would be robust. But it complicates and the fit should suffice. Let me not add it to keep changes minimal, OR add a simple safety. 

Hmm, let me reconsider: the fit estimate might not exactly match Triton's actual usage (could be slightly more). If actual > budget, it'd throw. My margin is 2048 which should cover the 1024 overhead. But what if Triton uses more for some config? To be safe, maybe increase margin or add a retry. Let me add a modest retry: catch OutOfResources and re-shrink further. But that requires restructuring the launch into a loop. 

Actually, let me reconsider the margin. The observed overhead was exactly 1024 for bf16. For fp32 maybe different. Let me use a larger margin, like 4096, to be safe. budget = limit - 4096 = 61440 for 64KB cards. Re-trace:
- bf16 128/64/64/2 = 49152 <= 61440. Fits.
- All fit. Good. Larger margin is safer. But might force smaller configs in edge cases. For our targets, fine. Let me use 4096? Or keep 2048. The overhead 1024 + some slack. Let me use 2048; if health check fails I'd adjust. But I can't iterate much. Let me use a safe margin. Actually, let me think: what's the max possible overhead? The +1024 might be for something fixed. Let me use 2048 margin (1024 overhead + 1024 slack). Should be fine.

Hmm, but actually there's risk: maybe for fp32 the overhead is larger, or for certain block sizes Triton allocates extra. To be safe, let me add a retry-on-OutOfResources fallback that shrinks more aggressively. This makes it robust regardless of exact overhead. Let me design `_matmul_persistent_triton` to attempt launch, and on OutOfResources, re-shrink with a larger margin and retry (a few times). But this changes control flow. It's allowed (I can modify `_matmul_persistent_triton`).

But wait — determinism: the config must be deterministic per GPU/dtype/layout. A retry that changes config based on catching an exception is still deterministic (same GPU/dtype → same sequence). It doesn't depend on M/N/K/B. So OK. But it's more complex. 

Let me keep it simpler: rely on fit with a safe margin, no retry. If the health check shows it doesn't fit, that's a problem, but I'll choose a conservative margin. Let me use margin = 4096 to be safe. Re-verify all fit with budget 61440:
- bf16 → 128/64/64/2 = 49152. ✓
- fp16 → 128/64/64/2 = 49152. ✓
- fp32 → 128/64/32/2 = (192)*32*2*4 = 49152. ✓
All well under. Good. gfx950 budget = 163840-4096 = 159744. Preferred bf16 147456 <= 159744 ✓ unchanged. fp16 147456 ✓. fp32 98304 ✓. Good.

Actually wait, with margin 4096, gfx950 bf16 147456 < 159744, unchanged. Good.

Let me use margin 4096. Hmm, but is 4096 too much, forcing unnecessarily small configs on cards with exact limits? For targets it's fine. Let me go with 4096 for safety. Actually, let me reconsider — maybe 2048 is enough and gives more room. The risk of actual > estimate+2048 is low. But to be safe against unknown overhead, 4096. I'll use 4096. Wait, but if a card has exactly 65536 and the real overhead is small, 4096 margin wastes 4KB — not a problem for fitting. OK, 4096.

Hmm, actually, let me reconsider whether reducing to these configs could hurt accuracy more than 1.2x. Since BK is unchanged, the K-reduction order is identical to upstream → the fp32 accumulation is bit-identical to what the upstream config would produce (for the same BK). Wait, is it bit-identical? The upstream config for bf16 is BK=64; our shrunk is also BK=64. The dot accumulation order over K is the same (BK=64 chunks). The only difference is num_stages (pipelining) and BN/BM (tiling of M/N). These don't affect the per-element K-reduction. So the result should be bit-identical to upstream! Therefore error vs float64 is identical to upstream → 1.0x, well within 1.2x. 

But wait — is that true? tl.dot with different BLOCK_SIZE_N: does it change how the dot is computed per element? No, each output element c[m,n] = sum_k a[m,k]*b[k,n], computed via the same tl.dot instruction shape (BM x BK) @ (BK x BN). The instruction might be the same MMA shape regardless of BN? Actually the MMA hardware instruction has fixed shapes (e.g., 16x16x16 or 32x32x8). Triton tiles the block into MMA instructions. Changing BN changes how many MMA tiles in N, but each element's accumulation over K is the same sequence of MMA K-steps. So bit-identical. Changing BM similarly. Changing num_stages: no effect on math. So yes, bit-identical to upstream (same BK). 

So our shrunk configs give identical numerics to upstream → accuracy unchanged. This is the safest. Since I preserve BK, this holds. 

Now, one concern: the upstream default for fp16 is BN=256, and I reduce to 64. Does that change numerics? No (BN doesn't affect K-reduction). Good. So fp16 result identical to upstream. 

Therefore accuracy is preserved exactly. Excellent. This satisfies rule 4 robustly.

Now let me also make sure bmm uses the same shrinking. bmm configs are inline. Let me refactor bmm to build configs via a helper and shrink. But bmm's preferred configs (no gfx950 special). Let me create `_bmm_preferred_configs()` returning the original bmm dict, then shrink. Or reuse: bmm preferred = same as matmul default but without gfx950 special. Let me just define the base configs inline and shrink.

Actually, to minimize duplication, let me define a base dict and a shrink step. Let me write:

```
def _base_matmul_configs() -> dict:
    configs = { ...original... }
    if _is_gfx95:
        configs[torch.bfloat16] = {...special...}
    return configs

def _matmul_persistent_configs() -> dict:
    return _shrink_configs_for_shared_memory(_base_matmul_configs())
```

Wait, but `_matmul_persistent_configs` is a top-level def I can modify. I can add `_base_matmul_configs` as a new helper. Or just put the base inside `_matmul_persistent_configs`. Let me keep `_matmul_persistent_configs` containing the base + shrink, to reduce added functions. But bmm needs base too. Let me add a shared `_default_persistent_configs()` helper returning the base (without gfx950 special), and `_matmul_persistent_configs` adds gfx950 special then shrinks; bmm uses base + shrink.

Hmm, but the gfx950 special is matmul-specific (bf16 128/64/128). bmm doesn't have it. So:

```
def _default_persistent_configs() -> dict:
    return {
        torch.bfloat16: {BM128,BN128,BK64,GROUP8,stages3,warps8},
        torch.float16: {BM128,BN256,BK64,GROUP8,stages3,warps8},
        torch.float32: {BM128,BN128,BK32,GROUP8,stages3,warps8},
    }

def _matmul_persistent_configs() -> dict:
    configs = _default_persistent_configs()
    if _is_gfx95:
        configs[torch.bfloat16] = { ...special with matrix_instr_nonkdim... }
    return _shrink_configs_for_shared_memory(configs)

def _bmm_persistent_configs() -> dict:
    return _shrink_configs_for_shared_memory(_default_persistent_configs())
```

Then bmm uses `_bmm_persistent_configs()`.

Wait, but on gfx950, `_matmul_persistent_configs` returns shrunk(special). Since special fits, unchanged. Good. And `_bmm_persistent_configs` on gfx950 returns shrunk(default) — default bf16 128/128/64/3 smem 98304 fits in 159744 → unchanged. Good, bmm gfx950 unchanged from original. 

Now `_shrink_configs_for_shared_memory(configs)`:
```
def _shrink_configs_for_shared_memory(configs: dict) -> dict:
    budget = _shared_memory_budget()
    out = {}
    for dtype, config in configs.items():
        itemsize = _dtype_itemsize(dtype)
        out[dtype] = _sh

Considering the limited time by the user, I have to give the solution based on the thinking directly now.