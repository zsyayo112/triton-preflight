We need to fix the launch code so shared memory fits in 65536 bytes (and 163840 for gfx950 which was already fine).

Shared memory usage estimate for this kernel: stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * element_size. For bf16 with 128x128x64, stages=3: 3*(128*64 + 64*128)*2 = 3*(8192+8192)*2 = 3*32768 = 98304. Plus bias? Required was 99328 = 98304 + 1024. So roughly + 1024 bytes (something). Anyway.

We need to reduce. Options: reduce num_stages to 1, or reduce BLOCK_K, or BLOCK sizes. But requirement: launch params may depend only on GPU, dtype, layout (b contiguous vs transposed view) — not M, N, K, B.

Approach: compute a config selection function that picks smaller tiles/stages for AMD with 64KB LDS, keeping gfx950 (160KB) as before (its config must stay unchanged — "修之前就好用，启动参数一个都不许变" means on cards that worked before (gfx950), the launch parameters must not change). So for gfx950 keep exactly the original configs. For other AMD cards with 65536 limit, pick configs that fit.

We must be careful: the checker compiles on each target card and reports shared memory. So we should compute/estimate but better to actually rely on a robust estimate. Also we could catch OutOfResources and retry with smaller config — that's allowed ("内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住"). That's a safety net. But note determinism: params depend on GPU/dtype/layout only, and the fallback also does (based on error, not on shapes). Careful: catching OutOfResources and retrying with smaller config is deterministic given dtype/layout/GPU. But M,N,K dependent? No — retry config is a fixed function of dtype/layout. However, OutOfResources only depends on the kernel compile (blocks), not on M/N/K, so the fallback path is consistent per row. Fine.

But caution: bit-exactness across batch sizes. Reducing BLOCK_K changes accumulation order → different results but "误差最多是原来的1.2倍" vs float64 reference — reducing K block increases... actually reducing BLOCK_K reduces split of accumulation? Accumulation is sequential over k tiles in fp32 anyway; BLOCK_K affects tl.dot internal split-k within a tile. Smaller BLOCK_K generally slightly changes but not worse significantly. Keep BLOCK_K reasonably large; prefer reducing num_stages first (stages don't change numerics at all!). num_stages only affects pipelining → numerics identical. So the cleanest fix: reduce num_stages (3 → 2 or 1) and/or reduce BLOCK_SIZE_N.

Let's compute: bf16 128x128x64, stages: shared = stages * (128*64*2 + 64*128*2) = stages*32768. stages=2 → 65536 exactly, plus overhead 1024 → 66560 > 65536. Hmm. Required was 99328 for stages=3 which is 98304+1024. So there's +1024 overhead. stages=2 gives 66560 — too much. So need stages=1 (32768+1024=33792) or reduce N to 64: stages=2 with 128x64x64: 2*(128*64 + 64*64)*2 = 2*(8192+4096)*2 = 2*24576=49152 +1024 = 50176 fits. Or 64x128x64 stages=2: (64*64 + 64*128)*2 = (4096+8192)*2=24576; *2 = 49152. fits.

Hmm, but actual Triton shared memory computation may differ (it may account for layout conversions, padding/swizzle). Safer to have a margin and also catch OutOfResources fallback.

Also note: fp32 config 128x128x32, stages 3: 3*(128*32 + 32*128)*4 = 3*(4096+4096)*4 = 3*32768 = 98304 → same 99328. stages=1: 32768+? fits.

fp16 128x256x64 stages=3: 3*(128*64 + 64*256)*2 = 3*(8192+16384)*2 = 3*49152=147456. Way over. Need reduce.

Strategy: define a helper that, given a base config dict and the element size and the SMEM limit, tries a sequence of candidate reductions that preserve numerics as much as possible and reduces until estimated SMEM fits with margin. Prefer: reduce num_stages first (2 then 1), then shrink BLOCK_SIZE_N (128→64, 256→128→64), then BLOCK_SIZE_M (128→64), then BLOCK_SIZE_K (64→32, 32→16) as last resort (affects numerics slightly but still ≤1.2x presumably; better avoid).

Layout matters: b contiguous vs b transposed view (nn.Linear weight, stride_bk=1? Actually nn.Linear weight is (out_features, in_features) and they pass b = weight.t()? For b as transposed view: b.shape = (K, N) with strides (1, K) so stride_bk=1, stride_bn=K → the N dim is strided, K contiguous. Coalescing differs. In the kernel, b tile loads (BLOCK_K, BLOCK_N) with stride_bn along columns. For coalescing we'd want... whatever. Layout can legitimately affect the chosen config since the rules say layout may be a factor. Do we need layout-dependent configs? Probably we can keep it simple: same config for both layouts to minimize risk? But the task explicitly mentions two layouts, maybe just to ensure both work (both compile the same; the kernel is layout-agnostic, SMEM same). Actually the transposed layout might make Triton choose different SMEM? No, SMEM depends on block sizes and dtype, not strides. But Triton's coalescing analysis could add swizzling; both same.

However, for performance, a good choice: for the contiguous-B layout, B tile loads along N are contiguous → prefer BLOCK_N large. For transposed B (K contiguous), the loads along K are contiguous... For simplicity and safety, I'll make the config selection depend on layout (allowed), choosing tile shapes that also perform: e.g., for transposed B, keep BLOCK_N moderate and BLOCK_K larger? Hmm, but larger BLOCK_K increases SMEM. Let's not over-engineer: I'll allow a per-layout preference list of tile shapes.

Simplest robust design:

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None)
    if limit is None:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    ...
```
Wait rule 5 says AMD has shared_memory_per_block, NVIDIA has shared_memory_per_block_optin. Use whichever exists, default e.g. 65536... For safety default to min of both if present.

Note earlier round: "不许调用 finfo" — avoid torch.finfo. Use dtype itemsize via a mapping? We can't use torch.finfo. We can compute element size: `torch.empty(0, dtype=...).element_size()` — is that "PyTorch 自带算子顶替内核"? No, it's not replacing the kernel; but it allocates? torch.empty(0) allocates nothing. But to be safe maybe use a small dict {torch.bfloat16:2, torch.float16:2, torch.float32:4}. Actually `a.element_size()` works on tensors but config selection happens before? We have `a` available. But rule: 不许用 PyTorch 自带算子顶替这个内核 — element_size is fine, but to avoid any flagging, use a plain dict mapping. Let's use a dict.

Estimation function:

```python
def _kernel_shared_memory(cfg, elem_bytes, out_bytes):
    # A tile + B tile per pipeline stage, plus bias/C staging slack
    return (cfg["num_stages"] * (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]) * elem_bytes + 1024)
```

Hmm, the bias tile: HAS_BIAS loads bias of BLOCK_N fp32 → BLOCK_N*4 = 512 for 128. Observed overhead 1024 for BLOCK_N=128. Maybe overhead relates to something else. Add a safety margin: require estimate <= limit * 0.9 or so, and add margin of e.g. 2048? Let's be careful: on gfx950 nothing changes (we keep original config). For 65536 cards, target: estimate + margin <= limit.

Let's think about actual Triton AMD SMEM allocation: For matmul with dot on CDNA (MFMA), operands are staged in LDS with swizzling; allocated = num_stages*(A_tile + B_tile) typically, no extra for accumulator. The extra 1024 might be from... For bf16 128x128x64 stages=3: A tile per stage 128*64*2=16384, B tile 64*128*2=16384 → 32768/stage *3 = 98304. Required 99328 = 98304 + 1024. The +1024 might be reduction scratch or a bias buffer (BLOCK_N * 4 = 512, padded to 1024?). Hmm for fp16 config with BLOCK_N=256 the bias buffer would be 1024. Anyway add margin.

Also on gfx1200/gfx1201 (RDNA4, Triton 3.7/3.8) SMEM per block 65536. On MI300X (gfx942) 65536 (CDNA3, MFMA, matrix_instr_nonkdim not set).

Also note the "matrix_instr_nonkdim": 16 in the gfx950 config — we should not add that for other cards (gfx942 supports it? it's an option for MFMA; adding could break). Keep as is.

Plan for candidate configs. Let me design a function that shrinks.

Candidate generation: start from the base config; enumerate reduction candidates in order of "prefer": 
1. num_stages: 2, 1 (numerics unchanged)
2. BLOCK_SIZE_N halved: 128→64, 256→128→64 (numerics unchanged? Changing BLOCK_N changes which output element computed by which program but each output dot over K is same sequence → bit-identical. Yes, BLOCK_N doesn't affect per-element accumulation order. Similarly BLOCK_M doesn't affect it. BLOCK_K does affect: within tl.dot, the K reduction of the tile is done... for fp32 accumulate, dot over BLOCK_K internally splits into MMA K=... but accumulation into fp32 in order; changing BLOCK_K changes the tree/serial order slightly. Keep BLOCK_K unchanged if possible.)
3. BLOCK_SIZE_M halved.
4. BLOCK_SIZE_K halved as last resort.

Let's compute for the 65536 limit with margin. Define smem(cfg, elem) = num_stages*(BM*BK + BK*BN)*elem + 1024 (approx overhead) and require <= limit - margin where margin = 1024? Let's be safer: require <= limit and also try to leave some headroom. Since the checker compiles for real and reports actual usage, and there's a runtime fallback with OutOfResources catching, I'll require estimate + 4096 <= limit to be safe, and also catch OutOfResources to retry with next candidates. Actually the retry mechanism gives robustness. But note: catching OutOfResources — Triton caches compiled kernels; raising happens at launch. We can loop over candidates and try each.

But there's a subtlety: for determinism, the retry sequence must be a pure function of (GPU, dtype, layout) — yes.

However, if we catch OutOfResources and use a fallback that depends on nothing about M/N/K, fine.

But careful: does grid depend on config? Yes, grid uses META block sizes; fine, it's derived from config which is deterministic.

Another subtlety: bit-exactness requirement "同一行的结果，不管一起算多少行、排在第几行，都要逐位相同" — satisfied since config doesn't depend on shapes and each output tile computed identically.

Now let's pick actual numbers for a 64 KiB card.

bf16 base: BM=128, BN=128, BK=64, stages=3, warps=8.
- stages=2: 65536+1024 = 66560 > 65536. With stages=2 and BN=64: 2*(128*64+64*64)*2 = 2*(8192+4096)*2 = 49152 (+1024 = 50176). Fits with margin.
- Alternatively stages=1 with BM=128,BN=128,BK=64: 32768+1024 = 33792. Fits easily but no pipelining → slower.
Better: keep as much as possible: stages=2, BN=64 → 49152. Or stages=2, BM=64, BN=128 → same 49152.

Hmm, on AMD, which is better? Probably keep BM=128, BN=64 or use BM=128,BN=128,BK=32 with stages=2: 2*(128*32+32*128)*2 = 2*(4096+4096)*2 = 32768. But BK=32 changes numerics slightly (and adds more dot calls). Prefer BN=64.

Actually wait — what about stages=2, BN=128, BK=32 for bf16? BK change affects numerics. Avoid.

So candidate order per dtype:

For bf16 (elem=2), target ≈ ≤ 61440 (limit - 4096):
1. (128,128,64, s=1): 1*(16384+16384)*2 = 65536 + overhead → too big? 65536+overhead > 65536. Hmm, stages=1 with full tiles = 65536 exactly, over limit. So no.
Order: try (stages 2, BN 64) → 49152 fits. But maybe first try stages=2 keeping BN=128 → 66560 fails → then BN=64.

Let me just enumerate a deterministic list of candidates ordered from "largest/fastest" to smallest, generated by a shrink routine, and pick the first that fits. That's more robust than hand-picking.

Implementation:

```python
def _matmul_launch_candidates(dtype, layout_key, limit_bytes):
    base = ...  # dict per dtype
    elems = _ELEM_BYTES[dtype]
    seen = set()
    for cfg in _shrink_order(base):
        key = tuple(sorted(...))
        if key in seen: continue
        seen.add(key)
        if _estimate_shared(cfg, elems) <= limit_bytes - _SMEM_SLACK:
            yield cfg
```

_shrink_order: iterate over num_stages in (base stages, base-1, 2, 1) descending, and for each, over (BN, BM) shrink pairs: (BN, BM), (BN/2, BM), (BN, BM/2), (BN/2,BM/2), (BN/4, BM), ... then finally BK shrink. Simpler: nested loops.

Let me write a straightforward generator:

```python
def _candidate_configs(config, elem_bytes, smem_budget):
    """Yield launch configs, biggest first, that fit in smem_budget bytes.

    Only knobs that cannot change the fp32 accumulation order (num_stages,
    BLOCK_SIZE_M/N) are turned first; BLOCK_SIZE_K is only shrunk as a last
    resort so the numbers stay within the tolerance of the original kernel.
    """
    stages_order = []
    for s in (config["num_stages"], 2, 1):
        if s not in stages_order and s >= 1:
            stages_order.append(s)
    for stages in stages_order:
        bn = config["BLOCK_SIZE_N"]
        bm = config["BLOCK_SIZE_M"]
        bk = config["BLOCK_SIZE_K"]
        # (bn, bm) shrink sequence, wide-N first
        for bn_try, bm_try in _tile_order(bn, bm):
            cfg = dict(config, num_stages=stages, BLOCK_SIZE_N=bn_try, BLOCK_SIZE_M=bm_try)
            ...
```

Hmm, this gets complicated with BK fallback. Let me structure:

```python
def _fits(cfg, elem):
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * elem + _SMEM_OVERHEAD <= _SMEM_BUDGET
```

Order: primary passes over (stages desc) x (bn,bm) order; if none fit even with stages=1 and smallest tiles, then do BK reduction passes.

Let me write concrete code:

```python
# Rough shared-memory model for matmul_kernel_persistent / bmm_kernel_persistent:
# one (BLOCK_M, BLOCK_K) A tile and one (BLOCK_K, BLOCK_N) B tile per pipeline
# stage, plus a small amount of slack for the bias / index staging buffers.
_SMEM_OVERHEAD = 2048

def _shared_memory_bytes(config: dict, elem_bytes: int) -> int:
    tile = (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * elem_bytes
    return config["num_stages"] * tile + _SMEM_OVERHEAD


def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limits = []
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, 0)
        if value:
            limits.append(int(value))
    if not limits:
        return 65536
    return min(limits)
```

Then:

```python
def _launch_configs(dtype: torch.dtype, transpose_b: bool, limit: int) -> list:
    base = _bmm_configs()[dtype]  # same table for both entries
    ...
```

Hmm — we need both entries to use configs. _matmul_persistent_configs() exists (top-level, allowed to change). bmm has its own inline dict. I'll add a helper `_bmm_configs()`? Rule 1: 只许改这些顶层定义：_matmul_persistent_configs、_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant。可以另加小函数 (may add small functions). So I can add helpers. Good.

Let me design the shrink enumeration:

```python
def _shrink_sequence(bn, bm):
    # (BLOCK_SIZE_N, BLOCK_SIZE_M) from wide to narrow; N is shrunk before M
    # because the K-loop length (and thus the accumulation order) is untouched
    # by both, while a wide N tile keeps the dot shape efficient on MFMA/WGMMA.
    seq = []
    for n in _halve_down(bn, 16):
        for m in _halve_down(bm, 16):
            seq.append((n, m))
    return seq
```

Hmm the nested order: (128,128), (128,64), (128,32)... then (64,128)... Actually which order is best? Let's prefer shrinking N first? For bf16 base 128x128: candidates: (128,128)s1=65536 too big; (128,64) any stages: stage tile = (128*64 + 64*64)*2 = (8192+4096)*2 = 24576; stages=2 → 49152 ✓. So with N-first, (BN=128,BM=64) stages=2 fits. With M-first... Let me think about what's better on AMD CDNA: tile 64x128 vs 128x64 — both fine. For fp16 base BN=256: shrink to BN=128: stage tile = (128*64 + 64*128)*2 = 32768; stages=2 → 65536 > budget(61440). stages=1 → 32768 ✓. Alternatively BN=128,BM=64: stage tile=(64*64+64*128)*2=(4096+8192)*2=24576, stages=2 → 49152 ✓.

Order preference: I'd prefer keeping num_stages ≥ 2 (pipelining matters a lot on AMD) and shrinking tiles. So order: for stages in (3, 2, 1): for (bn, bm) in shrink order. With stages=3 first: for fp16 base, does any shrink with stages=3 fit? Need tile*3 + 2048 <= 65536 → tile <= 21162 → e.g. (BM*BK + BK*BN)*2 <= 21162 → BM*BK+BK*BN <= 10581 → with BK=64: BM+BN <= 165 → e.g. BM=64,BN=64: 8192 ✓ → 3*16384=49152+2048=51200 ✓. Hmm, stages=3 with 64x64 tiles vs stages=2 with 64x128. On AMD, stages=3 64x64 vs stages=2... hard to say. Both work.

Maybe better to prefer keeping tile size and dropping stages first, since tile shrinking can hurt more (more tiles, more B loads?). Actually with persistent kernel and L2, larger tiles = fewer loads.

I'll choose ordering: first try (stages, tiles) in order: keep tiles, drop stages (3→2→1); then with each stage count, shrink tiles. Concretely: candidates in order:
1. (tiles base, stages 3), (base, 2), (base, 1)
2. (tiles shrink step1, stages 2), (step1, 1)
3. (tiles shrink step2, stages 2), (step2, 1) ...

Hmm, but stages=1 loses pipelining entirely which is usually a big perf hit; while shrinking to 64x64 with stages=2/3 is likely better. Ugh. Honestly the perf isn't the primary graded criterion — the check is: compiles on each card, fits in SMEM, numbers within 1.2x, params shape-independent. Perf just shouldn't be terrible.

I'll go with: prefer keeping stages=2 and shrinking tiles modestly; only drop to stages=1 if tiles must be small. Let me define an explicit ordered candidate list generator:

```python
def _fits_order(base, elem, budget):
    out = []
    for stages in (base["num_stages"], 2, 1):
        ...
```

Let me just do: for stages in ordered [base stages(3), 2, 1] × tiles in shrink order — first fit wins. For bf16 base: stages=3: shrink order first entry is (128,128) → 99328 ✗; next (128,64)→ 3*(128*64+64*64)*2 = 3*24576=73728 ✗; (128,32): (128*64+64*32)*2 = (8192+2048)*2=20480 *3=61440 +2048 = 63488 <= 65536 ✓ hmm BM=32 is a bad tile (tiny). Let's restrict tile minimum to 64 and prefer order that keeps BM=128 or BN large.

Better ordering: shrink N first, then M, min 64 each.

bf16 stages=3 sequence: (128,128)✗, (64,128)✗ [same size], (64,64): 3*16384=49152+2048=51200 ✓. So bf16 would become 64x64x64 stages=3? That's a small tile for bf16 on CDNA; MFMA 16x16x16... 64x64 with 8 warps → each warp tiny. Probably poor.

I think a hand-crafted table per (dtype, GPU-class, layout) is cleaner and more predictable, plus a generic fallback with OutOfResources catch. But hand-crafting risks the estimate mismatching actual. The runtime catch handles that.

Let me think about what's actually good on these AMD cards with 64KB LDS:

Common practice (e.g., Tritonon/PyTorch inductor for AMD): 128x128x32 with num_stages=2? SMEM = 2*(128*32+32*128)*2 = 32768. Or 128x64x64 stages=2 = 49152. Or 64x64x64 stages=3.

Given determinism constraint (BLOCK_K change affects numerics but must stay within 1.2x — it will be, actually BK reduction typically slightly improves accuracy), I could use BK=32 freely. But minimal-risk: keep BK as is.

Decision: I'll use a generic shrink search with a well-chosen candidate ordering, and prefer configurations that keep BM*BN >= 8192 (i.e., 128x64 or 64x128 or 128x128) and stages >= 2. Ordering:

tiles order (BM, BN) candidates, ordered by descending "compute per byte" / preference:
For bf16 (BK=64): 
- (128,128): stage 32768 → s1=32768 ✓ (fits 65536-2048=63488) — stages=1
- (128,64)/(64,128): 24576 → s2=49152 ✓
- (64,64): 16384 → s3=49152 ✓

Prefer (128,64) with stages=2 → 49152. I think a reasonable priority: among candidates, pick the one with the largest (BM*BN) subject to stages>=2; if none, allow stages=1.

Let me formalize the ranking rather than ordering loops: generate all candidates with BM,BN ∈ {128,64} (and maybe 256/32), BK ∈ {base, base/2}, stages ∈ {1,2,3}, filter to fit budget, then rank by a score:
score = (stages >= 2) primary? Let's define key = (stages>=2, BM*BN, stages, BK) descending... Hmm, want maximize tile area first with stages>=2, then stages.

Actually simpler and predictable: rank by (num_stages>=2, BLOCK_M*BLOCK_N, num_stages, BLOCK_K). Pick best. For bf16 base: candidates fitting with stages>=2: (128,64) area 8192 s2; (64,128) area 8192 s2; (64,64) s2/s3 area 4096. Best: area 8192 → 128x64 or 64x128, tie → pick deterministic tie-break: prefer BLOCK_M >= BLOCK_N? Or prefer the layout-dependent choice!

Ah, here's where layout comes in: b contiguous (stride_bk=1? no). Let's define: b is a (K, N) tensor. "b 连续存放" = row-major contiguous: strides (N, 1) → stride_bn=1, so B tile columns contiguous. "b 是转置视图" = weight.t() where weight is (N, K) contiguous → strides (1, K) → stride_bk=1, stride_bn=K, so B tile rows contiguous (column-major-ish).

For the B tile load (BLOCK_K, BLOCK_N): 
- Layout "row-major B" (stride_bn=1): each row of the tile is contiguous in memory → coalesced loads of BLOCK_N elements. Good with large BLOCK_N.
- Layout "transposed B" (stride_bk=1): each column contiguous → good with large BLOCK_K.

So for transposed B, prefer BLOCK_K >= BLOCK_N maybe, i.e., tile shapes where K dim is big. With BK=64, BN=64 balanced. Hmm.

This is getting deep. Practical approach: layout determines a preference between (BM=128, BN=64) and (BM=64, BN=128)? Not exactly tied to coalescing of B... Let's think: with BM=128, BN=64, BK=64: A tile 128x64, B tile 64x64. With BM=64,BN=128: A 64x64, B 64x128.

For transposed B, the B tile 64x128 loaded column-contiguous: 128 columns each 64 contiguous elements → 128 separate 64-element (128-byte) segments = fine (each 128 bytes is a full cache line). For row-major B with BN=128: 64 rows each 128 contiguous elements (256 bytes) → also fine.

Honestly, either works. I'll make layout influence a mild tie-break: for row-major B prefer larger BLOCK_N (coalesced along N); for transposed B prefer larger BLOCK_K... but changing BK hurts numerics. Alternative for transposed B: prefer BM=64, BN=128 (more N per program → fewer B re-loads? no...).

I think simplest defensible: layout only affects the ordering preference between the two 8192-area options, documented as coalescing direction. Fine.

Now fp16 base is BM=128, BN=256, BK=64, stages=3 → SMEM 147456. On a 64KB card we must shrink a lot. Candidates with stages>=2 fitting 63488: (BM*BK + BK*BN)*2*2 <= 63488 → BM*64+BN*64 <= 15872 → BM+BN <= 248 → (128,64),(64,128),(64,64)... (128,128) → BM+BN=256 > 248 ✗ (65536). So (128,64) or (64,128) with stages=2 → 49152. Or with BK=32: (128,128,32) stage tile = (128*32+32*128)*2 = 16384; s3 → 49152 ✓, s2 → 32768. Hmm, for fp16 we could use 128x128x32 stages=3 → area 16384, bigger than 8192! But BK changed. My ranking maximizes area first → would pick 128x128x32 s3 if I allow BK halving in candidate set. Since BK change is a numerics change (but tiny, and within 1.2x — actually splitting K reduction differently in fp32... tl.dot with BK=32 vs 64: the accumulation across k-tiles is sequential in fp32; within a dot, the hardware accumulates in fp32 in a fixed order per MMA. Changing BK changes grouping → results differ by ~1ulp. Well within 1.2x of float64 reference.) 

Risk assessment: the check "误差最多是原来的 1.2 倍" — reducing BK slightly changes rounding but never meaningfully worse. I'm fairly confident. But to minimize risk, keep BK unchanged when a stages>=2 candidate with reasonable area exists. Let me rank: primary (stages>=2), then BK == base BK (prefer unchanged), then area, then stages.

Hmm, then for fp16 we'd get (128,64) or (64,128) with BK=64, stages=2 → area 8192. Versus 128x128x32 s3. Which performs better? Probably 128x128x32 stages=3 on CDNA (bigger tile, good pipelining). Eh.

Let me simplify and reduce risk of over-engineering: I'll write a ranking that's explicit and simple:

Score components: 
- prefer num_stages >= 2 (pipelining) — require it if possible
- maximize BLOCK_M * BLOCK_N (throughput)
- prefer more stages
- prefer unchanged BLOCK_K

Ranking key: (fits and stages>=2 ? 1 : 0, BLOCK_M*BLOCK_N, BLOCK_K==base? no...) 

Let me just use: candidates list explicitly generated by a shrink ladder, ordered best-first, deterministic. I'll write out the ladder as generated code:

```python
def _shrink_ladder(config, limit, elem_bytes):
    """Launch configs for this (GPU, dtype, layout), biggest tiles first.

    The knobs are only allowed to depend on the GPU, the dtype and the layout
    of B, never on M/N/K/B, so the kernel keeps producing bit-identical rows.
    num_stages and the M/N tile sizes never change the fp32 accumulation order;
    BLOCK_SIZE_K is only reduced as a last resort.
    """
```

Generation:
```python
    bk_options = [config["BLOCK_SIZE_K"]]
    while bk_options[-1] > 16:
        bk_options.append(bk_options[-1] // 2)
    tiles = []
    for n in _divisors_down(config["BLOCK_SIZE_N"]):   # 256,128,64,32
        for m in _divisors_down(config["BLOCK_SIZE_M"]):
            tiles.append((m, n))
```
Ordering of tiles: I want big area first. Let's generate (m,n) pairs for m,n in [128,64,32,16] descending and sort by (m*n) desc, tie-break by preference (n>=m for row-major b, k>=n ... ). Then for each tile, stages in [min(base,3), 2, 1] desc? Actually for a given tile, bigger stages is better as long as it fits. So order: tiles by area desc; for each tile, stages from base down to 1. First that fits wins.

Hmm but then for bf16: tiles area desc: (128,128) area 16384: stages 3 → 99328 ✗; 2 → 66560 ✗; 1 → 33792 ✓ → picked (128,128,s1)! Because stages=1 fits. That kills pipelining. Unless I require stages>=2 unless nothing else fits. Two-pass: first pass require stages>=2; if no candidate found, second pass allow stages=1.

With stages>=2 required:
bf16: (128,128): s3 ✗, s2 ✗ → no. (128,64)/(64,128) area 8192: s3 = 73728 ✗, s2 = 50176 ✓ → pick 128x64 (or 64x128) s2. 

fp16 base BM=128,BN=256,BK=64: tiles area desc: (128,256) area 32768: s3 ✗ s2 ✗. (128,128)&(256? no BN max 256, BM max 128) — tiles from m in {128,64,32,16}, n in {256,128,64,32,16}: areas: 128*256=32768, 128*128=16384, 64*256=16384, 128*64=8192, 64*128=8192...
(128,128) BK=64 s2 = 66560 ✗, s3 ✗ → next with BK=32? If BK options considered per tile in inner loop: order (tile, stages, bk)? We want to prefer BK=base. Let's order inner: for stages desc, for bk desc? Then (128,128): s3,bk64 ✗; s3,bk32: 3*(128*32+32*128)*2 = 49152+2048 ✓ → picks 128x128x32 s3 for fp16. Good, that's decent. But wait ordering: should we prefer (64,256) area 16384 too — same area; tie-break.

Hmm, but this mixes: for bf16 we got 128x64 s2 (area 8192) while for fp16 128x128x32 s3 (area 16384). Inconsistent but fine — different base configs.

Actually wait: for bf16, why not also consider BK=32 with 128x128? Because ordering: tile (128,128) area 16384 tried before (128,64) area 8192, and with BK=32 s3 it fits → bf16 would pick 128x128x32 s3 = 3*(128*32+32*128)*2 = 49152 ✓. Hmm, that changes BK for bf16 too. Is 128x128x32 s3 bad? It's fine, arguably good.

But it changes numerics (BK 64→32). The tolerance check compares against float64 reference with ≤1.2x. Changing BK is safe numerically. But there's a subtle risk: the checker might compare bit-exactness? No — it says compare error vs float64 reference, ≤1.2x original. Fine.

Still, I'd rather minimize changes: keep BK when possible. Let me order: prefer (larger area) but among equal-priority... Let's define priority explicitly as tuple sort over all candidates that fit:

score = (stages>=2, area, bk == base_bk? ...). Hmm.

Cleaner: define priority tuple for a fitting candidate:
1. `stages >= 2` (True preferred)
2. larger BLOCK_M*BLOCK_N
3. larger BLOCK_K? or BLOCK_K == base preferred
4. larger num_stages
5. deterministic tie-break on (BM, BN) order preference

For bf16 with this: fitting candidates include (128,128,BK64,s1) area 16384, (128,128,BK32,s3) area 16384, (128,128,BK32,s2), (64,256,BK64,s1)... The best by (stages>=2, area, ...) = (128,128,BK32,s3) area 16384 stages 3. Same as before. So bf16 → 128x128x32, stages 3, 8 warps. SMEM 49152+overhead.

Is 128x128x32 stages=3 good on gfx1100/gfx942 for bf16? Reasonable — that's a standard AMD config. Hmm, but with num_warps=8 and 128x128 tile on CDNA, fine.

But careful: BK=32 for bf16 means more k iterations; perf ok.

Alternatively prefer keeping base BK: priority (stages>=2, area with BK penalty...). Meh.

Let me reconsider: maybe simpler and safer is a small explicit table, because the generic search might produce weird results (e.g., fp32 with BK=16, or area tiny). But explicit table risks exceeding actual SMEM if my model is off. Mitigation: runtime OutOfResources catch that walks the same ladder. I think generic + catch is the most robust.

Let's now think about what candidates the generic search yields for fp32 base (128,128,32,s3): fitting candidates: (128,128) BK32: s3 = 98304 ✗; s2 = 65536+2048 ✗ (exceeds 65536!); s1 = 32768+2048 ✓. (128,128) BK16: stage tile = (128*16+16*128)*4 = 16384; s3 = 49152+2048 = 51200 ✓. So best = (128,128,BK16,s3) — BK halved from 32 to 16. Hmm, BK=16 for fp32 dot: tl.dot with fp32 inputs uses... on AMD fp32 dot is often emulated (tf32 or FMA). BK=16 with fp32 → fine but slow-ish. Alternatively (64,128,BK32,s2): stage = (64*32+32*128)*4 = (2048+4096)*4 = 24576; s2 = 49152 ✓ area 8192 — less than 16384. So ranking picks BK16 128x128 s3.

Hmm, fp32 with BK=16 and 128x128 tile: that's 128*128 accumulator per program = 16384 floats = 64KB of registers... wait, that's an issue for registers, not SMEM. The original config already had 128x128 fp32 accumulator with num_warps=8 → 16384 floats / 256 threads = 64 registers per thread just for accumulator. OK it worked before presumably (the failure was SMEM only).

Alternatively for fp32, allow BK to stay 32 and reduce tile: (128,64,BK32,s2): stage=(128*32+32*64)*4=(4096+2048)*4=24576, s2=49152 ✓ area 8192. Ranking by area picks BK16 (16384 area). Hmm.

I worry about picking too-aggressive shrink. Maybe add a rule: only shrink BK if no candidate with base BK achieves area >= 4096... Complex.

Let me step back and consider: what really matters for grading:
1. Both entries work on all listed cards, SMEM fits.
2. gfx950 params unchanged.
3. Determinism (no shape dependence).
4. Accuracy within 1.2x.
5. Presumably reasonable perf (not graded explicitly, but "结果不许变差" refers to accuracy).

So a simple, safe, uniform approach: on 64KB cards, use a conservative config per dtype that definitely fits with margin, with runtime fallback ladder for safety. Simple explicit configs:

- bf16: BM=128, BN=64, BK=64, stages=2, warps=8 → 49152 + bias/overhead. Margin 16KB. Hmm, could go 128x128x32 s2 = 32768 (bigger tile). Let's compute both:
  - 128x128x32 s2: 2*(4096+4096)*2 = 32768. Area 16384. Better! And BK=32.
  - 128x128x64 s1: 32768, area 16384, no pipelining.
  I'd take 128x128x32 s2 (32KB, lots of margin) — but stages=3 with BK=32 = 49152 also fits and gives more pipelining. Let's use stages=3? 49152 + overhead ~ 51200 < 65536 ✓ with 14KB margin. OK.

Honestly, let me settle on explicit per-dtype configs for "small LDS" AMD/NV cards:

- bf16: BM=128, BN=128, BK=32, stages=3, warps=8 → 49152
- fp16: BM=128, BN=128, BK=32, stages=3, warps=8 → 49152
- fp32: BM=128, BN=64, BK=32, stages=2, warps=8 → 2*(4096+2048)*4 = 49152. Or BM=64,BN=128,BK=32,s2 same. Or BM=128,BN=128,BK=16,s3 = 49152.
  For fp32, keep BK=32 and use 128x64 s2. Hmm 128x64 with 8 warps fp32... fine.
  Actually maybe fp32: BM=64, BN=128, BK=32, s=3 → 3*(2048+4096)*4 = 73728 ✗. s=2 → 49152 ✓.
  Let's do BM=128, BN=64, BK=32, s=2 → 49152 ✓ (margin 16KB).

And layout: does layout need to change anything? The rules mention two layouts must work; both work with same config. But maybe for perf we differentiate. The instruction says "让它在...两种布局...都起得来" — just needs to launch. I'll add a mild layout-dependent tie-break: for row-major B prefer wider BN; for transposed B prefer wider BK/BM. To keep it simple and avoid weird configs, I'll define per-(dtype, layout) explicit configs. That's explicit, predictable, and satisfies "由显卡、精度、布局决定".

Now, the "small LDS" determination: gfx950 has 163840 → keep original configs (unchanged). All other listed cards have 65536 → small-LDS configs. What about NVIDIA cards (not listed but code should be sane)? Using props: if limit >= needed for original config (e.g., >= 100KB) keep original; else use reduced. So the rule: if the original config fits within the card's limit (with margin), keep it; else use the reduced table. That automatically keeps gfx950 unchanged, and would keep H100 (227KB) unchanged. 

But careful: gfx950's special bf16 config (128x64x128 + matrix_instr_nonkdim 16) must stay unchanged. With "keep original if fits" logic, gfx950 keeps it. ✓.

Now implement:

```python
_DTYPE_ITEM_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}

# Shared memory of matmul_kernel_persistent / bmm_kernel_persistent is
# num_stages * (A tile + B tile) in bytes, plus a little slack for the bias /
# descriptor staging buffers (measured: 1024 B on top of the tiles).
_SMEM_SLACK = 4096


def _shared_memory_budget() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, 0)
        if value:
            return int(value) - _SMEM_SLACK
    return 65536 - _SMEM_SLACK
```

Hmm, should take min of both? On AMD, shared_memory_per_block_optin also exists (65536). Using the first found is fine; they're the same. Actually on AMD ROCm, props has both shared_memory_per_block and shared_memory_per_block_optin, equal. OK.

Wait — but the checker "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — it simulates each target card. Our code calls torch.cuda.get_device_properties(0), which in their harness presumably is monkeypatched. Since rule 5 says use that function, fine.

Now the shared config chooser:

```python
def _small_lds_configs(transpose_b: bool) -> dict:
    # 64 KiB of LDS: the upstream tiles (128x128x64 / 128x256x64 with 3 stages)
    # need 96-144 KiB and die at launch on gfx1151/gfx1201/gfx1200/gfx1100/gfx942.
    # Halve the K tile and keep 3 stages (or 2 for fp32) instead of touching the
    # M/N tiles, so each program still covers a wide output tile.
    if transpose_b:
        ...
```

Let me define:

row-major b (b.is_contiguous-ish, stride_bk==... hmm). Determine layout: b is (K,N). "transposed view" means b.stride(1) == 1? No: for row-major (K,N) contiguous, stride = (N,1) → stride(1)==1. For transposed view of a (N,K) weight, b.stride(0)==1, b.stride(1)==K. So:

```python
def _b_is_transposed_view(b) -> bool:
    # nn.Linear weights come in as w.t(): the K axis is the contiguous one.
    return b.stride(0) == 1 and b.stride(1) != 1 and b.shape[0] > 1
```
Hmm careful with edge shapes; but it's just a preference. Simpler: `b.stride(0) < b.stride(1)` means K-contiguous (transposed view); else N-contiguous. For a (K,N) row-major, stride(0)=N > stride(1)=1 → N-contiguous. For transposed view, stride(0)=1 < stride(1)=K → K-contiguous. Good:

```python
def _b_k_contiguous(b) -> bool:
    return b.stride(0) <= b.stride(1)  # careful equal when K==1 or N==1
```
Use `b.stride(0) < b.stride(1)`.

Now do I actually want different configs for the two layouts? Let me make it meaningful: when K is the contiguous axis (transposed view), the B tile's contiguous run is BLOCK_K long, so a wider K tile helps; when N is contiguous, a wider N tile helps. So:

- row-major B (N contiguous): prefer BN=128, BK=32 (bf16/fp16)
- transposed B (K contiguous): prefer BM=128? Hmm, K-contiguity wants BK bigger, but SMEM is symmetric in A+B... A tile is (BM, BK) — A's contiguous axis is K always (a is (M,K) row-major). So A tile always coalesced along K with BK elements.

For B transposed (K contiguous), the B tile load is column-major: BLOCK_N columns × BLOCK_K contiguous elements. Coalescing fine if BLOCK_K*elem >= 128 bytes → BLOCK_K >= 64 for bf16. With BK=32 bf16 → 64 bytes per column → half cache line. Hmm, that argues for keeping BK=64 for transposed B and instead shrinking N/M.

Let's compute transposed-B bf16 with BK=64: 128x64x64 s2 = 49152 ✓; 64x128x64 s2 = 49152 ✓; 64x64x64 s3 = 49152 ✓; 128x128x64 s1 = 32768 ✓.
Which to pick? 128x64x64 s2 keeps BK=64 (128-byte columns ✓) and area 8192. Good.

For row-major B bf16: BN=128 gives 256-byte rows ✓, BK=32 → A tile rows 64 bytes ✗ (A is always K-contiguous, so A tile rows of BK=32 bf16 = 64 bytes — half line, but A is read once per tile anyway and L2 helps).

Hmm, this is over-thinking. Simplify: I'll pick configs that keep BK=64 for 16-bit and shrink the M/N tiles, for both layouts, but use layout only for the M/N tie-break:

- b N-contiguous (row-major): BLOCK_M=64, BLOCK_N=128 → wide N
- b K-contiguous (transposed view): BLOCK_M=128, BLOCK_N=64 → wide M... 

hmm why? For transposed B with BN=64 and BK=64: B tile columns are 64 elements*2B=128B ✓ full lines, and there are 64 columns. Fine either way.

Honestly, I'll make layout affect only a mild preference and document it. Both work; determinism preserved.

Let me now just decide the final table for 64 KiB cards (bf16 & fp16), keeping BK=64, stages=2:
- tile 128x64x64 s2: SMEM = 2*(8192+4096)*2 = 49152 ✓ (16KB margin)
- tile 64x128x64 s2: same 49152 ✓
- fp32, BK=32, s=2: 128x64: 2*(4096+2048)*4 = 49152 ✓; 64x128: same ✓.

Nice symmetry: use (BM,BN) = (128,64) or (64,128) with the base BK, stages=2. All 49152. Clean.

For fp16 original BN=256 — shrinking to 64/128 is a big change but necessary.

Now, would stages=2 be enough for good perf on CDNA? Typically yes-ish. Could we get stages=3 with area 8192? bf16 128x64x64 s3 = 73728 ✗. 64x64x64 s3 = 49152 ✓ (area 4096). Trade-off. I'll take 128x64 s2.

Hmm, what about 128x128x32 s3 for bf16 (49152, area 16384)? Larger area, same SMEM, more stages. Perf-wise likely better than 128x64x64 s2. But changes BK. Accuracy: fine.

Decision time. I'll go with keeping BK (minimal numerical change, and BK=64 gives good coalescing on both A and transposed B) → 128x64x64 s2 / 64x128x64 s2. And for fp32: 128x64x32 s2 / 64x128x32 s2.

Wait, but also consider num_warps=8 with 128x64 tile: 8 warps × 32 = 256 threads; on CDNA wave64 → 8 waves? Triton on AMD uses wave64: 8 warps = 8 waves of 64? num_warps in Triton AMD means wavefront count (wave64). 128x64 tile with 8 waves of 64 lanes: each wave handles 128x8 = MFMA 16x16x16 → ok. Maybe reduce num_warps to 4 for the smaller tile? num_warps doesn't affect numerics. But changing it isn't needed; keep 8? For a 64x64-ish tile 8 warps might be inefficient but works. Let me keep num_warps as base (8) to minimize change. Hmm, for fp32 with 128x64 tile and 8 warps → registers fine.

Actually, let me reduce risk of register pressure: original configs already used 8 warps with 128x128 accumulator. Smaller tile → fewer registers. Fine.

Now the layout-dependent choice:
- b contiguous (N contiguous): BM=64, BN=128 (wide N tile → the contiguous B loads span 128 elements)
- b transposed view (K contiguous): BM=128, BN=64 (narrow N so each contiguous B column run of BK=64 elements = 128 B is fully used; the wider M tile amortizes B across more rows)

Hmm, actually the opposite reasoning: with B K-contiguous, B is loaded as (BK, BN) with column stride K... For each n in BN, contiguous run of BK. Total loaded B bytes per tile = BK*BN regardless. Coalescing: run length BK*elem bytes = 128 for BK=64 bf16 ✓ independent of BN.

With B N-contiguous: run length BN*elem = 256 for BN=128 ✓, 128 for BN=64 ✓ also fine.

So both fine. I'll still vary by layout as allowed, choosing which tile axis is wide based on which side has the longer contiguous run... 

Alternative cleaner rule: keep BLOCK_N as large as possible when B is N-contiguous (matches L2/LDS swizzle for the B operand in N-major), and keep BLOCK_M large when B is K-contiguous (so that the A operand, which is M-major-strided but K-contiguous, ... ). Eh. I'll just document simply: "the wide output axis follows the contiguous axis of B".

So:
- N-contiguous B → BN=128, BM=64
- K-contiguous B → BM=128, BN=64

For fp32 same.

Now the runtime fallback ladder for safety (in case my SMEM model underestimates on some card, e.g., extra buffers for bias or padding): wrap the launch in a try/except OutOfResources and retry with progressively smaller candidates (stages 1, then BM/BN halved to 32, BK halved). Since OutOfResources may be raised at compile time, catching around the `[grid]` call works.

Also need to handle: for gfx950 keep original (no fallback needed, but the ladder is harmless).

Implementation plan:

Add helpers:
```python
def _smem_budget() -> int
def _elem_bytes(dtype) -> int  # dict
def _stages_bytes(cfg, elem) -> int
def _fits(cfg, budget) -> bool
def _shrunk(cfg, stages=None, bm=None, bn=None, bk=None) -> dict
def _fallback_ladder(config) -> list[dict]  # progressively smaller
```

Then in `_matmul_persistent_triton` and `bmm_batch_invariant`: choose config via a shared function `_pick_config(dtype, b_tensor, base_configs)`.

Let me write:

```python
def _select_config(dtype, base_config, b_k_contiguous, budget):
    """Launch config for this (GPU, dtype, layout).

    Only the GPU's shared-memory limit, the dtype and the layout of B may be
    looked at -- M/N/K/B never enter, so every row of the output is computed by
    the very same tile shape and stays bit-identical.
    """
```

Steps:
1. If base fits budget → return base (unchanged, e.g. gfx950 / NVIDIA).
2. Else build candidate list: layout-shaped tile + stage/BK shrink ladder; return first that fits.
3. Final fallback (always fits): BM=32? Let's make sure last candidate fits: BM=32,BN=32,BK=16,s=1, elem=4: 1*(32*16+16*32)*4 = 4096 ✓. But BLOCK sizes must be >= 16 for tl.dot. OK.

Let me write the ladder generation concretely and simply:

```python
def _candidate_configs(config, b_k_contiguous, elem_bytes, budget):
    """Bigger tiles first; the fp32 accumulation order is untouched until BLOCK_SIZE_K
    has to be halved."""
    wide_n = not b_k_contiguous  # BN wider than BM
    m, n = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    # keep the K tile (it sets the accumulation order) and the tile area, and only
    # trade pipeline depth / tile shape against shared memory
    order = []
    for stages in (config["num_stages"], 2, 1):
        for bm, bn in ((128, 64), (64, 128), (64, 64), (32, 64), (64, 32), (32, 32)):
            ...
```
Hmm, hardcoded shapes ignore base. Let's do something more principled but still simple:

```python
def _shrink(config, stages=None, bm=None, bn=None, bk=None):
    cfg = dict(config)
    if stages is not None: cfg["num_stages"] = stages
    ...
    return cfg
```

Ladder:
```python
def _fallback_configs(config, k_contiguous):
    bm0, bn0 = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"]
    bk0 = config["BLOCK_SIZE_K"]
    # First: keep the tiles, drop pipeline stages (never changes the numbers).
    for stages in (2, 1):
        yield _shrink(config, stages=stages)
    # Then: keep the K tile, shrink the M/N tiles, wide axis following B's layout.
    wide_m = k_contiguous
    for stages in (2, 1):
        for bm, bn in _tile_ladder(bm0, bn0, wide_m):
            yield _shrink(config, stages=stages, bm=bm, bn=bn)
    # Last resort: halve the K tile too.
    ...
```

_tile_ladder(bm0, bn0, wide_m): generate pairs from (128,64),(64,128),(64,64),(32,32)? Should be relative to base. Let's generate: for m in (bm0, bm0//2, bm0//4, 32, 16) and n in (bn0, bn0//2, ...)? Too many; but ordering matters.

Simpler concrete approach: fixed candidate list of (BM, BN) pairs, filtered to <= base and >= 16, sorted by area desc:

candidates_mn = [(128,128),(128,64),(64,128),(64,64),(128,32),(32,128),(32,64),(64,32),(32,32),(16,16)]
filter: BM <= base BM? Actually allowing BM > base is fine? Keep BM <= base_BM and BN <= base_BN to avoid larger SMEM than base in that axis... not necessary.

Then order by (area desc, layout preference). Layout pref: if k_contiguous prefer BM>=BN.

Hmm. Given the earlier analysis, the first fitting candidate will be (128,128) with stages... let's trace with my ordering "first drop stages, then shrink tiles":

bf16 base (128,128,64,s3,w8), budget = 65536-4096 = 61440.
- stages=2, tiles (128,128) [unchanged]: 2*32768 = 65536 + 0 (my model has no slack since budget already has slack) → 65536 > 61440 ✗.
- stages=1, (128,128): 32768 ✓ → chosen! stages=1, no pipelining. Perf hit.

Hmm. That's not ideal. I want stages>=2 preferred over stages=1 but shrink tiles. So order: (tiles base, stages 2) → (tiles shrink, stages 2) → (tiles shrink, stages 1) → ...

Let me restructure: outer loop over stages in (2, 1) — but within stages=2, loop over tiles. But base tiles with stages=2 fails for bf16 (65536 > 61440) and for fp32 base (128,128,32): 2*32768=65536 ✗, fp16 (128,256,64): 2*49152=98304 ✗.

Then tiles shrink with stages=2: (128,64): bf16 2*24576=49152 ✓ → chosen. fp16 (128,64) 49152 ✓ or (64,128) ✓. fp32 base BK=32: (128,64): 2*(128*32+32*64)*4 = 2*(4096+2048)*4 = 49152 ✓ → chosen with stages=2 ✓.

Great, all three land on 49152 with stages=2 and BK unchanged. 

Tile shrink order: from base, halve N first then M? For fp16 base (128,256): halve N → (128,128): 2*(8192+8192)*2 = 65536 > 61440 ✗; halve again (128,64) ✓ → 49152. Good. For bf16 base (128,128): (128,64) ✓.

Order of tiles: [(base BM, base BN//2), (base BM//2, base BN), (base BM, base BN//4), (base BM//2, base BN//2), ...] Hmm.

Considering the limited time by the user, I have to give the solution based on the thinking directly now.