Let me carefully analyze this problem.

We have a Triton persistent matmul kernel and bmm kernel. On AMD GPUs with 64 KiB shared memory limit, the current configs exceed shared memory. We need to modify launch configs so that on all target GPUs (gfx1151, gfx1201, gfx1200, gfx1100, gfx942 with 64KiB; gfx950 with 160KiB), three dtypes (bf16, fp16, fp32), two layouts (b contiguous; b transposed view as nn.Linear weights) it launches without OOR. Both entry points: matmul_persistent and bmm_batch_invariant.

Constraints:
- Only modify top-level definitions: `_matmul_persistent_configs`, `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. May add small helper functions, but no new kernels. Don't touch anything else, kernel bodies untouched.
- Entry params unchanged.
- No PyTorch ops replacing the kernel.
- Results must not be worse: vs float64 reference, error at most 1.2x original. Batch-invariant: same row result identical regardless of batch position — so launch params can only depend on GPU, dtype, layout; not on M, N, K, B. Note: grid can depend on M,N,K,B? Grid is part of launch... Hmm, grid depends on shapes but grid doesn't affect numerics since it's persistent kernel with deterministic tile ordering. Actually the requirement "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — launch parameters (block sizes, stages, warps) can only depend on GPU/dtype/layout, not M/N/K/B. But NUM_SMS grid... the grid itself uses M,N but that's existing. The batch invariance is preserved since each tile computes same result regardless. The constraint is about config choice — can't adapt block sizes per shape, only per device/dtype/layout.

- Device props via torch.cuda.get_device_properties(0): AMD has gcnArchName and shared_memory_per_block (limit); NVIDIA has shared_memory_per_block_optin; both have name, multi_processor_count. torch.version.hip is None on NVIDIA. OOR exception: triton.runtime.errors.OutOfResources can catch.

- gfx950 has 163840 bytes; it worked before; launch params must not change for it ("修之前就好用，启动参数一个都不许变" — before the fix it worked, no launch params may change). Hmm, "修之前就好用，启动参数一个都不许变" — I think this means: for gfx950, it worked before, and don't change launch params (for gfx950). So we should keep the existing behavior on gfx950, and only adjust for the 64KiB cards. Actually wait — maybe it means "before fixing it worked [on gfx950], [and] launch parameters must not change [on gfx950]". So keep gfx950 configs as-is.

Let me compute shared memory usage of the kernels.

matmul_kernel_persistent: shared memory usage for tl.dot pipelining. The kernel loads a tile (BLOCK_SIZE_M x BLOCK_SIZE_K) of A and (BLOCK_SIZE_K x BLOCK_SIZE_N) of B, num_stages buffers. Shared memory ≈ num_stages * (BM*BK + BK*BN) * dtype_size, plus maybe bias etc. Actually with num_stages=3, Triton pipelines loads with 3 buffers: each stage needs A tile and B tile. So SMEM = num_stages * (BM*BK + BK*BN) * elem_size.

bf16: 128x64 + 64x128 = 8192+8192=16384 elems * 2 bytes = 32768 bytes/stage * 3 = 98304. The error says Required: 99328 — close; maybe extra for something (bias? or padding). 99328 - 98304 = 1024. Hmm, maybe 1KB extra. Anyway ~99KB > 64KB.

fp16: 128x64 + 64x256 = 8192 + 16384 = 24576 elems * 2 = 49152 * 3 = 147456. Way over.

fp32: 128x32 + 32x128 = 4096+4096=8192 * 4 = 32768 * 3 = 98304. Over 64KiB.

So all three exceed 64KiB on all these AMD cards. Need configs that fit in 65536 bytes.

Also consider layout: b contiguous vs b transposed view (nn.Linear weight, i.e., b is (K, N) but stored transposed — stride_bk=1? Actually nn.Linear weight is (N, K) and x @ W.T so b = W.t() shape (K,N) with strides (1, K)). Layout affects... shared memory? Not directly, but affects performance and maybe Triton's swizzling. Shared memory requirement is same regardless of strides. But the task says configs may depend on layout. Hmm, why would layout matter for shared memory? It doesn't really. But maybe we need different block sizes for performance. The constraint is just that it must launch; we can pick same config for both layouts, or layout-specific. But wait — the determinism requirement: same row result must be bit-identical regardless of how many rows batched. With transposed b, tl.dot(a, b) where b loaded with different strides — the accumulation order within dot is fixed by block sizes; dot itself: accumulator = tl.dot(a, b, accumulator) — the order of K accumulation is sequential over k_tiles, deterministic given BLOCK_SIZE_K. The layout doesn't change numerics? Actually tl.dot with transposed B: loads b tile (BK, BN) from memory with stride_bk=1, stride_bn=K. The dot product computes same values, and hardware mma instruction accumulates in fixed order. Bit-identical results between contiguous and transposed layouts aren't required — only row-wise determinism across batch positions.

So why would we need layout-dependent configs? The task says "启动参数只能由显卡、精度、布局决定" — launch parameters may depend on GPU, dtype, layout. It's a permission, not requirement to differ. But maybe they expect that for transposed layout we need smaller blocks due to shared memory? No — SMEM same.

Hmm wait, maybe there's something: with b transposed, Triton might not be able to use certain optimizations, but SMEM usage is same. Let me not overthink: we can use same configs for both layouts, or we could choose to reduce BLOCK sizes further for safety.

Actually, wait. Let me reconsider: maybe on AMD, the b transposed view could cause issues with... no, it's about launching. Let's focus: make configs fit 64KiB.

Shared memory estimate: stages * (BM*BK + BK*BN) * elem_size ≤ 65536. Keep margin for extra ~1KB seen (99328 vs 98304). The extra 1024 bytes might be from the bias or from tl.store staging? Or alignment padding. Let's keep margin.

Also need to consider the fp32 case: elem 4 bytes.

Option: BLOCK_SIZE_K smaller, num_stages smaller.

Let's design configs for 64KiB cards:

bf16 (2 bytes): budget per stage 32768/... let's target num_stages* (BM*BK+BK*BN)*2 ≤ ~64512 (leaving a little headroom).

E.g., BM=128, BN=128, BK=32, stages=3: (128*32 + 32*128) = 8192 elems *2 = 16384 *3 = 49152. Fits.

Or BM=128, BN=64, BK=64, stages=3: (8192 + 4096) = 12288 *2 = 24576*3 = 73728 > 65536. Too big. stages=2: 49152 fits.

fp16: original 128x256x64 stages3 → huge. Choose BM=128, BN=128, BK=32, stages=3: 49152 fits. Or BM=64, BN=128?

fp32: BM=128, BN=128, BK=32, stages=2: (4096+4096)*4=32768*2=65536 exactly 65536 — might be exactly at limit but plus extra 1KB would OOR. Use stages=2 with BK=16? (128*16+16*128)=4096 elems*4=16384*2=32768. Or BM=128, BN=64, BK=32, stages=3: (4096+2048)=6144*4=24576*3=73728 no. BM=64,BN=128,BK=32,stages=3: (2048+4096)=6144*4=24576*3=73728 no. BM=128,BN=128,BK=32,stages=2 = 65536 exact — risky. Use BK=16 stages=3: 4096*4=16384*3=49152 fits. Hmm BK=16 for fp32 dot — tl.dot supports K=16? For fp32 tl.dot requires dimensions >= 16 generally. BK=16 is allowed (min 16).

Alternatively reduce num_stages to 2 and keep BK=32: 65536 exactly — the error showed Required 99328 for a config whose raw estimate is 98304, so there is ~1024 overhead. So exact 65536 would become 66560 → OOR. So need margin.

Let's be conservative: target ≤ 57344 or so (4/5 of 64KiB?). Actually we know overhead ~1KB. Let's target ≤ 60KB.

But also note: these are estimates; actual Triton AMD shared memory allocation may differ (e.g., buffer swizzling padding, separate buffers for A and B with alignment). To be safe, we should also catch OutOfResources and retry with smaller configs. Rule 5 says we can catch OutOfResources. That's a robust approach: try config; on OOR, fall back to progressively smaller config. But "启动参数只能由显卡、精度、布局决定" — retry doesn't depend on M,N,K,B, it's a fallback chain; the config chosen still only depends on device/dtype/layout (plus whether launch failed, which is deterministic given device). That's fine — deterministic across shapes? Hmm, if OOR depends only on config (not shapes), the fallback chain yields same config for all shapes. So determinism preserved.

Actually wait — could shared memory requirement depend on shapes? The kernel's SMEM usage depends on block sizes, dtypes, stages — not on M/N/K (they're runtime args). A_LARGE/B_LARGE/C_LARGE are int64 index flags — don't change SMEM. HAS_BIAS might add a tiny bit but bias is 1D loaded... Actually bias load is not staged. So SMEM independent of shapes. Good.

Strategy: compute a config per (device, dtype, layout) that fits in the device's shared memory limit, using a helper that picks from candidate configs, verifying estimated SMEM ≤ limit with margin; and additionally wrap launch in try/except OutOfResources to fall back to a conservative config (or to a guaranteed-fits tiny config). Since we can't test, we should make the estimate robust and also the fallback.

But careful: gfx950 (163840) must keep original params unchanged. So for gfx950, use exactly the original configs. For others, use new configs.

Now which devices: gfx1151, gfx1201, gfx1200, gfx1100, gfx942 → 65536. gfx950 → 163840. The helper can read shared_memory_per_block from device properties. AMD: gcnArchName present. We can detect "gfx95" via is_gfx95_supported() already defined (checks "gfx95" in gcnArchName). But gfx950 has 160KB+; what if a hypothetical gfx95 with 64KB? Not among targets. Rule: gfx950 params unchanged. Use shared_memory_per_block to decide: if limit >= 163840 use original configs (or if is_gfx95 and limit big). Actually simpler: keep original behavior when limit >= required original SMEM, else new configs. But "启动参数一个都不许变" for gfx950: original bf16 on gfx950 is overridden by the gfx95 branch (128x64x128 stages3 + matrix_instr_nonkdim=16). That config SMEM: (128*128 + 128*64) = 16384+8192 = 24576 *2 = 49152 *3 = 147456 ≤ 163840 OK. fp16 original: 147456 ≤ 163840 OK. fp32: 98304 OK. So on gfx950 original configs fit.

Design:

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return getattr(props, "shared_memory_per_block_optin", 65536)
    return getattr(props, "shared_memory_per_block", 65536)
```

Wait — on NVIDIA, dynamic shared memory per block opt-in is typically 227KB on Hopper etc. But Triton static allocation... whatever, we just need a number. Actually the task says these AMD cards; NVIDIA mention is for how to query. We should handle both.

Hmm, but careful: `shared_memory_per_block` on AMD — is that the max shared memory per block (workgroup)? The task says yes ("就是上限"). Good.

Now candidate configs. Let me define a function that estimates SMEM for the persistent kernels:

smem(config, elem_size) = num_stages * (BM*BK + BK*BN) * elem_size

Plus we observed overhead ~1024. To be safe use margin: estimated + 4096 ≤ limit? Or factor. Let's think about what actually determines Triton's AMD shared memory: for each pipelined load buffer, size = tile elems * elem_size, possibly padded for swizzle alignment. The 1024 extra observed might be the bias load staging or reduction scratch. Let's just add a fixed 2048-4096 headroom.

Alternatively, be very safe and pick configs comfortably under, then catch OOR and retry smaller.

Let me now choose configs per dtype for 64KiB:

bf16: BM=128, BN=128, BK=32, stages=3, warps=8 → 3*(4096+4096)*2 = 49152. Plus overhead ~1KB → ~50KB. Fits 64KB. Good perf-ish.

fp16: BM=128, BN=128, BK=32, stages=3, warps=8 → same 49152. (Original had BN=256; we shrink.) Or BM=64,BN=256,BK=32,stages=3: (2048+8192)=10240*2=20480*3=61440 + overhead → ~62.5KB, cutting close. Better BN=128.

Actually wait — could also reduce stages to keep bigger tiles: fp16 BM=128 BN=256 BK=32 stages=2: (4096+8192)=12288*2=24576*2=49152 fits! num_stages=2. Hmm performance tradeoff. But correctness of determinism unaffected. Let's consider: 2 stages may hurt perf but fine.

Alternatively fp16 BM=128, BN=128, BK=64, stages=2: (8192+8192)*2=32768*2=65536 exact → risky with overhead. No.

BM=128 BN=128 BK=32 stages=3 = 49152 safe. Or BM=64 BN=128 BK=64 stages=3: (4096+8192)=12288*2=24576*3=73728 no. stages=2: 49152 fits. Hmm.

Let's standardize: for 64KB cards:
- bf16: 128,128,32, stages 3, warps 8, GROUP 8.
- fp16: 128,128,32, stages 3, warps 8.
- fp32: 128,128,16, stages 3, warps 8? (128*16+16*128)=4096*4=16384*3=49152. Fits. BK=16 fp32 dot: tl.dot minimum K is 16? For fp32, tl.dot may require input precision tf32... Triton allows K=16. Alternatively BK=32 stages=2: 65536 exact, risky. BK=32, stages=2 with BM=64,BN=128: (2048+4096)*4=24576*2=49152 fits. Or BM=128,BN=64,BK=32,stages=2: same 49152. Hmm.

Wait, but also should we worry about whether smaller BLOCK_SIZE_M hurts? No, correctness same.

Alternatively fp32: BM=64, BN=64, BK=64, stages=3: (4096+4096)*4=32768*3=98304 no. stages=2: 65536 exact risky. BM=64 BN=128 BK=32 stages=3: (2048+4096)=6144*4=24576*3=73728 no. Hmm fp32 is 4 bytes so tight. BM=64 BN=64 BK=32 stages=3: (2048+2048)*4=16384*3=49152 fits. Or BM=128 BN=128 BK=16 stages=3: 49152 fits.

Which is better for fp32 perf? fp32 dot typically uses FMA or tf32. tl.dot with fp32 inputs defaults to tf32 on... AMD? Doesn't matter for correctness here (original used fp32 dot too). BK=32 with BM=BN=64 might be better than BK=16. Let's pick BM=64, BN=64, BK=32, stages=3 → 49152? Wait: 64*32=2048, 32*64=2048, sum 4096, *4 = 16384, *3 = 49152. Yes.

Hmm, but wait — num_warps for 64x64 tile: 8 warps is a lot; 4 warps typical. Keep 8? It launches fine either way. Perf not critical for the task ("结果不许变差" — error must not be worse; perf irrelevant? Actually only correctness/launch required). Let's not over-optimize; keep num_warps=8 for consistency, or adjust: for BM=64,BN=64 use 4 warps. Either fine.

Now layout dependence. Why would layout matter? Let me think again... For nn.Linear weight transposed view: b has strides (1, K) — i.e., stride_bk=1, stride_bn=K. Loading b tile (BK, BN): offs_k[:,None]*1 + offs_bn[None,:]*K. The loads are strided along N. Shared memory same. However! There's a subtlety: Triton's software pipelining on AMD with certain stride patterns might allocate additional buffers? Unlikely.

Actually maybe the reason for layout in the config decision: the `matrix_instr_nonkdim` for gfx950 bf16 config... no.

Or maybe they anticipate that for transposed B, tl.dot might need B loaded as (BN, BK) then transposed... no, kernel loads b as (BK, BN) directly with strides.

Hmm, wait — maybe the layout matters because of how Triton chooses "global scratch" / swizzling for performance, but SMEM identical. I think layout dependence is a red herring / permission. But the problem explicitly mentions two layouts and says launch params may depend on layout. Perhaps they expect that for the transposed layout we might want different block sizes (e.g., BN smaller for coalescing). But it's optional. Simplest: same config both layouts, determined by GPU and dtype. That satisfies constraints.

But hold on — maybe there IS a shared memory difference: when B is a transposed view, Triton may not be able to prove contiguity and might pad... no, SMEM determined by tile sizes only.

OK here's another thought: perhaps the intended solution is to compute whether the config fits using device's shared memory limit, with fallback chain on OutOfResources. The mention of layout is to allow per-layout tuning, e.g., for transposed b use BLOCK_SIZE_N=64. But we don't need it. However, to be safe regarding "三种精度、两种布局都起得来", same config for both layouts works if it fits.

Wait, actually, let me reconsider — is there any chance that with b transposed, the kernel's shared memory usage differs because Triton chooses to load B via `tl.trans` or because dot operand layout requirements force extra buffering? On AMD CDNA, mfma operands come from VGPRs, shared memory used for global-to-... Actually on CDNA (gfx9xx/gfx11xx/gfx12xx), Triton uses shared memory for pipelining global loads into "buffer_load" then to VGPRs? The dot operands on CDNA come from registers; shared memory is used for the async copy staging (global → LDS → VGPR). The LDS size = stages * tile size, independent of strides. Swizzling may pad rows to avoid bank conflicts: for a (BK, BN) tile with element size 2, swizzle padding could add up to... The observed +1024 over estimate suggests some padding. Padding depends on strides/alignment? Possibly. To be safe, margin + retry fallback.

Let me design the robust approach:

1. Helper `_device_shared_memory_limit()` reading device props.
2. Helper `_fits(smem_est, limit)`.
3. `_matmul_persistent_configs()` returns base dict per dtype — keep signature (no args) since it's a top-level def we can modify... wait, rule 1 says we can modify `_matmul_persistent_configs`. Its signature — it's called as `_matmul_persistent_configs()` in `_matmulersistent_triton`. We can change signature since we also modify that function. But is `_matmul_persistent_configs` used elsewhere (SGLang)? In this file only. We can change it to accept params or return device-aware configs. Let's make it return configs for current device, keeping same name. Or add a new helper `_matmul_configs_for(dtype, limit)`. The rule allows adding small functions.

Let me restructure:

```python
def _smem_budget() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin", 65536)
    else:
        limit = getattr(props, "shared_memory_per_block", 65536)
    return limit
```

Then candidate config lists per dtype ordered from largest to smallest, and pick first that fits with margin. Plus gfx95 keeps original.

Actually the requirement "gfx950 修之前就好用，启动参数一个都不许变" — keep original configs on gfx950. Original `_matmul_persistent_configs` has the gfx95 override. We can keep that logic: if `_is_gfx95` (or limit >= 163840?), keep originals. But what about gfx942 (64KB)? Original configs don't fit → need new. gfx950: keep.

Detection: use `torch.version.hip is not None and "gfx95" in gcnArchName` — already `_is_gfx95`. But should we key off `_is_gfx95` or off memory limit? The rule says gfx950 params must not change. If we key off memory limit ≥ some threshold... Original bf16 config needs ~99KB; if limit ≥ ~100KB original fits. gfx950 limit 163840. Simplest: if `_is_gfx95` and limit >= 163840 keep original; else use fitted configs. But honestly using limit-based fitting with the original configs as the first candidate would automatically preserve gfx950 (they fit) and pick smaller for 64KB cards. Let's do that: candidates include original config first; pick largest fitting. For gfx950, original bf16 (with matrix_instr_nonkdim=16) fits → chosen → unchanged. For 64KB cards, original doesn't fit → smaller chosen. This elegantly satisfies "gfx950 unchanged" without special-casing.

But wait: `_is_gfx95` bf16 config has `matrix_instr_nonkdim` extra key — passing it as kwarg to kernel: kernel doesn't declare it as constexpr... In Triton, extra kwargs like matrix_instr_nonkdim are compile options (num_stages, num_warps, etc. are options; matrix_instr_nonkdim is a metadata option?). Actually in Triton, `matrix_instr_nonkdim` is a compile option passed via kwargs (like num_warps). Triton's JIT accepts known options (num_warps, num_stages, num_ctas, ..., matrix_instr_nonkdim is an AMD option?). Hmm, in some versions there's `matrix_instr_nonkdim` as a compilation option for CDNA. It's in the upstream SGLang code, so presumably works on gfx950. We keep it for gfx950 only.

Now the fitting function:

```python
def _est_shared_memory(cfg, elem_size):
    return cfg["num_stages"] * (
        cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
        + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
    ) * elem_size
```

Add margin: say require est + 8192 ≤ limit? Observed overhead 1024. Let's use est * 1.1 + 1024? Simpler: `est + 4096 <= limit`. Hmm, but swizzle padding could be larger. With retry fallback on OOR, margin can be modest.

Actually, let's think about the retry fallback more concretely. We catch `triton.runtime.errors.OutOfResources` around the launch, and retry with a "safe" config guaranteed to fit even 64KB... but even a "safe" config could OOR if our estimate is wrong. Ultimate fallback: BM=16? BN=16? BK=16, stages=1? With stages=1, SMEM = (BM*BK+BK*BN)*elem. E.g., 16,16,16 bf16: (256+256)*2=1024 bytes. Tiny. But does num_stages=1 work with tl.range flatten? Should. But tiny blocks might still launch. Actually even simpler ultimate fallback: reduce stages to 1 and blocks to 32? Hmm.

Wait, but there's a subtlety: does OOR get raised at launch (synchronously) so we can catch and retry? The traceback shows OutOfResources raised from compiler.py during `matmul_kernel_persistent[grid](...)` — yes, at first launch (compile time). So try/except around launch works; retry triggers recompile with new config. Good.

However — caution: catching OutOfResources and retrying changes nothing about determinism (config choice independent of shape). Good.

But actually, is estimate-based selection enough, making retry unnecessary? We can't test on target cards, so belt-and-suspenders: pick config with conservative margin, plus retry chain. The retry chain could be: try selected config; on OOR, try progressively smaller predefined fallbacks; final fallback a config that fits any limit ≥ some tiny amount. Since all targets are 64KB (except gfx950), and our selected configs estimate ≤ 49152+overhead, they should fit. But if Triton's actual allocation is much bigger (e.g., it allocates separate buffers per operand plus alignment, or flatten pipelining uses more), fallback saves us.

Let me now also double check the bmm kernel: same SMEM structure (no bias). Same configs apply. bmm has HAS no bias. Fine.

Now, what about `num_warps` and tile sizes interplay: tl.dot needs BM,BN ≥ 16. BK ≥ 16. Our configs fine.

Also for fp32 tl.dot: inputs fp32 — Triton on AMD may require... it compiled before with BK=32, so BK=16 should also compile (fp32 dot min K 16? Actually `tl.dot` requires all dims ≥ 16). BK=16 OK.

Let me also consider: maybe better to reduce num_stages rather than blocks, to preserve accuracy? Accuracy: accumulation order over K is sequential in k_tiles regardless; BLOCK_SIZE_K changes grouping: dot computes partial sums per k-tile in fp32 accumulator... Actually `accumulator = tl.dot(a, b, accumulator)` — the tl.dot internally computes sum over BK in some fixed order (hardware mfma tree) then adds to accumulator. Different BK → different summation tree → different rounding. But error vs float64 reference: requirement is error ≤ 1.2x original. Changing BK from 64 to 32 for bf16: more sequential fp32 accumulation steps, typically *better* accuracy. fp32 BK 32→16: also fine. fp16 BN 256→128: no effect on K reduction. num_stages doesn't affect math. So accuracy should be same or better. 

Batch invariance: same row identical regardless of batch size/position — tile decomposition depends on BLOCK sizes only (not B for matmul; for bmm, tile order batch-major, each tile same computation). Config same for all shapes → deterministic. Good.

Now layout: do we need different config for transposed b? Let me think about whether SMEM could actually differ... In Triton, for the B operand load, if the layout of the tile in shared memory requires swizzling, the allocation might be padded based on the tile shape, not strides. I believe same. However, one more consideration: Triton might choose a different "dot operand layout" path... The kernel code is fixed; only strides are runtime values. SMEM allocation is compile-time based on shapes/dtypes. So identical. Layout doesn't affect SMEM. So we can ignore layout, or use it to slightly tune. I'll ignore layout for SMEM but... the problem says "启动参数只能由显卡、精度、布局决定" — permission. Using only GPU+dtype is a subset. Fine.

Hmm wait, but maybe there's a hidden trap: with b as a transposed view (nn.Linear weight), `b.stride(0)=1, b.stride(1)=K`. The kernel loads b tile with offs_k[:,None]*stride_bk + offs_bn[None,:]*stride_bn. Fine, works. No SMEM change. OK.

Now let me also think: do we need to worry about `grid` for bmm using config["BLOCK_SIZE_M"]? It reads config — we restructure bmm to use the same config selection helper. The grid computation uses M,N — that's allowed (grid doesn't affect numerics; it's existing behavior). The rule says launch params can't depend on M,N,K,B — grid does depend on them, but that's pre-existing and grid isn't a "启动参数" in the numerics sense... Actually grid is a launch parameter. Hmm. But the original code already computes grid from M,N. The rule must mean config params (block sizes etc.) that affect numerics. Grid size doesn't change per-row results (each tile's result independent; persistent loop covers all tiles deterministically). We keep grid as-is. Fine.

Also NUM_SMS as constexpr — device property, fine.

Now, A_LARGE/B_LARGE/C_LARGE don't affect SMEM.

Let me now write the code.

Plan:

Add helpers:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return int(getattr(props, "shared_memory_per_block_optin", 65536))
    return int(getattr(props, "shared_memory_per_block", 65536))


def _smem_estimate(config: dict, elem_size: int) -> int:
    # Two operand tiles are double/triple-buffered by the software pipeline.
    return config["num_stages"] * (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * elem_size


def _pick_config(candidates: list[dict], limit: int, elem_size: int) -> dict:
    for cfg in candidates:
        if _smem_estimate(cfg, elem_size) + 8192 <= limit:
            return dict(cfg)
    return dict(candidates[-1])
```

Wait, margin: observed overhead 1024 bytes (99328 vs 98304). 8192 margin is generous. But if margin too generous we might pick smaller than needed on gfx950? gfx950 limit 163840; original bf16 gfx95 config est 147456 + 8192 = 155648 ≤ 163840 ✓. Original fp16 est 147456 ✓. fp32 est 98304 ✓. bf16 default (if not gfx95... it is gfx95 so overridden). Good, gfx950 unchanged.

64KB cards: original bf16 est 98304+8192 > 65536 → falls to smaller candidates.

Candidate lists per dtype (largest first):

bf16 candidates:
1. original: 128,128,64,stages3 (est 98304) — fits gfx950.
2. 128,128,32,stages3: est 49152; +8192=57344 ≤ 65536 ✓ → chosen for 64KB.

fp16:
1. original 128,256,64,stages3: 147456 — gfx950 only.
2. 128,128,32,stages3: 49152 ✓ for 64KB.
Maybe intermediate 128,128,64,stages2: (8192+8192)*2*2=65536... est 65536+8192 > limit. skip. 128,128,32,stages3 is fine.

fp32:
1. original 128,128,32,stages3: 98304 — gfx950.
2. For 64KB: 64,64,32,stages3: (2048+2048)*4*3=49152 ✓. Or 128,128,16,stages3: 49152 ✓. Which better? For fp32 dot on AMD, BK=32 with 64x64 tiles vs BK=16 with 128x128. Hmm. tl.dot fp32 — on CDNA, fp32 dot uses... it may be lowered to FMA loop or mfma with tf32? Actually Triton allows `input_precision="tf32"` etc. Default for fp32 inputs is tf32 on NVIDIA; on AMD, fp32 dot... The original code used fp32 with BK=32 and it presumably produced correct results (error measured vs fp64). Changing to BK=16 changes summation order slightly but error likely similar or better. Both fine.

Let me pick for fp32: BM=64, BN=64, BK=32, stages=3, warps=4? num_warps for 64x64: 4 warps typical (each warp 16x32?). Actually with mfma, 64x64 tile with 4 warps works. But to be safe with warp-level tile constraints, 8 warps on 64x64 = each warp gets 8x32? mfma requires per-warp m ≥ 16? For 64x64 with 8 warps: warps arranged 4x2 → warp tile 16x32 OK. Or 2x4 → 32x16 OK. Fine either way. I'll use num_warps=4 for 64x64. Hmm, but does num_warps affect anything about launching? No. Keep it simple: maybe choose 128x128x16 with 8 warps to keep warps=8 uniform. BK=16 for fp32: is tl.dot with K=16 and fp32 OK? Triton requires K ≥ 16 for dot. Yes.

Alternatively 64x128x32 stages2: (2048+4096)*4*2 = 49152 ✓, warps 4 or 8. Eh.

Let me choose fp32 64KB config: BM=64, BN=64, BK=32, stages=3, warps=4 → est 49152. Hmm wait, but smaller tiles → more tiles → for tiny M/N fine.

Actually, let me reconsider: maybe prefer keeping BLOCK_SIZE_M=128 for better perf on M-heavy shapes? Not required. The task only demands launchability and accuracy. I'll pick reasonable ones.

Alternatively, simply reduce num_stages for fp32: 128,128,32,stages=2 → est 65536; +8192 > 65536 → rejected by margin. Without margin it'd be exactly 65536 which likely OORs (needs 66560 with overhead). So no.

OK let me also think about whether we want the retry fallback. I'll implement a launch wrapper that retries with a safe config on OutOfResources. Something like:

```python
def _launch_with_fallback(launch, configs_to_try):
    ...
```

Hmm, "可以另加小函数" — small helper functions allowed. Let me design a helper that, given the kernel, grid, and a list of config candidates plus base kwargs, tries each until one launches. But the two call sites differ. Simpler: a helper `_run_persistent(launch_fn, configs)` where launch_fn(cfg) does the launch. Hmm, closures.

Alternative simpler approach: since our estimated configs fit comfortably (49KB + overhead ~1KB vs 64KB), maybe skip retry. But "起不起得来没有人能告诉你，要自己想清楚" — they want robustness. The estimate uncertainty is the risk. Retry chain is the safety net. Let me include it.

Design:

```python
def _matmul_configs_for(dtype: torch.dtype, limit: int) -> list[dict]:
    """Candidate configs ordered from largest to smallest shared-memory footprint."""
```

Return list; `_matmul_persistent_triton` picks first fitting, then wraps launch in try/except OutOfResources and falls back through the list (and finally a minimal config).

Actually, cleaner: define helper `_fit_config(candidates, limit, elem_size)` returning the first that fits; and in the launch, catch OutOfResources, then try the next candidates in order until success; last resort minimal config.

But careful: the finally-fallback config must not be chosen based on M,N,K,B — it's a fixed last resort, fine.

Also for the gfx95 bf16 config with matrix_instr_nonkdim — keep in candidate list for bf16 (first). If on gfx950 it fits, chosen. On 64KB cards... bf16 gfx95 config has matrix_instr_nonkdim=16; if it were chosen on a non-gfx95 card, would that kwarg be accepted? It's an AMD compile option; probably accepted on any AMD. But it wouldn't fit anyway (est 147456 > 64KB), so never chosen on 64KB cards. But in the retry chain on a 64KB card, we'd skip it anyway since we only retry with configs that... hmm, retry chain should go through remaining candidates; if first chosen doesn't fit (estimate wrong), retry next. We should filter candidates by estimate too in retry? If estimate says it fits but actual OOR, retrying with it again is pointless; move to next smaller. Since candidates ordered by decreasing SMEM, just iterate the list from the start, catching OOR, until success. But then on gfx950 we'd try original first and succeed — good. On 64KB we'd try original first (OOR), then smaller... that means an extra failed compile attempt per process (cached after first). Compilation is cached by Triton, so the OOR compile is cached? OutOfResources occurs at compile; Triton caches compiled kernels keyed by config; the failed one isn't cached as success, so each new shape... actually the kernel compile cache is keyed on constexprs and options, not on M,N,K (runtime args). So the OOR failure happens once per process per config, then... hmm, does Triton cache the failure? Not sure; it might re-attempt compile each launch? No — the JIT caches by signature; since M,N,K are runtime (not constexpr), the cache key is same across shapes → compile attempted once; if it raises, subsequent launches re-attempt? The exception happens in `run` during compilation; Triton's kernel cache may not store failures, so each launch retries compilation → repeated overhead. To avoid, we should filter by estimate first (only launch configs that fit per estimate), and use retry only as safety net moving to smaller configs.

Better structure:

```python
def _select_config(candidates, limit, elem_size):
    fitting = [c for c in candidates if _smem_estimate(c, elem_size) + _SMEM_MARGIN <= limit]
    if fitting:
        return fitting[0]
    return candidates[-1]  # smallest; hope
```

Then launch with try/except: on OOR, iterate candidates smaller than the selected one, launch again; ultimately a minimal config guaranteed tiny.

Hmm, this is getting complex. Let me simplify: build the candidate list per (device,dtype); pick first that fits with margin; launch; on OutOfResources, walk the remaining candidates in order and try each; if all fail, try a "tiny" config (e.g., BM=32? BN=32, BK=16? stages=1... wait stages=1 might break pipelining assumptions? tl.range flatten with num_stages=1 is fine).

Actually, is there a config guaranteed to fit any limit? SMEM = stages*(BM*BK+BK*BN)*elem. With BM=BN=16, BK=16, stages=1: bf16 (256+256)*2=1024B; fp32 2048B. Any GPU with ≥ 4KB usable can run it. Also num_warps must be ≤ ... 16x16 tile with 8 warps — each warp gets tiny fragment; Triton might complain "not enough elements per warp"? For dot, minimum per-warp tile... Triton handles small tiles by... hmm, 16x16 with 8 warps might fail layout constraints? Actually Triton requires the block to be distributable; 16x16 with 4 warps: warpsPerCTA maybe [2,2] → warp tile 8x8 — mfma needs 16x16 per... it can still work via FMA fallback? Risky. Use num_warps=4 and 32x32? Let me set last-resort: BM=32, BN=32, BK=32, stages=1, warps=4: (1024+1024)*elem: bf16 4096B, fp32 8192B. Fits everywhere. dot 32x32x32 fp32 fine.

Hmm wait, but actually, do we even need stages ≥ 2 for correctness? No, just perf.

But hold on — maybe simpler and more robust: compute the config from the limit directly rather than candidate lists? E.g., choose BLOCK sizes as function of limit. But candidate lists are simpler to reason about.

Let me now also handle `bmm_batch_invariant`: it has its own inline configs dict. Replace with call to a shared helper `_bmm_configs_for(dtype, limit)` or reuse `_matmul_persistent_configs`-like selection. The bmm kernel has same SMEM profile (no bias). So same candidates. But note bmm's dtype support check raises ValueError for unsupported dtypes — keep that behavior: "Supported dtypes are: ..." Keep.

Also note bmm original configs equal matmul's base configs (no gfx95 override in bmm!). Interesting — bmm on gfx950 uses the default configs (128x128x64 etc.), not the gfx95 bf16 override. "启动参数一个都不许变" for gfx950 — so bmm on gfx950 must keep its original configs (which fit 160KB). If I unify bmm to use the matmul candidate selection with gfx95 override, bmm on gfx950 bf16 would change config → violates "no launch params change" for gfx950? The rule says "gfx950... 修之前就好用，启动参数一个都不许变" — on gfx950 it worked before, launch params must not change. So for gfx950, keep each entry's original config exactly. For matmul_persistent on gfx950 bf16: the gfx95 override config. For bmm on gfx950 bf16: default config (128,128,64,3,8). So bmm's candidate list should NOT include the gfx95 override; its first candidate is the default config which fits 160KB → chosen unchanged. Good: just don't add gfx95 override to bmm candidates.

So:

- matmul candidates per dtype: include gfx95 override first for bf16 (only when _is_gfx95... or always? If always, on 64KB cards it'd be tried first but filtered out by estimate; but if estimate says fits... 147456+margin > 65536 → filtered. Safe to always include? The original code only adds it when _is_gfx95. Keep that condition to preserve exact gfx950 behavior and avoid passing matrix_instr_nonkdim on non-gfx95 devices unnecessarily).

Actually cleaner: `_matmul_persistent_configs()` keeps its existing structure (returns dict with gfx95 override), and we add fitting logic on top. Let me restructure minimally:

Keep `_matmul_persistent_configs()` returning the original dict (maybe unchanged!), and add a new helper that, given dtype, returns candidate list ordered by SMEM: original config first, then progressively smaller. Then selection by limit.

Wait — rule 1 allows modifying `_matmul_persistent_configs`. We could keep it as-is and add `_matmul_candidates(dtype)`. That's allowed ("可以另加小函数").

Let me define:

```python
def _smem_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return int(getattr(props, "shared_memory_per_block_optin", 65536))
    return int(getattr(props, "shared_memory_per_block", 65536))


def _smem_bytes_for(config: dict, elem_size: int) -> int:
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * elem_size
    )


# Head-room for swizzle padding / bias / driver reserved LDS observed on gfx1151.
_SMEM_HEADROOM = 8192


def _fitting_configs(candidates, limit, elem_size):
    return [c for c in candidates if _smem_bytes_for(c, elem_size) + _SMEM_HEADROOM <= limit]
```

Then candidate builder:

```python
def _persistent_candidates(dtype: torch.dtype, include_gfx95: bool) -> list[dict]:
    base = _matmul_persistent_configs()  # hmm, this returns fitted? no, original
```

Wait, I need to be careful: `_matmul_persistent_configs()` currently returns the dict used directly. If I keep it unchanged, then `_matmul_persistent_triton` will use new selection. Let me keep `_matmul_persistent_configs()` exactly as-is (it's allowed to modify but no need) — actually I might not touch it at all. But the task says "只许改这些顶层定义" — meaning only these may be changed, not that all must be changed. Keep it.

New helper:

```python
def _fallback_configs(dtype: torch.dtype) -> list[dict]:
    """Smaller-block candidates for GPUs whose LDS cannot hold the tuned configs."""
    return [
        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},  # bf16/fp16
        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 4},  # fp32
        ...
    ]
```

Hmm, let me structure candidates per dtype explicitly.

For matmul:

bf16 candidates (ordered largest→smallest):
1. if _is_gfx95: the override {128,64,128,8,stages3,warps8,matrix_instr_nonkdim16} — est: (128*128 + 128*64)=24576 *2*3 = 147456.
2. {128,128,64,8,3,8} — 98304.
3. {128,128,32,8,3,8} — 49152.
4. {64,64,32,8,3,4} — 24576? (64*32+32*64)=4096*2*3=24576.
5. last resort {32,32,32,8,1,4} — (1024+1024)*2=4096.

fp16:
1. {128,256,64,8,3,8} — 147456.
2. {128,128,64,8,3,8} — 98304.
3. {128,128,32,8,3,8} — 49152.
4. {64,64,32,...,4} — 24576.
5. last resort.

fp32:
1. {128,128,32,8,3,8} — 98304.
2. {128,128,16,8,3,8} — (2048+2048)*4*3 = 49152. Hmm BK=16.
   or {64,64,32,8,3,4} — 49152.
3. {64,64,16,...} — (1024+1024)*4*3=24576.
4. last resort.

For 64KB: fp32 picks candidate with est+8192 ≤ 65536 → est ≤ 57344. Candidate 2 (49152) qualifies. Good.

Which fp32 candidate 2: {128,128,16} vs {64,64,32}? Both 49152. I'd go {64,64,32} keeping BK=32 (dot K=32 more standard, fewer k iterations... actually more iterations with BK=16). Hmm, for fp32, tl.dot on AMD: fp32 inputs → uses... whatever. Both fine. Let me pick {64, 64, 32, stages 3, warps 4}. Hmm wait, num_warps=4 with 64x64: warp tile e.g. 32x16? 4 warps → 2x2 arrangement → 32x32 warp tile. Fine.

Actually, let me reconsider: maybe keep num_warps=8 everywhere to minimize variables. 64x64 with 8 warps → warp tiles 16x16 (4x2 → 16x32; 2x4 → 32x16; 8x1... Triton picks). It works (original 128x128 with 8 warps → 32x32 warp tiles... wait 128x128/8 = 2048 per warp; e.g., 4x2 warps → 32x64). 64x64 with 8 warps = 512/warp, e.g., 4x2 → 16x32. mfma fine. I'll just keep num_warps=8 for all fallbacks to reduce risk? Hmm, num_warps doesn't affect SMEM or correctness. Either is fine. I'll keep 8 for consistency... actually for 64x64, 4 warps is more standard but 8 also compiles. Keep 8? Let me keep 4 for 64x64 — no, consistency: the original uses 8 everywhere; fallbacks with 8 are known-good patterns. I'll use 8. Hmm, but 64x64 with 8 warps... Triton distributes 64x64 across 8 warps: warpsPerCTA could be [4,2] → each warp 16x32. dot per warp 16x32x32 — mfma instruction handles 16x16x16 or 32x32... it works via multiple mfma. Fine.

Eh, I'll go with 4 warps for the 64x64 config — it's the conventional choice and avoids any potential "too many warps for tile" edge. Actually there's no such error; Triton handles it. Let me just pick 4 for small tiles, 8 for 128. Whatever — decide: fallback configs:

- bf16_2: {128,128,32,G8,3,8}
- bf16_3: {64,64,32,G8,3,4}
- fp16_2: {128,128,32,G8,3,8}
- fp16_3: {64,64,32,G8,3,4}
- fp32_2: {64,64,32,G8,3,4}
- fp32_3: {32,32,32,G8,2,4}? est (1024+1024)*4*2=16384. Hmm stages=2.
- last resort all: {32,32,32,G8,1,4}? With stages=1... does tl.range(..., flatten=True) with num_stages=1 work? Should. But let me instead make last resort {64,64,16? ...}. 

Hmm, let me simplify: last resort config per dtype = {BM:32, BN:32, BK:16, stages:1, warps:4}? BK=16 fine. est bf16: (512+512)*2=2048B. fp32 4096B. Guaranteed fits.

But actually, wait. Do we even need the retry? Let me reconsider the risk. Our chosen configs est ~49KB; actual observed overhead ~1KB on gfx1151 (99328 vs 98304 estimate — our formula matched almost exactly! 98304 + 1024 = 99328). Interesting: the error message "Required: 99328" for bf16 128x128x64 stages3. Our formula: 3*(128*64+64*128)*2 = 3*16384*2 = 98304. Required 99328 = 98304 + 1024. So Triton's allocation = formula + 1024. Great, the formula is accurate with ~1KB overhead. With 8192 headroom, chosen configs (est 49152 → ~50176 actual) fit comfortably in 65536. 

So estimate-based selection is quite reliable. The retry is extra insurance for unforeseen cases (e.g., different Triton version allocating more). Keep it but simple.

Actually, also consider: maybe Triton's required includes bias load staging when HAS_BIAS... bias is (N,) fp — loaded per tile, might be staged in SMEM? 1024 extra could be that. Whatever, headroom covers.

Also num_stages affects... note `tl.range(..., flatten=True)` — with flatten, pipelining across iterations; SMEM = stages buffers. Our formula matched. Good.

Now, one more consideration: `matrix_instr_nonkdim` — only in gfx95 bf16 config. Keep.

Now implement selection + launch with retry:

```python
def _launch_persistent(kernel, grid, args, candidates, limit, elem_size, constexpr_kwargs):
    fitting = [c for c in candidates if _smem_bytes_for(c, elem_size) + _SMEM_HEADROOM <= limit]
    tried = set()
    for cfg in fitting + [c for c in candidates if c not in fitting]:  # hmm dict comparison
        ...
```

Simpler: iterate candidates in order; skip those that don't fit by estimate (unless we're in retry mode?). Actually: first pass — pick first fitting; launch; on OOR, try next fitting; if none fitting, try candidates from smallest? Let me just do:

```python
ordered = fitting if fitting else list(reversed(candidates))
```

Hmm. Let me write concretely in the two call sites with a shared helper that takes a `launch` callable:

```python
def _run_with_lds_fallback(launch, candidates, limit, elem_size):
    fitting = [
        c for c in candidates
        if _smem_bytes_for(c, elem_size) + _SMEM_HEADROOM <= limit
    ]
    # Try the largest config that should fit; if the compiler still reports
    # OutOfResources, walk down to smaller ones.
    for cfg in fitting or list(reversed(candidates)):
        try:
            launch(cfg)
            return
        except triton.runtime.errors.OutOfResources:
            continue
    raise ...
```

Wait, if nothing fits by estimate, trying reversed candidates (smallest first) — the smallest might still OOR if even tinier needed... but last-resort config is tiny. But if candidates list's smallest isn't tiny enough... I'll ensure last candidate is tiny. Also if all fail, re-raise last exception. Let me structure:

```python
def _launch_with_smem_fallback(launch, candidates, limit, elem_size):
    fitting = [c for c in candidates if _smem_bytes_for(c, elem_size) + _SMEM_HEADROOM <= limit]
    order = fitting if fitting else list(reversed(candidates))
    last_err = None
    for cfg in order:
        try:
            launch(cfg)
            return
        except triton.runtime.errors.OutOfResources as err:
            last_err = err
    raise last_err
```

Hmm, but if `fitting` is empty and we try reversed candidates and all OOR... last_err raised. Fine.

But wait — determinism concern: the config chosen depends on whether OOR occurred, which depends only on device/dtype (not shape). OK.

One more subtlety: `triton.runtime.errors.OutOfResources` — need to reference it. `triton.runtime.errors` — is it auto-imported with `import triton`? In Triton 3.x, `triton.runtime.errors` exists; `import triton` imports `triton.runtime`? Let me check: triton/__init__.py imports from .runtime? I believe `triton.runtime` is accessible after `import triton` (runtime is a subpackage imported in __init__). The traceback shows `triton.runtime.errors.OutOfResources`. To be safe, `import triton.runtime.errors`? We're only allowed to add small functions, not change imports? Rule 1: "只许改这些顶层定义...可以另加小函数，不许另写内核。别的一个字都不许动" — "don't touch another word". Adding an import line would violate? It says only these top-level definitions may be changed; adding small functions allowed. Adding an import is not a function... risky. Use `triton.runtime.errors.OutOfResources` via attribute access — if `triton.runtime` is imported by `import triton`, fine. In Triton 3.x, `triton/__init__.py` does `from triton.runtime import ...`? Let me recall: triton/__init__.py has `from typing import ...`, imports `from . import runtime`? Hmm. Actually I recall `import triton; triton.runtime.errors.OutOfResources` works because triton/__init__.py imports `from .runtime import JITFunction, ...`? Not sure. In triton 3.x source: `triton/__init__.py` contains:

```python
from .runtime import (JITFunction, ...)
```

Hmm not certain. But `triton.runtime` is very commonly accessed. The safest within our constraint: catch via `getattr(triton.runtime, "errors", None)`... ugly. Alternatively catch broad `Exception`? That could mask real errors. Hmm.

Actually, in Triton 3.x, `triton/__init__.py`:

```python
import triton.language as tl
from .runtime import (AutoCapNP... )
```

Let me think... I've seen code like:

```python
import triton
except triton.runtime.errors.OutOfResources
```

Hmm, in SGLang and vLLM code, they do `from triton.runtime.errors import OutOfResources`? Not sure. Actually I recall vLLM uses `except triton.runtime.errors.OutOfResources` hmm. There's also `triton.KernelInterface`... 

In Triton 3.x `triton/runtime/__init__.py` defines JITFunction etc. And `triton/__init__.py` does `from .runtime import JITFunction`? Let me recall the actual file:

```python
from typing import Any, List
import functools
from . importilers?
```

I genuinely recall that `triton.runtime.errors` is importable as `import triton.runtime.errors`. And since `import triton` executes `triton/__init__.py` which imports submodules... In triton 3.1+, `triton/__init__.py` has:

```python
from .runtime import (
    Autotuner,
    JITFunction,
    ...,
)
```

Hmm, if it does `from .runtime import ...`, then `triton.runtime` becomes an attribute of the `triton` package (importing submodule binds it). Actually `from .runtime import X` imports the submodule `triton.runtime` and binds X; the submodule is also set as attribute on parent package. So `triton.runtime` works, and `triton.runtime.errors` — errors is a module inside runtime package; is it imported by runtime/__init__? `triton/runtime/__init__.py` does `from .errors import ...`? I think `triton/runtime/__init__.py` contains JITFunction, Autotuner, etc., and maybe not errors. But `triton.compiler.compiler` imports errors... The traceback path `triton/compiler/compiler.py` raising — errors module loaded. Attribute access `triton.runtime.errors` requires `errors` submodule imported somewhere and bound. Since compiler imports `from .runtime.errors import ...`? If any imported module does `from triton.runtime.errors import X` or `from .runtime import errors`, the attribute gets bound. During `import triton`, compiler is imported? `triton/__init__.py` imports JITFunction from runtime; runtime/__init__ imports... cache, jit... The `errors` module: `triton/runtime/errors.py`? Hmm, in newer Triton it's `triton/runtime/errors.py`? The traceback says `triton.runtime.errors.OutOfResources` — wait, actually it says the exception class path in the error message is just how Python prints it: `triton.runtime.errors.OutOfResources`. So module `triton.runtime.errors` exists and is loaded at raise time (compiler imported it). But is it loaded at `import triton` time? compiler.py is imported lazily? `triton.compiler` — `triton/__init__.py` might not import compiler eagerly. Hmm.

To be safe without touching imports: catch using a helper that resolves the exception class lazily:

```python
def _oor_exception():
    try:
        import triton.runtime.errors as _e
        return _e.OutOfResources
    except Exception:
        return None
```

But "import" inside function — is that allowed? It's within a small function we add. The rule says don't touch other words (of the file); adding functions with imports inside should be fine. But simpler: in the except clause, catch `Exception` and check type name? Ugly.

Alternative: `except Exception as e: if type(e).__name__ != "OutOfResources": raise; ...`. Hmm hacky but robust and doesn't need import. But catching broad Exception then re-raising non-OOR is acceptable.

Actually cleanest: 

```python
def _out_of_resources_types():
    import triton.runtime.errors
    return (triton.runtime.errors.OutOfResources,)
```

Meh. Let me just do:

```python
try:
    launch(cfg)
    return
except Exception as err:  # noqa: BLE001
    if type(err).__name__ != "OutOfResources":
        raise
    last_err = err
```

Hmm, but OutOfResources subclass? It's a direct class. Name check works. But is this too hacky? Alternatively reference `triton.runtime.errors.OutOfResources` directly in except — if attribute missing, AttributeError at exception-handling time only when an exception occurs... actually `except triton.runtime.errors.OutOfResources:` evaluates the expression only when an exception is raised? No — the except clause expression is evaluated when an exception propagates to it. If it raises AttributeError then, bad. But by the time a kernel launch happens, triton.compiler has been imported (launch path goes through compiler), which imports errors. Actually the launch `[grid]` → JITFunction.run → compiles via triton.compiler → imports errors. So at except-evaluation time, `triton.runtime.errors` is loaded. But is `errors` bound as attribute of `triton.runtime`? If compiler does `from triton.runtime.errors import OutOfResources` hmm — wait, actually where is OutOfResources defined? In triton 3.x: `triton/runtime/errors.py`? Hmm, hmm. Let me recall: older triton had `triton.compiler.errors` (CompileTimeAssertionFailure...). The error says `triton.runtime.errors.OutOfResources`? Hmm, actually I'm not 100% sure of the module path across versions; the given traceback says `triton.runtime.errors.OutOfResources`. Hmm wait, actually looking again: "triton.runtime.errors.OutOfResources: out of resource: shared memory". Yes.

Hmm, but hold on, in Triton 3.x I believe it's `triton.runtime.errors` — hmm, there's `triton/runtime/errors.py`? I recall `OutOf

Considering the limited time by the user, I have to give the solution based on the thinking directly now.