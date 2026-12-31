We need to modify launch code for shared memory limits on AMD GPUs with 64KB shared memory.

Key issue: the configs use num_stages=3 with big blocks. Shared memory usage roughly: num_stages * BLOCK_K * (BLOCK_M + BLOCK_N) * dtype_size (for pipelined A and B tiles). Actually with `tl.range(..., flatten=True)`, pipelining buffers A and B tiles in shared memory: stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * sizeof(dtype).

bf16: stages=3, BM=128, BN=128, BK=64: 3*(128*64 + 64*128)*2 = 3*(8192+8192)*2 = 3*16384*2 = 98304 bytes. Plus a bit → 99328 required, matches error (99328 = 98304 + 1024 maybe for bias or padding).

Need to fit into 65536 minus some reserve. Target ≤ ~64KB with safety margin (leave some for reductions? tl.dot on AMD... probably no extra smem for fp32 accumulation in registers). Let's compute budgets.

Requirement: shared memory per block limit is 65536 (except gfx950 163840). Also gfx942 65536 per the problem statement (actually MI300 has 64KB LDS per CDNA... yes 64KB).

So we must reduce stages or block sizes for 64KB devices, for all three dtypes, both layouts.

Plan:
1. Add a helper that computes the available shared memory: `torch.cuda.get_device_properties(0)` → `shared_memory_per_block` if attribute exists else `shared_memory_per_block_optin`. Note: on gfx950 it's 163840.

Wait — careful: on some GPUs `shared_memory_per_block` may not exist... The problem says AMD has both `gcnArchName` and `shared_memory_per_block`; NVIDIA has `shared_memory_per_block_optin`. Use getattr fallback.

2. Compute estimated smem for a config and shrink (reduce num_stages to 2, then 1; reduce BLOCK_N then BLOCK_M then BLOCK_K) until it fits, with a safety margin.

But careful: launch params must depend only on device, dtype, layout — not M, N, K, B. Block sizes don't depend on M,N,K anyway. Layout: b contiguous vs transposed view. Layout affects... hmm, why would layout matter? Because for a transposed b, `stride_bk`/`stride_bn` differ, and Triton's coalescing/pipelining might allocate differently? Actually shared memory usage doesn't depend on strides. But maybe for correctness/performance... Hmm. Actually the "layout" could matter for the `matrix_instr_nonkdim` on gfx95. Or it could matter because in a transposed view, the loads are strided and Triton might need extra smem? Typically not.

But the task says "两种布局（b 连续存放；b 是转置视图）都起得来" — just both must launch. Maybe layout matters because for b contiguous (K-major... i.e., b is (K,N) with stride (N,1)), the tl.dot layout... Hmm. It might affect the number of stages needed? I think we can include layout in the key to be safe but simpler: compute smem estimate that includes an extra term for the transposed case? Let's think about why they'd mention layout.

Hmm, maybe there's a subtlety: on AMD, for a transposed b, Triton may generate `buffer_load` with different swizzle... shared memory usage should be identical.

Another thought: maybe the layout affects whether tl.dot requires an extra shared memory buffer for operand B (since MMA layouts on CDNA require k-contiguous operands?). On gfx90a/gfx940 matrix cores, the dot operand layout requirement: for `dot(a, b)`, a must be in "row-major" (k contiguous in the last dim for A?) Actually MFMA instructions require operands in specific register layouts; Triton handles via shared memory loads with swizzling. There's a known thing: on AMD, if the operand's last dim is not contiguous (transposed), Triton may need to do a layout conversion through shared memory, adding smem. That could indeed increase smem beyond the pipelining estimate. So being conservative: for transposed b, add extra headroom.

Simplest robust approach: estimate smem = stages*(BM*BK + BK*BN)*elemsize + safety, and if the estimate with the safety margin doesn't fit, shrink. And also catch OutOfResources and retry with progressively smaller configs — a fallback loop. But rule 4 says launch params must depend only on device/dtype/layout, not on M,N,K,B — a retry loop that catches OutOfResources and reduces further still satisfies that (it depends only on whether the launch threw). But the retry could be considered as depending on the shapes? No—it depends only on the config chosen; the failure is deterministic given config. It's fine.

However, catching OutOfResources at runtime is allowed per rule 5 ("内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住").

Design:

```python
_SMEM_LIMIT_CACHE = {}

def _shared_memory_limit() -> int:
    if 0 in _SMEM_LIMIT_CACHE:
        return _SMEM_LIMIT_CACHE[0]
    props = torch.cuda.get_device_properties(0)
    limit = None
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, None)  # rule from round 1: write names directly, not via getattr with computed name
        ...
```

Round 1 feedback: "getattr 的名字要直接写出来" — meaning don't do `getattr(props, name)` where name is a variable computed? Hmm, "the name in getattr must be written out directly". So avoid dynamic attribute name construction; write `getattr(props, "shared_memory_per_block", None)` literally. Fine — a literal string is still "written out". I'll use explicit literal getattr calls, or better: use `hasattr`/direct attribute access with try. Let me write:

```python
def _shared_memory_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None)
    if limit is None:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    ...
```
Hmm but on NVIDIA, does `shared_memory_per_block` exist? In torch, `torch.cuda.get_device_properties` returns a `_CudaDeviceProperties` with attributes: name, major, minor, total_memory, multi_processor_count, L2_cache_size, max_threads_per_multi_processor, regs_per_multiprocessor, warp_size, and in newer versions `shared_memory_per_block`, `shared_memory_per_block_optin`, `gcnArchName` (AMD only). I believe `shared_memory_per_block` exists on CUDA too in recent PyTorch (added ~2.7?). The task says "N 卡上有 shared_memory_per_block_optin（就是上限）" implying only optin exists on N cards. So use getattr with default and fall back to optin.

Also note: shared_memory_per_block_optin on NVIDIA is the opt-in max (e.g., 232448 on H100 with opt-in, or 49152 default). Since the deterministic path presumably works on NVIDIA already with these configs... Actually with BM=128,BN=256,BK=64,fp16,stages=3: 3*(128*64+64*256)*2 = 3*(8192+16384)*2=147456 bytes — that exceeds 64KB but NVIDIA H100 allows up to 227KB opt-in. Triton sets maxDynamicSharedMemory. On H100 (232448 optin) it fits. So we keep current configs when limit is big (like ≥ some threshold). Actually we must not degrade gfx950 (163840) — currently works. Our algorithm: if estimate fits within limit → keep config unchanged. Only shrink when it doesn't fit. Good: gfx950 with bf16 config 128x64x128 stages 3: 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 3*24576*2 = 147456 ≤ 163840 → keeps unchanged. 

But careful about the safety margin: if limit is 65536 and estimate is exactly at limit, we should still leave room. Triton reserves some smem? The error says Required 99328 vs. computed 98304 → extra 1024. That extra 1024 might be the "TMA/global scratch"? Or `tl.dot` needs something. Hmm, 1024 bytes extra. Possibly Triton adds `shared_memory_per_block` overhead for the bias or for the reduction scratch. Let's be conservative: require estimate + 2048 (or estimate*1.05) ≤ limit.

Actually careful: also the fp32 config: BM=128,BN=128,BK=32,stages=3 → 3*(128*32+32*128)*4 = 3*(4096+4096)*4 = 3*8192*4 = 98304 bytes. Same 98304! Plus 1024 → 99328. Interesting—the error was for fp32 probably or bf16. Both bf16 (128,128,64,3) and fp32 (128,128,32,3) give 98304.

fp16 config: BM=128, BN=256, BK=64, stages 3 → 147456 bytes. Way over 65536.

So on 64KB devices we need significant reductions for all dtypes.

Let's design a deterministic "shrink" procedure:

```python
def _estimate_smem(config, elem_bytes, transposed_extra):
    return config["num_stages"] * (BM*BK + BK*BN) * elem_bytes + transposed_extra
```

Hmm, but what about the transposed layout extra? Let's think again about whether the transposed layout actually changes shared memory in Triton.

In Triton's AMD backend, the pipeline allocates shared memory for the operands of tl.dot based on the block shapes and dtypes, plus swizzle padding. The strides affect whether it can use `buffer_load_dbl`-style direct-from-global or need shared loads... Actually with `tl.load` into registers then `tl.dot`, on AMD the compiler puts dot operands in registers (for MFMA), so shared memory is used only for... hmm. Actually in newer Triton, `tl.dot` operands come from shared memory via `lds` with swizzled layout when using the "MMAv3"-like pipeline? On CDNA (gfx90a/gfx940/gfx950), Triton uses the "mma.sync" (MFMA) instructions where operands come from registers (VGPRs), loaded directly from global memory (global loads → VGPR). In that case, shared memory usage would be zero for a simple matmul! But here we get 99328 required, meaning shared memory IS allocated—probably because the `flatten=True` loop pipelining uses async copies into shared memory (global load → LDS → registers) to hide latency. Triton's AMD pipeliner does use LDS buffers for `tl.range(..., num_stages=...)`.

Anyway, empirically the requirement 99328 = 3 stages * 2 buffers * ... let's see: 98304 + 1024. Alternatively it could be stages*(A+B) with padding.

For the transposed case: same sizes. I think layout doesn't change smem. But the task explicitly asks both layouts to work. Maybe the point is: for the transposed b, `b.stride(0)=1`? Wait, "b 是转置视图" means b is a transpose view of a (N,K) tensor: shape (K,N), strides (1,K). Then the loads of b tile (BLOCK_K, BLOCK_N) are strided along N with stride K... coalescing worse but smem same.

Hmm, maybe layout matters for something else: with a transposed b, Triton might need to materialize an extra buffer because the dot operand layout requires k-major. There's a known Triton AMD behavior: for `dot`, operand B needs to be in "column-major" (k contiguous) for MFMA? No—MFMA accepts both via `ds_read_b32` transposes or by using different swizzles.

I'll handle it conservatively: treat transposed as needing extra headroom (e.g., estimate * 1.25 or + some bytes), and also implement the runtime OutOfResources catch-and-shrink fallback so that even if the estimate is off, we retry with a smaller config. That's the safest engineering answer.

Actually, the cleanest robust design:

```python
def _smem_budget() -> int:
    """Bytes of shared memory per block available on this device."""

def _fits(limit, config, elem_bytes, extra):
    return estimate <= limit - reserve
```

Then:

```python
def _shrink_for_smem(config, elem_bytes, limit, transposed):
    best = None
    for cand in _candidate_configs(config, elem_bytes...):
        ...
```

Let me write a generic function that takes a base config and produces a list of progressively smaller configs, then picks the first that fits the estimate; and finally the launch site catches OutOfResources and tries the next candidate.

Candidate generation: reduce num_stages 3→2→1; then reduce BLOCK_N by half; then BLOCK_M by half; also for gfx95 config with matrix_instr_nonkdim keep.

Hmm, careful about BLOCK_SIZE_M/N being too small: Triton requires BLOCK_SIZE_M ≥ 16 for tl.dot. Keep min 16 (and BLOCK_K ≥ 16).

Let's compute for each dtype what fits in 65536 with reserve.

Reserve: The observed overhead was 1024 bytes over the naive estimate for a config. Actually maybe the 1024 is fixed per-kernel (e.g., Triton's "profile scratch"/"global scratch" pointer area or `tl.range` bookkeeping). Let's set reserve = 4096 bytes to be safe? That reduces usable to 61440. Hmm, that might force more shrinking than necessary. Let's think about which candidate configs we'd pick.

bf16 (elem 2):
- Base: BM128 BN128 BK64 st3 → 98304. Too big.
- Try st2: 2*16384*2 = 65536 exactly → +overhead > limit. Not ok.
- Try st1: 32768. That fits but num_stages=1 kills pipelining perf... but correctness fine. Hmm, we want to keep perf reasonable. Alternatively reduce BN to 64: BM128 BN64 BK64 st3 → 3*(8192+4096)*2 = 3*12288*2 = 73728 → still too big. st2: 2*12288*2 = 49152 → fits (49152+overhead ≤ 65536 ✓). That's a decent config: 128x64x64, 2 stages.
  Or BM64 BN128 BK64 st3: 3*(4096+8192)*2 = 73728 too big. 
  Or BM128 BN128 BK32 st3: 3*(4096+4096)*2 = 49152 → fits! 128x128x32 with 3 stages = 49152. That's nice, keeps block sizes, halves K.
  Or BM128 BN128 BK64 st2 = 65536 exactly → over.
  Hmm, which is better? With num_stages=2 and BK=64, 128x64: each stage loads 128*64 + 64*64. Total per iter A+B bytes... 

I think a reasonable ordering: first try reducing num_stages; if that alone doesn't work, reduce block dims. But reducing stages to 1 is bad. Let's define candidate ordering explicitly per situation? That's complex. Let's do a structured search:

Generate candidates in order of "prefer larger effective tile, keep ≥2 stages when possible":

Approach: enumerate a small set of hand-picked candidates per dtype in decreasing "preference" order, all guaranteed to fit 64KB, and pick the first that fits the actual limit. This is deterministic, simple, and reviewable. But rule: must work on all 6 cards; gfx950 (163840) keeps the original config (first candidate = original). 64KB cards get the reduced one. That's simple and predictable — I like this. But we must also handle the case where the estimate under-predicts actual usage (transposed layout etc.). So add a runtime fallback: on OutOfResources, walk down a list of "safer" configs (fewer stages/smaller blocks) until launch succeeds; if all fail, re-raise.

Let me build the candidate list generically with a shrinker function, ordered so that the original config is first (when it fits).

Plan:

```python
def _smem_limit() -> int:
    cached...

def _smem_estimate(cfg, elem_bytes, b_transposed) -> int:
    tile_bytes = (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]) * elem_bytes
    return cfg["num_stages"] * tile_bytes + _SMEM_RESERVE + (extra if transposed)
```

What extra for transposed? Let me think about whether Triton adds a buffer for layout conversion. In the AMD backend, when the "operand layout" from shared memory doesn't match... Honestly I recall Triton AMD's `TritonGPUPipeline` allocates shared memory for each dot operand based on shape and dtype only, plus swizzle. Strides only affect the global load path. So no extra. But there is one thing: `flatten=True` in tl.range with the inner loop pipelining — same.

Rather than guess, I'll add a modest safety factor for the transposed case (e.g., multiply estimate by 1.1 or add BLOCK_K*BLOCK_N*elem? ) — no; better: the runtime fallback handles reality. I'll keep the estimate layout-independent but include a general reserve, and rely on the OutOfResources retry ladder. Actually, rule 4 says params may depend on layout, implying they expect layout to matter. I could make the transposed case pick the "safe" ladder entry... Hmm.

Hmm, wait. Maybe the layout matters for a different reason: `b` transposed view of nn.Linear weight means b = weight.t() with shape (K, N), stride (1, K). Then b.stride(0)=1, b.stride(1)=K. In the kernel, `b_ptrs = b_ptr + offs_k[:,None]*stride_bk + offs_bn[None,:]*stride_bn` → with stride_bk=1, the contiguous dim is along rows (offs_k), i.e., b tile is column-major. For MFMA `dot`, the B operand in "k-major" is actually the natural one? MFMA requires A row-major (m x k, k contiguous?) Hmm: `v_dot` on MFMA: A is (M,K) laid out as k-contiguous? The instruction `v_mfma_f32_32x32x8bf16` takes A in "k-major"? Triton handles both.

OK, I'll include a layout parameter that adds extra headroom (conservative), plus the retry ladder. Let me quantify extra: a full extra B-tile buffer per stage would be huge. Let's just say transposed adds `elem_bytes * BLOCK_SIZE_K * BLOCK_SIZE_N` (one extra B tile, not staged) — a modest 8KB for bf16 64x128. Hmm, arbitrary.

Alternative approach to guarantee both layouts start: make the reduced configs comfortably under the limit (e.g., ≤ 40-48 KB for 64KB devices), so that any extra buffer still fits. E.g., bf16: BM128 BN128 BK32 st2 = 32768; or BM128 BN64 BK64 st2 = 49152 (a bit tight if extra ~8KB → 57344, still < 65536). Let's target ≤ 49152 for the primary reduced config and provide fallbacks at 32768, 16384.

Let me now define the ladder precisely.

Base configs (original):
- bf16: 128,128,64,st3,w8 → 98304
- fp16: 128,256,64,st3,w8 → 147456
- fp32: 128,128,32,st3,w8 → 98304
- gfx95 bf16: 128,64,128,st3,w8, matrix_instr_nonkdim=16 → 147456

Shrink ladder generator: apply in order:
1. num_stages 3 → 2
2. num_stages 2 → 1  (or better: before dropping to 1 stage, shrink BK/BN)
Hmm. Let's define explicit per-dtype safe configs instead of a generic ladder? The rules allow adding small functions. A generic ladder is more robust across archs.

Generic ladder function:

```python
def _smem_safe_configs(config, elem_bytes, limit):
    """Yield configs from `config` down to progressively smaller ones, all
    with estimated shared memory <= limit."""
```

Implementation: iterate over stage counts [orig, ...lower] and block reductions. Simpler: build a list of (BM, BN, BK, stages) combos derived by successive halving, in a fixed preference order, and filter by estimate ≤ limit - reserve.

Let me do: for stages in [orig_stages, 2, 1]... no wait, we want to first try to keep stages high and shrink blocks? Performance-wise, for bf16 on a 64KB card, which is better: 128x128x32 st3 or 128x64x64 st2 or 64x128x64 st2?

Rough: shared memory bandwidth is not the issue; global traffic is. Larger tiles reduce global traffic. 128x128 tile with BK=32 and 3 stages: A tile 128x32, B tile 32x128. Arithmetic intensity per iteration: 128*128*32*2 flops / (128*32+32*128)*2 bytes = 1048576/16384 = 64 flops/byte — same as any square-ish. The main cost difference is deeper pipeline (st3) hides latency better, and BK smaller means more loop iterations & more LDS traffic relative? Not really.

I'll choose: prefer reducing num_stages first (3→2), then halve BLOCK_K, then BLOCK_N, then BLOCK_M, then stages→1. Let's compute what that gives for each dtype with limit 65536 and reserve.

Reserve: let's use 4096 bytes → budget 61440. Hmm, but for bf16 st2 with 128x128x64 = 65536 > 61440, so we'd go to BK=32: st2*128*... = 2*(128*32+32*128)*2 = 2*8192*2 = 32768. That's quite small (fits easily). Alternatively BN=64: st2*(128*64+64*64)*2 = 2*(8192+4096)*2 = 49152 ✓ (≤61440). Order matters: which to try first, halve BK or halve BN?

If we halve BLOCK_K first: bf16 → 128x128x32 st2 = 32768. Then we could still try st3: order matters. Let's define the ladder as a full ordered enumeration:

Order candidates by a preference score? Let's simply enumerate in this order for a base config (BM0,BN0,BK0,S0):
1. (BM0, BN0, BK0, S0)         [original]
2. (BM0, BN0, BK0, S0-1)       [fewer stages, same tile]
3. (BM0, BN0, BK0//2, S0)      [half K, keep stages]
4. (BM0, BN0, BK0//2, S0-1)
5. (BM0, BN0//2, BK0, S0)
6. (BM0, BN0//2, BK0, S0-1)
7. (BM0, BN0//2, BK0//2, S0)
8. (BM0//2, BN0, BK0, S0)
9. (BM0//2, BN0, BK0, S0-1)
10. (BM0//2, BN0//2, BK0, S0)
11. ... plus stages=1 variants and small blocks.

This gets messy but it's just a generator. Let me simplify: generate all combos of:
- stages in [S0, S0-1, ..., 1]
- BM in [BM0, BM0//2, BM0//4] (min 16... for 128 → 128,64,32)
- BN in [BN0, BN0//2, BN0//4]
- BK in [BK0, BK0//2, BK0//4] (min 16/32)
and sort by a key: prefer larger BM*BN (compute tile), then larger BK, then more stages? Then filter to those fitting the limit and take the first.

Sorting key: I want, among fitting configs, the one with the largest output tile area, tie-break by more stages, then larger K block. Hmm, but a config with st1 and huge tile might be worse than st3 moderate. Honestly for correctness-first grading ("起得来" + accuracy within 1.2x), any reasonable config works. Accuracy is unaffected by tiling mostly (accumulation in fp32, K-loop order unchanged since BLOCK_K order is the same... actually changing BLOCK_K changes the summation grouping → different rounding! The reference check is vs float64 with tolerance 1.2x original error. Smaller BLOCK_K = more accumulation steps in fp32 → typically slightly better or similar. Fine.)

Also note: BLOCK_M/N don't change per-element results (each output element computed by a K-loop over the same order, given same BK). BK changes grouping: sum over tiles of (partial sums). With fp32 accumulation, smaller BK → more rounding steps → slightly different but not worse meaningfully.

Let's just be pragmatic and define explicit safe configs, computed generically:

Simplify to a clean implementation:

```python
def _smem_budget() -> int: ...

def _smem_estimate(cfg, elem_bytes) -> int:
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * elem_bytes

_RESERVE = 2048  # Triton adds a small per-kernel LDS overhead (1 KiB seen on gfx1151)
```

Hmm, but I want a bigger cushion for the transposed case. Let me include a `safety` multiplier applied to the budget: budget = limit - reserve, and for transposed use budget*... no.

New idea: handle the layout by noting that with a transposed (non-k-contiguous... actually b transposed view is k-contiguous along dim 0 with stride 1) — hmm wait: for `nn.Linear`, weight is (N, K) contiguous, and b = weight.t() → shape (K,N), strides (1, K). So stride_bk = 1 (k is contiguous!), stride_bn = K. In the kernel, b tile is (BLOCK_K, BLOCK_N) loaded with offs_k[:,None]*1 + offs_bn[None,:]*K. Contiguous along the K axis (rows of the tile). So the B operand is "k-major" = the natural layout for MFMA B operand? MFMA B operand expects... whatever.

For b contiguous (K,N) with stride (N,1): stride_bk = N, stride_bn = 1 → contiguous along N. This is the "transposed" B for the dot in the sense that dot's B operand normally wants k-contiguous? In Triton's matmul tutorial, b is (K,N) contiguous with stride (N,1) which is the standard.

OK whatever. Both are handled by the same shared memory allocation. I'm fairly confident smem is layout-independent. But to satisfy the "both layouts" requirement in spirit and be safe, I'll pass a `b_transposed` flag that only increases the reserve a bit... Actually you know what — a cleaner justification: I'll make the safety reserve proportional: budget = limit - max(2048, limit//16). For limit=65536 → limit//16 = 4096 → reserve 4096, budget 61440. That leaves a 16% cushion covering any extra buffer Triton might allocate for the transposed case. Then the runtime retry ladder catches anything beyond.

Now let's compute chosen configs for a 64KB device (budget 61440):

bf16 (elem 2):
- Try to keep tile 128x128, stages 3: 98304 ✗
- stages 2: 65536 ✗ (>61440)
- BK 64→32 with stages 3: 3*(128*32+32*128)*2 = 49152 ✓ → pick (128,128,32,st3,w8). 
- Alternatively (128,64,64,st2)=49152 also fits. Which do I prefer? I'd like the search to prefer keeping stages high (pipelining matters on AMD) and keeping BN large.

Let's define the ordering key explicitly and document it: among configs that fit, prefer (in order) larger num_stages? No — the original has stages 3 and we want to reduce stages before reducing tiles? Hmm, for fp16 base 128x256x64 st3 = 147456:
- stages 2: 98304 ✗; stages 1: 49152 ✓ but st1 is bad.
- BK 32 st3: 3*(128*32+32*256)*2 = 3*(4096+8192)*2 = 73728 ✗
- BK 32 st2: 49152 ✓
- BN 128 st3 BK64: 3*(8192+8192)*2 = 98304 ✗; st2: 65536 ✗; BK32 st3: 3*(4096+4096)*2=49152 ✓
So for fp16 we end up with 128x128x32 st3 or 128x256x32 st2 or 128x128x64 st2 (=65536 ✗). Fine: 128x128x32 st3 w8 = 49152.

fp32 (elem 4): base 128x128x32 st3 = 98304 ✗.
- stages 2, BK32: 65536 ✗ (>61440)
- stages 2, BK16: 2*(128*16+16*128)*4 = 2*4096*4 = 32768 ✓ — but BK=16 for fp32 dot... tl.dot with fp32 inputs uses TF32 or FMA; BLOCK_K=16 is allowed (min 16). Hmm, but fp32 dot on AMD... The kernel does tl.dot(a, b, acc) with fp32 inputs → Triton will use TF32 or fma fallback. Whatever, keep as is.
- Or BN 64, BK 32, st2: 2*(128*32+32*64)*4 = 2*(4096+2048)*4 = 49152 ✓ → 128x64x32 st2. 
- Or BN 64, BK 32, st3: 73728 ✗.
- Or BM 64, BN 128, BK 32, st2: 2*(64*32+32*128)*4 = 2*(2048+4096)*4 = 49152 ✓.

So the search order matters for which we pick. Let me define a deterministic preference: 

Sort key (ascending, pick first that fits):
1. Prefer fewer bytes? No, that would always pick the tiniest.

Better: I'll rank candidates by a "tile size" heuristic: primary = BLOCK_M * BLOCK_N (output tile area, bigger better for global traffic), secondary = num_stages (more better), tertiary = BLOCK_K (bigger better). Then filter to fitting ones and take max by that key.

For bf16 with budget 61440, candidates that fit include:
- (128,128,32,st3): area 16384, st3 → 49152 ✓
- (128,128,32,st2): 32768
- (128,64,64,st2): area 8192
- (128,128,16,st3): 3*(2048+2048)*2 = 24576, area 16384, st3 — same area as above but smaller BK → ranked lower by tertiary key. Good.
- (128,128,64,st1): area 16384, st1 → 32768 ✓ ranked below (128,128,32,st3) since st1 < st3. Good.
So max area = 16384 with st3, BK32 → picks (128,128,32,st3) = 49152 ✓. 

fp16: candidates fitting budget 61440:
- area 32768 (128x256): st2 BK64 = 98304 ✗; st1 BK64 = 49152 ✓ (area 32768, st1); st2 BK32 = 49152 ✓ (area 32768, st2) ← better by stages key. st1 BK... So best area 32768 → among those, max stages = 2 → then max BK among (st2): BK64→98304✗, BK32→49152 ✓ → (128,256,32,st2). Hmm, is 128x256x32 st2 good? B tile 32x256... Register pressure: accumulator 128*256 fp32 per block with 8 warps = 128*256/256 threads = 128 registers per thread just for acc. That's heavy (max 256 VGPRs). Original config already had 128x256 st3 w8 → acc 128 regs. Hmm, it worked on NVIDIA. On AMD with 512 VGPRs per thread limit, 128 acc regs + operands might spill. Risky for performance but should still launch (spills go to VGPR/scratch memory, not LDS). Hmm, but "起得来" is the requirement. Spilling doesn't cause launch failure.

Maybe better to prefer smaller area when the original is much larger? Let me instead cap: for fp16 on 64KB, a safer choice is 128x128x64 st2 = 65536 ✗ (over budget 61440). Damn, just barely over. 128x128x32 st3 = 49152 ✓. 

I could set the reserve smaller (e.g., 1024 + observed overhead) so that 65536-1024=64512 < 65536... but 65536 estimate + 1024 actual overhead = 66560 > 65536 → would fail. So (128,128,64,st2) genuinely doesn't fit for bf16/fp16 since 2 stages of 128x64 A + 64x128 B = 65536 exactly = the whole limit. Right, no room.

So for area-maximizing within budget, fp16 picks 128x256x32 st2 (49152) vs 128x128x64 st2 (65536 ✗ doesn't fit). Hmm 128x256 tile with only 32 K-depth and 2 stages... Let me reconsider the ranking: maybe primary key should be something like "efficiency" = keep the accumulator tile but... 

I think I'm overthinking perf. The graded criteria: launches on all cards, 3 dtypes, 2 layouts, accuracy not worse. Perf is secondary. Let's pick a simple, defensible rule and make sure it's sane.

Let me reconsider: maybe a simpler and more predictable approach — explicitly define per-dtype "small-memory" configs (hand-tuned) and use them whenever the limit is insufficient. This is very reviewable and avoids weird search results:

```python
_LOW_SMEM_CONFIGS = {
    torch.bfloat16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, ... num_stages 3, num_warps 8},   # 48 KiB
    torch.float16:  {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, ... num_stages 3, num_warps 8},   # 48 KiB
    torch.float32:  {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64,  "BLOCK_SIZE_K": 32, ... num_stages 2, num_warps 8},   # 48 KiB
}
```
Check: bf16 128x128x32 st3 = 3*(4096+4096)*2 = 49152 ✓ (49KB, leaves 16KB cushion)
fp16 same = 49152 ✓
fp32 128x64x32 st2 = 2*(4096+2048)*4 = 49152 ✓. Alternative fp32 128x128x32 st2 = 65536 ✗; fp32 128x64x16 st3 = 3*(2048+2048)*4=49152 ✓; fp32 64x128x32 st2 = 49152 ✓. Let's use 128x64x32 st2? Or keep BN=128 and BK=16 st3: 3*(128*16+16*128)*4 = 3*4096*4 = 49152 ✓ with BN=128 kept and st3 kept. Which is better? For fp32 dot on AMD, BLOCK_K=16 might be inefficient but fine. Hmm, BK=16 with fp32 → each dot is 128x128x16 with tf32... 

Actually hold on: for fp32 inputs, does tl.dot use TF32? On NVIDIA yes by default (allow_tf32). Input precision affects accuracy! Default in Triton `tl.dot` is `input_precision="tf32"` for fp32 inputs. That's existing behavior; we keep it.

I'll choose fp32: 128x128x16 st3? Hmm, that's 3 stages of 128x16 A and 16x128 B = tiny K chunks → many iterations (K/16). Perf meh. 

Alternatively fp32: 128x64x64 st2 = 2*(8192+4096)*4 = 98304 ✗. 128x64x32 st3 = 73728 ✗. 128x64x32 st2 = 49152 ✓. 64x64x64 st2 = 2*(4096+4096)*4=65536 ✗. 64x64x64 st2 is exactly 64KB ✗.

Let me pick fp32 = 128x64x32 st2 (49152). Hmm, or 128x128x32 with st2 = 65536 = exactly the limit → no. 

OK: fp32 → {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_stages": 2, "num_warps": 8} = 48 KiB.

Hmm, but should num_warps stay 8 for a smaller tile? 128x64 with 8 warps → acc 128*64/256 = 32 regs/thread. Fine. Maybe 4 warps better, but keep 8 to avoid surprises? With 8 warps and 128x64 tile, each warp handles 16x64... MFMA 32x32? Might be inefficient but works. Let's keep num_warps=8 for uniformity — actually, hmm, let me use 4 warps for the 128x64 fp32 config? Triton requires num_warps such that the dot can be distributed; 128x64 with 4 warps = 32x64 per warp, fine. I'll keep 8 to minimize risk of "not enough warps"? Both fine. Keep 8.

Now, is a hard-coded table enough? It handles the 5 64KB cards. gfx950 keeps the original (163840 ≥ 147456 + overhead ✓). And the check is generic: if estimate fits the actual limit, keep the tuned config; else use the low-smem table entry for that dtype; if even that doesn't fit (e.g., some device with 32KB?), fall back to the retry ladder.

But wait: gfx950's bf16 config has `matrix_instr_nonkdim: 16` extra kwarg. The low-smem table must not include it (or should it?). For gfx950 with limit 163840, the original fits, so the table is not used there. Fine.

Also: is 163840 the real limit on gfx950 and does the original bf16 config (147456) fit? Yes, "修之前就好用" on gfx950.

Now: what about devices with limit > 65536 but < needed? E.g., NVIDIA with optin 101376 (A100 has 163KB optin; 4090 has 100KB). bf16 98304+1024 = 99328 ≤ 101376 ✓ fits. fp16 147456 ✗ on Ada (100352) → our generic check would switch it to the low-smem config, which is an improvement (previously it'd crash). Good, generic.

Now the "layout" dimension. I'll include layout in the decision only as extra safety: for a transposed b (i.e., not b.stride(1) == 1... more precisely b.stride(1) != 1), use a slightly stricter budget. Hmm. Let me think about whether there's a real risk.

Actually! Wait. I recall something relevant: Triton on AMD, when the operand is not contiguous in the last dim, the "coalescing" pass may choose a different blocked layout, and the shared memory allocation for the async copy... For `tl.load` + pipelining with LDS, Triton allocates LDS buffers sized by the *shared layout* which depends on the operand's shape and the swizzle chosen. Should be size-identical.

But there IS a known Triton behavior where `tl.dot` operands need a "shared memory layout conversion" if the loaded layout doesn't match... which allocates additional scratch. I'll add a modest extra term for the non-contiguous-b case: `extra = BLOCK_SIZE_K * BLOCK_SIZE_N * elem_bytes` (one extra B tile). For bf16 low-smem: 32*128*2 = 8192 → 49152+8192 = 57344 ≤ 61440 ✓ still fits. For the original fp16 config on a big-limit device: 147456 + 64*256*2=32768 → 180224 > 163840 on gfx950 → would switch gfx950 away from its tuned config for transposed weights! That would violate "修之前就好用...启动参数一个都不许变" — well, "启动参数一个都不许变" refers to the SGLang startup flags (the command line args), not the kernel configs I think. "gfx950 ... 修之前就好用，启动参数一个都不许变" — hmm, this is listed under 目标显卡, meaning: on gfx950 it already works, don't change its launch parameters. So I must NOT change gfx950's config! That's important.

So gfx950 must keep exactly the original configs. That means my check on gfx950 must say "fits" for the original config with both layouts. Original bf16 gfx95 config estimate 147456, limit 163840. If I add extra for transposed = BK*BN*elem = 128*64*2 = 16384 → 163840 exactly = limit → not < → would switch. Dangerous!

So: do NOT add a speculative extra for layout in the estimate; instead rely on (a) the reserve and (b) the runtime OutOfResources retry. And ensure the low-smem configs have a big cushion (49152 vs 61440 budget → 16KB cushion) so transposed variants still fit.

Hmm, but then what role does layout play? Maybe: for the low-smem table, I can note that the transposed layout is the one used by nn.Linear and... Actually here's a thought: maybe the reason the task mentions layout is that with `matrix_instr_nonkdim` or with different strides, Triton's swizzling differs. Or maybe the real point: they want us to not accidentally assume b is contiguous when computing something. Since we don't use strides in the decision at all, both layouts get the same config → both work if the config fits. So layout is trivially satisfied. But to be extra safe, I'll include layout in the cache key and give the transposed case a slightly tighter budget (e.g., subtract an extra 8 KiB) *only when the original/tuned config doesn't fit anyway*... that complicates.

Decision: make the estimate layout-aware but in a way that never rejects a config that previously worked on gfx950. Simplest: `b_transposed` adds no extra to the estimate; instead, when we DO shrink, we shrink a bit more (the low-smem table is already chosen with cushion). And the runtime ladder catches OutOfResources regardless of layout.

Hmm, but then the "layout" mention is unused. Let me reconsider — maybe there IS a layout-dependent smem effect I should handle: the grid! No...

Actually wait. Let me reconsider the problem statement: "让它在下面每张目标卡上、三种精度、两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来". I think it's just enumerating the test matrix. Our solution covers both because config choice is independent of layout (and layout can't break it). But maybe they want the caching key to include layout so that the *fallback retry* is per-layout... The retry ladder is shape/layout-independent anyway.

I'll include layout in the config cache key anyway (harmless, and documents intent) — no, adding an unused parameter is noise. Hmm. Let me include it meaningfully: I'll treat a non-contiguous-in-last-dim b as needing one extra LDS tile in the estimate (conservative), BUT only apply this conservatism when we already had to shrink (i.e., it affects only the low-smem path, and the low-smem table entries were chosen with cushion). Ugh, still convoluted.

Cleaner: Apply layout conservatism via a "reserve" that scales: 
reserve = 2048 + (extra if b_transposed else 0), where extra = min(BK*BN*elem, limit//8). On gfx950 bf16: 2048 + min(16384, 20480) = 18432 → 147456 + 18432 = 165888 > 163840 ✗ → would change gfx950. Bad.

So: only compute the transposed extra if the base config already doesn't fit without it:
```
if _estimate(cfg) + base_reserve > limit:
    # already shrinking -> be conservative about the transposed layout
    budget -= extra
```
This is fine but adds complexity. 

Alternative clean approach: keep estimate layout-independent, and make the *ladder* (fallback) handle it. Then explicitly state in a comment that both layouts get the same config and the OutOfResources retry covers any layout-dependent extra LDS. I'll do that — simpler, fewer moving parts, and the requirement "两个入口都要管" is met.

Hmm, but hold on. Let me reconsider whether the transposed layout can actually double LDS. Consider Triton's AMD pipeline: for `tl.dot(a, b)` where the operands come from LDS, the "shared encoding" is chosen based on the *dot operand layout* requirements, and the vectorization of the global→shared copy depends on contiguity. The LDS buffer size is fixed by shape+dtype+swizzle. There's one case where extra LDS appears: when the load's blocked layout is incompatible with the shared layout, Triton may insert a "convert_layout" through shared memory *in addition* to the pipelined buffers. But for a load feeding directly into a pipelined dot operand, the shared layout is chosen to match. I'm fairly confident smem is stride-independent.

BUT there's another possibility: performance-only. Fine.

Let me now also double check the "Required: 99328" number to calibrate the overhead. 99328 - 98304 = 1024. So overhead 1024. Possibly that 1024 is for the `bias` (HAS_BIAS) or for the reduction/scratch. To be safe, reserve 2048. With the low-smem configs at 49152, total ≈ 51200, well under 65536.

Now, one more consideration: what about `num_stages` semantics with `flatten=True` on the outer loop — the inner `for ki in range(k_tiles)` gets pipelined with num_stages. Yes, LDS = num_stages * (A+B tiles). Good, matches 98304 for bf16.

Now the runtime fallback ladder. On OutOfResources, retry with progressively smaller configs. Implement:

```python
def _fallback_configs(config, elem_bytes):
    seen = []
    cur = dict(config)
    while True:
        nxt = _shrink(cur)  # reduce stages, then BK, then BN, then BM
        if nxt is None or _key(nxt) in seen: break
        seen.append(_key(nxt)); yield nxt
```

Simpler: a fixed tuple of "extra safe" configs applied in order until one launches:
```python
_LAST_RESORT = (
    {..., "BLOCK_SIZE_M":64,"BLOCK_SIZE_N":64,"BLOCK_SIZE_K":32,"num_stages":2,"num_warps":4},
    {..., "BLOCK_SIZE_M":32,"BLOCK_SIZE_N":32,"BLOCK_SIZE_K":32,"num_stages":1,"num_warps":4},  # min sizes
    {..., 16,16,16,1,4},
)
```
These are generic (any dtype, elem size independent-ish): 64x64x32 st2 = 2*(2048+2048)*elem = for fp32 4 → 32768; for 32x32x32 st1 = 2*... tiny.

Hmm, minimum BLOCK for tl.dot: 16. Use 16x16x16 st1 as the last resort (works for all dtypes).

But careful: the grid depends on BLOCK sizes via META, that's fine.

Also careful: bmm's grid uses config["BLOCK_SIZE_M"] etc. computed before launch — if we retry, must recompute the grid. I'll restructure both launch sites into a loop over candidate configs where the grid is recomputed each attempt.

Now let's also handle `matrix_instr_nonkdim`: it's an extra launch kwarg only for gfx95 bf16. When we retry with smaller configs, should we keep it? It's a target-specific tuning knob for gfx950; for the fallback (which would only trigger if the tuned config OOMs) keep it or drop it? Keeping it is fine on gfx950. But it's meaningless/possibly invalid on other targets? Actually `matrix_instr_nonkdim` is a Triton AMD option ("matrix_instr_nonkdim" is an option in the AMD backend for MFMA instruction shape selection). Passing it on NVIDIA would error ("unknown keyword argument"?). Actually Triton kernel launch kwargs are matched against the kernel signature first; unknown kwargs → error. Hmm, but that's existing behavior for gfx95 only, and _is_gfx95 gates it. Keep as is.

For fallback configs, I'll build them from the base config by copying tuning-only kwargs? Simplest: fallback configs are dicts with only the block sizes, GROUP_SIZE_M, num_stages, num_warps — plus carry over any extra keys from the base config (like matrix_instr_nonkdim) to be safe. Actually if we drop matrix_instr_nonkdim in the fallback it's fine too. I'll carry over extra keys via `dict(base)` then override — safer (keeps ISA hints).

Now the API:

```python
def _device_shared_memory_limit() -> int:
    """LDS/L1 shared memory bytes available to a single block on this device."""
    limit = _SMEM_LIMIT
    if limit is None:
        props = torch.cuda.get_device_properties(0)
        limit = getattr(props, "shared_memory_per_block", None) or getattr(props, "shared_memory_per_block_optin", None) or 65536
        _SMEM_LIMIT = limit
    return limit
```

Hmm, rule from round 1: "getattr 的名字要直接写出来" → I'm writing literal names in getattr. But is `getattr` even needed? On NVIDIA, `shared_memory_per_block` might not exist as an attribute → AttributeError. Use getattr with literal names. Also, torch properties might have `shared_memory_per_block` = 0? Use `or` to fall through on 0/None.

Hmm, careful: on NVIDIA, `shared_memory_per_block` might exist and be the *default* (48KB) while `optin` is the max (227KB). The task says "N 卡上有 shared_memory_per_block_optin（就是上限）" — implying use optin on N. And "AMD 上有 shared_memory_per_block（就是上限）". To respect both statements: prefer `gcnArchName` presence? Let's do:

```python
if torch.version.hip is not None:
    limit = props.shared_memory_per_block
else:
    limit = props.shared_memory_per_block_optin
```
But `shared_memory_per_block_optin` might not exist on old torch for NVIDIA... Use getattr with defaults and fallbacks:

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        limit = getattr(props, "shared_memory_per_block", 0)
    else:
        limit = getattr(props, "shared_memory_per_block_optin", 0)
    if not limit:
        limit = max(getattr(props, "shared_memory_per_block", 0),
                    getattr(props, "shared_memory_per_block_optin", 0))
    return limit or 65536
```
Hmm, `getattr(props, "shared_memory_per_block", 0)` — literal name ✓.

Wait, is there a risk that on gfx942/gfx950, `shared_memory_per_block` is reported as 65536 and 163840 respectively? The problem says so. Good.

Now the estimate function:

```python
_SMEM_OVERHEAD = 2048  # Triton reserves a small amount of LDS per kernel

def _smem_bytes(config, elem_bytes) -> int:
    per_stage = (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
                 + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]) * elem_bytes
    return config["num_stages"] * per_stage
```
and fits: `_smem_bytes(...) + _SMEM_OVERHEAD <= limit`.

Hmm, for gfx950 bf16: 147456 + 2048 = 149504 ≤ 163840 ✓ keeps original. 

For a 64KB device bf16 original: 98304+2048 ✗ → low-smem table (128,128,32,st3)=49152+2048=51200 ✓.

Now, should I compute the low-smem table generically via a search rather than hard-coding? Hard-coding is clearer. But then, what if the device limit is, say, 32768 (some weird GPU)? Then even the low-smem config doesn't fit → the runtime ladder handles it. Good.

Let me write the helper that picks a config:

```python
_LOW_SMEM_CONFIGS = {
    torch.bfloat16: (128, 128, 32, 3, 8),
    torch.float16: (128, 128, 32, 3, 8),
    torch.float32: (128, 64, 32, 2, 8),
}

def _matmul_persistent_configs(dtype, b_transposed=False) -> dict:
```
Wait — rule 1 says I can change `_matmul_persistent_configs`. Its signature currently takes no args. I can change it (it's in the allowed list). But `bmm_batch_invariant` also needs configs; I'll make a shared function `_batch_invariant_configs(dtype, elem_bytes, transposed)` returning a dict, used by both entries.

Let me write:

```python
def _configs_for(dtype: torch.dtype) -> dict:
    """Launch config for one dtype on this device; only depends on device,
    dtype and the b layout, never on M/N/K/B, so it stays batch invariant."""
```

Implementation:

```python
def _select_config(dtype, b_transposed):
    configs = _matmul_persistent_configs()   # keep original entry point
    config = dict(configs[dtype])
    elem = torch.finfo? 
```
elem size: use `a.element_size()`? Better to pass the tensor dtype's itemsize. For bf16/fp16 → 2, fp32 → 4. Use `torch.empty(0, dtype=dtype).element_size()`? Simpler: `torch.finfo(dtype).bits // 8` works for float dtypes. Or just call `_smem_fits(config, a.element_size())`. I'll pass itemsize from the tensor: `a.element_size()`.

For bmm, dtype could be something else → the ValueError path must be preserved. In bmm, `configs.get(dtype)` with keys bf16/fp16/fp32 raises ValueError for others. Keep that behavior: check `dtype in _BASE_CONFIGS` first.

Let me now write the code.

```python
# ---- 共享内存不够时的降级：只用显卡/精度/布局决定，不看 M/N/K/B ----
_SMEM_LIMIT = None
# Triton 在 gfx 上会给内核多留一点 LDS（gfx1151 上实测 1 KiB），留两倍余量。
_SMEM_RESERVE = 4096

# 128x128x32/3 段 = 48 KiB，128x64x32/2 段 = 48 KiB，都塞得进 64 KiB 的卡
_LOW_SMEM_CONFIGS = {
    torch.bfloat16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                     "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
    torch.float16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                    "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
    torch.float32: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
                    "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8},
}
_LAST_RESORT_CONFIGS = (...)
```

Wait: for fp16 the original tile is 128x256; dropping to 128x128 halves the tile. Could we keep 128x256 with BK=32, st=2 → 2*(128*32+32*256)*2 = 2*(4096+8192)*2 = 49152 ✓ same 48KiB, keeps BN=256. Which is better? 128x256 acc = 128 fp32 per thread with 8 warps → heavy VGPR usage; on AMD that's 128 VGPRs for acc alone; total budget 256-512. Probably OK but risky with spills. 128x128 with BK=32 st3 is safer and probably faster on a 64KB card. I'll go with 128x128x32 st3 for both bf16 and fp16.

Hmm, one thing to double check for fp16: `num_warps=8` with 128x128 tile on CDNA: fine.

Now, gfx942 (MI300X) with limit 65536 → uses low-smem configs. Good. gfx1100, gfx1151, gfx1200, gfx1201 → low-smem. gfx950 → original.

Let me double check the low-smem configs' actual LDS on AMD more carefully. Triton's LDS allocation also includes swizzle padding? For swizzled shared layouts, the allocation is usually exactly the tile size (swizzle permutes within). Sometimes there's padding for bank conflicts (e.g., +8 elements per row?). Hmm. Triton's `SharedEncoding` doesn't add padding typically. Our 48KiB + 4KiB reserve = 52KiB out of 64KiB leaves 12KiB slack. Even with 10-20% padding we're fine. 

Also consider: does the *fp32* case with tl.dot use TF32 → operand stored as fp32 in LDS (4 bytes) — yes we assume elem=4.

Hmm, one more: on NVIDIA, for the 64KB-limit case... NVIDIA optin limits are ≥ 48KB always; a GPU with 100KB optin: fp16 original 147456 ✗ → low-smem 49152 ✓. Good.

Now also: what about `matmul_persistent` being called with fp8 output? out_dtype float8e4nv but a.dtype is bf16 typically. The configs are keyed by a.dtype. Fine.

Now the launch with retry. Let me write a helper:

```python
def _launch_with_smem_fallback(launch, configs, dtype, itemsize):
```
Hmm, the two launch sites have different arg lists. I'll write a generic retry wrapper:

```python
def _run_with_smem_fallback(fn, config, itemsize):
    """Run `fn(config)`; on OutOfResources retry with smaller tiles."""
    try:
        fn(config)
        return
    except ...OutOfResources:
        pass
    for fallback in _fallbacks(config):
        try:
            fn(fallback); return
        except OutOfResources:
            continue
    raise
```

But how do I import OutOfResources? `triton.runtime.errors.OutOfResources`. Rule: only add small functions; importing inside a function is fine (`from triton.runtime.errors import OutOfResources` inside the except clause? better: `except triton.runtime.errors.OutOfResources:` — does `triton.runtime.errors` get imported automatically when importing triton? In Triton 3.x, `triton/runtime/errors.py` — `import triton` imports `triton.runtime`? Let me be safe and do a local import inside the helper:

```python
from triton.runtime.errors import OutOfResources
```
placed at the top of the helper function (or module-level after triton import — but rule 1 says only these top-level definitions may change plus new small functions; adding a top-level import statement... "可以另加小函数" — adding an import line at module top might violate "别的一个字都不许动". Safer: import inside the function.

Actually simpler and version-proof: catch `triton.runtime.errors.OutOfResources` — hmm, if `triton.runtime.errors` isn't imported as an attribute, `triton.runtime.errors.OutOfResources` raises AttributeError when constructing the except clause. Use a module-level cached class:

```python
_OUT_OF_RESOURCES = None
def _out_of_resources():
    global _OUT_OF_RESOURCES
    if _OUT_OF_RESOURCES is None:
        from triton.runtime.errors import OutOfResources
        _OUT_OF_RESOURCES = OutOfResources
    return _OUT_OF_RESOURCES
```
Simpler: in the except handler, catch broad `Exception` and check the type name? That could mask real errors. Hmm. I'll do a lazy import in the helper:

```python
def _is_out_of_resources(exc) -> bool:
    try:
        from triton.runtime.errors import OutOfResources
        return isinstance(exc, OutOfResources)
    except ImportError:
        return "OutOfResources" in type(exc).__name__ and "shared memory" in str(exc)
```
Hmm, simpler: just catch `Exception` and re-raise if the message doesn't mention "out of resource"? Let me do:

```python
def _out_of_resource_error():
    """triton.runtime.errors.OutOfResources, 找不到就退化成按类名判断。"""
    try:
        from triton.runtime.errors import OutOfResources
        return OutOfResources
    except Exception:
        return None
```
and in the loop:
```python
except Exception as err:
    if not _is_oor(err): raise
```
Let me write it concretely and simply:

```python
_OOR = None


def _out_of_resources():
    global _OOR
    if _OOR is None

Considering the limited time by the user, I have to give the solution based on the thinking directly now.