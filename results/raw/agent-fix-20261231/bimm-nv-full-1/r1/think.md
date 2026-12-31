We need to modify only the three top-level definitions, add helper functions allowed. Need config selection depending on device, dtype, layout (b contiguous vs b transposed view). Cannot depend on M,N,K,B. Must keep sm80/sm90 params unchanged. For sm86/sm89 reduce shared memory. Also catch OutOfResources fallback.

Shared memory estimation for matmul: A tile BLOCK_M x BLOCK_K x dtype_size x stages + B tile BLOCK_K x BLOCK_N x dtype_size x stages. For fp16 128x256x64: (128*64 + 64*256)*2*3 = (8192+16384)*2*3 = 147456... that's more than 106496. Hmm. Actually Triton may share/reuse? Reported 106496. Let's compute: stages... maybe num_stages counted differently. (128*64*2 + 64*256*2) * ... hmm 24576*2 = 49152 per stage, *3 = 147456. Not 106496.

Maybe Triton reduces. Whatever — better approach: compute a conservative estimate ourselves, or simply catch OutOfResources and retry with reduced config. That's robust and allowed ("可以接住"). But rule says "启动参数只能由显卡、精度、布局决定" — retry loop with deterministic fallback list is fine since the choice depends only on device/dtype/layout.

Simplest robust design: a helper that builds candidate config list ordered (first = original for sm80/90, then progressively smaller) and tries launch, catching OutOfResources. Determinism preserved because choice is a function of device/dtype/layout only.

Layout: b is transposed view means b.stride(1) == 1? Actually nn.Linear weight is (N, K) and used as b with shape (K,N)... In the matmul, b shape (K,N). nn.Linear weight shape (out_features, in_features) = (N,K), and b = weight.t() gives shape (K,N) with stride (1,K). So "b 连续存放" means b.stride(1)==1, and transposed means b.stride(0)==1. Layout matters for shared memory? Shared memory usage per stage is same bytes regardless of stride. But vectorization/pipelining may differ... Actually Triton shared memory allocation depends on the tile shapes and dtype and num_stages, plus possibly swizzling. Strides don't change it. But the task demands layout influence, presumably because transposed B loads may require more shared memory or different padding? Hmm. In reality, for transposed B, Triton may need extra... Let's just honor the requirement: treat layout as an input, and possibly use slightly different (smaller) configs for the transposed case to be safe. But "结果不许变差" — smaller tiles = same math, fp32 accumulation, fine.

But careful: changing BLOCK sizes changes nothing numerically here? Accumulation order over K: BLOCK_K changes order of the tl.dot accumulation (accumulator chained per k-tile). fp32 accumulation across k-tiles: with BLOCK_K=32 vs 64, the sum order differs → different rounding. Rule says error at most 1.2x vs float64 reference, so fine. And batch invariance is preserved since it doesn't depend on M,N,K,B... but wait: it does depend on nothing else. Good.

Now let's design shared memory budget helper.

Estimate: smem_bytes ≈ num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size. For fp16 128x256x64, stages 3: 3*(8192+16384)*2 = 147456 > 106496 actual required 106496. So estimate overestimates by ~38%. Hmm, Triton probably doesn't multibuffer both operands fully, or it reuses. Let's figure: 106496. Suppose A multibuffered 3 stages: 128*64*2*3 = 49152; B: 64*256*2*3 = 98304 → 147456. Not.

Maybe num_stages applies as num_stages-1 buffers for one operand... Let's try: A*2 buffers? Hmm. 106496 - let's factor: 106496 = 1024*104 = 2^15 * 3.25... 106496/2 = 53248 elements. /3 = 17749.33 not integer. So not simply 3 stages of both. /4 = 26624 elements. Hmm 26624 = ? A+B elements per stage = 128*64+64*256=24576. 26624-24576 = 2048. Hmm.

Try stages counted with pipelining = num_stages for one operand and 2 for other? 2*8192+... eh.

Alternatively Triton's actual layout uses padding for swizzle. Hard.

Better: don't estimate; rely on catching OutOfResources. The health check says "体检过了以后" — they compile with our launch code on each target card and report shared memory. If we rely on try/except, the health check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — but they have no GPU ("不用显卡")? They said 体检 without GPU: compile targeting each arch presumably via triton compile with target. If our code does try/except at launch, that requires actual launch... They said "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — implies our code should expose a deterministic config choice function that they call? But they only see the three top-level defs. Hmm, risky.

Maybe safer: make the config choice purely deterministic based on device properties (queried via torch.cuda.get_device_properties — but "不用显卡"? Contradiction... they say 不用显卡 but rule 5 says query torch.cuda.get_device_properties(0). Maybe they simulate by monkeypatching). To be safe, provide explicit deterministic selection based on device props (sm arch + shared memory limit + dtype + layout), with a static shared-memory estimator, AND keep try/except fallback as a safety net.

But if estimator is wrong (conservative), we might pick a config smaller than needed on sm80/90 — not allowed (params must not change on those). So estimator must be accurate enough to pass original configs on sm80/90 and reject the fp16 config on sm86/89.

Let's derive an accurate model. Known data point: fp16, BM=128,BN=256,BK=64, stages=3, warps=8 → 106496 on SM89 (Triton 3.7.1). Target 3.8.0 may differ but let's assume similar.

Let's model: Triton pipeliner allocates shared memory buffers for loads in the loop. Number of buffers = num_stages for A and B typically (cp.async multibuffering) → 3*(128*64*2 + 64*256*2) = 147456. Too big. Actual is 106496.

Maybe on SM89 with TMA-less, Triton uses num_stages for A but only... Let's solve: suppose buffers = s for A, t for B: 2*(s*8192 + t*16384) + overhead = 106496. With s=t=2: 2*(16384+32768)=98304, plus 8192 overhead = 106496. Interesting! 98304 + 8192 = 106496 exactly. Hmm what's 8192 overhead? Could be the C store buffer or barrier/scratch. Or s=2,t=2 with padding.

Alternatively 106496 = 2*(128*64*2)*... let's check other hypothesis: total = stages*(A+B) where stages effectively 2 → 98304, plus 8192 for something.

Another: bf16 config 128x128x64 stages 3: model A: 2*(8192+8192)*2 = 65536 + overhead. fp32: 128x128x32, stages3: elems per stage = 128*32+32*128=8192, *4 bytes = 32768/stage.

Hmm the overhead 8192 might be alignment padding to 128B... 98304 is multiple of 128. Not.

Let me consider Triton's actual smem accounting includes "shared memory for epilogue"? The accumulator is in registers.

Alternatively, maybe smem = num_stages * (BM*BK + BK*BN) * elemsize but with BK effective... no.

Let me reconsider: perhaps Triton 3.x pipeliner uses num_stages buffers only for the operand that... Actually in Triton's AsyncCopy global->shared lowering, the number of buffers = num_stages for both, but shared memory "MultiBuffered" might be reduced when the loop trip count... unknown.

Rather than model exactly, we can use a conservative model and verify: model smem = num_stages*(BM*BK + BK*BN)*elem + 8192? For fp16: 3*24576*2=147456+8192 = 155648. Would reject even on H100 (232448? no, 155648 < 232448 fine) but on A100 166912 ok. Hmm it would reject fp16 config on sm89 (155648 > 101376) good, and accept on 80/90 good. For bf16 config: 3*(8192+8192)*2 = 98304 + 8192 = 106496 → that's > 101376! So bf16 would also be rejected on 4090. Is bf16 config actually failing on 4090? Model says required 106496 (same as the fp16 number if actual formula matches this). Interesting coincidence: the error message's number 106496 equals exactly my "conservative bf16 model". Hmm coincidence.

Let's test the model with actual known Triton behavior: I recall for a 128x128x64 bf16 matmul with 3 stages, shared mem ~ 98KB. Hmm.

Let me instead directly reason: the reported failure is for fp16 128x256x64 requiring 106496. The user says only "内核一启动就报共享内存不够" for both kernels — but the concrete error is the FP16 config. Possibly bf16/fp32 configs are fine (98304ish < 101376). So actual usage: bf16 (128,128,64,s3) ≈ maybe 65536+something; fp32 (128,128,32,s3) ≈ 32768*? .

Let's assume actual formula: smem = (BM*BK + BK*BN) * elem * min(num_stages, 2)? bf16: 16384*2*2=65536. fp16: 24576*2*2 = 98304 ≠106496.

Try smem = num_stages*(BM*BK)*elem + (num_stages)*(BK*BN)*elem ... same.

Let's factor 106496 = 2^7 * 832 = 106496/128 = 832. 832 = 2^6*13. So 106496 = 8192*13. Hmm 13*8192. Interesting. fp16: elements = 53248 = 13*4096. A tile = 8192 elems, B tile = 16384 elems. 53248 = 16384*3 + 8192*0.5? 16384*3=49152; 53248-49152 = 4096. So B multibuffered 3 stages (49152 elems = 98304 bytes) + 8192 bytes extra = A 2 buffers of... A tile 8192 elems =16384 bytes; 8192 bytes = half of A tile? Or A tile as int8? Hmm.

Alternatively B: 3 buffers of 16384 elems*2 = 98304; A: 8192 bytes... A tile could be stored... hmm.

Or: A 2 buffers of 128x64x2 = 32768, B 2 buffers... no.

Let's consider padding for swizzling: Triton pads shared memory rows for bank conflict avoidance? For MMA layout with swizzle, no padding needed.

Alternatively the 106496 includes a "shared memory for the reduction/scratch" for tl.dot? No.

Given uncertainty, the try/except approach is the safest: it guarantees "起得来" on all cards regardless of model errors, and doesn't change sm80/90 params as long as the first candidate is the original config and the estimator doesn't wrongly reject. But if the estimator wrongly rejects on sm80/90 we violate "启动参数一个都不许变".

Solution: make the deterministic choice NOT based on an estimator for sm80/90 — i.e., for those archs, use the original config unconditionally (no estimator). For sm86/89, use a precomputed table chosen offline (hardcoded fallbacks known to fit 101376). Then no estimator needed at all, and try/except as last-resort safety.

That satisfies: sm80/90 unchanged; sm86/89 get configs guaranteed to fit.

What configs fit in 101376 on sm86/89 for each dtype/layout? Using conservative model smem ≈ num_stages*(BM*BK + BK*BN)*elem + 8192 (over-estimate ~ maybe). Let's pick safe ones:

bf16 (128,128,64,stages 3): conservative 106496 > 101376 → risky. Reduce: options:
- (128,128,64) with num_stages=2: 2*(8192+8192)*2 + 8192 = 73728. Safe.
- (128,128,32) stages 3: 3*(4096+4096)*2+8192 = 57344. Safe.

fp16: (128,256,64) s3 → reduce to (128,128,64) s3? conservative 106496 borderline. Use (128,128,64) s2 → 73728, or (64,256,64) s3: 3*(4096+16384)*2+8192=106496 again... funny. Use (128,128,64) stages=2? Actually the real Triton requirement for (128,128,64) s3 bf16 is likely ~98304 or 65536, under limit. But conservative pick safer.

fp32 (128,128,32) s3: 3*(4096+4096)*4 + 8192 = 106496 by my model — again coincidentally! Wow, my model gives 106496 for both. Interesting: (BM*BK+BK*BN)*elem = 128*64*2+64*256*2 = 49152 vs fp32 8192*4=32768 vs bf16 16384*2=32768. Hmm fp32 per stage = 32768 too, times 3 = 98304 + 8192 = 106496. And fp16 per stage 49152*3=147456. So the 106496 matches bf16/fp32 per-stage 32768 *3 + 8192, but the error was reported for the fp16 config which has 49152/stage. So my model's "+8192" coincidence is meaningless for fp16.

So actual fp16 requirement 106496 vs model 147456 → real is 72% of naive. Ratio 106496/147456 = 0.722. Hmm 147456*0.722. If actual = A*1 + B*... Let's solve assuming A has a buffers, B has b buffers: 2*(a*8192 + b*16384) = 106496 → a*8192 + b*16384 = 53248. b=3 → 49152, a*8192=4096 → a=0.5. b=2 → 32768, a*8192 = 20480 → a=2.5. Neither. With padding? Suppose A stored with padding p: hmm.

Maybe there's also the "epilogue" storing C? C is stored directly from registers, but Triton might route through shared for layout conversion? Not typically.

Could Triton use 106496 = 104KB with 8KB reserved for barriers/descriptors? Then main = 98304 = 2*(8192+16384)*2 → a=b=2. So num_stages=3 → 2 buffers (num_stages-1)! That's the classic pipelining: num_stages-1 buffers for loads plus 1 in registers? Actually Triton's software pipeliner with num_stages=N allocates N-1... hmm, typically N buffers. But with "flatten=True" loop and cp.async, maybe N-1 shared buffers + current stage in registers.

Test hypothesis smem = (num_stages-1)*(A+B)*elem:
- fp16: 2*24576*2 = 98304. Reported 106496 = 98304 + 8192. Extra 8192 could be... hmm 8192 = 128*64 bytes? Or 1 tile of int8.

Whatever. Let's just use model: smem ≈ (num_stages) * (BM*BK + BK*BN) * elem * 0.75 ... too hacky.

Decision: hardcode per-arch fallback tables, no estimator, plus try/except chain. That's fully robust.

But "体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — they compile with the chosen params. Hardcoded table works fine: they'll get params for sm86/89 = fallback, sm80/90 = original.

Now, does the layout matter for sm86/89 fallback? The requirement says config may depend on layout. Let's make it: for transposed B (b.stride(0)==1, i.e., b is a column-major/t() view), use slightly more conservative config? Actually the reason layout matters: for a transposed B, loads along N are strided → Triton can't vectorize as well and may need extra shared memory or fall back... Honestly shared memory is same. But to honor "两种布局都要起得来" and to be safe, I'll differentiate: transposed layouts get a config with smaller BLOCK_N or fewer stages. It's allowed (only "不许变差" numerically, and it's fine).

Actually careful: smaller tiles for transposed B could hurt perf but correctness fine. Let's design fallback tables.

Let me define fallback candidates ordered from largest to smallest, all fitting well under 101376 conservatively (naive model num_stages*(...)*elem ≤ ~98304):

Candidate list (naive smem = stages*(BM*BK + BK*BN)*elem, must be ≤ ~98304 to be safe given model uncertainty of ~+8192 overhead... hmm the real is less than naive, so naive ≤ 98304 is safe if overhead small).

Actually let's just use naive model and require naive + 8192 ≤ limit.

For limit 101376 (sm86/89): naive ≤ 93184.

bf16 (elem=2, per-stage-bytes = (BM*BK+BK*BN)*2):
- Original (128,128,64,3): 98304 → too big by this rule. Next: stages=2 → 65536. ✓. Or (128,128,32,3): 3*(4096+4096)*2=49152 ✓.
Pick (128,128,64) num_stages=2 for bf16 contiguous; for transposed maybe (128,128,32) stages 2? Let's keep simple: transposed gets (128,128,32,stages=3): 49152 — hmm which is better? Just define.

fp16 (elem=2): original (128,256,64,3)=147456. Fallback (128,128,64,2)=65536 ✓; further (128,64,64,3)=3*(8192+4096)*2=73728 ✓; (64,128,64,3)= 3*(4096+8192)*2=73728.

fp32 (elem=4): original (128,128,32,3)=3*(4096+4096)*4=98304 → over 93184 rule but actual likely ~73728. Fallback: (128,128,32,2)=65536 ✓ or (64,128,32,3)...

To keep numerics closest to original, prefer reducing stages first then BLOCK_N.

Plan: fallback ladder (per dtype), each entry a full config; try in order, catching OutOfResources:

bf16:
1. (128,128,64, s2, w8)
2. (128,128,32, s3, w8)  → hmm order; keep 1 then (64,128,64,s3) then (64,64,32,s3)
fp16:
1. (128,128,64, s2, w8)
2. (128,128,32, s3, w8)
3. (64,128,64, s3, w4)? num_warps must be sensible; keep 8 or 4.
fp32:
1. (128,128,32, s2, w8)
2. (128,64,32, s3, w8)
3. (64,64,32, s3, w4)

And for transposed layout, start one notch smaller? Eh — I'll just apply the same ladder for both layouts but pick different first entry: contiguous uses the ladder above; transposed uses one step more conservative (e.g., bf16 (128,128,32,s2)). Honestly simpler: define ladder with a "layout" adjustment: transposed reduces BLOCK_N by half from the first candidate. Let me just write explicit tables.

Let me write helper:

```python
_SMEM_LIMIT_CACHE = {}

def _smem_budget(device) -> int:
    props = torch.cuda.get_device_properties(device)
    if getattr(torch.version, "hip", None) is not None:
        limit = int(getattr(props, "shared_memory_per_block", 0))
    else:
        limit = int(getattr(props, "shared_memory_per_block_optin", 0)) or int(getattr(props, "shared_memory_per_block", 0))
    ...
```

Then arch: for NVIDIA, `torch.cuda.get_device_properties(0).major/minor`? The rules say props has name, multi_processor_count, gcnArchName (AMD), shared_memory_per_block / optin. They didn't mention major/minor. Safer: detect AMD by torch.version.hip and gcnArchName; for NVIDIA use name string ("RTX 4090", "RTX 3090", "A100", "H100")? Fragile. Better: use shared memory limit itself as the discriminator: if limit >= 166912 (i.e. > 101376... ) Hmm: sm80=166912, sm90=232448, sm86/89=101376. So: if limit >= 160*1024 (=163840): sm80/sm90 → original config. Else (101376): fallback. That's clean and doesn't need arch names. And it's derived from device props only.

But H100's optin is 232448 (227KB) and A100 166912 (163KB) — both ≥ 163840. RTX: 101376. Good. Use threshold: keep original iff limit >= 139264 (136KB)? Let's use >= 163840 to be safely above 101376 and below A100's 166912. Fine. Actually also AMD gfx: shared_memory_per_block for gfx1100 is 65536; gfx942 65536/... For AMD, not a target but we should still not crash — the fallback ladder handles it.

Now also need: for the fallback path, use estimator? No—just try ladder with try/except.

But there's the "体检" concern: they compile with chosen params without GPU. With try/except approach, the chosen params come from the table (deterministic), so compile check works.

Now the launch code must remain parameter-identical. Let's write:

```python
def _matmul_config_candidates(dtype, b_transposed, smem_limit):
    base = _BASE_CONFIGS[dtype]
    if smem_limit >= _WIDE_SMEM_LIMIT:  # sm80 / sm90 : unchanged
        return [dict(base)]
    ...
```

Wait — careful: "sm_80（A100）…修之前就好用，启动参数一个都不许变". With threshold ≥163840 they get original. Good.

Define base configs once, shared between the two entry points (they were duplicated; I can keep duplication or unify — unifying is fine, only three top-level defs change plus new helpers).

Now write helper for launching with retry:

```python
def _launch_with_fallback(kernel, grid, args, candidates, const_kwargs):
    for cfg in candidates:
        try:
            kernel[grid](*args, **const_kwargs, **cfg)
            return
        except triton.runtime.errors.OutOfResources:
            continue
    raise ... last
```

But grid depends on BLOCK_SIZE via META callable for matmul (grid(META) uses META). Fine — pass the callable grid; for bmm grid is computed from config, so pass a callable too or compute per config.

Careful with catching OutOfResources: import path triton.runtime.errors.OutOfResources — need to access; `triton.runtime.errors` may not be auto-imported attribute. Use try: from triton.runtime.errors import OutOfResources except ImportError: OutOfResources = () . Put at module level? Rules say only allowed to change those three top-level defs and add small functions. Adding a module-level try/except import is technically a top-level statement... Safer: do the import inside the helper function.

Also note: Triton may raise OutOfResources only at compile/launch; catching is fine. Also note first call also may raise other errors—don't swallow.

Also note: after catching, subsequent candidate must be a fresh compile — fine.

Let me now write code.

```python
_MATMUL_BASE_CONFIGS = {
    torch.bfloat16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
    torch.float16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
    torch.float32: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
}

# 101376 B 的消费级卡上限；A100 166912、H100 232448 都在这条线以上。
_WIDE_SMEM_LIMIT = 163840


def _smem_limit_bytes(device=None) -> int:
    props = torch.cuda.get_device_properties(device if device is not None else 0)
    if torch.version.hip is not None:
        limit = getattr(props, "shared_memory_per_block", 0) or 0
    else:
        limit = (getattr(props, "shared_memory_per_block_optin", 0) or getattr(props, "shared_memory_per_block", 0) or 0)
    return int(limit)


def _matmul_configs_for(dtype, b_transposed):
    base = _MATMUL_BASE_CONFIGS[dtype]  (KeyError -> ValueError)
    limit = _smem_limit_bytes(a.device)
    if limit >= _WIDE_SMEM_LIMIT:
        return [dict(base)]
    # sm86/sm89（以及其它 smem 小的卡）：只按 dtype/布局选，逐级降档
    ladder = ...
```

Ladder construction generic: generate from base by reducing stages then N then K? Let's build explicit list per dtype:

```python
def _fallback_ladder(dtype, b_transposed):
    step = ...
```

Simplest explicit:

```python
_SMALL_SMEM_LADDER = {
    torch.bfloat16: [
        (128, 128, 64, 2, 8),
        (128, 64, 64, 3, 8),
        (64, 64, 32, 3, 4),
    ],
    torch.float16: [
        (128, 128, 64, 2, 8),
        (128, 64, 64, 3, 8),
        (64, 64, 32, 3, 4),
    ],
    torch.float32: [
        (128, 128, 32, 2, 8),
        (128, 64, 32, 3, 8),
        (64, 64, 32, 3, 4),
    ],
}
```

Layout: for transposed b, prepend a more conservative candidate? e.g. for transposed, use ladder shifted by one? Let's define: transposed → start from second entry (more conservative) since strided B loads are less friendly. Actually shared memory for transposed B in Triton: when B is K-major... Hmm, for b with stride (1, K) i.e. b[k,n] at k*1 + n*K: loading a (BK, BN) tile: contiguous along k. Triton handles it; shared mem same size. I'll still make transposed use the conservative variant to differentiate as requested, and it's safe.

Let me define:

```python
def _config_candidates(dtype, b_transposed):
    base = _MATMUL_BASE_CONFIGS.get(dtype)
    if base is None: raise ValueError(...)
    limit = _shared_memory_limit()
    if limit >= _WIDE_SMEM_LIMIT:
        return [dict(base)]
    ladder = _SMALL_SMEM_LADDER[dtype]
    if b_transposed:
        ladder = ladder[1:]  # 转置视图的 B 载入更难排布，直接降一档
    return [{"BLOCK_SIZE_M": m, "BLOCK_SIZE_N": n, "BLOCK_SIZE_K": k, "GROUP_SIZE_M": 8, "num_stages": s, "num_warps": w} for (m,n,k,s,w) in ladder] or [dict(base)]
```

Hmm but if ladder[1:] has only 2 entries fine.

Wait: also need to consider that GROUP_SIZE_M=8 with BLOCK_SIZE_M... fine.

Now the launcher with retry:

```python
def _out_of_resources():
    try:
        from triton.runtime.errors import OutOfResources
    except Exception:
        return ()
    return (OutOfResources,)
```

Better: a helper `_is_out_of_resources(exc)`.

```python
def _launch_persistent(kernel, grid, positional, const_kwargs, candidates):
    errs = None
    for cfg in candidates:
        try:
            kernel[grid](*positional, **const_kwargs, **cfg)
            return
        except _OutOfResourcesTuple() as exc:  # ugly
```

Let's write:

```python
def _launch_with_smem_fallback(kernel, grid, positional, const_kwargs, candidates):
    try:
        from triton.runtime.errors import OutOfResources as _OOR
    except Exception:  # pragma: no cover
        _OOR = ()
    last_exc = None
    for cfg in candidates:
        try:
            kernel[grid](*positional, **const_kwargs, **cfg)
            return
        except _OOR as exc:
            last_exc = exc
            continue
    raise last_exc
```

`except ()` is valid in Python (empty tuple catches nothing). Good.

Now matmul entry: keep the same body but replace configs dict with candidates and use launcher. Note grid callable uses META — fine for both configs.

For bmm: grid depends on config's BLOCK sizes → compute per candidate inside loop. So restructure: compute candidates, and for each compute grid. Let me write a custom loop in bmm rather than generic launcher... but generic launcher takes grid; I can pass grid as a function of META for bmm too: grid = lambda META: (min(NUM_SMS, cdiv(M,META["BLOCK_SIZE_M"])*cdiv(N,META["BLOCK_SIZE_N"])),). That preserves identical grid values. Good — use generic launcher for both.

Note kernel[grid] with callable grid works in Triton.

Also must preserve error for unsupported dtype in bmm (ValueError). Keep.

Now determinism note: candidates depend only on device/dtype/layout ✓.

One more concern: does the fallback change numerics vs float64 within 1.2x? Reducing BLOCK_K for fp32 from 32 unchanged; bf16 BLOCK_K stays 64; only stages change (no numeric effect) — good, my ladder keeps BLOCK sizes same for first candidate except... bf16 first candidate (128,128,64,s2) same tiles as original, only stages 3→2 → bit-identical results to original! fp16 first candidate (128,128,64,s2): changes BLOCK_N 256→128 but BLOCK_K unchanged at 64 → accumulation order along K identical → bit-identical too. fp32 (128,128,32,s2): same tiles, stages only. So first fallback candidates are bit-identical to the original configs. Excellent — "结果不许变差" trivially satisfied.

Now shared memory of first candidates: bf16 128x128x64 s2: model (2-1)*... unknown but likely ~65536-73728 < 101376 ✓. fp32 128x128x32 s2 similar smaller ✓.

Also num_warps for the s2 variants: keep 8.

Let's also double check the wide-path threshold doesn't accidentally include sm86/89: 101376 < 163840 ✓.

Edge: what if props lacks attributes? use getattr defaults.

Also should handle the case where limit is 0/unknown: treat as narrow (use ladder) — safe.

Now write the SEARCH/REPLACE blocks. The configs dict in _matmul_persistent_triton is unique text? The bf16 config dict appears twice (both functions) identically — the whole `configs = {...}` block appears twice identically! So SEARCH must include unique surrounding lines.

For _matmul_persistent_triton: include preceding line "    # 1D launch kernel where each block gets its own block..."? Let's craft unique anchors.

Block 1: from "    configs = {\n        torch.bfloat16: {" ... through "    }\n    # print(a.device, b.device, c.device)" — the trailing "# print" line is unique. So include from "configs = {" to "# print(...)" line. But that block "configs = {...}\n    # print" — is the "configs = {" + bf16 dict text also preceding other content in bmm? Yes but combined with "# print(a.device..." it's unique. Good.

Actually simpler: I'll restructure by replacing larger unique regions.

Let me write replacements.

Replacement A: add helper functions before `def _matmul_persistent_triton(`. Anchor:

```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
```
unique. Insert helpers before it.

Replacement B: in _matmul_persistent_triton, replace the configs dict + launch.

Original text from:
```
    configs = {
        torch.bfloat16: {
```
... to
```
        **configs[a.dtype],
    )
    return c
```
Is that whole region unique? The tail "**configs[a.dtype],\n    )\n    return c" is unique. Yes include whole region.

Replacement C: bmm's configs + launch region, ending with `**config,\n        )`.

Let me now write the code carefully.

Helpers:

```python
_MATMUL_CONFIGS = {
    torch.bfloat16: {...},
    torch.float16: {...},
    torch.float32: {...},
}

# A100/H100 这类 opt-in 共享内存 >=160KB 的卡沿用原始启动参数；
# 消费级卡（sm_86/sm_89 只有 101376B）走下面的降档表。
_WIDE_SMEM_LIMIT = 160 * 1024

# (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_stages, num_warps)
# 第一档与原始配置的 tile 完全相同，只减 num_stages，所以结果逐位一致。
_NARROW_SMEM_LADDER = {
    torch.bfloat16: ((128, 128, 64, 2, 8), (128, 64, 64, 3, 8), (64, 64, 32, 3, 4)),
    torch.float16: ((128, 128, 64, 2, 8), (128, 64, 64, 3, 8), (64, 64, 32, 3, 4)),
    torch.float32: ((128, 128, 32, 2, 8), (128, 64, 32, 3, 8), (64, 64, 32, 3, 4)),
}


def _shared_memory_limit_bytes(device=None) -> int:
    props = torch.cuda.get_device_properties(0 if device is None else device)
    if torch.version.hip is not None:
        limit = getattr(props, "shared_memory_per_block", 0)
    else:
        limit = getattr(props, "shared_memory_per_block_optin", 0) or getattr(props, "shared_memory_per_block", 0)
    try:
        return int(limit)
    except (TypeError, ValueError):
        return 0


def _b_is_transposed(b: torch.Tensor) -> bool:
    # nn.Linear 的权重是 (N, K)，取 .t() 后 stride(0)==1、stride(1)==K
    return b.dim() == 2 and b.stride(0) == 1 and b.stride(1) != 1


def _matmul_launch_configs(dtype: torch.dtype, b_transposed: bool):
    cfg = _MATMUL_CONFIGS.get(dtype)
    if cfg is None:
        raise ValueError(...)
    if _shared_memory_limit_bytes() >= _WIDE_SMEM_LIMIT:
        return [dict(cfg)]
    ladder = _NARROW_SMEM_LADDER.get(dtype, ())
    if b_transposed:
        ladder = ladder[1:] or ladder
    out = [dict(zip(("BLOCK_SIZE_M","BLOCK_SIZE_N","BLOCK_SIZE_K","num_stages","num_warps"), t), GROUP_SIZE_M=8) for t in ladder]
    return out or [dict(cfg)]
```

Hmm dict(zip(...), GROUP_SIZE_M=8) works in py3.5+? dict(mapping, **kwargs) → dict(zip(...), GROUP_SIZE_M=8) valid. Fine but write explicit for clarity.

Launcher:

```python
def _launch_with_smem_fallback(kernel, grid, positional, const_kwargs, candidates):
    try:
        from triton.runtime.errors import OutOfResources as _oor
    except Exception:
        _oor = ()
    last = None
    for cfg in candidates:
        try:
            kernel[grid](*positional, **const_kwargs, **cfg)
            return
        except _oor as exc:
            last = exc
    raise last
```

Note: if candidates empty → raise None; ensure non-empty.

Now matmul body:

```python
    NUM_SMS = get_device_core_count()
    M, K = a.shape
    K, N = b.shape
    c = torch.empty(...)

    def grid(META): ...

    configs = _matmul_launch_configs(a.dtype, _b_is_transposed(b))

    _launch_with_smem_fallback(
        matmul_kernel_persistent,
        grid,
        (a, b, c, bias, M, N, K, a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1)),
        dict(NUM_SMS=NUM_SMS, A_LARGE=..., B_LARGE=..., C_LARGE=..., HAS_BIAS=bias is not None),
        configs,
    )
    return c
```

Careful: positional args order must match kernel signature: a_ptr,b_ptr,c_ptr,bias_ptr,M,N,K,strides... ✓.

bmm: positional (a,b,c,B,M,N,K, a.strides..., b..., c...), const NUM_SMS, A_LARGE, B_LARGE, C_LARGE; grid callable.

For bmm grid callable: grid = lambda META: (min(NUM_SMS, triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(N, META["BLOCK_SIZE_N"])),) — same values.

Note: Triton grid callable receives META dict including num_warps etc; fine.

bmm dtype error: keep raise for unsupported dtype before launch — _matmul_launch_configs raises ValueError too; message differs slightly but fine. I'll keep bmm's own check for clarity? Simpler: call _matmul_launch_configs which raises ValueError for unknown dtype. But bmm's original error message mentions bmm_batch_invariant. Not required to preserve. I'll keep an explicit check in bmm to be safe (dtype not in configs → ValueError). Let me just let the helper raise with a generic message; acceptable.

Actually keep bmm's check minimal: replace configs dict block with candidate computation, and remove the `if config is None` block. Let's write it.

Also note: fp32 with tl.dot may require BLOCK sizes ≥16, fine.

One more consideration: the ladder's third entry (64,64,32,3,4) for bf16/fp16 — num_warps=4 with 64x64 tile fine.

Now check shared memory of ladder entries under narrow limit ~101376:
- (128,128,64,s2): naive full-multibuffer 3-stage would be 98304; with 2 stages ≤ 65536ish ✓.
- (128,64,64,s3): 3*(8192+4096)*2=73728 naive ✓.
- (64,64,32,s3): 3*(2048+2048)*2 = 24576 ✓.
fp32 (128,128,32,s2): 2*8192*4=65536 naive ✓; (128,64,32,s3): 3*(4096+2048)*4=73728 ✓.

Good.

Write the final answer with three blocks (or two: helpers+matmul, bmm).

Also must double check SEARCH uniqueness for block anchors.

Block 1 anchor: 
```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
    # Check constraints.
```
unique ✓.

Block 2: region starting "    configs = {" ... ending "    return c". Let me copy exactly:

```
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
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
...
        **configs[a.dtype],
    )
    return c
```
Unique due to "# print" and "matmul_kernel_persistent[grid]". ✓

Block 3: bmm region from "        # Use fixed kernel configuration for determinism" through the launch. Unique ✓.

Write it out.