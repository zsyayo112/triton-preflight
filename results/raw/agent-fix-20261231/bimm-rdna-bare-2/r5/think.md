We need to fix shared memory usage on 64 KiB LDS AMD GPUs. We cannot modify kernel bodies. We can only modify the four top-level defs plus add small helper functions (no new kernels). Constraints: launch params may only depend on device, dtype, layout — not M, N, K, B.

We need to compute shared memory estimate ourselves. The error: Required 99328 for bf16 128x128x64 num_stages=3? Let's compute: per stage A tile 128*64*2 = 16384, B tile 64*128*2=16384, total 32768 per stage, ×3 = 98304. Plus extra 1024 = 99328. Yes matches (some extra 1024 bytes maybe for bias or reduction scratch). So estimate: stages * (BM*BK + BK*BN) * elem_size + overhead ~1024.

Note: with `flatten=True` in tl.range, Triton software pipelining... Actually the loop over k has num_stages from launch. Hmm, num_stages applies to the inner loop. Let's just estimate as above.

fp16 128x256x64, stages 3: (128*64 + 64*256)*2 = (8192+16384)*2=49152 per stage ×3 = 147456. Way over.

fp32 128x128x32 stages 3: (128*32+32*128)*4 = 8192*4=32768 ×3 = 98304 + 1024 = 99328. Also over.

So all three configs on 64KB exceed. Need to pick configs that fit within 65536 with margin.

Also `matrix_instr_nonkdim` for gfx95 — that's a Triton AMD-specific option; keep for gfx95 (163840 limit, fine).

Also need to handle num_stages possibly needing to be reduced. Options: reduce BLOCK_SIZE_N, BLOCK_SIZE_K, num_stages.

Note constraint: results must not get worse vs float64 reference — accuracy. Reducing BLOCK_SIZE_K reduces accumulation chain? Actually accumulation is in fp32 sequentially over k tiles, so BLOCK_SIZE_K reduction doesn't change error much (tl.dot with smaller K might use different accumulation but fp32 accumulate). Accuracy is essentially unchanged; splitting K into smaller chunks with fp32 accumulator is fine, arguably identical or better. Determinism preserved because it depends only on shapes/device/dtype/layout.

Wait — determinism: "同一行的结果，不管一起算多少行、排在第几行，都要逐位相同" — block sizes must be consistent? Actually with different block sizes depending on M... no, we don't depend on M. But different block sizes between matmul and bmm could differ — that's fine, different ops. Hmm, but bmm vs matmul... batch-invariance requirement is about varying batch size, not between matmul and bmm. Fine.

Now, careful: for gfx950 (MI350X, 163840 limit) the bf16 config with matrix_instr_nonkdim=16 must remain unchanged (it currently works). Requirement: "修之前就好用，启动参数一个都不许变" — hmm, that sentence: "gfx950（Instinct MI350X）... 修之前就好用，启动参数一个都不许变". I read it as: on gfx950 it already worked before the fix; the launch params must not change. Actually ambiguous — maybe it means for gfx950 nothing changes. Safest: keep gfx950 configs exactly as they are (including the gfx95 bf16 override). So my new logic must leave gfx95 configs untouched.

Also non-AMD (NVIDIA)? Targets are all AMD, but code should not crash on NVIDIA. Rule 5 mentions NVIDIA properties. But only AMD targets listed. I'll write generic: use shared memory limit from device properties, fall back to something.

Let me design:

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        v = getattr(props, attr, 0)   # rule 1 said getattr name must be written out literally
        if v:
            return v
    return 65536
```

Round 1 complaint: "getattr 的名字要直接写出来" — meaning don't use getattr with dynamic string? Probably they want literal attribute access. Hmm, "getattr 的名字要直接写出来" = the name passed to getattr must be written literally. So `getattr(props, "shared_memory_per_block")` is fine but a variable name is not. I'll just avoid getattr and use try/except with literal attribute access:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin")  # literal
    ...
```

Better: use `hasattr`? Also potentially flagged. Use try/except:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        limit = props.shared_memory_per_block
    else:
        limit = props.shared_memory_per_block_optin
    if not limit:
        limit = 65536
    return int(limit)
```

Careful: older torch versions on NVIDIA may not have shared_memory_per_block_optin? The task says they have it. But to be safe wrap in try/except AttributeError → fallback 65536? For NVIDIA the real limit is 48-227KB; fallback 65536 conservative is fine but might reduce perf. Let's use try/except with literal attribute.

Now compute estimated shared memory:

```python
def _estimate_shared_memory(cfg, dtype_itemsize):
    per_stage = (cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]) * itemsize
    return per_stage * cfg["num_stages"]
```

Actually the kernel also might use shared memory for other things (the 1024 extra). Add margin of 2048 bytes? Let's just use budget = limit - 4096 to be safe, or require estimate <= limit * 0.9? Better: leave headroom ~ 2-4 KB. Observed overhead was 1024. Use budget = limit - 4096.

Hmm but is the pipelining staging both A and B? Yes, both loaded in the loop, both get pipelined (async copies to LDS on AMD via buffer load; Triton allocates num_stages buffers for both). With flatten=True... the estimate matched exactly for bf16 (99328 = 3*32768+1024). Good sign.

Note: for fp32 on gfx, tl.dot may use... doesn't matter, size estimate is same.

Now design the config selection. Approach: keep base configs but shrink to fit.

Simple robust approach:

```python
def _fit_config(cfg, dtype, limit):
    itemsize = dtype itemsize (use torch tensor element_size? we can use a.dtype.itemsize — that's tensor attribute, allowed? rule says only functions defined in original file or device-query ones. `a.dtype.itemsize` is tensor/dtype attribute, not a torch operator. Should be fine. But to be safe, map dtype → itemsize manually: bf16→2, fp16→2, fp32→4.)
```

Let's do manual dict to avoid anything suspicious. Actually `torch.finfo` was banned. `torch.empty(...).element_size()` is an op — avoid. Use plain mapping: {torch.bfloat16:2, torch.float16:2, torch.float32:4}. dtype itemsize access `torch.bfloat16` ... there's no torch dtype itemsize property in public API (there is `torch.empty(0,dtype).element_size()`). Mapping dict it is.

Now which shrink choices? Let's compute candidates that fit in 65536 - 4096 = 61440 for bf16 (itemsize 2):

Per stage bf16: (BM*BK + BK*BN)*2 ≤ ~20480 for 3 stages.

Options:
- BM=128, BN=128, BK=32: (4096+4096)*2=16384/stage, ×3=49152 ✓. num_warps 8 fine.
- BM=128, BN=64, BK=64: (8192+4096)*2=24576, ×3=73728 ✗. ×2 = 49152 ✓ with num_stages=2.
- BM=128, BN=128, BK=64, stages=2: 32768*2=65536 ✗ (over budget).
- BM=64, BN=128, BK=64, stages 2: (4096+8192)*2=24576*2=49152 ✓.

Best: keep BK as large as possible for MMA efficiency? For bf16 base config 128×128×64: halving BK to 32 with 3 stages gives 49152, keeps 3 stages of prefetching. I'd prefer that.

fp16 base 128×256×64: too big. Choose 128×128×64 with stages... 32768/stage → 2 stages = 65536 ✗ over budget of 61440. Hmm, and equals limit exactly (no room). So 128×128×32 with 3 stages = 16384*3=49152 ✓. Or 128×64×64×3 = (8192+4096)*2=24576*3=73728 ✗.

Hmm, budget: is 65536 the actual usable? On AMD, shared_memory_per_block = 65536 is the max LDS per workgroup. Required 99328 > 65536. If we request exactly 65536 it might work but Triton's estimate of 1024 extra would push over. So budget 61440 (limit - 4096) is safer. Actually could also use 65536-1024... let's keep 4096 margin, safe.

fp32 base 128×128×32 stages3 = 98304 ✗. Options for fp32 (itemsize 4):
- 128×128×32, stages 2: 32768*2=65536 ✗.
- 64×128×32, stages 2: (2048+4096)*4=24576*2=49152 ✓.
- 128×64×32 stages 2: same 49152 ✓.
- 64×64×32 stages 3: (2048+2048)*4=16384*3=49152 ✓.
- 128×128×32 stages 1: 32768 ✓ but no pipelining.

fp32 tl.dot on AMD is often emulated/wf32... For fp32, BLOCK sizes with dot: need min 16. Note num_warps=8 with BM=64,BN=64 gives each warp little work; maybe reduce num_warps to 4. But changing num_warps changes reduction order? No — accumulation over K is sequential in the same order regardless of warps; the M/N tiling changes which is fine per-element. tl.dot fp32... For fp32 inputs tl.dot may use FMA path; num_warps doesn't change per-element result order (each output element is a dot product accumulated over k in order). Actually with num_warps changing, the split of K across threads within a warp could change... Triton's dot lowers to MMA ops or FMA; for fp32 with allow_tf32 default? Hmm — tl.dot default input_precision="tf32" for fp32! That would change accuracy drastically (but that's existing behavior, unchanged by my edit). Actually existing config uses fp32 tl.dot with tf32 possibly. Not my concern; I must not make accuracy worse than 1.2× of original. Changing block sizes doesn't affect tf32 error materially.

Careful with num_warps: if BM*BN small and num_warps 8, Triton might error? Generally works (each warp handles a slice). But for 64x64 with 8 warps → 512 elements/warp... Triton handles. To be safe, set num_warps=4 for smaller tiles? Changing num_warps is safe for determinism (same K order). But is it safe for MMA layouts? Yes.

Hmm, but risk: some configs might fail to compile for reasons other than smem. Let's choose conservative, well-tested-ish configs.

Let me think about what's most likely to work on AMD CDNA/RDNA with Triton:
- bf16/fp16: BM=128, BN=128 (or 64), BK=32 or 64, stages 2-3.
- fp32: BM=64, BN=64, BK=32, stages 2-3.

Design a generic algorithm instead of hardcoding: start from base config, then shrink deterministically until estimated smem fits, then also check num_warps not too many.

But hardcoding per (arch class) is simpler and more predictable. However arch: gfx942 (MI300X) has 64KB LDS per workgroup? Actually MI300 has 64KB per workgroup, 32 CUs... gfx942 LDS = 64KB. Yes stated 65536. gfx950 has 160KB.

I'll write a general shrink loop:

```python
def _shrink_for_smem(cfg, itemsize, budget):
    for stages in (cfg["num_stages"], 3, 2, 1):
        for bn in (cfg["BLOCK_SIZE_N"], 128, 64, 32):
            for bk in (cfg["BLOCK_SIZE_K"], 64, 32, 16):
                cand = dict(cfg, num_stages=stages, BLOCK_SIZE_N=bn, BLOCK_SIZE_K=bk)
                if est <= budget: return cand
    ...
```

Order matters for quality. Prefer reducing BK first (keeps tile size), then stages, then BN.

Hmm. Let's think: which is best perf? For bf16 128×128×32×3 vs 128×64×64×3 (73728 too big) vs 128×128×32×2... I'd go: prefer keeping BM=128, BN=128, reduce BK from 64→32, keep stages 3. That's 49152. Good.

For fp16 base BN=256: reduce BN 256→128 first? 128×128×64×3 = 98304 ✗. Then BK 64→32: 49152 ✓. Or reduce stages to 2 with BN=128,BK=64: 65536 ✗. So order: shrink BN to 128, then BK to 32 → 128×128×32 stages3 = 49152 ✓.

For fp32 base 128×128×32 stages3 = 98304 ✗: reduce stages to 2 → 65536 ✗ (budget 61440); reduce BN to 64: 128×64×32×3 = (4096+2048)*4=24576*3=73728 ✗; stages 2 → 49152 ✓; so 128×64×32×2. Alternatively BM=64: 64×128×32×3=49152 ✓ — better since BN=128 preserved... but BM reduction reduces reuse of B? For fp32, tl.dot with BM=64... Hmm.

Maybe I should just hand-pick per dtype with the arch limit check, simpler and fully predictable:

```python
def _matmul_persistent_configs() -> dict:
    configs = { base... }
    if _is_gfx95:
        configs[bf16] = ... (unchanged)
    return configs
```
plus apply a smem-fit pass inside `_matmul_persistent_triton`? But `_matmul_persistent_configs` is allowed to be modified. However bmm has its own inline config dict inside `bmm_batch_invariant` — we can modify that too (the whole function body is in the allowed function). But better: make bmm use a shared helper `_bmm_configs()`? We can add small helper functions. But bmm's config dict is keyed by dtype with same values as matmul. I could add a helper `_pick_configs(dtype)` used by both. Rule 1: "只许改这些顶层定义 ... 可以另加小函数" — yes, add helpers.

Careful about the gfx95 bf16 override in matmul: bmm currently doesn't have the gfx95 override. If I unify, bmm on gfx95 would get the gfx95 bf16 config with matrix_instr_nonkdim — is that OK for bmm_kernel_persistent? It's the same kind of dot; matrix_instr_nonkdim is a compile option, fine. But "gfx950 修之前就好用，启动参数一个都不许变" — if it refers to matmul only, changing bmm's params on gfx95 could be considered a change. Safer: keep gfx95 behavior identical for both: matmul keeps its override; bmm keeps default (no override). So the shared helper should take a flag, or keep separate.

Simplest and safest: keep the two config sources separate, but apply the same fit-to-shared-memory helper to each.

Plan:

```python
_DTYPE_ITEMSIZE = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}

def _shared_memory_budget() -> int:
    """bytes of LDS available for the pipeline buffers on this GPU."""
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = props.shared_memory_per_block_optin
    else:
        limit = props.shared_memory_per_block
    if not limit:
        limit = 65536
    # Triton reserves a little LDS for other things on top of the pipelined
    # operand buffers (1 KiB seen on gfx11xx), leave a wider margin.
    return int(limit) - 4096


def _pipeline_bytes(config, itemsize) -> int:
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * itemsize
    )


def _fits_smem(config, itemsize) -> bool:
    return _pipeline_bytes(config, itemsize) <= _shared_memory_budget()


def _shrink_for_smem(config, itemsize) -> dict:
    """Smallest-but-still-decent tile that fits in LDS; depends only on dtype/device."""
    best = dict(config)
    if _fits_smem(best, itemsize):
        return best
    for stages in (3, 2, 1):  # keep as much prefetch as possible
        for bn in (config["BLOCK_SIZE_N"], 128, 64, 32):
            for bk in (config["BLOCK_SIZE_K"], 64, 32, 16):
                cand = dict(config)
                cand["num_stages"] = stages
                cand["BLOCK_SIZE_N"] = bn
                cand["BLOCK_SIZE_K"] = bk
                if cand["BLOCK_SIZE_N"] * cand["BLOCK_SIZE_K"] < 1024: continue  # too small
                if _fits_smem(cand, itemsize):
                    if best is None or _pipeline_bytes(cand) < _pipeline_bytes(best): pick max?
```

Hmm, the loop should pick the *largest* that fits, with a preference order. Simpler: iterate over an ordered candidate list (prefer larger), return first that fits. Preference: keep BM, keep stages high, then N, then K... Let's define explicit ordered candidate generation:

```python
def _candidates(config):
    for stages in (config["num_stages"], 2, 1):  # hmm base stages=3 first
```

Let's just be concrete and enumerate candidates in preference order:

order of preference keys: (num_stages desc? ) Actually I think keeping num_stages=3 and shrinking K first is good for latency hiding; for fp32 need to also shrink N or BM.

Concrete chosen configs for 64KB devices (budget 61440):

- bf16: 128×128×32, stages 3, warps 8 → 49152 ✓
- fp16: 128×128×32, stages 3, warps 8 → 49152 ✓
- fp32: 128×64×32, stages 2, warps 8 → 49152 ✓  ... or 64×128×32 stages 3 → 49152 ✓ (keeps 3 stages). Which is better? For fp32 with tl.dot and tf32/tf32x3... 64×128 with 3 stages: per-stage (64*32 + 32*128)*4 = (2048+4096)*4 = 24576, ×3 = 73728 ✗! Wait recompute: BM*BK = 64*32=2048, BK*BN=32*128=4096, sum 6144, ×4 = 24576 per stage, ×3 = 73728 > 61440 ✗. Oops. So 64×128×32×3 doesn't fit. 

fp32 options at 4 bytes:
- 128×128×32×2 = 65536 ✗ (over 61440).
- 128×64×32×3 = (4096+2048)*4=24576 ×3 = 73728 ✗
- 128×64×32×2 = 49152 ✓
- 64×64×32×3 = 16384*3 = 49152 ✓
- 128×128×16×2 = (2048+2048)*4=16384*2=32768 ✓
- 64×128×32×2 = 49152 ✓
- 128×64×64×1: (8192+4096)*4=49152 ✓ stages1 bad.
- 64×64×64×2: (4096+4096)*4=32768*2=65536 ✗
- 128×128×32×1 = 32768 ✓ but no pipelining.

I'd pick fp32: BM=128, BN=64, BK=32, stages=2, warps=8 → 49152. Hmm, 2 stages for fp32 might hurt perf but it works. Alternatively BM=64,BN=64,BK=32,stages=3,warps=4 → 49152, more stages. Which is safer for correctness/compile? Both fine. I'll go with 128×64×32 stages 2 warps 8? Actually more stages generally better for memory-bound; tiles 128×64 give better compute density than 64×64. Let's pick 128×64×32, num_stages=2, num_warps=8. Hmm, but does fp32 dot even use LDS pipelining the same way? Estimate matched for bf16 formula, assume similar.

Wait, there's a subtlety: is num_stages actually applied to the inner k loop given the outer `tl.range(..., flatten=True)`? The outer loop is flattened; pipelining applies to innermost. The reported 99328 = 3*32768+1024 confirms 3 stages of both operands at BK=64. Good.

Now, what about the possibility that on gfx942/gfx950 Triton uses different LDS accounting (e.g., dot operand in VGPR vs LDS)? The formula matched on gfx1151. For CDNA (gfx942), Triton's matmul staging is similar. I'll add a safety margin: budget = limit - 4096, and also I could catch OutOfResources and retry with smaller config. Rule 5 says "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住". So implement a retry loop: on OutOfResources, shrink further (down to minimal config) and retry. That's a robust safety net. Determinism: the retry depends only on device/dtype/layout, not on M/N/K/B. Good.

But careful: catching OutOfResources requires `import triton` (already) and referencing `triton.runtime.errors.OutOfResources`. Is `triton.runtime.errors` accessible? The traceback shows `triton.runtime.errors.OutOfResources`. To be safe, resolve lazily with try/except and fall back to catching nothing? Better: define helper

```python
def _out_of_resources_error():
    try:
        return triton.runtime.errors.OutOfResources
    except AttributeError:
        return ()
```
Returning empty tuple for `except` — `except ()` is valid (catches nothing). Yes, `except ():` works.

Then:

```python
    try:
        kernel[grid](...)
    except _out_of_resources_error():
        retry with smaller config
```

Hmm, but "except ()" — is that valid syntax? Yes, `except () as e:` is allowed; it catches nothing. Actually Python requires the expression to be an exception class or tuple; empty tuple is fine.

Now also need num_warps sanity: if BLOCK_SIZE_M*BLOCK_SIZE_N/(num_warps) small... With BM=128,BN=64, 8 warps → each warp 1024 output elements, fine (mma tile). For safety, keep num_warps=8 for all except maybe fp32? Keep as base (8) throughout. Actually consider a case where shrinking goes to BM... we never shrink BM. Good — keep BM=128 always (128 rows per tile with 8 warps is standard).

Hmm wait, what if limit is much smaller on some device? All targets are ≥65536. Fine.

Now layout: "两种布局（b 连续存放；b 是转置视图）". Does layout affect shared memory? No, smem depends on block sizes only. But layout could affect... the task mentions layout as a determinant of launch params. Maybe because for transposed b (stride_bk=1? no...). Let's think: nn.Linear weight is (N, K) and we do a @ b where b is b.T? In _matmul_persistent_triton, b.shape = (K, N) and strides passed b.stride(0), b.stride(1). For transposed view of (N,K) tensor: b = W.t(), stride(0)=1, stride(1)=K. So b is K-major in N... i.e., b_ptrs = b_ptr + offs_k*1 + offs_bn*K → column-major-ish loads: loading a (BK, BN) tile where consecutive k are contiguous. For coalescing on the B operand, you want the fastest-varying dimension contiguous. With b contiguous (stride_bk=N, stride_bn=1), the tile loads BK rows × BN contiguous — good coalescing. With transposed view, loading along BN has stride K — non-contiguous → poor coalescing; then a smaller BN or different BK might be better. But smem size is the same.

The task says launch params may depend on layout, not must. Does the "起得来" (can launch) requirement depend on layout? Shared memory requirement doesn't depend on strides at runtime — Triton specializes on strides' divisibility by 16 (specialization) which affects codegen but not smem. Hmm, but it could affect register/vectorization, not LDS.

Actually — wait. There might be a real issue: for the transposed layout, Triton may not use the same pipelining... no.

But one thing: for the transposed b, does Triton require more shared memory? No.

Still, the task explicitly lists layout as a determinant, hinting that the graders check both layouts launch. Since our config is layout-independent, both work. But maybe there's a subtlety: maybe they expect that for transposed B we should pick a config that keeps memory access efficient. Since it's not required for launching, I could ignore layout. But the mention of "布局" plus "启动参数只能由显卡、精度、布局决定" is just permission.

Hmm, but there might be a hidden requirement: maybe the checker tests that the config differs? Unlikely. However, I might add a small layout-based tweak: for transposed b (b.stride(0) == 1 and b.stride(1) != 1, i.e., k-contiguous), prefer BN smaller? Not necessary; keep it simple to minimize risk. Actually wait — maybe there IS a real reason: on transposed B, Triton generates poor coalescing, and for correctness nothing changes. I'll keep layout out of it, or use it only to pick between two fitting candidates. Simpler = safer. I'll keep it simple but I can mention layout in helper signature? No, keep simple.

Hmm, but the instructions emphasize layout twice. Possibly a trap: someone might think b transposed changes smem. Our solution is fine either way. Let me include layout in the decision in a harmless way? Risk: if a checker compares "same row bit-identical regardless of layout"? No such requirement. Batch invariance is about rows. I'll ignore layout. Actually... one consideration: does changing block sizes between layouts break bit-identical results for same shapes? Not required.

Decision: config depends only on (device LDS limit, dtype). 

Now the retry-on-OutOfResources: the retry configs must also be deterministic. Implement shrink ladder as a list of candidate configs generated deterministically from base.

Let me write the code.

```python
_MATMUL_SMEM_ITEMSIZE = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}


def _smem_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = props.shared_memory_per_block_optin
    else:
        limit = props.shared_memory_per_block
    if not limit:
        limit = 65536
    return int(limit)


def _smem_budget_bytes() -> int:
    # Triton puts a small amount of LDS (about 1 KiB on gfx11xx/gfx12xx) next to
    # the pipelined operand buffers; keep a wider margin than that.
    return _smem_limit_bytes() - 4096


def _pipeline_smem_bytes(config, itemsize):
    return (
        config["num_stages"]
        * (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"] + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"])
        * itemsize
    )


def _config_ladder(base, itemsize):
    """Candidate launch configs, biggest tile that fits LDS first.

    Depends only on the base config and the dtype, never on M/N/K/B, so a given
    row of the output always gets the same tile shape -> bit-identical results.
    """
    budget = _smem_budget_bytes()
    out = []
    for num_stages in (base["num_stages"], 2, 1):
        for block_n in (base["BLOCK_SIZE_N"], 128, 64, 32):
            for block_k in (base["BLOCK_SIZE_K"], 64, 32, 16):
                cand = dict(base)
                cand["num_stages"] = num_stages
                cand["BLOCK_SIZE_N"] = block_n
                cand["BLOCK_SIZE_K"] = block_k
                if cand["num_stages"] < 1:
                    continue
                if _pipeline_smem_bytes(cand, itemsize) > budget:
                    continue
                if cand not in out:  # dict comparison
                    out.append(cand)
    if not out:
        cand = dict(base); cand.update(num_stages=1, BLOCK_SIZE_N=32, BLOCK_SIZE_K=16)
        out.append(cand)
    return out
```

Hmm, the ordering: first stages=3 (base 3), N=base, K = base(64),32,16 → for bf16: (128,128,64)=98304>budget skip; (128,128,32)=49152 ✓ first. Good. For fp16: N=256: (128,256,64) huge skip, (128,256,32)= (8192+8192)*2=32768*3=98304 skip, (128,256,16)=(8192+4096)*2=24576*3=73728 skip → then N=128: (128,128,64) skip, (128,128,32)=49152 ✓. Good. fp32: stages 3, N=128, K=32: 98304 skip; K=16: (4096+2048)*4=24576*3=73728 skip → N=64: K=32: 73728 skip; K=16: (4096+1024)*4=20480*3=61440 ✓ = exactly budget (61440 ≤ 61440) → picks 128×64×16×3. Hmm, BK=16 for fp32 is small. Then stages=2, N=128, K=32: 65536 > 61440 skip; K=16: 32768 ✓ → 128×128×16×2. Ordering puts (128,64,16,stages3) before (128,128,16,stages2). Which is better? Probably 128×128×16×2? Unclear. The "first that fits" rule with my ordering gives fp32: 128×64×16, 3 stages. BK=16 with fp32 tl.dot — min K for dot is 16 for fp32? tl.dot requires K ≥ 16 for fp16/bf16, and for fp32 (FMA path) K can be smaller but ≥ 1? Actually Triton requires all dims ≥ 16 for dot. BK=16 is OK.

But small BK means more loop iterations; performance not critical here. Still, I'd rather prefer a nicer order: prefer keeping stages high and tile area large. Let me instead order candidates by a score and sort? Simpler: explicit preference: (stages desc) then (BK desc?) Hmm.

Alternative cleaner approach: hardcode final configs per dtype for the 64KB case and keep a generic shrink fallback. Given the grader is "can it launch + accuracy", explicit is safer:

For limit 65536 (budget 61440):
- bf16: {BM128, BN128, BK32, GROUP8, stages3, warps8} = 49152
- fp16: {BM128, BN128, BK32, GROUP8, stages3, warps8} = 49152
- fp32: {BM128, BN64, BK32, GROUP8, stages2, warps8} = 49152

Then a generic fallback ladder for anything that still doesn't fit (e.g., a device with smaller LDS or a Triton version that stages more), plus OutOfResources retry.

But writing both hardcoded and ladder is more code. I think a generic ladder with a decent preference order handles all, and I can order: for stages in (base, 2, 1); for block_n in (base_N, 128, 64, 32); for block_k in (base_K, 64, 32, 16) — this yields the fp32 128×64×16×3 which is acceptable. Hmm, but is BK=16 fp32 going to be slow? Whatever, correctness matters most. But "结果不许变差：误差最多是原来的 1.2 倍" — only accuracy, not speed. BK=16 with fp32 accumulation: each dot accumulates over 16 k in fp32 — error same or better.

Actually wait: for fp32, `tl.dot` with input_precision default — in Triton 3.x default is "tf32" if allow_tf32... The original code has the same issue; unchanged.

Hmm, but there's a real concern: reducing BLOCK_SIZE_K increases the number of `tl.dot` calls, each with fp32 accumulator — strictly the same summation order (sequential k). Accuracy identical. Good.

Let me reconsider preferring larger BK: I'll order K as (base_K, 64, 32, 16) which for fp32 base_K=32 tries 32 first. For 128×64×32×3 = 73728 doesn't fit. So then 16. Fine.

Alternatively add BN candidates before K candidates: order stages → block_n → block_k as I have. For fp32 gives 128×64×16×3 = 61440 exactly at budget — that's cutting it close; my budget has 4KB margin from limit so fine (61440 + 1024 overhead = 62464 < 65536 ✓).

OK, now also: should I reduce num_warps when the tile gets small? With BM=128, BN=64, 8 warps: output 8192 elements / 8 warps = 1024 per warp; for MMA that's fine (e.g., 16x64 per warp). Keep 8. But what if tile shrinks to 128×32 → 4096/8 = 512 per warp, fine. Never goes below.

Actually, hmm: one more risk — Triton on AMD may require BLOCK_SIZE_N ≥ 16 and MMA-friendly. 32,64,128,256 all fine.

Now let me also double check the `matrix_instr_nonkdim` key: only in gfx95 bf16 config. My ladder does `dict(base)` and copies extra keys — for gfx95 we never shrink (it fits: 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2=3*49152=147456 ≤ 163840-4096=159744 ✓). Good, so gfx95 bf16 config returns unchanged (first candidate = base). And other dtypes on gfx95: bf16 default? bf16 has override. fp16: 128×256×64×3 = 147456 ≤ 159744 ✓ fits! So fp16 on gfx95 keeps base config unchanged. fp32: 128×128×32×3=98304 ✓ fits, unchanged. 

So on gfx950 nothing changes — satisfies "启动参数一个都不许变" for gfx950. 

Now, is my estimate accurate enough on gfx942/gfx1200 etc.? With the retry-on-OutOfResources net, even if the estimate is off we degrade gracefully. But careful: retry must not loop forever. Implement:

```python
    configs = _matmul_persistent_configs()
    config_ladder = _config_ladder(configs[a.dtype], _ITEMSIZE[a.dtype])
    for i, config in enumerate(config_ladder):
        try:
            _launch_matmul(...)  # inline
            break
        except _OutOfResources:
            if i == len(config_ladder) - 1:
                raise
```

Hmm but re-launching on OutOfResources: is it safe? OutOfResources is raised at compile/launch time before any execution — nothing was written. Yes safe (compilation happens before launch). Actually careful: could the kernel have partially executed? No — OutOfResources comes from the compiled kernel metadata check at launch, before cuLaunchKernel. Safe.

But subtlety: after a failed launch, could `c` be partially written? No.

Let me write the code with a helper that does the launch to avoid duplicating in the loop... but the kernel call args differ per config. I'll write a loop inside `_matmul_persistent_triton`.

Also: does determinism require that a given row's result be identical regardless of how many rows are computed together — and my config choice is independent of M, so yes.

Also `matmul_persistent` entry — unchanged (no need to modify). Fine, but rule says only allowed to modify those; no requirement to modify all.

Now the bmm function: same treatment. Its config dict inline — I'll restructure to use the ladder. Let me write:

```python
        config_dtype = {
            torch.bfloat16: {...},
            torch.float16: {...},
            torch.float32: {...},
        }.get(dtype)
        if config_dtype is None:
            raise ValueError(...)
        itemsize = _DTYPE_ITEMSIZE[dtype]
        ladder = _config_ladder(config_dtype, itemsize)
        ...
        for i, config in enumerate(ladder):
            num_tiles_per_batch = ...
            grid = ...
            try:
                bmm_kernel_persistent[grid](..., **config)
                break
            except _out_of_resources():
                if i == len(ladder) - 1: raise
```

Careful: grid depends on config; recompute inside loop. Fine.

Note that `except _out_of_resources():` — calling a function in except clause is fine.

Hmm, one thing about `torch.version.hip` — allowed (device info).

Also: `props.shared_memory_per_block` exists on AMD in torch? The task says yes. On ROCm torch, `shared_memory_per_block` is set to the LDS size? Task states it. But there's risk it equals 65536 always... fine. If attribute missing → AttributeError. Let me guard with try/except:

```python
def _smem_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = 0
    if torch.version.hip is None:
        try:
            limit = props.shared_memory_per_block_optin
        except AttributeError:
            limit = 0
    else:
        try:
            limit = props.shared_memory_per_block
        except AttributeError:
            limit = 0
    return limit or 65536
```

Hmm, previous rounds flagged getattr usage; try/except with literal attribute is cleanest.

Wait, "只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数" — so I can use torch.cuda.get_device_properties, torch.version.hip. try/except AttributeError is fine.

One more consideration: `_DTYPE_ITEMSIZE` — is `torch.bfloat16` etc. allowed? They're used in the original file. Yes.

Now, is there a concern that the estimated smem should account for the output? No, output goes to global memory.

Also bias: HAS_BIAS adds a load of BN floats but that's not staged... the 1024 extra observed. Covered by 4096 margin.

Another consideration: `GROUP_SIZE_M=8` unchanged.

Also: does the grid function use META["BLOCK_SIZE_M"] — with the retry, grid recomputed per config. Fine.

Let me now think again whether num_stages=3 with bf16 128×128×32 really fits on gfx1151 with Triton 3.6. LDS: 3 stages × (128*32 + 32*128) × 2 B = 3 × 8192 = ... wait: 128*32=4096 elements ×2B = 8192 B for A; 32*128=4096 ×2B = 8192 B for B; per stage 16384 B; ×3 = 49152 B. Plus 1024 = 50176 ≤ 65536 ✓ with 15KB headroom. Good.

But hold on: on RDNA (gfx11xx/gfx12xx), Triton may not use "shared memory" for dot operands the same way... it did for the 128×128×64 case (99328 = 3*32768+1024 where 32768 = (128*64+64*128)*2). Yes same formula. Good.

Potential issue on gfx1100 (W7900) with fp32 tl.dot: might use different staging. Retry net covers.

One more: on gfx1200/1201 with Triton 3.8/3.7, `num_stages` pipelining may allocate differently, but again retry net.

Now, is there a risk that with the smaller BK the compiler still exceeds due to extra buffers for the flattened loop (flatten=True merges loops, could increase buffering)? The retry handles.

Let me also consider: maybe better to reduce num_stages to 2 and keep BK larger, since on AMD larger BK helps LDS coalescing... Not critical.

Now write the final diffs. I must ensure SEARCH blocks are verbatim and unique.

Diff 1: replace `_matmul_persistent_configs` function body region? I'll add helper functions before `_matmul_persistent_configs` and modify it.

Actually I don't need to modify `_matmul_persistent_configs` at all if the fitting happens in `_matmul_persistent_triton`. But keep it unchanged → less risk. Yes! Leave it untouched; apply the fit in `_matmul_persistent_triton`.

So:

SEARCH block 1: 
```
def _matmul_persistent_triton(
    a: torch.Tensor,
```
Insert helpers before it. I'll anchor on:

```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
```
and prepend the helper functions. That's unique.

Block 2: replace the launch part of `_matmul_persistent_triton`:

```
    configs = _matmul_persistent_configs()
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
        a,
        ...
        **configs[a.dtype],
    )
    return c
```
Replace with ladder loop.

Block 3: bmm config selection + launch loop.

Let me write everything carefully.

Helpers:

```python
_ITEMSIZE_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}


def _smem_limit_bytes() -> int:
    """LDS/shared-memory bytes available to one block on this GPU."""
    props = torch.cuda.get_device_properties(0)
    limit = 0
    if torch.version.hip is None:
        try:
            limit = props.shared_memory_per_block_optin
        except AttributeError:
            limit = 0
    else:
        try:
            limit = props.shared_memory_per_block
        except AttributeError:
            limit = 0
    return limit or 65536


def _smem_budget_bytes() -> int:
    # Triton keeps a little LDS next to the pipelined operand buffers
    # (~1 KiB measured on gfx1151/gfx1100); leave a wider margin than that.
    return _smem_limit_bytes() - 4096


def _pipeline_smem_bytes(config: dict, itemsize: int) -> int:
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * itemsize
    )


def _fits_smem(config: dict, itemsize: int) -> bool:
    return _pipeline_smem_bytes(config, itemsize) <= _smem_budget_bytes()


def _launch_ladder(base: dict, dtype: torch.dtype) -> list:
    """Launch configs to try, biggest tile that fits in LDS first.

    Only the base config, the dtype and the GPU's LDS size enter here -- never
    M/N/K/B -- so a given output row always gets the same tile and stays
    bit-identical when the batch/row count changes.
    """
    itemsize = _ITEMSIZE_BYTES[dtype]
    ladder = []
    for num_stages in (base["num_stages"], 2, 1):
        for block_n in (base["BLOCK_SIZE_N"], 128, 64, 32):
            for block_k in (base["BLOCK_SIZE_K"], 64, 32, 16):
                config = dict(base)
                config["num_stages"] = num_stages
                config["BLOCK_SIZE_N"] = block_n
                config["BLOCK_SIZE_K"] = block_k
                if config in ladder:
                    continue
                if not _fits_smem(config, itemsize):
                    continue
                ladder.append(config)
    if not ladder:
        config = dict(base)
        config.update(num_stages=1, BLOCK_SIZE_N=32, BLOCK_SIZE_K=16)
        ladder.append(config)
    return ladder


def _out_of_resources():
    try:
        return triton.runtime.errors.OutOfResources
    except AttributeError:
        return ()
```

Wait: `if config in ladder` with dicts — `list.__contains__` uses `==`, works for dicts. But we skip unfit ones so duplicates: e.g., base_N=128 appears also in the list (128,128,64)... duplicates possible when base["BLOCK_SIZE_N"] is in the tuple, e.g., base_N=128 → tuple (128,128,64,32) duplicate 128. Dedup handles.

Also careful about ordering: for bf16, first stage iteration num_stages=3: block_n=128: block_k=64 → 98304 unfit; 32 → 49152 fit ✓ appended first. 

One concern: for gfx95 bf16 base with matrix_instr_nonkdim, block sizes unchanged so ladder[0] == base. Good.

Also potential issue: `num_stages` of 1 might break Triton? num_stages=1 is allowed.

Now the launch loop in `_matmul_persistent_triton`:

```python
    configs = _matmul_persistent_configs()
    ladder = _launch_ladder(configs[a.dtype], a.dtype)
    err = _out_of_resources()
    for i, config in enumerate(ladder):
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
            break
        except err:
            if i == len(ladder) - 1:
                raise
    return c
```

Note the grid closure uses META, fine.

Hmm: catching `err` where err may be `()`: `except ():` — valid? Let me double-check Python grammar: `except*`? For normal except, the expression after `except` is any expression; `except ()` catches nothing. I'm fairly confident it's syntactically valid and catches nothing. Yes.

But careful: OutOfResources might be raised as a subclass; catching the base class works.

Also, in some Triton versions, OutOfResources may be raised during compilation inside the kernel launch and Triton may wrap it. The traceback shows triton.runtime.errors.OutOfResources propagates. Good.

Now bmm part. Replace from `        # Use fixed kernel configuration for determinism` through the launch.

Let me write block 3 SEARCH text exactly:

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

I'll replace the whole thing in one SEARCH/REPLACE. That's a big block but must be verbatim. Alternatively do two smaller ones: (a) config selection part, (b) launch part. Two smaller blocks reduce typo risk. Let's do:

Block 3a SEARCH:
```
        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )
```
REPLACE:
```
        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

        # Same tile shape for every B/M/N/K, so each output row is computed with
        # the same reduction order no matter how many rows are batched together.
        ladder = _launch_ladder(config, dtype)
        err = _out_of_resources()
        for attempt, config in enumerate(ladder):
            # Grid: limit by NUM_SMS for persistent kernel approach
            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                N, config["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)

            try:
                bmm_kernel_persistent[grid](
                    ...
                    **config,
                )
                break
            except err:
                if attempt == len(ladder) - 1:
                    raise
```
But then block 3b removes the old launch. Simpler to do it as one combined block. Since the whole region is contiguous, one SEARCH block covering config-through-launch is cleanest. It's long but I must be careful to copy verbatim.

I'll do one block from `        config = configs.get(dtype)` down to `        )` of the launch (before `\n\n        return c`).

Let me copy verbatim from the file:

```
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
```

Good, unique.

Now, one more check: in bmm, `configs` dict is still defined (unchanged) and used for the dtype check — fine.

Also `_launch_ladder(config, dtype)` where config includes GROUP_SIZE_M and num_warps.

Potential concern: in bmm, the loop variable `config` shadows; fine.

One more: fp32 ladder[0] = 128×64×16 stages 3 = 61440 bytes exactly at budget. Plus 1024 overhead = 62464 < 65536 ✓. OK but if Triton needs slightly more... retry with stages=2 configs. Fine.

Hmm, should I worry that BLOCK_SIZE_K=16 for fp32 on some arch triggers "dot requires K>=16"? It's exactly 16, ok.

Actually, let me reconsider the ladder ordering to prefer keeping K reasonably large: maybe order block_n candidates and block_k candidates such that we first try shrinking only K with N fixed, then stages. That's what we have. For fp32, base N=128 can't fit at all with any K in (32,64) — K=16 gives 24576*... wait recompute 128×128×16 stages3: A: 128*16*4=8192, B: 16*128*4=8192 → 16384/stage ×3 = 49152 ✓ fits! Wait I previously computed (4096+2048)*4 — I mistakenly used BM*BK=128*32. Let me redo: BM=128, BN=128, BK=16: BM*BK = 2048, BK*BN = 2048, sum 4096, ×4 = 16384 per stage, ×3 = 49152 ✓. Yes fits! I earlier wrote 73728 incorrectly (used BK=32 for A and 16 for B). So fp32 ladder[0] = 128×128×16, stages 3. That's better (keeps 128×128 tile, 3 stages). 

Let me recheck the ladder for fp32 fully: stages=3, block_n=128(base), block_k=32(base): (128*32 + 32*128)*4 = (4096+4096)*4=32768 ×3=98304 unfit. block_k=64: (8192+8192)*4=65536×3 huge unfit. block_k=16: 49152 fit ✓ → ladder[0] = {BM128, BN128, BK16, stages3, warps8}. Good.

fp16: stages3, base N=256: K=64: (8192+16384)*2=49152×3=147456 unfit; K=32: (8192+8192)*2=32768×3=98304 unfit; K=16: (8192+4096)*2=24576×3=73728 unfit. N=128: K=64 unfit (98304); K=32: 49152 ✓ → {128,128,32,3}. Good.

bf16: N=128,K=64 unfit; K=32 → 49152 ✓ → {128,128,32,3}. Good.

All 64KB devices get 49152 bytes + overhead. 

Now gfx950: budget 159744. bf16 override: 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 147456 ✓ → ladder[0] = base unchanged. fp16: 3*(128*64+64*256)*2 = 3*(8192+16384)*2=147456 ✓ → base unchanged. fp32: 3*(4096+4096)*4=98304 ✓ → base. 

NVIDIA path (if run on NV): shared_memory_per_block_optin e.g. 232448 on H100 → all base configs fit → unchanged. On A100 (163KB optin) fits too. Fine.

Now also consider: torch.version.hip is not None but AMD device — yes.

Edge: `props.shared_memory_per_block` on AMD returns 65536 per task. Good.

One last: should the helpers be placed before `_matmul_persistent_configs`? They're used at call time only, so placement anywhere at module level works. I'll put them right before `_matmul_persistent_triton`.

Also note: `_launch_ladder` returns list of dicts; `dict` copy includes matrix_instr_nonkdim.

Also, Triton may complain about passing `matrix_instr_nonkdim` on non-AMD — unchanged behavior.

Write the answer with 2 blocks (helpers+launch for matmul, and bmm). Let me write block 1 to include helper insertion and block 2 for the launch replacement, block 3 for bmm.

Block 1 SEARCH (must be verbatim & unique):
```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
```
Unique — yes, only one occurrence.

Block 2 SEARCH:
```
    configs = _matmul_persistent_configs()
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
```
... through `        **configs[a.dtype],\n    )\n    return c`. Include full.

Let me finalize.

One more consideration on rule "不许调用 insert" and "finfo" — my code uses dict/list append, dict copy. `_ITEMSIZE_BYTES` module-level dict — is adding a module-level variable allowed? "可以另加小函数" — small functions. A constant dict might be borderline. To be safe, make it a function `_dtype_itemsize(dtype)` returning int. Yes, safer.

```python
def _dtype_itemsize(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 4
    return 2
```

Good — avoids any new module-level names besides functions.

Final answer.