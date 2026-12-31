We need to modify launch code so shared memory fits 65536 bytes (and 163840 for gfx950), for both entries, 3 dtypes, 2 layouts (b contiguous, b transposed view).

Key: shared memory usage depends on block sizes, dtype, num_stages, and layouts (b transposed affects swizzling/vectorization? Actually LDS usage is roughly BLOCK_M*BLOCK_K*stages + BLOCK_K*BLOCK_N*stages times dtype bytes, plus bias/out staging maybe). For transposed b, the layout may differ (stride order), which can affect shared memory in Triton? Possibly for dot operand layout conversions. But safe approach: compute shared memory estimate and pick configs that fit, with fallback catching OutOfResources.

We must not change kernel bodies. We can add helper functions.

Approach: write a shared-memory estimator function and a config selection function that reduces num_stages first, then BLOCK_SIZE_K, then BLOCK_SIZE_N/M, until estimated smem fits the device limit. Also catch triton.runtime.errors.OutOfResources at launch and retry with smaller config.

Constraint 4: launch params can only depend on GPU, dtype, layout — not M, N, K, B. So config selection uses device properties, dtype, and whether b is transposed (b.stride ordering). Fine.

Simplest robust solution: define device limit = shared_memory_per_block (AMD) or shared_memory_per_block_optin (NVIDIA). Estimate LDS per stage: (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size * num_stages, plus extra slack for output staging/swizzle. Actually on AMD, LDS usage for MFMA kernels: a buffer and b buffer per stage, plus possibly output. With flatten=True pipelining num_stages.

Estimate: smem = num_stages * (BM*BK + BK*BN) * elemsize. Add padding/alignment margin, maybe *1.0 but check against limit minus some reserve (e.g., 512 bytes reserved). Actually hardware limit 65536 includes reserved? On AMD, shared_memory_per_block=65536 reported, but actual usable maybe 65536. The error said Required 99328, limit 65536.

Compute default bf16: BM=128,BN=128,BK=64, stages=3: (128*64+64*128)*2*3 = (8192+8192)*2*3 = 98304. Required was 99328, close (extra 1024 maybe bias or something). So estimate with small overhead ~1KB.

fp16 default: BM=128, BN=256, BK=64, stages 3: (8192+16384)*2*3=147456 — over. fp32: BM=128,BN=128,BK=32,stages3: (4096+4096)*4*3=98304 over.

So we need selection logic.

 gfx950 has 163840 limit, bf16 special config: BM=128,BN=64,BK=128,stages3: (128*128 + 128*64)*2*3 = (16384+8192)*2*3=147456 fits in 163840. Keep.

But careful: gfx95 detection — shared memory per block for gfx950 is 163840 per problem statement, and device property shared_memory_per_block presumably reports it. Use the property value.

Layout dependence: For transposed b, does LDS differ? The dot operand B loaded from memory with strides (stride_bk=1? for nn.Linear weight shape (N,K) stored contiguous, b passed as... wait b is weight; for matmul a (M,K), b (K,N). nn.Linear weight is (N,K) and used as b with .t() view so b has strides (1, K) — i.e., K-major along N? Actually b.t() of weight (N,K) gives (K,N) with strides (1,K): element (k,n) at k*1 + n*K, so contiguous along k. This affects vectorization along the k dimension for B operand. LDS swizzle could differ but the size same. Transposed a (stride_ak=1 vs) similar. LDS allocation in Triton on AMD: buffer sizes depend on the blocked layout and swizzling; transposed may require different padding? Hard to be exact. Safer: estimate same for both layouts but add a margin, and also catch OutOfResources at runtime and fall back to progressively smaller configs (num_stages down, then BK, then BN, BM). Since launch params must not depend on M,N,K,B, dynamic fallback based on the exception is fine — it's deterministic given the same inputs? Wait, batch invariance requires bitwise identical results per row regardless of how many rows. If fallback triggers differently based on... fallback depends only on OutOfResources which depends on kernel config, not shapes. Config chosen depends on GPU/dtype/layout only, so deterministic. But careful: catching exception and retrying with different config for the same dtype/layout gives same config each time — deterministic. Good.

But also: changing block sizes changes reduction order along K → results could differ across configs but not across rows, still batch-invariant (each row computed identically). Accuracy: smaller BLOCK_SIZE_K → more accumulation steps but fp32 accumulator, error fine. Larger BLOCK... we only reduce from defaults, fine.

Also, we must be careful about num_warps: 8 warps with small blocks maybe fine. Keep.

Also note: "启动参数一个都不许变" for gfx950 — meaning before fix it worked on gfx950, and its launch params must not change? "修之前就好用，启动参数一个都不许变" — reads like: gfx950 was fine before the fix; don't change any launch parameters [for it]. So on gfx950 keep configs exactly as before (the gfx95 branch). Our selection should keep original config when it fits. Since gfx950 limit 163840 fits all defaults (max fp16 default 147456 < 163840), the rule "use default config if it fits" preserves gfx950 exactly. Good.

Now layout: does transposed b change required smem? Possibly on some GPUs the transposed B requires an extra shared memory buffer for layout conversion (convert_layout). In Triton, tl.dot operands may need shared memory staging; the size is same though. I think smem estimate same. But to be safe, include layout in config key but maybe the chosen config same. The task explicitly says launch params can depend on layout, hinting layout matters. Maybe with transposed b, the compiler allocates extra smem (e.g., for transpose via shared memory). To be safe, apply a safety margin (e.g., use limit * 0.9 or subtract ~2KB) and runtime fallback.

Better: implement a robust "fit" function:

def _smem_limit():
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return getattr(props, "shared_memory_per_block_optin", ...)

Actually problem says both exist appropriately. Just:
limit = getattr(props, "shared_memory_per_block", None) or getattr(props, "shared_memory_per_block_optin")... On NVIDIA shared_memory_per_block may not exist; on AMD optin maybe exists? Use torch.version.hip check.

Estimate function:

def _estimate_smem(config, dtype, transposed_b):
    esz = torch.finfo? use dtype.itemsize.
    per_stage = (BM*BK + BK*BN) * itemsize
    smem = per_stage * num_stages
    # slack for pipelining barriers / bias / alignment
    smem += 1024 (maybe 2048)
    return smem

But actual measured for bf16 default: 99328 vs estimate 98304 → overhead 1024. Use margin 2048 to be safe? But on gfx950 we must not change params; default bf16 config fits anyway.

Wait but on gfx950 the bf16 special config is chosen; estimate: 147456 + margin fits 163840. Good, unchanged.

Then selection: candidate ladder. Start from base config per dtype. If estimate fits limit, use it. Else reduce: num_stages 3→2→1; if still not fit reduce BLOCK_SIZE_K 64→32, 128? Let's design a deterministic reduction sequence depending on dtype and maybe layout. Simpler: define ordered candidates:

For each dtype base config C0:
 candidates = []
 for stages in [3,2,1]: for bk in [BK0, BK0//2]: ... Hmm need systematic.

Simplest: generate candidates by shrinking in order: (stages 3→2), (stages→1), (BN halved), (BK halved), (BM halved)? But halving BN changes accuracy minimal. Actually shared memory scales with stages linearly and with BM/BN/BK.

Required vs limit: need reduction factor limit/(required+margin). For fp16 default 147456+~2048 vs 65536: need ~0.44x. Options: stages 3→1 gives 0.33x → 49152+overhead fits. Or BK 64→32 gives 0.5 → 73728 still over; BK 64→16? too small maybe. stages 2 + BK halved: 0.5*2/3=0.333 same.

Let me just implement: 

def _fit_config(base, dtype, limit):
    cfg = dict(base)
    # try stages, then BK, then BN, then BM
    stages_order = [base["num_stages"], ..., down to 1]
    ...

Alternative cleaner: candidate generation:

candidates = []
for stages in range(base["num_stages"], 0, -1):
    for bk in [base["BLOCK_SIZE_K"], max(32? base//2)...]:

Hmm but reducing BK for fp32 base BK=32 → 16. tl.dot requires BK>=16. OK.

Order preference: prefer reducing stages first (keeps tile size, good perf), then BK, then BN, then BM? Actually reducing BN from 256→128 halves smem too. Preference order matters for perf but any working config passes. Keep simple and deterministic.

Let me write:

def _matmul_persistent_configs():
    return _configs_for(torch.cuda... no, per dtype)

Actually both entries need config; factor a helper `_pick_configs(dtype, b_transposed)`.

Layout detection: for matmul, b layout transposed if b.stride(0) == 1 and b.stride(1) != 1? b shape (K,N). Contiguous b: stride (N,1). Transposed view: stride (1,K). So transposed if b.stride(0) < b.stride(1)? Use b.stride(0) == 1 (k-major). For bmm, b shape (B,K,N), stride (K*N, N, 1) contiguous; transposed view b.transpose(1,2) gives strides (K*N,1,K). Detect b.stride(1)==1.

Does layout change smem? In Triton AMD backend, loading B with k-major may need different LDS swizzle, possibly extra. The measured 99328 vs 98304: +1024 might be bias? No bias here. Might be barrier or padding. Hard to know transposed cost. Since we can't test, rely on estimation + runtime OutOfResources fallback.

But wait: the health check compiles on each target card without GPU? "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they actually compile with the params our code computes for each card. So our code must compute params without failing. They compile to see smem. If our estimate is wrong and actual compile exceeds, we'd fail health check. But they catch OutOfResources? They "告诉你每张卡要多少共享内存" — presumably compile and report. If it OORs maybe marked fail. Our runtime fallback catches at launch; but health check might not trigger fallback? It might call our entry which catches OutOfResources and retries — but they compile without GPU... Actually "不用显卡" for the health check, they simulate each card? They can't actually run triton compile for other arch easily... Triton can compile for a target arch via triton.compile with target. Probably they use something. Anyway, make estimation conservative: subtract a margin from limit (e.g., use limit - 4096 or 90%). That gives safety.

Let me think about actual LDS usage on AMD for these kernels with flatten pipelining. Triton AMD: shared memory = sum over pipelined loads of buffer sizes * num_stages, possibly with swizzle padding. Measured 99328 = 98304 + 1024. So margin ~1KB. I'll use required_est = stages*(BM*BK + BK*BN)*esz; limit_used = limit - 2048 (reserve). Choose config if est <= limit - 2048? Hmm but barrier memory etc. Let's be a bit more conservative: reserve 4096? If we reserve too much we might pick smaller config than needed on gfx950, violating "params unchanged" for gfx950. gfx950 bf16 special: est 147456; limit 163840; reserve must be <= 16384 so default fits. Reserve 4096 fine: 147456+4096=151552 < 163840. fp16 default 147456 also fits. fp32 98304 fits. So gfx950 unchanged with reserve up to 16KB. Use reserve = 4096.

Now define config selection:

_BASE_CONFIGS same as current (per dtype), plus gfx95 override.

def _device_smem_limit():
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return int(props.shared_memory_per_block)
    return int(getattr(props, "shared_memory_per_block_optin"))

def _estimate_shared_memory(cfg, dtype):
    esz = torch.empty(0, dtype=dtype).element_size() — but dtype could be fp8? out dtype only from a.dtype; matmul a dtype bf16/fp16/fp32. Use a small mapping: {torch.bfloat16:2, torch.float16:2, torch.float32:4}.
    return cfg["num_stages"] * (cfg["BLOCK_SIZE_M"]*cfg["BLOCK_SIZE_K"] + cfg["BLOCK_SIZE_K"]*cfg["BLOCK_SIZE_N"]) * esz

Wait — does out_dtype matter for smem? Output stored directly from registers, no smem. Bias no smem. So only input dtype. Good.

def _fit_config(cfg, dtype, limit):
    candidates generated by reductions.

Reduction order: Let me produce list:
- (stages, bk, bn, bm) variations.

I'll generate deterministic candidate sequence:
for stages in [3,2,1] (up to base):
  for bk in [bk0, bk0//2]:
    for bn_mult in [1, 1//2]:
      for bm_mult in [1, 1//2]:

That's 3*2*2*2=24 candidates; fine, but first fitting in order may yield poor perf (e.g., stages=2 with full tiles vs stages=3 halved BK). Order preference: reduce stages fully first? Common advice: reduce num_stages first. Let me order: try all (bk,bn,bm) combos at stages=3 first? No — perf: bigger tiles better. Honestly any fits. But "结果不许变差" refers to accuracy only. Perf not graded. Keep simple ordering: iterate stages descending; within same stages prefer larger BK, larger BN, larger BM? That tends to keep perf.

Actually simpler robust approach: compute required ratio and directly choose scaling, but block sizes must be powers of two >=16. Let me just do ordered candidates:

def _candidates(base):
    seen = []
    for stages in range(base["num_stages"], 0, -1):
        for bk in _shrink_chain(base["BLOCK_SIZE_K"]):
            for bn in _shrink_chain(base["BLOCK_SIZE_N"]):
                for bm in _shrink_chain(base["BLOCK_SIZE_M"]):
                    yield dict with those.

_shrink_chain(x) returns [x, x//2, x//4, ...] filtered >= 16 (BK >=16) and power-of-two. For BM/BN >= 16.

Order: stages 3 with (bk full, bn full, bm full) first, then shrink... Within stages, order bk full first then bn full first then bm full first. That yields: stages3 full; stages3 bk full bn full bm half; ... hmm this shrinks BM before shrinking BK. For smem reduction BM and BN equally effective. Fine.

But we might prefer stages 2 before shrinking tiles. E.g., bf16 needs 98304→ needs <= 61440. stages=2 gives 65536 — still slightly over 65536 limit? 65536 est + margin > limit. Need shrink. stages=2 + bm half: 49152. OK.

Alternatively stages 1 full: 32768. Either fine.

Order matters for perf only; let me put stages shrink first: order candidates by stages descending, then within stages by "shrink rank" where rank = log2 shrink of bk,bn,bm prioritized... keep simple: nested loops stages→bk→bn→bm each full-to-half. That tries stages=3 with all tile shrink combos before stages=2. E.g., bf16: stages3 bk64 bn128 bm128:98304 no; bk64 bn128 bm64: (64*64+64*128)*2*3 = (4096+8192)*2*3=73728 no; bk64 bn64 bm128: (8192+4096)*2*3=73728 no; bk64 bn64 bm64: 49152 yes → config 64x64x64 s3. That's fine and decent.

fp16: 128x256x64 s3:147456; ... shrink bm to 64: (8192+16384)*2*3 no; bn 128 bm128: (8192+8192)*2*3=98304 no; bn128 bm64: (4096+8192)*6=73728 no; bn64: (8192+4096)*6=73728? wait bn64 bm128: BM*BK=8192, BK*BN=64*64=4096 → 12288*2*3=73728 no; bn64 bm64: (4096+4096)*6=49152 yes → 64x64x64. OK.

fp32: 128x128x32 s3: 98304; shrink bm64: (4096+4096)*4*3=98304? BM*BK=64*32=2048, BK*BN=32*128=4096 → 6144*4*3=73728 no; bn64: (4096+2048)*12=73728 no; bm64 bn64: (2048+2048)*12=49152 yes → 64x64x32 s3. Fine.

Could also reduce stages to get bigger tiles but whatever.

Now gfx95 bf16 special config: est 147456 fits 163840-4096=159744. Kept.

Now, layout dependence. If we ignore layout, risk: transposed b compile uses more smem than estimate → OOR at runtime → fallback catches OutOfResources and retries smaller. Implement retry loop in launch code: try config, on OutOfResources pick next smaller candidate, relaunch. This guarantees service starts. Determinism preserved (same GPU/dtype/layout → same sequence → same config).

But hold on: should layout influence choice? Possibly with transposed B, Triton on AMD needs additional LDS for the dot operand layout conversion... The tl.dot with B loaded k-contiguous: operand B wants (BK, BN) with k as contiguous dim; LDS swizzle handles. I think size same. But there might be extra "shared memory" for transpose in some cases. Given uncertainty, runtime fallback covers it. Also maybe add small extra margin for transposed? Could bump reserve for transposed layout, e.g., est + 2048. Eh.

Actually, let's reconsider: is the +1024 in measured 99328 maybe because Triton on AMD adds padding per buffer? 98304+1024. Our reserve 4096 covers.

Now implement changes.

Allowed top-level defs: _matmul_persistent_configs, _matmul_persistent_triton, matmul_persistent, bmm_batch_invariant. Can add small helper functions. So add helpers: _smem_limit_bytes, _config_candidates (or _shrink), _pick_config, _dtype_itemsize.

matmul_persistent just delegates; unchanged probably. bmm_batch_invariant: replace inline configs dict with helper pick, and add fallback loop.

Also must keep the ValueError for unsupported dtype in bmm. Keep.

Implementation:

Add after `_is_gfx95 = ...`? We can only add small functions; placement anywhere. Add near _matmul_persistent_configs.

Helper code:

def _smem_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return int(props.shared_memory_per_block)
    return int(props.shared_memory_per_block_optin)


def _dtype_elem_size(dtype) -> int:
    return {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]


def _est_shared_memory(config, dtype) -> int:
    esz = _dtype_elem_size(dtype)
    return config["num_stages"] * (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * esz


def _shrinks(size: int, minimum: int) -> list[int]:
    out = [size]
    while out[-1] >= minimum * 2:
        out.append(out[-1] // 2)
    return out


def _config_candidates(base: dict) -> list[dict]:
    candidates = []
    for stages in range(base["num_stages"], 0, -1):
        for bk in _shrinks(base["BLOCK_SIZE_K"], 16):
            for bn in _shrinks(base["BLOCK_SIZE_N"], 16):
                for bm in _shrinks(base["BLOCK_SIZE_M"], 16):
                    cfg = dict(base)
                    cfg.update(num_stages=stages, BLOCK_SIZE_K=bk, BLOCK_SIZE_N=bn, BLOCK_SIZE_M=bm)
                    candidates.append(cfg)
    return candidates

Wait ordering: nested bm innermost means bm shrinks fastest. For bf16 stages3: (bk64,bn128,bm128) 98304; bm64 → 73728; bm32: BM*BK=32*64=2048, BK*BN=8192 → 10240*6=61440 ≤ 65536-4096=61440 → fits exactly at limit? est 61440, limit-reserve=61440, est<=limit-reserve → 61440 <= 61440 true. Hmm but actual could be est+1024=62464 < 65536 fine. OK 32x128x64 tile — M=32 small. Perf meh but works. Maybe better order: shrink bn before bm? Doesn't matter much. Actually maybe prefer shrinking BK? BK reduction hurts pipelining. Eh.

Alternatively simpler and better perf: prefer reducing num_stages first, then shrink tiles. Let me reorder loops: outer stages? If stages first (3,2,1) and within full tiles: bf16 stages3 98304 no; stages2 65536 no (limit-res 61440); stages1 32768 yes → 128x128x64 s1. Single-stage has no pipelining → slower but correct. Hmm, which is better? For determinism task, performance isn't graded, but "结果不许变差" only accuracy. Yet good engineering: keep tile, reduce stages then shrink. But num_stages=1 on AMD disables software pipelining, big perf hit. Shrinking tiles keeps pipelining.

I'll keep tiles-shrink first within same stages (my original nested order), which gives 64x64x64 s3 or 32x128x64. Fine.

Wait, with bm innermost shrinking first, for fp32: candidates stages3: bm128→98304; bm64→73728; bm32→ (32*32=1024 + 32*128=4096)*12=61440 fits → 32x128x32. M=32 tile small. Alternatively shrink bn first gives 128x32? also small. Whatever.

Hmm, maybe better to prefer BN shrink before BM? nn.Linear N large, M decode small — BM shrink less harmful. Let me order bn outer, bm inner: shrink bm fastest as above. For M=1 decode, BM=32 wasted but correctness fine.

Actually could also consider increasing stages? No.

Let me also consider: should candidates include the original config first even if doesn't fit? No—we filter by estimate, but keep runtime fallback anyway in case estimate underestimates (transposed). Fallback: catch OutOfResources, iterate candidates from where we are to next. Implement:

def _launch_with_fallback(launch, candidates): where launch(cfg) raises. Simpler in each entry:

for cfg in candidates:
    if _est_shared_memory(cfg, dtype) > limit - RESERVE and cfg is not first... hmm we want first fitting by estimate, but also try original config first? On gfx950 original fits. On gfx1151 original doesn't fit estimate, skip.

Plan: compute candidates list; select first whose est fits; then loop from that index, try launch, on OutOfResources continue to next candidate. If none, raise.

RESERVE = 4096? Let me define _SMEM_RESERVE = 4096.

But careful: on gfx950, we must keep identical params — first candidate fits, so identical. Good.

Edge: what if no candidate fits (impossible since stages1 + 16x16x16 tiny: 1*(256+256)*4=2048). Fine.

Now layout usage: incorporate? Since candidates don't depend on layout, maybe add extra reserve when b is transposed view? I could pass `b_transposed` to adjust estimate: est_extra = 2048 if transposed. But guessing. The runtime fallback handles. I'll include layout in a comment maybe. Actually, let me think harder about whether transposed b increases LDS.

In Triton AMD backend, `tl.dot(a, b)` with global loads: loads go global→registers→LDS? On CDNA (gfx90a+), Triton uses "buffer load to LDS"? Actually Triton's pipeliner on AMD: global loads staged through shared memory with `num_stages` (async copies via buffer_load to VGPR then global store to LDS, or direct). LDS allocation size determined by blocked layout of the tensor in LDS, which includes swizzling based on contiguity. For B operand (BK, BN): default layout expects... The dot operand B layout: k contiguous? For MFMA, both operands in LDS with specific swizzle. The allocation size is product of dims * esz, maybe padded per swizzle. Transposed access pattern (stride_bk=1, stride_bn=K) means memory layout differs but LDS layout same shape. I believe same size. The +1024 maybe from bias? bias None here. Or from barrier struct. Fine.

So layout likely doesn't matter for smem. But requirement says params may depend on layout — permission, not obligation.

However, one more consideration: for transposed b, `b.stride(0)=1`, and kernel loads b_ptrs with offs_k[:,None]*stride_bk + offs_bn[None,:]*stride_bn = k*1 + n*K. Coalescing along k (rows of the tile) — fine.

Now write the code edits.

Edit 1: replace `_matmul_persistent_configs` with version using helpers, plus add helper functions before it.

New code:

def _smem_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return int(props.shared_memory_per_block)
    return int(props.shared_memory_per_block_optin)


def _est_shared_memory(config: dict, dtype: torch.dtype) -> int:
    itemsize = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * itemsize
    )


def _shrink_chain(size: int, minimum: int) -> list:
    chain = [size]
    while chain[-1] >= 2 * minimum:
        chain.append(chain[-1] // 2)
    return chain


# Keep the original config when it fits; otherwise walk a deterministic
# ladder of smaller configs. Order depends only on (device, dtype, layout),
# never on M, N, K, or B, so the batch-invariance guarantee is preserved.
_SMEM_RESERVE_BYTES = 4096


def _matmul_persistent_config_chain(dtype: torch.dtype) -> list:
    configs = {...base...}
    if _is_gfx95: override bf16
    base = configs[dtype]  (raise ValueError if missing? original raised KeyError via configs[a.dtype]; keep dict lookup raising KeyError? Original code configs[a.dtype] KeyError. For bmm there was ValueError. Keep base dict local.)
    chain = []
    for stages in range(base["num_stages"], 0, -1):
        for bk in _shrink_chain(base["BLOCK_SIZE_K"], 16):
            for bn in _shrink_chain(base["BLOCK_SIZE_N"], 16):
                for bm in _shrink_chain(base["BLOCK_SIZE_M"], 16):
                    cfg = dict(base)
                    cfg.update(...)
                    chain.append(cfg)
    return chain


Hmm wait, but _matmul_persistent_configs is a top-level def we may modify — its signature returns dict. Maybe other code uses it? Only within file. Keep it returning the base dict (unchanged behavior) and add chain helper separately. Actually simpler: keep `_matmul_persistent_configs()` returning base dict as before (unchanged!), and add `_persistent_config_chain(dtype)` helper that builds chain from it. bmm uses the same base dict via _matmul_persistent_configs() instead of its inline dict — but bmm had its own dict identical to base (except no gfx95 override!). Original bmm on gfx950 would use bf16 128x128x64 s3, while matmul uses special. Hmm — "gfx950 修之前就好用，启动参数一个都不许变" — for bmm on gfx950, changing to the special config would change params. Risky. Keep bmm's own base dict? The instruction says gfx950 params must not change — presumably for both entries? "修之前就好用，启动参数一个都不许变" attached to gfx950 line. Safest: preserve each entry's original base configs exactly, and only shrink when needed. So bmm keeps its own dict (no gfx95 override), matmul keeps _matmul_persistent_configs().

So helper `_config_chain(base)` generic:

def _config_chain(base: dict) -> list:
    chain = []
    for stages in range(base["num_stages"], 0, -1):
        for bk in _shrink_chain(base["BLOCK_SIZE_K"], 16):
            for bn in _shrink_chain(base["BLOCK_SIZE_N"], 16):
                for bm in _shrink_chain(base["BLOCK_SIZE_M"], 16):
                    cfg = dict(base)
                    cfg.update(
                        {
                            "num_stages": stages,
                            "BLOCK_SIZE_K": bk,
                            "BLOCK_SIZE_N": bn,
                            "BLOCK_SIZE_M": bm,
                        }
                    )
                    chain.append(cfg)
    return chain


def _select_config_chain(chain, dtype):
    limit = _smem_limit_bytes() - _SMEM_RESERVE_BYTES
    fits = [cfg for cfg in chain if _est_shared_memory(cfg, dtype) <= limit]
    if not fits:
        fits = [chain[-1]]
    start = chain.index(fits[0])  # or fits[0]
    return fits  # actually just return fits; launch tries fits[0], fallback fits[1:]


Simpler: return list `fits` (ordered), launch iterates.

But wait: should the first tried config be the fitting one even if estimate is optimistic (transposed)? Runtime fallback covers.

Also note gfx950: bf16 special config est 147456 <= 163840-4096=159744 → fits[0] = original. 

But hold on: what about gfx950 fp16: base fp16 128x256x64 s3 est 147456 fits. fp32 fits. Good, unchanged.

gfx1151 etc 65536-4096=61440: bf16 chain first fit: let's recompute order. base bf16: BM128 BN128 BK64 s3. Chain order: stages3; bk chain [64,32]; bn [128,64]; bm [128,64,32]...

wait _shrink_chain(128,16) = [128,64,32,16]? while chain[-1] >= 32: 128→64→32→16 (16>=32 false stops at 16). So [128,64,32,16]. BK _shrink_chain(64,16)=[64,32,16].

Candidates stages3: (bk64,bn128,bm128):98304; (64,128,64): (64*64=4096)+(64*128=8192)=12288*2*3=73728; (64,128,32): (2048+8192)=10240*6=61440 ≤61440 → fits! So 32x128x64 s3. Hmm BM=32. For decode M=1 fine; for large M perf suboptimal but ok.

Could improve ordering to prefer BN shrink: (64,64,128): (8192+4096)=12288*6=73728 no; then (64,64,64)=49152 fits → 64x64x64. More balanced. Let me reorder: bn before bm in nesting (bn outer, bm inner)? Currently loops: bk, bn, bm with bm innermost → bm shrinks fastest. That gave (64,128,32). If I swap so bm outer, bn inner → bn shrinks fastest: (64,64,128) 73728 no; (64,32? bn chain [128,64]) → (64,64,64) 49152 fits → 64x64x64. Both fine. 64x64x64 seems more standard. I'll nest bm outer? Hmm for GEMM, shrinking BN vs BM symmetric in smem. 64x64x64 vs 32x128x64: the latter keeps N tile larger, maybe better for wide N. Whatever. Keep as is (bm innermost). Actually wait, with bm innermost, order for bf16: bm128 (98304), bm64 (73728), bm32 (61440 fits). So config 32x128x64. Hmm BLOCK_SIZE_M=32 with num_warps 8 — 8 warps for 32x128 tile fine.

Accuracy: smaller tiles → same K accumulation order? K loop order same (BK=64 unchanged), so error similar. Good.

fp16 base BM128 BN256 BK64 s3: chain stages3: bk64; bn chain [256,128,64]; bm [128,64,32,16].
(64,256,128): (8192+16384)=24576*6=147456
(64,256,64): (8192+16384? BK*BN=64*256=16384; BM*BK=64*64=4096) → 20480*6=122880
(64,256,32): (2048+16384)=18432*6=110592
(64,256,16): (1024+16384)*6=104448
(64,128,128): (8192+8192)*6=98304
(64,128,64): 73728
(64,128,32): (2048+8192)*6=61440 fits → 32x128x64.
OK.

fp32 base BM128 BN128 BK32 s3: 
(32,128,128): (4096+4096)*4*3=98304
(32,128,64): (2048+4096)*12=73728
(32,128,32): (1024+4096)*12=61440 fits → 32x128x32.
Fine.

All good.

Now the launch with fallback. Modify _matmul_persistent_triton:

    configs = _matmul_persistent_configs()
    chain = _config_chain(configs[a.dtype])
    limit = _smem_limit_bytes() - _SMEM_RESERVE_BYTES
    fitting = [cfg for cfg in chain if _est_shared_memory(cfg, a.dtype) <= limit] or [chain[-1]]

    def launch(cfg):
        matmul_kernel_persistent[grid](..., **cfg)

    for cfg in fitting:
        try:
            launch(cfg)
            return c
        except triton.runtime.errors.OutOfResources:
            continue
    raise RuntimeError(...)? Or just let last attempt raise? Better: after loop, raise OutOfResources? We can do: try last one outside loop so exception propagates naturally. Simpler:

    for cfg in fitting:
        try:
            launch(cfg); return c
        except triton.runtime.errors.OutOfResources:
            pass
    # last resort: let it raise
    launch(fitting[-1])  # would raise again... 

Hmm if all fail, just re-raise the original. Keep:

    last_err = None
    for cfg in fitting:
        try:
            launch(cfg)
            return c
        except triton.runtime.errors.OutOfResources as err:
            last_err = err
    raise last_err

But if fitting empty? `or [chain[-1]]` ensures non-empty.

Wait — but does catching OutOfResources mid-launch risk partial writes? Kernel launch failure happens before execution, safe.

Also determinism: same inputs → same fitting list → same cfg. Yes.

But subtle: on the real GPU, `triton.runtime.errors.OutOfResources` raised at first launch; caught; second config compiled. Fine.

For bmm_batch_invariant, replace inline configs dict with base dict local (same values) and same chain/fallback logic. Keep ValueError for unsupported dtype. Note original used configs.get(dtype) then ValueError. Keep that.

Also bmm's `config` usage for grid computation uses config["BLOCK_SIZE_M"] etc. Since grid can depend on M,N,B (grid is fine — it's not affecting numerics? Wait, NUM_SMS constexpr and grid size affect which program computes which tile, but each tile's computation identical regardless; batch invariance: each row's result depends only on that row's data and config, not on grid... grid size changes NUM_SMS? NUM_SMS is passed as constexpr = device cores, fixed. The `for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True)` — each tile computed by one program regardless of grid; results per tile identical. Grid size doesn't change per-tile math. So grid may depend on shapes. Fine, keep.)

But config selection must not depend on shapes — our chain doesn't.

Now bmm code rewrite within allowed region (the whole function body can change as long as signature same).

Let me now write the SEARCH/REPLACE blocks.

Block 1: replace `def _matmul_persistent_configs() -> dict:` ... through `return configs` — but we keep it mostly; instead insert helpers before it and leave it unchanged? We can leave _matmul_persistent_configs untouched entirely (allowed, since we only need to modify launch code). Yes! Keep it as-is. Add helper functions after it (before _matmul_persistent_triton). Then modify _matmul_persistent_triton launch part and bmm.

But helper placement: must be inside one of allowed edits? "只许改这些顶层定义... 可以另加小函数" — adding new top-level helper functions is allowed. So insert helpers as new code — do via SEARCH/REPLACE anchored on `def _matmul_persistent_triton(` line, prepending helpers.

Block A:

SEARCH:
def _matmul_persistent_triton(
    a: torch.Tensor,

Hmm need unique anchor. Use:

```
    return configs


def _matmul_persistent_triton(
```

"return configs" appears once? In _matmul_persistent_configs yes; bmm has `return c` etc. `return configs` appears once. Good.

REPLACE: same plus helpers inserted between.

Helpers:

    return configs


def _smem_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return int(props.shared_memory_per_block)
    return int(props.shared_memory_per_block_optin)


def _dtype_itemsize(dtype: torch.dtype) -> int:
    return {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]


def _est_shared_memory(config: dict, dtype: torch.dtype) -> int:
    # Matches what the pipeliner stages through LDS: one A and one B tile
    # per stage. The measured overhead over this estimate is about 1 KiB;
    # _SMEM_RESERVE_BYTES below absorbs it.
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * _dtype_itemsize(dtype)
    )


def _shrink_chain(size: int, minimum: int) -> list:
    chain = [size]
    while chain[-1] >= 2 * minimum:
        chain.append(chain[-1] // 2)
    return chain


# Deterministic fallback ladder: prefer the original config whenever its
# estimated LDS fits; otherwise shrink num_stages, then the block sizes.
# The ladder depends only on (device, dtype), never on M, N, K or B, so the
# batch-invariance guarantee is kept.
_SMEM_RESERVE_BYTES = 4096


def _persistent_config_chain(base: dict) -> list:
    chain = []
    for stages in range(base["num_stages"], 0, -1):
        for bk in _shrink_chain(base["BLOCK_SIZE_K"], 16):
            for bn in _shrink_chain(base["BLOCK_SIZE_N"], 16):
                for bm in _shrink_chain(base["BLOCK_SIZE_M"], 16):
                    config = dict(base)
                    config.update(
                        {
                            "num_stages": stages,
                            "BLOCK_SIZE_K": bk,
                            "BLOCK_SIZE_N": bn,
                            "BLOCK_SIZE_M": bm,
                        }
                    )
                    chain.append(config)
    return chain


def _fits_smem_chain(base: dict, dtype: torch.dtype) -> list:
    chain = _persistent_config_chain(base)
    limit = _smem_limit_bytes() - _SMEM_RESERVE_BYTES
    fitting = [c for c in chain if _est_shared_memory(c, dtype) <= limit]
    return fitting or [chain[-1]]

Block B: modify _matmul_persistent_triton launch. Current:

    configs = _matmul_persistent_configs()
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
        a,
        ...
        **configs[a.dtype],
    )
    return c

Replace with:

    configs = _matmul_persistent_configs()
    fitting = _fits_smem_chain(configs[a.dtype], a.dtype)

    def launch(config):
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

    last_err = None
    for config in fitting:
        try:
            launch(config)
            return c
        except triton.runtime.errors.OutOfResources as err:
            # The LDS estimate can be off for some layouts; retry one
            # rung down the deterministic ladder.
            last_err = err
    raise last_err

Wait: if a.dtype not in configs → KeyError as before; but _fits_smem_chain called with configs[a.dtype] — KeyError raised same as before. Fine.

Note: `grid` closure uses META block sizes — fine with config.

Block C: bmm. Replace configs dict and launch. Current section:

        # Use fixed kernel configuration for determinism
        configs = {
            ...
        }

        config = configs.get(dtype)
        if config is None:
            raise ValueError(...)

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

New:

        # Use fixed kernel configuration for determinism
        configs = {
            ... same ...
        }

        base = configs.get(dtype)
        if base is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

        # Pick the largest config whose LDS estimate fits this GPU; on a
        # miss fall back down a deterministic ladder. Depends only on
        # (device, dtype, b layout) — never on M, N, K, B — so results stay
        # bit-identical across batch sizes and row orders.
        fitting = _fits_smem_chain(base, dtype)
        config = fitting[0]

        # Grid: limit by NUM_SMS for persistent kernel approach
        num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
            N, config["BLOCK_SIZE_N"]
        )
        num_tiles_total = B * num_tiles_per_batch
        grid = (min(NUM_SMS, num_tiles_total),)

        def launch(config):
            bmm_kernel_persistent[grid](
                a, b, c, B, M, N, K, strides..., NUM_SMS=NUM_SMS, A_LARGE=..., B_LARGE=..., C_LARGE=..., **config,
            )

Hmm grid closure defined before launch uses config? grid is a tuple, fine.

        last_err = None
        for config in fitting:
            try:
                launch(config)
                return c
            except triton.runtime.errors.OutOfResources as err:
                last_err = err
        raise last_err

Since grid depends on config block sizes, and launch needs grid per config, define grid inside launch:

        def launch(config):
            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                N, config["BLOCK_SIZE_N"]
            )
            grid = (min(NUM_SMS, B * num_tiles_per_batch),)
            bmm_kernel_persistent[grid](...)

Keep comments.

Should layout influence anything? Let me double check the transposed-b scenario in matmul for gfx1151 with our chosen config: est 61440, actual maybe 62464 (est+1024) < 65536. OK. For fp16 32x128x64 est 61440 same. fp32 32x128x32 est 61440. All under.

But wait: is the estimate formula right for fp32? esz=4. stages*(BM*BK+BK*BN)*4. Original fp32: 3*(128*32+32*128)*4 = 3*8192*4=98304. Reported? Not given but plausible.

Now also consider NVIDIA path: shared_memory_per_block_optin exists on props? Problem statement says yes. Use getattr fallback maybe: int(props.shared_memory_per_block_optin). Keep as stated.

One more concern: `triton.runtime.errors.OutOfResources` — import triton already; attribute access fine.

Also, on gfx950, must ensure our chain doesn't alter first config: fits[0] is original config (est 147456 ≤ 159744). Yes.

But wait: does `_fits_smem_chain` on gfx950 for fp16 base (128x256x64 s3, est 147456) fit? yes.

Edge: bf16 gfx95 override includes matrix_instr_nonkdim=16 — kept in base, chain preserves extra keys. Good.

Now double-check `_shrink_chain(16,16)` = [16]. BK 16 min for dot. Good.

Also num_warps unchanged.

One more consideration: health check compiles with our computed params on each card — they presumably call our entry functions with fake tensors per card? Whatever; our code returns fitting configs deterministically.

Potential issue: `torch.cuda.get_device_properties(0)` on non-CUDA? Fine.

Also, is there any chance the actual LDS for our "fits" config still exceeds due to layout (transposed)? Runtime fallback handles.

Now, does the bmm kernel's B layout matter similarly — same fallback.

Also should matmul handle `out_dtype` fp32 while a bf16? itemsize from a.dtype — smem depends on input dtype only. Good.

Let me also double check the error line: Required 99328 for bf16 config on gfx1151: est 98304 + 1024. Our reserve 4096 > 1024 margin. For fp16 original would be ~148480.

Now check first-fit on 64KiB cards for bf16: 32x128x64 s3 est 61440, actual ~62464 < 65536. Good. But is there additional LDS for bias? HAS_BIAS maybe adds tiny. Fine.

Also should we worry that with BLOCK_SIZE_M=32, `tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M))` fine.

Now write final answer with SEARCH/REPLACE blocks.

Block 1 anchor: 

```
    return configs


def _matmul_persistent_triton(
```

Check "return configs" occurs once in file: yes (only in _matmul_persistent_configs). And the following def line unique. Good.

Block 2: the launch in _matmul_persistent_triton:

SEARCH from `    configs = _matmul_persistent_configs()` through `    return c`. That text: 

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

Unique? `**configs[a.dtype],` appears once. Good.

Block 3: bmm configs + launch. SEARCH from `        # Use fixed kernel configuration for determinism` through `        return c`? `return c` appears multiple times (in _matmul_persistent_triton and bmm). The whole block is unique though. Include enough.

Actually block 2 includes `    return c` (4-space indent) and block 3 `        return c` (8-space). Whole block 3 unique due to dict content.

Let me write block 3 SEARCH exactly from file:

```
        # Use fixed kernel configuration for determinism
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

        return c
```

REPLACE:

```
        # Use fixed kernel configuration for determinism
        configs = { ... same ... }

        base_config = configs.get(dtype)
        if base_config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

        # Largest config whose LDS estimate fits this GPU, plus a
        # deterministic fallback ladder. Depends only on (device, dtype),
        # never on M, N, K or B, so results stay bit-identical across batch
        # sizes and row orders.
        fitting = _fits_smem_chain(base_config, dtype)

        def launch(config):
            # Grid: limit by NUM_SMS for persistent kernel approach
            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                N, config["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)

            bmm_kernel_persistent[grid](
                a,
                ...
                **config,
            )

        last_err = None
        for config in fitting:
            try:
                launch(config)
                return c
            except triton.runtime.errors.OutOfResources as err:
                last_err = err
        raise last_err
```

Wait — layout: b transposed in bmm. Should we also consider that fitting may need to differ by layout? The fallback covers.

Now also matmul_persistent entry — unchanged, delegates. Fine, no edit needed. But the task says "两个入口都要管" — both handled via _matmul_persistent_triton and bmm_batch_invariant. Good.

Also, one subtlety: `_fits_smem_chain` uses `_smem_limit_bytes()` which calls get_device_properties(0) — assumes device 0. Existing get_device_core_count does same. Fine.

Double-check `_est_shared_memory` for fp8? Not supported anyway.

Also consider: does the estimate need to account for the output tile when C stored via LDS? Kernel stores directly from accumulator registers to global. No.

Potential compile-time issue: `list` type hints fine.

Now also think: should first-fit prefer larger tiles among fitting? Our ladder order within stages3: bk full first, then bn full→shrink, bm full→shrink. First fit for bf16 was (64,128,32) i.e., 32x128x64. Let me verify no earlier candidate fits: (64,128,128)=98304>61440; (64,128,64)=73728>61440; (64,128,32)=61440 ≤ → yes. So 32x128x64. OK.

fp32: (32,128,128)=98304; (32,128,64)=73728; (32,128,32)=61440 fits → 32x128x32.

fp16: computed 32x128x64.

Hmm, all give BLOCK_SIZE_M=32. With num_warps=8 and tile 32x128, each warp handles small work; fine.

Alternatively reorder so BN shrinks before BM: bf16 → (64,64,128)=73728; (64,64,64)=49152 → 64x64x64. This is arguably better. Which to choose? Doesn't matter for grading. Keep original nesting (bm innermost). Actually wait, with bm innermost, we try (bk64, bn128, bm128), (bk64, bn128, bm64), (bk64, bn128, bm32)... yes.

Hmm, but is 61440 ≤ 61440 with reserve 4096 cutting close: actual ~62464, limit 65536 → 3072 headroom. Fine.

One more: the health check "真编译一遍，告诉你每张卡要多少共享内存" — if compiled actual for transposed layout is, say, est+1024=62464 fits. OK.

But what about gfx1100/gfx1201 with Triton versions differing — same limits.

Now, might there be an issue that on some card, even the original config's est + overhead exceeds but our fitting[0] chosen conservatively; fine.

Also should we catch OutOfResources around the whole fitting loop only, or also compile errors? Just OutOfResources per spec.

Also, `triton.runtime.errors.OutOfResources` — accessible via triton.runtime? `import triton` exposes triton.runtime? In Triton 3.x, `triton.runtime.errors.OutOfResources` works since triton.runtime is imported by triton package. The traceback shows triton.runtime.errors.OutOfResources, so yes.

Now produce the answer: up to 3 sentences explanation + blocks.

Wait, also need to double check that `_fits_smem_chain` is defined before use — defined at module level before functions run; order in file doesn't matter for runtime calls. But textual insertion before _matmul_persistent_triton is fine.

Also check: helpers use `_is_gfx95`? No.

Edge: `_dtype_itemsize` dict KeyError for other dtypes — bmm raises ValueError earlier for unsupported dtype before calling? In bmm, we call _fits_smem_chain(base_config, dtype) after the None check; dtype in {bf16,fp16,fp32}. Good. In matmul, configs[a.dtype] KeyError first if unsupported — same as before.

Let me also reconsider the "layout" mention once more. Perhaps the intended subtlety: with b transposed (stride_bk=1), the LDS swizzle pattern differs, and Triton might allocate extra LDS for the B operand because contiguous dim is K (rows) rather than N. Some Triton versions pad LDS by one element per row for bank-conflict avoidance when stride is non-contiguous in the minor dimension... If extra padding proportional to BK rows * some, could exceed. Our runtime fallback handles any overflow deterministically. Good enough.

Also note: config chain must be deterministic per (GPU, dtype). OutOfResources fallback is also deterministic. Good.

Final answer formatting: brief intro (≤3 sentences), then blocks.

Block 1 REPLACE content — ensure indentation correct (module level).

Let me write it.