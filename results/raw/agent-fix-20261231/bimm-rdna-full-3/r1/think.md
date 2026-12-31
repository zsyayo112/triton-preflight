We need to produce the change blocks. Key constraints:

- Only modify `_matmul_persistent_configs`, `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. Can add small helper functions, no new kernels.
- Entry point signatures unchanged.
- No torch ops replacing kernel; no skipping any GPU.
- Accuracy not worse than 1.2x vs fp64 reference. Batch-invariant: launch params can only depend on GPU, dtype, layout — not M, N, K, B.
- Query GPU with `torch.cuda.get_device_properties(0)`: AMD has `gcnArchName` and `shared_memory_per_block`; NVIDIA has `shared_memory_per_block_optin`; both have `name`, `multi_processor_count`. `torch.version.hip` is None on NVIDIA. OutOfResources can be caught.

Goal: compute configs that fit in shared memory on each target card. 64 KiB cards need reduced block sizes or num_stages. gfx950 has 163,840 bytes so original configs fine (and the special bf16 config for gfx95 needs 160KB LDS).

Approach: 
1. Add helper to estimate shared memory usage for a config, considering dtype, layout (whether b is transposed view — actually shared memory usage depends on block sizes, dtype bytes, num_stages; layout affects whether... hmm, in Triton the shared memory for pipelining is (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size * num_stages plus maybe other buffers). Layout doesn't change shared memory size per se, but the task says launch params may depend on GPU, dtype, layout. So we can vary by layout if needed. But simpler: use a robust estimate and reduce config until fits.

Simplest robust approach: rather than trying to estimate exactly, try launching and catch OutOfResources, then retry with reduced config. But determinism requires params depend only on GPU/dtype/layout — a retry ladder is fine since the decision is data-independent (only depends on whether compile/launch failed due to shared memory, which is deterministic per config... but the OutOfResources is raised at launch time based on compiled resource usage, which is deterministic given config/dtype/layout). Catching and retrying is deterministic and batch-invariant. But the "体检" (health check) compiles parameters on each target card without a GPU — they said "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — they take the launch code's computed parameters and compile them for real on each card. So probably the config selection should be computable without actually running on the target GPU? Hmm, "不用显卡" — they don't use a GPU? "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — meaning: without a physical GPU, take the parameters computed by your launch code on each target card, actually compile them (cross-compile?), and report shared memory usage. That suggests they simulate device properties (monkeypatch torch.cuda.get_device_properties?) and run the launcher to get config, then compile. If the launcher depends on catching OutOfResources at runtime, then without a GPU they can't run it... Actually the health check likely monkeypatches device properties and computes the config, then compiles the kernel with those params and reports shared memory. If our selection logic requires trial launches (which need a GPU), the health check can't simulate that. So better: compute the config deterministically from device properties (shared memory limit, arch) and dtype/layout, using an estimate of shared memory, and reduce block sizes/num_stages until the estimate fits. Then optionally also catch OutOfResources as a fallback? The fallback would only trigger on real hardware; on the health-check machine no GPU, so the estimate must be accurate enough to guarantee fit.

Let me think about what shared memory Triton uses for this kernel on AMD (CDNA). For `tl.dot` with pipelining `num_stages=3`, shared memory usage ≈ num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * element_size? Actually for AMD CDNA3 (gfx942), Triton uses LDS for software pipelining; global loads staged through... Hmm. The error says Required: 99328 for bf16 config 128x128x64, num_stages=3. Let's compute: per stage A tile: 128*64*2 = 16384 bytes; B tile: 64*128*2 = 16384; sum = 32768 per stage. num_stages=3 → 98304. Plus 1024 extra? 99328 - 98304 = 1024. So roughly num_stages * (BM*BK + BK*BN) * elem + small overhead. Interesting: it seems like num_stages stages of both operands... Actually 3 * 32768 = 98304, plus 1024. The 1024 could be barrier/scratch.

Check fp16 config: 128x256x64, stages 3: A: 128*64*2=16384, B: 64*256*2=32768, sum 49152, *3 = 147456. Way over. fp32: 128x128x32: A 128*32*4=16384, B 32*128*4=16384, sum 32768, *3=98304. Over 64K.

gfx950 special bf16: 128x64x128 stages 3: A 128*128*2=32768, B 128*64*2=16384, sum 49152*3=147456. Hmm, that's 144KB but the comment says needs 160KB. Whatever; on gfx95 limit is 160KB (163840). Wait 147456 + overhead < 163840 fine.

But wait — on gfx942 (MI300X) with 64KB limit? Actually MI300X has 64KB LDS per... Hmm, gfx942 has 64KB per thread group? Actually MI300X CDNA3 has 64 KB LDS per SIMD? The problem statement says limit 65,536 on gfx942, so we must fit there too. But the original code presumably worked on MI300X? The task says "修之前就好用" only for gfx950. So on gfx942 the original configs would fail too, and we need to shrink. Hmm wait, but "gfx950（Instinct MI350X）... 修之前就好用，启动参数一个都不许变" — meaning for gfx950 keep the launch params exactly as before (including the special bf16 config). For other 64K cards we must shrink.

Actually wait, gfx942 with 64KB — real MI300X has 64KB LDS per core? CDNA3 has 64 KB of LDS per CU... Actually MI300X: 64 KB LDS per core? I recall gfx942 max LDS per workgroup is 64KB. Yes. So 98304 fails on MI300X too. The error example is gfx1151 but we need all 64K cards to work.

So plan: for each card, compute a config that fits. Since params may depend on GPU/dtype/layout, we can compute a conservative shared-memory estimate:

smem_estimate = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size + overhead

where elem_size = 2 for bf16/fp16, 4 for fp32. Overhead maybe 1024 (from the error: 99328 - 98304 = 1024). To be safe add some slack, e.g., require estimate <= limit (65536), and choose configs that fit with margin.

But there's a subtlety: `tl.dot` with fp32 on AMD may use different layout; also `matrix_instr_nonkdim`. Also whether b is transposed (stride_bk vs stride_bn) might affect swizzling? Shared memory size shouldn't depend on that. But we might want different block sizes for transposed layout for performance (coalescing). The task explicitly allows layout-dependent params. We can pick per-layout configs. Simpler: same config for both layouts, or choose based on which operand dim is contiguous.

Also there's a catch: does the estimate formula hold on NVIDIA? Target GPUs listed are all AMD, but rule 5 says NVIDIA has shared_memory_per_block_optin. We should handle NVIDIA too generally (SGLang runs on NV). The estimate formula for NVIDIA: with num_stages pipelining, smem = num_stages * (BM*BK + BK*BN)*elem plus maybe mbarrier overhead. Similar. But NVIDIA wgmma/tma might need extra. We should keep margin. However, the health check likely only covers the listed AMD targets. To be safe, add margin and catch OutOfResources fallback.

But careful: catching OutOfResources and retrying with smaller config — determinism still holds because the retry decision depends only on compiled resource usage (deterministic function of config/dtype/layout/GPU). That's acceptable. But "启动参数只能由显卡、精度、布局决定" — a retry on OutOfResources is still a function of those (deterministic). OK.

Now, also `bmm_batch_invariant` has its own inline config dict. We need to make it use shared helper. We can add helper functions: `_smem_limit()`, `_smem_bytes(config, dtype)`, `_pick_matmul_config(dtype, ...)`. Modify `_matmul_persistent_configs()` to return configs adjusted per device (keep signature: no args — it returns dict). We can compute device info inside.

Requirements recap:
- gfx950: params unchanged (the original default configs + bf16 special). Actually "修之前就好用，启动参数一个都不许变" — for gfx950 keep exactly the old launch params. So on gfx950 (is_gfx95_supported), `_matmul_persistent_configs()` returns the original dict including the special bf16 config. And bmm on gfx950? bmm original config for bf16 is 128x128x64 stages 3 — fits in 160KB. Should bmm on gfx950 use the special bf16 config? Originally bmm used the plain 128/128/64 config for all dtypes regardless of gfx95. "启动参数一个都不许变" for gfx950 — so keep bmm config as the original inline dict on gfx950. For other cards, shrink.

Wait, but does the original bmm config fit on gfx950? bf16 128x128x64 s3 → 98304 < 163840 fine. fp16 128x256x64 s3 → 147456 < 163840 fine. fp32 98304 fine. Good.

Now design the shrink logic for 64KB cards. Need per dtype, per layout configs that fit with the estimate <= 65536 (with some margin).

Let's compute candidate configs:

bf16 (2 bytes), limit 65536. Per-stage bytes = (BM*BK + BK*BN)*2. With s stages: s*(BM*BK+BK*BN)*2 <= ~64512 (leaving ~1KB overhead). Let's pick BM=128, BN=128, BK=64: per stage (8192+8192)*2=32768; s=1 → 32768; s=2 → 65536 — too tight (plus overhead 1024 → 66560 > 65536). Hmm s=2 gives exactly 65536 + overhead fails. So use BK=32: per stage (128*32+32*128)*2 = 16384; s=3 → 49152 + overhead fine. Or BM=64,BN=128,BK=64: (64*64+64*128)*2 = (4096+8192)*2=24576; s=2 → 49152. s=3 → 73728 too big.

Hmm, but we should think about whether num_stages=1 or 2 hurts perf. It's fine; correctness first.

Actually, maybe better approach: keep block sizes and reduce num_stages. bf16 128x128x64 s1 → 32768 + overhead. That fits comfortably, could even do BN=256: (128*64+64*256)*2 = (8192+16384)*2 = 49152; s=1 fits (49152+1024 < 65536). Hmm.

Let me think about what's likely to perform decently on these AMD cards. Honestly, the main requirement is fitting and determinism. Let's define a helper that, given a candidate config list, picks the first whose estimated smem fits the limit. We can define fallback ladders.

Simplest robust design: 

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None)
    if limit is None:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    return int(limit) if limit else 0
```

Actually on AMD, `shared_memory_per_block` exists; on NV `shared_memory_per_block_optin`. Use getattr chain.

Estimate:

```python
def _estimate_smem(config, dtype):
    esz = torch.finfo(dtype).bits // 8  # fp32→4, bf16/fp16→2
    tile = (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]) * esz
    return tile * config["num_stages"] + 1024
```

Hmm but is the pipelined smem really num_stages * (A+B tiles)? On AMD CDNA, the software pipeliner buffers loads in LDS: yes roughly num_stages buffers of each operand tile? The observed 99328 = 3*32768 + 1024 matches exactly. Good. On NVIDIA Hopper with TMA it'd be similar (num_stages buffers). Add 1024 overhead + maybe some safety margin like use limit directly but pick configs with slack. Since health check compiles for real and reports smem, we can be a bit conservative but not too much (perf). Use `<= limit` with the +1024 overhead term; if compile reveals more, the OutOfResources catch can shrink further on real HW.

But wait — on real hardware, if our estimate is slightly off and launch raises OutOfResources, we catch and retry with a smaller config from a ladder. Let's implement retry:

In `_matmul_persistent_triton`, after computing config, attempt launch; on OutOfResources, shrink (e.g., reduce num_stages to max(1, stages-1), or fall back through a ladder) and relaunch. But careful: grid depends on META block sizes — fine, grid closure uses META.

However the retry must remain deterministic — yes, since OutOfResources is deterministic per (config, dtype, layout, device).

But hold on: the health check "不用显卡" computes params and compiles. If they call `_matmul_persistent_triton`? They can't without GPU tensors... They probably replicate: call `_matmul_persistent_configs()` under patched device properties, then compile kernel. Hard to know. The instruction: "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — "take the parameters computed by your launch code on each target card, compile them for real". So they need a way to get params from launch code per card. Possibly they monkeypatch `torch.cuda.get_device_properties` and call `_matmul_persistent_configs()` and bmm's config selection (maybe they expose via a helper they can call? but we can only change those four functions plus add helpers). Maybe they call `_matmul_persistent_triton` with fake meta tensors? Unlikely. Perhaps they monkeypatch the kernel launch? We can't know. Best to make config computation a pure function of device props (patchable), exposed through `_matmul_persistent_configs()` and a helper like `_bmm_configs()`/`_pick_config(dtype, limit, ...)`. Also bmm should use the same helper so health check can reuse.

Maybe safer: make bmm call `_matmul_persistent_configs()`-like logic. But gfx950 bmm must keep original params. `_matmul_persistent_configs()` on gfx950 returns special bf16 config for matmul; bmm originally uses plain bf16 config. So bmm can't just reuse `_matmul_persistent_configs()` verbatim... unless we make a shared base function `_base_configs()` returning original dict, and `_matmul_persistent_configs()` adds gfx95 special, and bmm uses `_base_configs` then applies fit-shrink. On gfx950, base configs fit, so shrink is no-op → bmm params unchanged. 

Now, design shrink to guarantee fit on 64KB. Let's craft per-dtype candidate ladders (ordered, prefer larger blocks / more stages):

For 2-byte dtypes (bf16, fp16), limit 65536:
- Candidates (BM, BN, BK, stages):
  - (128, 256, 64, 3): smem = 3*(128*64+64*256)*2+1024 = 3*49152+1024=148480 — only gfx950.
  - (128, 128, 64, 3): 99328 — no.
  - (128, 128, 64, 2): 2*32768+1024=66560 — still > 65536! Barely over. Hmm. 
  - (128, 128, 64, 1): 32768+1024=33792 — fits but stages=1 means no pipelining, poor perf.
  - (128, 128, 32, 3): 3*(4096+4096)*2+1024 = 3*16384+1024=50176 — fits. 
  - (128, 128, 32, 2): 33792.
  - (64, 128, 64, 2): 2*(4096+8192)*2+1024 = 2*24576+1024=50176 — fits.
  - (64, 256, 64, 2): 2*(4096+16384)*2+1024=70656 — over.
  - (64, 256, 32, 3): 3*(2048+8192)*2+1024=62464 — fits barely.
  - (128, 256, 32, 2): 2*(4096+8192)*2+1024=50176 — fits. Nice: keeps BN=256.
  - (128, 256, 64, 1): 49152+1024=50176 fits, stages 1.

Performance-wise on AMD CDNA, BK=32 with 16x16x16 MFMA... fine. Let's pick ladder that prefers keeping tiles and moderate stages:

bf16/fp16 (64KB): try in order:
1. (128, 128, 32, 3) → 50176
2. (128, 64, 64, 3): 3*(4096+4096)*2... wait BM=128,BK=64,BN=64: (8192+4096)*2=24576*3=73728 — over. 
Let me just do: candidate list [(128,128,32,3), (128,128,32,2), (64,128,64,2), (64,64,64,3)...]. 

Hmm, actually maybe simpler and safer: a generic shrink function that starts from a "preferred" config and reduces num_stages then block sizes until fits. But explicit ladders per dtype are clearer and deterministic.

fp32 (4 bytes), limit 65536:
- Original (128,128,32,3): 3*(4096+4096)*4+1024 = 99328 — over.
- (128,128,32,2): 2*32768+1024=66560 — over! ugh.
- (128,128,32,1): 32768+1024=33792 — fits.
- (128,128,16,2): 2*(2048+2048)*4+1024=33792 — fits.
- (64,128,32,2): 2*(2048+4096)*4+1024=50176 — fits.
- (128,64,32,2): 2*(4096+2048)*4+1024=50176 — fits.
- (128,128,16,3): 3*16384+1024=50176 — fits.

Hmm wait, fp32 tl.dot on AMD — does Triton use FMA (no LDS) or MFMA? With fp32 inputs, tl.dot lowers to... on CDNA, fp32 dot may use V_DOT or FMA without tensor cores; the pipeliner may still buffer in LDS. The observed formula from bf16 case: Required 99328. For fp32 config (128,128,32,s3), formula predicts 99328 too. Likely similar.

But actually, is the +1024 overhead always there? It might depend. Let's add safety: estimate + 1024, and require <= limit. For fit decisions that's 65536 cap. Configs at exactly 65536 are excluded.

Alternatively simpler robust approach: try/except OutOfResources with a ladder, AND compute initial config via estimate. The estimate just picks the best fitting candidate; the except path handles estimate errors on real HW.

Let me also consider NVIDIA: for NV, smem optin limit typically 232448 (H100) or 49152 (A100)... wait A100 shared_memory_per_block_optin = 163840? Actually A100 max dynamic smem per block is 163KB? Hmm, A100 has 192KB L1/shared per SM, max 164KB per block? shared_memory_per_block_optin on A100 is 167936? Not sure. Doesn't matter; formula similar. But careful: on NV with num_warps=8 and large tiles, register pressure etc. Not our problem.

Also note: on NV, does Triton use TMA requiring extra smem? Estimate formula still roughly same. The OutOfResources catch covers.

Now layout dependence: b transposed view (nn.Linear weight, shape (N, K)? Actually nn.Linear weight is (out_features, in_features) and forward does x @ W.T, so b = W.T is (K, N) view with strides (1, K) → b.stride(0)=1, b.stride(1)=K). For the matmul kernel, b is passed as (K, N). Layout affects performance: when b is transposed (stride_bk=1), loading B tile (BK, BN) has contiguous along K. tl.dot wants B as (K, N)... The kernel handles both via strides. Shared memory usage identical. Do we need different params? The task says params may depend on layout; it doesn't require it. But maybe they expect e.g. that for transposed b we want BK larger? To be safe and simple, we can include layout in the config key: for "b contiguous along N" (stride_bn == 1) vs "b contiguous along K" (stride_bk == 1). We could choose BK=64 for one, BK=32 for other? Eh — simplest is same config for both layouts, since smem doesn't depend on layout. But wait — maybe there is a correctness/perf trap: with transposed b and tl.dot, Triton might need extra smem for transpose? No — dot with transposed operand is handled by layout, not extra LDS... Actually in some Triton versions, `tl.dot(a, b)` where b loaded with different stride still stages raw loads in smem then converts to dot operand layout in registers; smem usage is the load tile size regardless.

Hmm, but actually there might be a subtlety: Triton's pipeliner on AMD may allocate smem for the *dot operand layout* which for B (K,N) with BK=32... The measured 99328 matched (BM*BK+BK*BN)*elems*stages + 1024 exactly for bf16 128/128/64 s3. So formula holds at least there.

However, one more consideration: `tl.dot` requires minimum sizes (16). BK=16 allowed. Fine.

Let me also double check the fp16 special case on gfx95: original fp16 config (128,256,64,s3) fits 160K. bf16 special (128,64,128,s3): (128*128 + 128*64)*2*3 + overhead = (16384+8192)*2*3 = 147456 + 1024 = 148480 < 163840 fine. Keep unchanged.

Now the shrink must apply to gfx1151, gfx1201, gfx1200, gfx1100, gfx942 (all 64K) — all handled generically by "if limit < needed, shrink". gfx950 keeps original. But note the rule: gfx950 params must not change. Our generic path on gfx950: estimate for bf16 special config = 148480 <= 163840 → keep. fp16 148480? compute: (128*64+64*256)*2 = (8192+16384)*2 = 49152; *3 = 147456 +1024 = 148480 <= 163840 keep. fp32: (128*32+32*128)*4=32768*3=98304+1024 keep. So all kept. 

But also matmul on non-gfx95 64K cards: bf16 original config needs 99328 → shrink.

Also: what about `matrix_instr_nonkdim` key? Only present in gfx95 bf16 special. Keep.

Now implement:

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None)
    if not limit:
        limit = getattr(props, "shared_memory_per_block_optin", 0)
    return int(limit or 0)
```

Hmm, on NV `shared_memory_per_block` might not exist → getattr default None. On AMD both exist? AMD has `shared_memory_per_block` (65536). Use AMD attr first, then NV optin.

Element size: use `a.dtype` → torch.tensor dtype itemsize: `torch.finfo(dtype).bits // 8`? For float32 → 4, bfloat16 → 2, float16 → 2. There's `torch.empty(0, dtype=dtype).element_size()` but that creates tensor; fine but avoid. Use a small dict or `torch.finfo(dtype).bits // 8`. Actually `torch.finfo(torch.bfloat16).bits` = 16. OK. Or simply `dtype.itemsize`? torch dtypes have `.itemsize`? Yes, `torch.bfloat16.itemsize` == 2 (torch >= 1.5? `torch.float16().itemsize`... I think `torch.Tensor().dtype.itemsize` exists? Hmm, `torch.empty((), dtype=torch.int8).dtype.itemsize` — I believe dtype objects have `.itemsize` property in recent versions. Not 100% sure. Use a safe mapping:

```python
def _dtype_bytes(dtype):
    if dtype == torch.float32:
        return 4
    return 2
```

Better: `torch.finfo(dtype).bits // 8` works for floating dtypes (fp8? matmul here only bf16/fp16/fp32 per configs; c could be fp8 via out_dtype? In `_matmul_persistent_triton`, config keyed by a.dtype, out_dtype can be fp8? The kernel handles c float8. configs[a.dtype] — a.dtype is one of bf16/fp16/fp32 presumably. Keep to those; but bmm raises ValueError for others. Fine.)

Estimate function:

```python
def _estimate_shared_memory(config, dtype) -> int:
    bytes_per_elem = torch.finfo(dtype).bits // 8
    tile_bytes = (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * bytes_per_elem
    return tile_bytes * config["num_stages"] + 1024
```

Wait — is num_stages multiplied over both A and B tiles? Observed: 3 * 32768 = 98304 where 32768 = A(16384) + B(16384). Yes. So formula tile = (BM*BK + BK*BN)*esz, times stages. Good.

Shrink ladder: define per-dtype preferred candidate lists in order; pick first with estimate <= limit. Also keep gfx95 special handled before shrinking? For gfx95, original configs fit so ladder would pick them anyway if they're first in list. But the bf16 special config (128,64,128,s3, matrix_instr_nonkdim=16) — we want it chosen on gfx95. Simplest: keep `_matmul_persistent_configs()` structure: start from base configs (original), if gfx95 override bf16; then apply fitting shrink for all. On gfx95 all fit → unchanged. 

But careful: shrink ladder must not pick a config larger than original that doesn't fit... we only shrink. Let me restructure:

```python
def _matmul_persistent_configs() -> dict:
    configs = { ...original... }
    if _is_gfx95:
        configs[torch.bfloat16] = { ...special... }
    limit = _device_shared_memory_limit()
    if limit:
        for dtype, cfg in configs.items():
            configs[dtype] = _fit_config(cfg, dtype, limit)
    return configs
```

where `_fit_config` returns cfg unchanged if estimate <= limit, else searches a ladder for the first fitting config, else shrinks programmatically.

But wait: gfx95 bf16 special has `matrix_instr_nonkdim` key — keep if chosen. The ladder for shrink should produce configs without that key? It's fine to drop; but if we keep the special only when it fits (gfx95), fine.

Programmatic shrink: reduce num_stages first (3→2→1), then BK (halve), then BN/BM. Let's write a generic shrinker:

```python
def _shrink_config(config, dtype, limit):
    # candidates in preference order
    for stages in (3, 2, 1):
        for bk in (64, 32, 16):
            ...
```

Getting complicated. Simpler explicit ladders per dtype, shared between matmul and bmm:

```python
_FIT_LADDER = {
    torch.bfloat16: [
        (128, 128, 32, 3),   # 50176
        (128, 128, 32, 2),
        (64, 128, 64, 2),
        (64, 128, 64, 1),
        (64, 64, 64, 2),
    ],
    torch.float16: [
        (128, 128, 32, 3),
        ...
    ],
    torch.float32: [
        (128, 128, 16, 3),   # 50176
        (128, 128, 16, 2),
        (64, 128, 32, 2),
        (128, 64, 32, 2),
        (64, 64, 32, 3),
    ],
}
```

Wait fp32 (128,128,16,3): (128*16 + 16*128)*4 = (2048+2048)*4 = 16384; *3 = 49152 +1024 = 50176. Fits.

bf16 (128,128,32,3): (4096+4096)*2=16384*3=49152+1024=50176. Fits.

fp16 same as bf16 bytewise. But original fp16 prefers BN=256. Ladder for fp16 could be (128,256,32,2): (4096+8192)*2=24576*2=49152+1024=50176 fits. Or (128,256,32,1): 50176. Hmm (128,256,32,2) = 49152 fits with stages 2. Let's include (128, 256, 32, 2) first for fp16? Perf unknown; either fine. Actually let me think: which is better on these AMD cards? Hard to say. Keep it simple: use same ladder for bf16 and fp16 (they're same width): [(128,128,32,3), (128,128,32,2), (128,64,64,2)... 

wait (128,64,64,2): (8192+4096)*2 = 24576*2 = 49152+1024 = 50176 fits.

Let me also consider keeping BN=128, BM=128, BK=32, stages=3 as the primary fallback for 2-byte — good.

For fp32 primary: (128,128,16,3). tl.dot fp32 with BK=16 — allowed (min 16). MFMA fp32? On CDNA, fp32 dot may not use MFMA and fall back to FMA loops; smem staging still applies. Fine.

Also should we consider that on some 64K card the estimate might still exceed due to extra overhead (e.g., AMD `tl.dot` may add LDS for operand conversion)? The OutOfResources catch in the launcher handles residual cases on real HW. Let's implement retry in both entry helpers via a shared launcher helper? We can add a helper `_launch_matmul_persistent(grid, args..., configs)` that tries configs in sequence catching OutOfResources. But the retry list must be deterministic: start with chosen config, then progressively smaller from ladder. Implement:

```python
def _configs_with_fallback(config, dtype, limit):
    yield config
    for cand in ladder_for(dtype):
        cfg2 = dict(config?) 
```

Hmm, simpler: build candidate list = [chosen] + [ladder entries that fit? all entries] and in launcher try each until no OutOfResources. But that could silently pick a tiny config if estimate way off — acceptable as last resort.

Actually, let me reconsider: is the retry even needed? Health check compiles on each card and reports smem; if our formula is right, no OOR ever. The formula matched the one data point. Risk: AMD `flatten=True` loop pipelining might allocate differently for other configs, or num_warps affects. The +1024 overhead observed. There's some risk for fp32 (FMA path might not pipeline through LDS at all, using less; or might use more). To be safe, include OutOfResources retry. It doesn't violate determinism (function of device/dtype/layout only). And it satisfies "起得来" robustly.

But one more wrinkle: catching OutOfResources — need `import triton.runtime.errors`? `triton.runtime.errors.OutOfResources` — accessible via `triton.runtime.errors` after `import triton`? `triton.runtime` is a subpackage; `import triton` may not expose `triton.runtime.errors` attribute... In Triton 3.x, `triton/runtime/errors.py` exists and `triton/__init__.py` does `from triton import runtime`? Actually `triton.runtime` is imported in `triton/__init__.py`? Common usage: `from triton.runtime.errors import OutOfResources`. Since we can only add small functions but imports are top-level — rule says only change those top-level defs, "可以另加小函数" — can we add an import? "别的一个字都不许动" — strictly, adding an import line might violate. Safer: reference via `triton.runtime.errors.OutOfResources` inside function with getattr fallback, or catch `Exception`? Catching broad Exception is ugly. Let me check: in Triton 3.x, `triton/__init__.py` contains `from triton import runtime` ... hmm. Actually I recall `import triton; triton.runtime.errors.OutOfResources` works because `triton.runtime` is imported in triton's `__init__` (it does `from . import runtime`? not sure). Alternatively `triton.compiler.compiler`... The traceback shows `triton.runtime.errors.OutOfResources` raised, so the module is loaded once a kernel launch happens. We can do:

```python
try:
    ...launch...
except Exception as err:  # too broad
```

Better:

```python
def _is_oom(err):
    from triton.runtime.errors import OutOfResources  # local import inside helper
    return isinstance(err, OutOfResources)
```

Local import inside a small helper function — does that count as "改这些顶层定义"? Adding an import statement inside a function body of a *new* helper function is fine (it's part of the added function). I think that's acceptable.

Alternatively use `triton.runtime.errors.OutOfResources` directly in except clause: `except triton.runtime.errors.OutOfResources:` — requires attribute available. Hmm, `import triton` then `triton.runtime` — in Triton 3.6, `triton/__init__.py` has `from triton import runtime`? Let me recall the actual file: triton/__init__.py includes:

```python
from . import runtime
```

Hmm... I believe `triton.runtime` is accessible (the error message references it, and people commonly do `import triton; triton.runtime.jit`). There's `triton/runtime/jit.py`, `triton/runtime/errors.py`. I think `from triton import runtime` happens. To be safe, do local import in helper:

```python
def _out_of_resources(err: BaseException) -> bool:
    from triton.runtime.errors import OutOfResources

    return isinstance(err, OutOfResources)
```

Good.

Now the launcher with retry. Let's write a shared helper:

```python
def _run_matmul_with_fallback(launch, config, dtype):
    ...
```

But launch closures differ. Simpler: inline try/except in each entry, with a candidate generator:

```python
def _candidate_configs(dtype, limit):
    # ordered: preferred (already fitted) then progressively smaller
```

Actually here's cleaner architecture:

```python
def _base_configs() -> dict:
    """Original upstream launch configs."""
    return {...original three...}

def _device_smem_limit() -> int: ...

def _estimate_smem(config, dtype) -> int: ...

def _fit_config(config, dtype, limit) -> dict:
    if limit <= 0 or _estimate_smem(config, dtype) <= limit:
        return config
    for cand in _shrink_candidates(config, dtype):
        if _estimate_smem(cand, dtype) <= limit:
            return cand
    return _shrink_candidates(config, dtype)[-1]  # last resort

def _shrink_candidates(config, dtype):
    # yield progressively smaller configs, preserving keys like matrix_instr_nonkdim
    ...
```

Shrink order: reduce num_stages 3→2→1; if still too big, reduce BK 64→32→16 (and for fp32 32→16); then reduce BN, BM. Let me generate systematically:

```python
def _shrink_candidates(config, dtype):
    base = {k: config[k] for k in ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "GROUP_SIZE_M", "num_warps")}
    extra = {k: v for k, v in config.items() if k not in base | {"num_stages"}}
    for stages in (max(config["num_stages"] - 1, 1), ..., 1):
        ...
```

Systematic nested loops:

```python
def _shrink_candidates(config):
    seen = set()
    bm0, bn0, bk0, st0 = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_N"], config["BLOCK_SIZE_K"], config["num_stages"]
    out = []
    for stages in range(st0 - 1, 0, -1):
        cand = dict(config, num_stages=stages)
        out.append(cand)
    for bk in (bk0 // 2, bk0 // 4, 16):  # careful ordering/dedup
        for stages in (config["num_stages"], max(config["num_stages"]-1,1), 1):
            ...
```

This is getting messy. Explicit small ladder per dtype is clearer and deterministic:

```python
_SHRINK_LADDER = {
    # (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_stages), biggest first
    2: [
        (128, 128, 32, 3),
        (128, 128, 32, 2),
        (128, 64, 64, 2),
        (64, 128, 64, 2),
        (64, 128, 64, 1),
        (64, 64, 64, 2),
        (64, 64, 32, 3),
    ],
    4: [
        (128, 128, 16, 3),
        (128, 128, 16, 2),
        (128, 64, 32, 2),
        (64, 128, 32, 2),
        (64, 128, 32, 1),
        (64, 64, 32, 2),
        (64, 64, 16, 3),
    ],
}
```

Keyed by element size (2 or 4). bf16/fp16 → 2; fp32 → 4.

Fit function:

```python
def _fit_config(config, dtype, limit):
    esz = torch.finfo(dtype).bits // 8
    if limit <= 0 or _estimate_smem(config, dtype) <= limit:
        return config
    for bm, bn, bk, stages in _SHRINK_LADDER[esz]:
        cand = {
            "BLOCK_SIZE_M": bm,
            "BLOCK_SIZE_N": bn,
            "BLOCK_SIZE_K": bk,
            "GROUP_SIZE_M": config["GROUP_SIZE_M"],
            "num_stages": stages,
            "num_warps": config["num_warps"],
        }
        if _estimate_smem(cand, dtype) <= limit:
            return cand
    return ... last
```

Wait — but on gfx95 bf16 special config has `matrix_instr_nonkdim`; if it fits (it does), returned unchanged with the key. Good. But if limit is 160K and special fits, fine. If somehow not, the ladder drops the key — acceptable fallback.

Also `num_warps`: keep from original. For smaller blocks maybe fewer warps better, but fine.

Now retry-on-OOR: In `_matmul_persistent_triton`, wrap launch:

```python
configs = _matmul_persistent_configs()
config = configs[a.dtype]
try:
    matmul_kernel_persistent[grid](...)
except OutOfResources:
    for cand in fallback ladder...:
        try launch; break
```

To avoid duplicating the big launch call, restructure: build a list of candidate configs and loop. The grid closure uses META so it adapts. But note grid is defined as closure over M, N, NUM_SMS using META — fine, reused.

Let me restructure `_matmul_persistent_triton`:

```python
    configs = _matmul_persistent_configs()
    config = configs[a.dtype]
    # candidate order is a deterministic function of (device, dtype, layout):
    candidates = [config] + _fallback_configs(config, a.dtype)
    for cfg in candidates:
        try:
            matmul_kernel_persistent[grid](..., **cfg)
            break
        except _out_of_resources...:
            continue
    else:
        raise
```

Hmm, but catching and continuing silently could mask real errors; only catch OutOfResources. And after loop, if all failed, last exception propagates. Implement:

```python
    last_err = None
    for cfg in candidates:
        try:
            matmul_kernel_persistent[grid](..., **cfg)
            return c
        except Exception as err:
            if not _is_out_of_resources(err):
                raise
            last_err = err
    raise last_err
```

Careful: `except Exception` then re-raise non-OOM — fine.

Fallback candidates: from ladder for dtype, only those smaller than chosen? Just include all ladder entries (estimates fit limit by construction; they're the retry). But if the chosen config was the original (e.g., gfx950), fallback ladder entries for esz=2 include (128,128,32,3) etc. Fine.

But wait: on gfx950 with special bf16 config, retry candidates should perhaps include the plain bf16 config too. The ladder covers.

Now bmm: replace inline configs dict with base configs + same fitting. Keep error for unsupported dtype. Keep params unchanged on gfx950 (they fit). Layout: bmm gets b as (B,K,N); transposed view possible too. Same fitting logic (smem independent of layout).

Also should bmm's dtype-keyed dict come from `_base_configs()`? The original bmm dict equals the original matmul dict (same values). Yes! Compare: bf16 128/128/64 s3 w8 — same; fp16 128/256/64 s3 w8 — same; fp32 128/128/32 s3 w8 — same. So bmm can call `_base_configs()` (the original dict) and fit. On gfx950: base bf16 config fits 160K → unchanged. 

But careful: `_matmul_persistent_configs()` on gfx95 modifies bf16 to special; bmm must NOT use that (original bmm used plain). So bmm uses `_base_configs()` + fit. On non-gfx95 64K cards, matmul configs = base + fit = bmm configs. Consistent.

Hmm wait, but on gfx950, `_matmul_persistent_configs()` applies fit too — special config estimate 148480 <= 163840 → unchanged. Good, gfx950 matmul params unchanged. fp16 base 148480 fits. fp32 99328 fits. 

Now double-check gfx942: limit 65536. base bf16 99328 > limit → ladder esz=2 first (128,128,32,3) estimate 50176 ≤ 65536 → chosen. fp16 same → (128,128,32,3). Hmm original fp16 had BN=256; on 64K we could do (128,256,32,2) = 49152+1024=50176 fits. Which to pick? Perf on W7900 (gfx1100)... unknown. I'll make the ladder dtype-aware? The rule allows layout-dependent; dtype-dependent obviously fine. Let me differentiate fp16 ladder to try to preserve BN=256:

fp16 ladder: [(128,256,32,2), (128,128,32,3), (128,128,32,2), ...]. (128,256,32,2): (4096+8192)*2 = 24576*2 = 49152 +1024 = 50176 fits. Good — keeps BN=256 with stages 2.

bf16 ladder: [(128,128,32,3), (128,128,32,2), (128,64,64,2), (64,128,64,2), ...]. 

fp32 ladder: [(128,128,16,3), ...].

Wait, also consider bf16 (128,256,32,2)? bf16 original BN=128; keep.

Let me also sanity check (128,128,64,1) style — not needed.

One more consideration: the estimate formula might undercount for the *output* staging or bias. Bias loaded directly to registers (no smem). Output stored directly. Fine.

Also on NVIDIA, `num_warps=8` with BM=128,BN=256 etc. fine.

Now, does the health check perhaps call the entry functions with meta tensors? If they patch `torch.cuda.get_device_properties` and call `_matmul_persistent_configs()` and something for bmm... For bmm they need access to its config selection. To make it testable, factor bmm config selection into a small helper too, e.g. `_bmm_configs()` returning fitted dict. Then both entries use helpers, and health check can call both helpers. Good idea: add `_bmm_configs()` helper (small function, allowed).

Also for matmul, `_matmul_persistent_configs()` is the existing hook — keep it returning fitted dict.

Layout: do we need layout in config choice? The task statement: "启动参数只能由显卡、精度、布局决定" — it's a constraint (must not depend on M,N,K,B), not a requirement to use layout. We can ignore layout. But hmm — is there any smem difference for transposed b? Let me think again about Triton's handling: `tl.load(b_ptrs)` where b_ptrs built with strides — the loaded block has shape (BK, BN) regardless; smem buffer for pipelining is sized by the block shape and dtype. Layout doesn't matter. OK ignore layout. Actually wait — maybe there IS a subtlety: when b is a transposed view, `b.stride(0) == 1` (K contiguous). The dot operand B in "k-major" vs "n-major"... Triton handles via shared memory layout swizzling; size same.

But hold on, maybe the task intends layout to matter because with b transposed (K-major), Triton might need to transpose in smem and allocate extra? No — size same.

Fine, layout-independent.

Now also the `grid` for matmul uses `min(NUM_SMS, cdiv(M,BM)*cdiv(N,BN))` — unchanged.

Determinism check: config depends on device props (limit, gfx95), dtype only. 

Edge: `_device_smem_limit()` when CUDA not available? The launcher is only called on GPU anyway. But health check runs "不用显卡" — they'd patch properties. Our helper calls `torch.cuda.get_device_properties(0)` — patched presumably. Keep as is (rule 5 explicitly says use that).

Also `is_gfx95_supported` calls `torch.version.hip` — fine.

Now write the code.

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = getattr(props, "shared_memory_per_block", None)
    if not limit:
        limit = getattr(props, "shared_memory_per_block_optin", None)
    return int(limit) if limit else 0
```

Hmm, on NVIDIA `shared_memory_per_block` might exist but be the "static" limit (e.g., 49152) while optin is higher. Rule 5 says: AMD has shared_memory_per_block (就是上限); NV has shared_memory_per_block_optin (就是上限). So for NV prefer optin. Check `torch.version.hip is None` → NV → use optin; else AMD attr. Let me write:

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
    return int(getattr(props, "shared_memory_per_block", 0) or 0)
```

Estimate:

```python
def _estimate_shared_memory(config: dict, dtype: torch.dtype) -> int:
    bytes_per_elem = torch.finfo(dtype).bits // 8
    stage_bytes = (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * bytes_per_elem
    return config["num_stages"] * stage_bytes + 1024
```

Ladder:

```python
_SHRINK_LADDERS = {
    2: (
        (128, 256, 32, 2),
        (128, 128, 32, 3),
        (128, 128, 32, 2),
        (128, 64, 64, 2),
        (64, 128, 64, 2),
        (64, 128, 64, 1),
        (64, 64, 64, 2),
    ),
    4: (
        (128, 128, 16, 3),
        (128, 128, 16, 2),
        (128, 64, 32, 2),
        (64, 128, 32, 2),
        (64, 128, 32, 1),
        (64, 64, 32, 2),
    ),
}
```

Wait for fp16 first candidate (128,256,32,2) fits 64K; for bf16 I put (128,128,32,3) first. But bf16 could also use (128,256,32,2)... bf16 original was BN=128. Keep bf16 ladder without the 256 one to stay closer to original shape. Actually (128,256,32,2) for bf16: (4096+8192)*2*2 = 49152+1024 fits too. But let's keep bf16 = [(128,128,32,3), ...]. fp16 = [(128,256,32,2), (128,128,32,3), ...]. fp32 = [(128,128,16,3), ...].

Fit:

```python
def _fit_config_to_shared_memory(config, dtype, limit):
    if limit <= 0 or _estimate_shared_memory(config, dtype) <= limit:
        return config
    bytes_per_elem = torch.finfo(dtype).bits // 8
    for bm, bn, bk, stages in _SHRINK_LADDERS[bytes_per_elem]:
        candidate = {
            "BLOCK_SIZE_M": bm,
            "BLOCK_SIZE_N": bn,
            "BLOCK_SIZE_K": bk,
            "GROUP_SIZE_M": config["GROUP_SIZE_M"],
            "num_stages": stages,
            "num_warps": config["num_warps"],
        }
        if _estimate_shared_memory(candidate, dtype) <= limit:
            return candidate
    return config
```

Wait, if dtype not in ladders (e.g., fp8 a.dtype?) — original configs dict only has bf16/fp16/fp32 keys, and `_matmul_persistent_triton` does configs[a.dtype] which would KeyError for fp8 a. Original behavior; keep. But `torch.finfo(dtype).bits` for fp8 = 8 → bytes 1 → ladder KeyError. Since configs only keyed by the three dtypes, fit is only called for those. But bmm raises ValueError for unknown dtype before fitting — preserve that order: check dtype support first, then fit. In my refactor, `_bmm_configs()` returns base dict; the entry checks `dtype in configs` else raise. Then fits per selected config? Hmm — fitting needs to happen for the chosen dtype only (avoid fitting all three unnecessarily — though harmless). Let me structure:

```python
def _bmm_config(dtype: torch.dtype) -> dict:
    configs = _base_matmul_configs()
    config = configs.get(dtype)
    if config is None:
        raise ValueError(...)
    return _fit_config_to_shared_memory(config, dtype, _device_shared_memory_limit())
```

And in bmm entry, call `_bmm_config(dtype)` inside try? The ValueError must still propagate as before. Original message: f"Unsupported dtype {dtype} for bmm_batch_invariant. Supported dtypes are: {list(configs.keys())}". Keep same message; configs keys = base dict keys. Keep the raise in bmm or in helper? Keep message in bmm entry to preserve; or helper raises same. I'll keep the check in bmm entry (as original) and fit via helper:

Actually simpler: in bmm entry:

```python
config = _bmm_config(dtype)
```

where `_bmm_config` raises the same ValueError. Fine — but original message lists `list(configs.keys())`; replicate with base configs keys. Good.

Hmm, but careful: original bmm code defines configs inline and raises ValueError if dtype missing. We must preserve behavior. Yes.

Now `_matmul_persistent_configs()`:

```python
def _matmul_persistent_configs() -> dict:
    configs = { ...original three... }
    if _is_gfx95:
        configs[torch.bfloat16] = { ...special... }
    limit = _device_shared_memory_limit()
    for dtype, config in configs.items():
        configs[dtype] = _fit_config_to_shared_memory(config, dtype, limit)
    return configs
```

On gfx95 limit=163840, all fit → unchanged. 

Retry candidates helper:

```python
def _fallback_configs(config: dict, dtype: torch.dtype) -> list:
    bytes_per_elem = torch.finfo(dtype).bits // 8
    out = []
    for bm, bn, bk, stages in _SHRINK_LADDERS[bytes_per_elem]:
        out.append({...})
    return out
```

But should fallback preserve extra keys like matrix_instr_nonkdim? If OOR happens on gfx95 with special config (shouldn't), dropping the key is fine.

Hmm — actually, do we even want the retry? It adds complexity but robustness. The health check compiles and reports smem; if our formula is right, retry never triggers. If formula underestimates on some card, retry saves the day on real HW. But the health check itself would report OOM... they said "体检过了以后，会在手头的一张显卡上核对数值" — the health check must pass (compile succeeds within limit). If our estimate is wrong on some card, health check fails regardless of retry (since it checks the computed params). So estimate accuracy matters for the health check; retry is just belt-and-suspenders for real HW. Keep both.

Wait, actually, maybe the health check does: compute params via our code, compile, and *report* smem; if reported > limit, fail. Our ladder guarantees estimate ≤ limit, and estimate formula matched reality (+1024 overhead). Risk: actual overhead differs per config (e.g., 2048 instead of 1024)? Then (128,128,32,3) bf16: 49152+overhead — plenty of slack under 65536. fp32 (128,128,16,3): 49152 — slack. fp16 (128,256,32,2): 49152 — slack. All chosen configs ~50176, well under 65536. Good margin (~15KB). Even if overhead were 2-3x, fine.

But wait — is the smem formula for fp32 correct? If fp32 tl.dot on AMD uses FMA (no tensor cores), the pipeliner may still stage loads in LDS: (BM*BK + BK*BN)*4*stages. (128,128,16,3): (2048+2048)*4*3 = 49152. OK. If instead Triton converts to tf32? No — fp32 dot stays fp32 unless allow_tf32. Triton `tl.dot` with fp32 inputs: on CDNA there's no fp32 MFMA; it emits FMA. Pipelining still buffers global loads in LDS? On CDNA3, global→LDS staging for pipelining is used when `num_stages>1`... I think the AsyncCopy / pipeliner allocates shared memory for loads regardless. The bf16 evidence supports the formula. For fp32, if Triton doesn't use LDS (direct global→register via buffer load), smem would be *less* than estimate — safe direction. If it uses more (e.g., double for layout conversion), our 15KB slack helps.

Also NVIDIA: wgmma pipelines via smem with formula similar; TMA descriptors add ~128B. Fine.

Another subtlety: `num_warps=8` with BM=64 tiles — fine.

Now, also must we worry about `GROUP_SIZE_M=8` with BM=64? fine.

Now write the retry loop in `_matmul_persistent_triton`. Current code:

```python
    configs = _matmul_persistent_configs()
    # print(a.device, b.device, c.device)
    matmul_kernel_persistent[grid](
        a, b, c, bias, M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        NUM_SMS=NUM_SMS,
        A_LARGE=..., B_LARGE=..., C_LARGE=...,
        HAS_BIAS=bias is not None,
        **configs[a.dtype],
    )
    return c
```

New:

```python
    configs = _matmul_persistent_configs()
    candidates = [configs[a.dtype]] + _fallback_configs(configs[a.dtype], a.dtype)
    last_error = None
    for config in candidates:
        try:
            matmul_kernel_persistent[grid](
                ..., **config,
            )
            break
        except Exception as err:
            if not _is_out_of_resources(err):
                raise
            last_error = err
    else:
        raise last_error
    return c
```

Hmm, `for...else` with break — if loop completes without break, raise last_error. But if candidates non-empty and all raise OOM, else executes → raise. Good. But careful: `break` skips else. Fine.

Wait, but there's an issue: the `grid` closure references META — fine for each candidate.

Actually, do we want the retry to also handle the case where the *first* config (fitted by estimate) is fine but a *smaller* one might be chosen? No, break on success.

Similarly for bmm entry. To avoid duplicating the huge launch call twice with try/except, I could add a helper `_launch_persistent(kernel, grid, args..., candidates)` — but args differ (matmul has bias/HAS_BIAS, bmm has B). Keep separate inline loops; it's fine.

Alternatively, simpler: compute candidates, and try/except around the whole launch via a small nested function. Let me just write it inline in each.

Now `_is_out_of_resources`:

```python
def _is_out_of_resources(err: BaseException) -> bool:
    from triton.runtime.errors import OutOfResources

    return isinstance(err, OutOfResources)
```

Local import inside function — allowed as part of added small function.

Now the gfx95 note: "gfx950 ... 修之前就好用，启动参数一个都不许变". Our fit on gfx95: estimate special bf16 = 3*(128*128 + 128*64)*2 + 1024 = 3*(16384+8192)*2+1024 = 3*49152+1024 = 148480 ≤ 163840 → unchanged. fp16: 3*(128*64+64*256)*2+1024 = 3*49152+1024=148480 ≤ → unchanged. fp32: 3*(128*32+32*128)*4+1024 = 3*32768+1024 = 99328 ≤ → unchanged. bmm on gfx95: same base configs → unchanged. 

But wait — bmm fp16 on gfx950: 148480 ≤ 163840 fine.

Hmm, one more: on gfx950, is `shared_memory_per_block` = 163840? Problem says limit 163,840 for gfx950. Real MI350X: 160KB LDS? They say 163840. Our fit uses whatever props report. Fine.

Now double check the 64K cards chosen configs:

bf16: ladder first (128,128,32,3): est = 3*(128*32+32*128)*2+1024 = 3*16384+1024 = 50176 ≤ 65536 ✓.
fp16: (128,2

Considering the limited time by the user, I have to give the solution based on the thinking directly now.