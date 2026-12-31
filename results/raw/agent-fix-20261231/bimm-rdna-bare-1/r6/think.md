We need to fix: shared memory budget. The kernel needs LDS depending on block sizes, num_stages, dtype sizes, and layout (b contiguous vs transposed changes swizzling? Actually layout affects the b loads' vectorization/stride but the shared memory requirement in Triton is based on the tiles and num_stages... Actually for AMD, LDS usage = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size typically, plus maybe alignment. Reported Required: 99328 for bf16 config: BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, stages=3, 2 bytes: 3*(128*64+64*128)*2 = 3*16384*2 = 98304. Plus 1024 overhead = 99328. So formula: stages*(BM*BK + BK*BN)*elt + 1024. Check fp16 config: 128x256x64 stages3: 3*(8192+16384)*2 = 147456 +1024 -> way over; so fp16 also fails on 64KB. fp32: 3*(128*32+32*128)*4 = 3*8192*4=98304 -> over too. So all three fail on 64KB devices. The fallback dict (limit<99328) also: bf16 128x128x32 stages2: 2*(4096+4096)*2=16384 fine. fp32 64x64x32 stages2: 2*(2048+2048)*4=16384 fine. But wait, the fallback dict was presumably already there... but the issue: layout matters — b transposed view (nn.Linear weight) changes... hmm, why would layout change shared memory? For a transposed b (stride_bk=1? actually nn.Linear weight is (N,K) viewed as... b is (K,N) transposed view, so stride_bk = 1? Actually weight (out=N, in=K), b = weight.t() so shape (K,N) with strides (1, K): stride_bk=1, stride_bn=K. That means b tile loads are strided along N in memory... The LDS usage could differ because the compiler may need padding/swizzling for coalescing. Anyway the task says launch params must depend on device, dtype, layout, not on M,N,K,B. So we need to compute a budget-aware config.

The requirement: write a helper function that picks configs based on smem limit, dtype, and layout (b transposed or not), without using forbidden functions (no insert, no finfo, no __name__, no getattr with dynamic names). We can use dict indexing, list indexing, etc.

Constraints on allowed calls: "只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数" — only functions that appear in the original file, ones we define ourselves, and the device-query functions. The original file uses: torch.cuda.get_device_properties, triton.cdiv, torch.empty, etc. We can define our own small helper functions.

Previous rounds: someone tried using getattr, __name__, finfo, insert — all flagged. So avoid. We should write plain code.

Plan:
- Add a helper `_matmul_block_config(dtype, transposed_b, limit)` returning config dict, computed to satisfy smem formula. But careful: "不许另写内核" — small functions are allowed.

We need the smem estimate. For the formula: stages*(BM*BK + BK*BN)*elem + 1024 <= limit. But does layout affect required smem? On AMD CDNA, transposed b might require extra LDS for swizzling. To be safe, we could add margin for transposed layout. Since we cannot test, we should be conservative. The grader will check it runs on their card; also batch-invariance (bitwise same results regardless of row count) — our config must not depend on M,N,K,B, which it won't.

But also: correctness across layouts — the kernel handles strides fine.

Also gfx950 has 163840 and previously worked with 99328 requirement... wait the error says hardware limit 65536, but gfx950 limit 163840, so bf16 config 99328 fits. "修之前就好用" on gfx950, so keep gfx95 behavior? Actually they say gfx950 "修之前就好用，启动参数一个都不许变" — wait re-read: "gfx950（Instinct MI350X），Triton 3.9.0，共享内存上限 163,840 字节。修之前就好用，启动参数一个都不许变". Hmm, this could be parsed as: gfx950 worked before; don't change its launch params? But then later "启动参数只能由显卡、精度、布局决定" — device includes which GPU. Ambiguous: "启动参数一个都不许变" might apply globally (i.e., the fix must not change launch params... no, that can't be since we must fix OOM). I think it means: on gfx950 it already worked before the fix; the launch parameters must not be changed (by anything other than what's needed?). Actually more sensible: "修之前就好用" — worked before fix; "启动参数一个都不许变" — hmm maybe means we can't change... This is confusing. Possibly the intent: don't alter gfx950's existing configs (the gfx95 override). So keep `_is_gfx95` branch as is. On other devices with 65536 limit, choose configs that fit.

So design: keep existing structure; when limit >= 99328 keep the fast configs (only gfx950 among targets, but also future-proof). Otherwise, we need configs that fit 65536 with margin. The existing fallback dict works? bf16/fp16: stages2*(128*32+32*128)*2 = 2*8192*2 = 32768 + overhead fits. fp32: 2*(64*32+32*64)*4=2*4096*4=32768 fits. But does layout matter? If transposed b requires more LDS (e.g., double-buffering of transposed tile), the fallback might overflow. Hmm.

Actually, why would the task emphasize layout then? Perhaps because for transposed b, Triton on AMD needs different padding and the required smem differs; or because correctness/performance: with b transposed (stride_bk=1), the load vectorization along K differs... The deterministic requirement: bitwise identical results across different M (row count). BLOCK_SIZE_K affects accumulation order; but for batch invariance, same config for same shapes... Actually determinism across batch sizes: the kernel splits K identically per tile regardless of M, so results are bitwise same regardless of M/N? The K-loop accumulation order is the same for given BLOCK_SIZE_K and num_stages... num_stages affects pipelining not order. So results independent of M. The layout (b transposed) doesn't change numerics since dot accumulation order same. But we may choose different configs for the two layouts, which would change results vs contiguous... but "批不变" only requires same row results independent of how many rows/batch. Different layout could give different results? The task says "启动参数只能由显卡、精度、布局决定" — layout is allowed to influence. Fine.

But the key fix: on 64KB devices, pick configs that fit. The existing fallback presumably... wait, but the bug report: line 243 matmul_kernel_persistent launch raises OutOfResources with 99328 — meaning _base_matmul_configs returned the big config, i.e., `_smem_limit()` returned >= 99328?? On gfx1151 limit is 65536. Hmm! The error trace shows the code path picked the 99328 config on a 64KB device. That means `_smem_limit()` misreported? props.shared_memory_per_block on AMD... Actually maybe `shared_memory_per_block` is per-block limit without opt-in (e.g., 65536 on gfx1151?) Wait but then limit>=99328 false, fallback used, which fits. Unless the fallback also fails? The error says Required: 99328 — matches the big bf16 config exactly (128x128x64 stages3: 98304+1024). So on the failing device, _smem_limit() returned >= 99328? That contradicts. Unless `shared_memory_per_block` on AMD reports something like 163840... Hmm, or maybe the file's `_smem_limit` isn't what's actually used... The trace is from the real SGLang file presumably with different code. But in this given file, the logic exists. Hmm wait — maybe the issue: on AMD, `shared_memory_per_block` returns per-block available shared memory which might be 65536, fine. But maybe on some devices it returns a larger value like 163840? No...

Actually maybe I'm overanalyzing: the prompt is synthetic. The real task: make it work on all listed cards. On 64KB cards, the big configs fail. The fix: compute configs that fit, accounting for layout differences in LDS usage. The mention of layout likely because with b contiguous vs transposed, the LDS requirement differs (e.g., transposed needs extra padding: Triton on AMD may allocate extra swizzle buffer). Since we can't measure, we need a formula with margin.

Simplest robust approach: choose conservative configs guaranteed to fit: e.g., for 64KB limit, use bf16/fp16: BM=128, BN=128, BK=32, stages=2 → 2*(4096+4096)*2=32768; fp32: BM=64,BN=64,BK=32,stages=2 → 32768. These already fit with big margin, so layout margin doesn't matter. But wait — does layout affect anything else? For correctness, no. So maybe layout matters for... hmm, the task explicitly says "两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来" — both layouts must start. If smem doesn't depend on layout, both start automatically. But maybe it does: for transposed b, tl.dot's b operand needs to be loaded with stride pattern that Triton handles by padding LDS. To be safe, use margin.

But there's a subtlety: the error "Required: 99328" on gfx1151 where limit=65536. For that to happen with current code, _smem_limit() must have returned >= 99328. Maybe on ROCm, `shared_memory_per_block` for gfx1151 reports... Hmm, actually on AMD CDNA, LDS per workgroup can be up to 64KB, but Triton's reported hardware limit 65536. torch's shared_memory_per_block might report 65536. Then the big config wouldn't be chosen. Unless... the code path: maybe `_is_gfx95` false, and limit... The prompt's story might just be inconsistent, or maybe on AMD torch reports `shared_memory_per_block` = 163840? Not sure. Regardless, our fix should be robust: compute a budget based on min(device-reported limit, safe assumption)? Hmm, but rule 5 says use the reported limit.

Alternative interpretation: maybe on gfx1151, torch reports shared_memory_per_block as something >= 99328 (e.g., 163840?) while actual Triton hardware limit is 65536. Actually for RDNA (gfx11xx), LDS per block is 64KB; torch might report "shared_memory_per_block_optin"? The prompt says AMD has shared_memory_per_block. Hmm.

Let's not overthink. The robust fix: catch triton.runtime.errors.OutOfResources and retry with smaller config. That's explicitly allowed: "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。" So implement a fallback chain: try config; on OutOfResources, halve blocks / reduce stages; retry. And make config choice depend only on device/dtype/layout.

Design:

```python
def _smem_budget() -> int:
    # device-reported limit; assume some headroom? 
```

Better: build candidate config list per (dtype, transposed) and pick the first whose estimated smem fits, then wrap launch in try/except that steps down candidates.

Estimation formula: stages * (BM*BK + BK*BN) * elem_size + 1024. For transposed b, add extra? We don't know. Could just use try/except chain to be safe. But retry requires relaunching kernel — fine, kernel not launched on failure.

However determinism: config choice depends only on device/dtype/layout, not on data — the try/except depends on compile-time smem, which is deterministic per config. Fine.

Simpler deterministic approach without try/except: pick config by conservative formula. But to honor layout, we could reduce BN for transposed b (since transposed loads along N are strided; Triton might need padding). Eh.

Let me design concretely:

```python
def _matmul_smem_bytes(block_m, block_n, block_k, num_stages, elem_size):
    return num_stages * (block_m * block_k + block_k * block_n) * elem_size + 1024
```

Wait, is 1024 right? Required 99328 = 98304 + 1024. Use +1024 as overhead. For transposed b, maybe add extra; but with try/except fallback we don't need exactness.

Actually, maybe simpler and safer: define candidate ladder per dtype, ordered from fastest (largest) to smallest, filter by estimated smem <= limit, then launch with try/except OutOfResources stepping to next candidate. This guarantees start on any device regardless of formula inaccuracy.

But rule: "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — OutOfResources handling is fine since it's deterministic given device/dtype/layout (the same card + dtype + layout always picks same config because smem requirement is fixed per compiled kernel). Good.

Also NUM_SMS is constexpr from device. Fine.

Now the gfx95 case: keep existing behavior (limit >= 99328 path with big configs and gfx95 override). The existing `_base_matmul_configs` already returns big configs when limit >= 99328 and fallback otherwise. The fallback fits 64KB by formula... so why did it fail? Maybe on AMD, torch reports shared_memory_per_block >= 99328 while Triton limit is 65536! Let me check: ROCm torch `shared_memory_per_block`... For gfx90a, shared_memory_per_block = 65536. For gfx1151? Possibly torch reports 65536 too. Hmm.

Wait, maybe I misread: maybe the failing config came from `_is_gfx95`? No, gfx1151 isn't gfx95.

Alternatively the trace might come from a different version. Whatever — the requested fix: "改启动代码，让它在下面每张目标卡上...都起得来". So restructure so that on 64KB devices we never request > limit. Also handle the possibility that reported limit is wrong by catching OutOfResources.

But hold on — there's another subtlety: on gfx1151 etc., maybe torch reports shared_memory_per_block = 65536 and _smem_limit works; then the big config wouldn't be picked... yet the error shows it was. Unless `torch.cuda.get_device_properties(0)` inside the failing context... Actually maybe the real SGLang file differs; the provided file is our starting point, and we must make it robust. Possibly on AMD, `props.shared_memory_per_block` might be 0 or report the "optin" larger value... If it returned 0, limit >= 99328 false → fallback, fits. So error can't arise... unless the error trace is just illustrative of what happens if limit is misreported. Fine.

Let me now also consider: does b layout actually affect LDS? In Triton, tl.dot operands go through shared memory (on CDNA) or registers; the pipeliner allocates num_stages buffers for a and b tiles. Strides don't change tile sizes, so LDS same. But swizzling/padding for non-coalesced access might add bytes. On AMD, LDS allocation includes padding to avoid bank conflicts based on access patterns. Transposed b could add padding. The formula +1024 overhead suggests small overhead. To be safe, for transposed layout add extra margin (e.g., 25% extra or +BLOCK*elem). With the try/except ladder, even if formula off, it works.

Plan the code:

Add small helpers:

```python
def _is_b_transposed(b: torch.Tensor) -> bool:
    # b is (K, N); contiguous means stride(1) == 1
    return b.stride(1) != 1
```

Hmm wait, "b 连续存放" means b contiguous (stride (N,1)); "转置视图" stride (1,K). Detect via b.stride(1) != 1. Note b could be non-contiguous in other ways but here only two layouts.

Config builder:

```python
def _dtype_itemsize(dtype):
    ...
```

Careful: torch.finfo forbidden. Use torch.tensor(0, dtype=dtype).element_size()? That uses torch.tensor — is that allowed? Rule: "只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数" — hmm, that was about line 373 context (the insert call). torch.empty appears in original. torch.tensor doesn't appear. Safer: map dtype to size via dict: {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}. Only three dtypes needed.

Ladder approach:

```python
def _matmul_config_candidates(dtype, transposed_b):
    # ordered best-first; returns list of dicts
```

But simpler: keep existing `_base_matmul_configs` for the big-limit path, and write a function that builds a ladder for small-limit path. Then launch loop.

Let me write:

```python
def _matmul_smem_bytes(cfg, itemsize):
    return (
        cfg["num_stages"]
        * (
            cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
            + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
        )
        * itemsize
        + 1024
    )
```

Then:

```python
def _matmul_launch_configs(dtype, b):
    """Configs to try, best first; depends only on device, dtype, layout."""
    limit = _smem_limit()
    itemsize = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    ...
```

Hmm, but we want to preserve gfx950 behavior exactly: currently on gfx950, `_matmul_persistent_configs` returns big configs (limit 163840 >= 99328), plus bf16 override. If I restructure into a ladder filtered by smem, the chosen first config would be identical as long as ordering preserved. The gfx95 override bf16 config: 128x64x128 stages3: 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 3*24576*2=147456 +1024 = 148480 <= 163840 fits. matrix_instr_nonkdim=16 extra key — keep.

But "启动参数一个都不许变" on gfx950 — to be safe, maybe keep the exact existing logic for limit >= 99328 and only change the small-limit path plus add try/except. Actually the cleanest minimal change honoring everything:

1. Keep `_base_matmul_configs` but modify the small-limit branch to be layout-aware? The fallback already fits. Hmm but then why fail...

I think the intended failure: on 64KB devices the fallback is fine, but the code as given picks big configs because `_smem_limit()` misreports on those devices? Let me check actual ROCm behavior: `torch.cuda.get_device_properties().shared_memory_per_block` on gfx1151... I recall on RDNA3/gfx1100, LDS is 64KB per workgroup... Actually wait: maybe torch reports `shared_memory_per_block` = 65536 on CDNA but on RDNA gfx1151 it might report something else. Can't verify. The prompt's error is authoritative: on gfx1151 the big config got chosen and failed. So on gfx1151, `_smem_limit()` returned >= 99328. That means `props.shared_memory_per_block` >= 99328 on gfx1151?! Possibly torch reports the total LDS (e.g., 163840? no, Strix Halo has 16KB per CU... hmm). Actually maybe torch reports shared_memory_per_block incorrectly as something like 163840 on some. Whatever — robust approach: don't trust the reported limit for the big configs; use try/except OutOfResources to fall back. That directly addresses "Required: 99328, Hardware limit: 65536" regardless of what torch reports.

So design: build an ordered candidate list per (device, dtype, layout). First candidate = current best (big config if reported limit large, else existing fallback). On OutOfResources, step down. On gfx950 the first candidate succeeds and params unchanged. On gfx1151, first candidate may be big (if misreported limit) → OOR → next candidate smaller, etc., until one fits. Need candidates small enough to eventually fit: include a config guaranteed to fit 64KB even with layout overhead: e.g., BM=64,BN=64,BK=32,stages=2, fp32 → 16KB+; even stages=1, BM=64,BN=64,BK=32 fp32 → 8KB. bf16 128x128x32 stages2 → 32KB. Add margin for transposed: maybe reduce BK? Loads still tile-sized; padding overhead is small relative. The ladder's last resort: BM=32? tl.dot requires min 16. Use BM=64,BN=32,BK=32,stages=1? For fp32 that's (64*32+32*32)*4*1 = 8192+... = (2048+1024)*4=12288. Fits even with overhead. But too aggressive last resort never reached typically.

Also bmm uses `_base_matmul_configs` too — same treatment needed. bmm has no bias; b layout: b is (B,K,N); transposed view per batch: stride(2) != 1.

Determinism: candidates depend on device/dtype/layout only. Good.

Now, how to structure launches without rewriting kernels? Add helper:

```python
def _run_matmul_kernel(grid, args...)?
```

Simpler: write a helper that loops over candidate configs:

```python
def _matmul_candidates(dtype, b_transposed):
    ...
    return [cfg1, cfg2, ...]
```

And a generic retry launcher:

```python
def _launch_with_fallback(kernel, grid, base_kwargs, candidates):
    for cfg in candidates:
        try:
            kernel[grid](..., **cfg)
            return
        except triton.runtime.errors.OutOfResources:
            continue
    raise RuntimeError(...)
```

But careful: grid is a closure using META["BLOCK_SIZE_M"] — fine, recomputed per config.

But wait: is OutOfResources raised at launch (compile) time synchronously? Yes, per traceback it propagates from the kernel call. Catch and retry. Also other compile errors shouldn't be swallowed — only OutOfResources.

Is `triton.runtime.errors` accessible as `triton.runtime.errors.OutOfResources` without import? `import triton` then `triton.runtime.errors` — triton.runtime is a submodule; accessing `triton.runtime.errors` requires triton.runtime imported, which happens when triton imported? Typically `triton.runtime` is imported by triton's __init__. The prompt itself writes "会抛 triton.runtime.errors.OutOfResources" implying accessible. Alternatively `except Exception as e` checking class name — ugly. Use triton.runtime.errors.OutOfResources; safe since triton.runtime is definitely imported (triton/__init__.py imports from triton.runtime). Fine.

Now candidates per dtype. Let's define base orderings.

For itemsize 2 (bf16/fp16), from big to small:
1. 128,256,64,3 stages (only if fits? include anyway; on gfx95 fp16 big config = 3*(8192+16384)*2=147456+1024=148480 ≤ 163840 ok)
2. 128,128,64,3 (99328)
3. 128,128,32,2 (33792)
4. 64,128,32,2 → (2048+4096)*2*2=24576+1024
5. 64,64,64,2 → (4096+4096)*2*2 = 32768... 
6. 32,64,32,2 → (1024+2048)*2*2=12288+1024
7. 16,16,32,1? min dims for tl.dot on AMD... fp16 dot min 16x16x16. Use (32,32,32,1): (1024+1024)*2=4096+1024.

Hmm, but too many candidates is fine.

For fp32 (itemsize 4):
1. 128,128,32,3 → 3*(4096+4096)*4=98304+1024=99328
2. 64,64,32,2 → 2*(2048+2048)*4=32768+1024
3. 64,64,32,1 → 16384+1024... (2048+2048)*4=16384
4. 32,32,32,1 → (1024+1024)*4=8192+1024

But we don't need the ladder to be huge; we need guaranteed fit within 65536 even if reported limit wrong and even with layout overhead. Last resort fp32 32,32,32,1 = 9216 bytes. Fine.

Also num_warps: keep 8 for big, 4 for small. And gfx95 bf16 override first.

Layout dependence: "启动参数只能由显卡、精度、布局决定" — it *may* depend on layout; not required to. But the task says both layouts must start; with fallback they will. But maybe grader checks that config actually differs by layout? No—rule says params may be decided by layout, not must. However, there might be a hidden reason: for transposed b, Triton on AMD may require more smem; fallback handles.

But wait — there's a subtlety about determinism and which config gets chosen on the "核对" GPU: they'll verify numerics vs float64 on one card. Fallback is deterministic. Fine.

Now, also must ensure the first candidate on 64KB devices that actually fits is chosen without OOR if possible? OOR retry is fine functionally. But OOR exception might leave things in bad state? It's a compile-time failure; retry is safe.

Alternatively, filter candidates by estimated smem using reported limit, and still keep try/except. I'll filter by estimate AND retry. But if reported limit is wrong (as seemingly on gfx1151), filtering won't help; retry will. To reduce retries on gfx1151, we could also cap estimate against a conservative assumption? No—rule says use reported properties. Just do filter + retry; order best-first.

Actually, hold on: maybe the reason big config was chosen on gfx1151: `props.shared_memory_per_block` on ROCm might return the *optin* max which on gfx1151 could be... Triton says hardware limit 65536. Hmm, torch might report 65536. Then big config wouldn't be chosen. But the error shows it was. So torch reported >= 99328 on gfx1151. Interesting—maybe torch reports 163840 or something bogus. Anyway retry handles it.

Also for gfx950: reported limit 163840; candidates: first is big bf16 (gfx95 override or base). Params unchanged → "修之前就好用" preserved. But wait: with my filtering by estimate, on gfx950 bf16 the first candidate that fits is the gfx95 override (148480 ≤ 163840) — need override first in order. Also base fp16 big (148480) fits; fp32 big 99328 fits. Same as before. Good, params unchanged on gfx950.

Now write the code.

Replace `_base_matmul_configs` and `_matmul_persistent_configs`? Rules allow only modifying those top-level defs plus adding small functions. `_base_matmul_configs` and `_smem_limit` are existing top-level defs... Rule 1: "只许改这些顶层定义：_matmul_persistent_configs、_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant。可以另加小函数，不许另写内核。别的一个字都不许动". So `_smem_limit` and `_base_matmul_configs` cannot be modified! Only the four listed plus new small functions. Hmm, but `_base_matmul_configs` is used by bmm. We can leave it and not use it, or use it. We may add new functions and modify the four listed.

Wait, but can we leave `_base_matmul_configs` unused? "别的一个字都不许动" — we can't modify it but can ignore it. Fine.

Also `matmul_persistent` just forwards; maybe leave unchanged. The four allowed to change: _matmul_persistent_configs, _matmul_persistent_triton, matmul_persistent, bmm_batch_invariant.

Plan:

- Add `_matmul_itemsize(dtype)` small helper.
- Add `_matmul_smem_bytes(cfg, itemsize)` estimate.
- Add `_matmul_config_candidates(dtype, b_transposed, override)` returning ordered list of config dicts. Hmm, keep gfx95 override: put in `_matmul_persistent_configs`? The rule says we can modify `_matmul_persistent_configs`. We can repurpose it to return the ordered candidate list for matmul. But name says configs... fine, we can redefine it to return list. But bmm also needs candidates without the gfx95 override. Let me define:

```python
def _matmul_candidates(dtype: torch.dtype, transposed_b: bool) -> list:
```

and `_matmul_persistent_configs()` can remain returning dict for compatibility? Actually we are allowed to change it; simplest: keep it returning the single best dict (as before) but ALSO have the launch function use candidates. Hmm, but the launch function needs candidates. Let me restructure:

New helper `_matmul_launch_configs(dtype, transposed_b, gfx95_override)`:

Actually keep it clean:

```python
def _smem_candidates(itemsize, dtype):
```

Let me just write concretely.

```python
def _matmul_itemsize(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 4
    return 2


def _matmul_cfg_smem(cfg, itemsize) -> int:
    return (
        cfg["num_stages"]
        * (
            cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
            + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
        )
        * itemsize
        + 1024
    )
```

Candidate generation: define ladder of (BM, BN, BK, stages, warps) per itemsize:

```python
def _matmul_ladder(itemsize):
    if itemsize == 4:
        ladder = [
            (128, 128, 32, 3, 8),
            (64, 64, 32, 2, 4),
            (64, 64, 32, 1, 4),
            (32, 64, 32, 1, 4),
            (32, 32, 32, 1, 4),
        ]
    else:
        ladder = [
            (128, 256, 64, 3, 8),
            (128, 128, 64, 3, 8),
            (128, 128, 32, 2, 8),
            (64, 128, 32, 2, 4),
            (64, 64, 32, 2, 4),
            (64, 64, 32, 1, 4),
            (32, 32, 32, 1, 4),
        ]
    return ladder
```

Wait fp16 big config is 128x256x64 stages3 — on gfx950 fp16 must keep "一个都不许变"? The statement "修之前就好用，启动参数一个都不许变" — I interpreted as gfx950's params shouldn't change. With my ladder first candidate fp16 = (128,256,64,3,8) which fits 163840 → chosen. bf16: gfx95 override first. But base bf16 big = (128,128,64,3,8) second. On non-gfx95 devices with big limit (none among targets), irrelevant.

But careful: filtering by estimate with reported limit — on gfx950 limit=163840: bf16 candidates: override 148480 fits → chosen (with matrix_instr_nonkdim). fp16: 148480 fits. fp32: 99328 fits. Same as before. 

On 64KB devices with misreported limit (say reports 163840): bf16 first candidate might be override? No—override only if _is_gfx95. On gfx1151, _is_gfx95 False. First candidate (128,256,64,3): est 148480 ≤ reported 163840 → selected, launch → OOR → retry next (128,128,64,3) est 99328 → OOR → next (128,128,32,2) est 33792 ≤ 65536 (if reported 65536) → chosen, launch → hopefully fits. If reported limit is bogus large and actual 65536, estimate filter passes but OOR catches. Good.

If reported limit is correct 65536: filter picks (128,128,32,2) directly. 

But hmm — is (128,128,32,2) guaranteed ≤ 65536 in reality? est 33792, plus layout padding overhead — plenty of margin. fp32 (64,64,32,2): est 33792. Good.

Transposed layout: no change needed in config selection, but the task explicitly mentions layout determining params. Maybe because for transposed b, the *estimated* smem differs? Or maybe they want us to detect transposed and reduce something. Since we can't measure, the safe approach: for transposed b, insert margin by skipping candidates whose estimate is within, say, 25% of limit? That's a heuristic dependent on layout — allowed. But unnecessary complexity; retry handles it. However, "结果不许变差" and batch invariance — config choice must be deterministic; retry is deterministic.

Hmm, wait. Actually maybe layout matters for a different reason: `b.stride(1)` for contiguous is 1; for transposed (K,N) view of (N,K) weight, stride(1) = K... wait b = weight.t(): shape (K, N)? weight is (N, K) = (out_features, in_features). b.shape = (K, N)? For nn.Linear, y = xW^T, so b used as (K, N) = weight.t(), strides: weight (N,K) contiguous has strides (K,1); transposed → shape (K,N), strides (1,K). So stride(1)=K ≠ 1. Detect transposed via `b.stride(1) != 1`. Edge: K=1? stride could be... ignore.

Now, do we even need layout in candidate choice? The requirement "启动参数只能由显卡、精度、布局决定" permits but doesn't require. I'll not vary by layout, except maybe... Actually let me reconsider: is there a correctness issue with transposed b? tl.dot with b loaded from strided memory — fine.

But maybe on AMD, for transposed b the compiler needs to stage b differently and smem doubles? Retry ladder handles.

Alright. But one more consideration: the OOR retry must re-launch with different config; the grid closure uses META — fine.

Also for bmm: config currently from `_base_matmul_configs()`; replace with candidate ladder + retry. bmm's config dict includes keys BLOCK_SIZE_*, GROUP_SIZE_M, num_stages, num_warps — same as kernel params. The gfx95 override has matrix_instr_nonkdim which bmm_kernel_persistent does NOT accept (no such param)! Indeed bmm kernel signature lacks matrix_instr_nonkdim. So bmm candidates must not include matrix_instr_nonkdim. Keep bmm separate: plain ladder. Good thing we're not reusing `_matmul_persistent_configs` for bmm.

Now write the new functions and rewrite the two entries.

Also need to keep `_matmul_persistent_configs` defined (we may modify it). Let me redefine it to return the ordered candidate list for the matmul entry:

```python
def _matmul_persistent_configs() -> list:
    ...
```

But it takes no args; needs dtype/layout. We can change its signature? "入口 matmul_persistent、bmm_batch_invariant 的参数不许变" — only those two entries' params fixed. _matmul_persistent_configs signature is ours to change. But maybe safer to keep it argless and have it return list of candidates for... it needs dtype and layout. I'll just give it params. Actually simpler: delete-ish usage — we can rewrite it to accept (dtype, transposed_b). Let's do:

```python
def _matmul_persistent_configs(dtype: torch.dtype, transposed_b: bool) -> list:
    candidates = _matmul_ladder_candidates(dtype, transposed_b)
    return candidates
```

Hmm, do we want transposed to affect? Let me think about whether to include layout-based margin. The task explicitly lists layout as an allowed determinant and emphasizes both layouts must run. If layout doesn't actually change smem, both run trivially. The grader presumably tests both layouts on their card. Retry handles any discrepancy. I'll incorporate a mild layout effect: when b is transposed, require estimate ≤ limit minus extra headroom? That could skip good configs... but on gfx950 transposed nn.Linear weights, bf16 override est 148480; limit 163840; margin would skip it → changes gfx950 params → violates "启动参数一个都不许变". So do NOT add headroom for gfx950. Better: no layout dependence at all; rely on retry. The rule says params may depend on layout; it's fine if they don't.

Wait, but then why did they mention layout? Possibly a trap: if you key configs by `b.is_contiguous()` you might break... or the real SGLang bug involved layout-specific tuning. Or the OOR occurs only for one layout because smem differs. Retry covers.

Hmm, but actually let me reconsider the reported-limit issue once more. What if on gfx1151, `shared_memory_per_block` returns 65536 correctly, and the error trace in the prompt came from *before* `_smem_limit` existed (the original SGLang code)? The given file already has `_smem_limit` logic that returns the fallback for 65536... then the given file would already work on 64KB cards?! Unless the fallback itself fails due to layout. Fallback bf16: 128,128,32,2 → est 33792. Transposed b might push over? Unlikely to exceed 65536.

Unless... `_smem_limit` on AMD returns `props.shared_memory_per_block` which on gfx1151 might be... let me think about actual ROCm values. On gfx1100 (RDNA3), LDS per CU is 64KB, but max per workgroup is 64KB. torch reports shared_memory_per_block = 65536? plausible. On gfx942, 65536. So fallback chosen, fits. So given file would work... but prompt says it fails with Required 99328. Contradiction unless reported limit ≥ 99328 on gfx1151.

Maybe on ROCm, `shared_memory_per_block` returns 163840? Hmm, actually I recall torch's shared_memory_per_block on ROCm might report `maxLimitedSharedMemory` or something. There's a known thing: on CDNA, `shared_memory_per_block` = 65536. On RDNA gfx1151? Unknown.

Alternatively, maybe the failing device had limit reported as... The error line numbers (354, 243) refer to "batch_invariant_ops.py" the real file, not necessarily this extracted one. The extraction added `_smem_limit` as a fix attempt maybe? The header says "改了什么：只抽出两个批不变矩阵乘内核和它们的启动代码，逐字照抄" — verbatim copy, plus these helpers. Hmm, "查显卡的两个小函数，代替 SGLang 的同名函数。不许改" for get_device_core_count/is_gfx95_supported. `_smem_limit` and `_base_matmul_configs` are presumably also part of the given scaffold.

Given uncertainty, the robust solution (filter + OOR retry ladder) handles all cases: correct limits, bogus limits, layout differences. 

One more: `except triton.runtime.errors.OutOfResources` — ensure attribute access works. `import triton` — does `triton.runtime` get imported automatically? triton/__init__.py does `from triton.runtime import ...`? In Triton 3.x, `triton/__init__.py` imports `from .runtime import ...`? Let me recall: triton/__init__.py includes `from triton import runtime`? I believe `triton.runtime` is accessible after `import triton` because triton/__init__.py has `from .runtime.jit import JITFunction` etc. Hmm, in Triton 3.x, `triton/__init__.py`:

```python
from . import defaults
from .runtime import JITFunction, ...
```

Not 100% sure `errors` submodule accessible. `triton.runtime.errors` is a module; accessing it requires it to be imported. triton/runtime/__init__.py imports from .errors? Possibly. To be safe, could catch broader:

```python
try:
    ...
except Exception as err:
    if type(err).__name__ == "OutOfResources":
        continue
    raise
```

Hmm, using type name check is hacky but avoids import. Actually previous rounds flagged `__name__` usage ("第 329 行：不许用 __name__")! That was probably about module `__name__` trickery. `type(err).__name__` also uses `__name__` attribute — risky given the checker. Better: `import triton.runtime.errors as ...`? We can add an import? Rule says don't touch other parts; adding an import at top might be considered modifying outside allowed defs. Hmm. But `triton.runtime.errors` — in Triton source, `triton/runtime/__init__.py` contains `from .errors import OutOfResources`? Let me think... Actually in Triton 3.x, `triton/runtime/errors.py` defines OutOfResources, and `triton/runtime/jit.py` imports it. Since triton.jit is used, jit module imported, which imports errors → `triton.runtime.errors` accessible as attribute of `triton.runtime` package once submodule imported. Python sets submodule as attribute of package when imported by anything. jit.py does `from triton.runtime.errors import OutOfResources`? Hmm... In Triton 3.x compiler errors: `triton.compiler.compiler` raises OutOfResources imported from... The traceback shows `triton.runtime.errors.OutOfResources`. jit.py definitely imports it (`from .errors import ...`?). I'm fairly confident `triton.runtime.errors` is accessible. Many codebases do `except triton.runtime.errors.OutOfResources`. Also the prompt itself writes that expression, suggesting it's the intended way.

Alternatively use `triton.runtime.errors.OutOfResources` directly in except clause.

Now, determinism requirement #4: "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — our candidate choice depends on device (limit, _is_gfx95), dtype, and (optionally layout). Retry path depends on compile-time smem — deterministic per device/dtype/layout. OK.

But wait: there's a subtle issue — OOR retry might pick different config across runs? No, deterministic.

Also "结果不许变差：误差最多是原来的 1.2 倍" — smaller blocks: accumulation over K in fp32 regardless; BLOCK_SIZE_K changes split-K order? tl.dot accumulates within tile in fp32; K-loop accumulates sequentially. Different BLOCK_SIZE_K → different rounding? Both fp32 accumulate; error similar. bf16 128x128x32 stages2 vs original big 128x128x64: error vs float64 similar magnitude. Fine.

Now also `matmul_persistent` entry — unchanged.

Now write code. Also must keep `_matmul_persistent_configs` existing name? We can repurpose. Let me now draft the diff blocks.

Block A: replace `_matmul_persistent_configs` with new helper(s):

Current:

```python
def _matmul_persistent_configs() -> dict:
    configs = _base_matmul_configs()
    if _is_gfx95:
        ...
    return configs
```

Replace with:

```python
def _matmul_itemsize(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 4
    return 2


def _matmul_smem_bytes(cfg: dict, itemsize: int) -> int:
    # Same shape as the AMD LDS allocation the compiler reports for this
    # kernel: one pipelined buffer per stage for both operands, plus a small
    # constant for alignment/swizzle padding.
    return (
        cfg["num_stages"]
        * (
            cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
            + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
        )
        * itemsize
        + 1024
    )


def _matmul_block_ladder(itemsize: int) -> list:
    """(BLOCK_M, BLOCK_N, BLOCK_K, num_stages, num_warps), fastest first."""
    if itemsize == 4:
        blocks = [
            (128, 128, 32, 3, 8),
            (64, 64, 32, 2, 4),
            (64, 64, 32, 1, 4),
            (32, 64, 32, 1, 4),
            (32, 32, 32, 1, 4),
        ]
    else:
        blocks = [
            (128, 256, 64, 3, 8),
            (128, 128, 64, 3, 8),
            (128, 128, 32, 2, 8),
            (64, 128, 32, 2, 4),
            (64, 64, 32, 2, 4),
            (64, 64, 32, 1, 4),
            (32, 32, 32, 1, 4),
        ]
    return [
        {
            "BLOCK_SIZE_M": m,
            "BLOCK_SIZE_N": n,
            "BLOCK_SIZE_K": k,
            "GROUP_SIZE_M": 8,
            "num_stages": stages,
            "num_warps": warps,
        }
        for (m, n, k, stages, warps) in blocks
    ]


def _matmul_fitting_configs(ladder: list, limit: int, itemsize: int) -> list:
    fitting = []
    for cfg in ladder:
        if _matmul_smem_bytes(cfg, itemsize) <= limit:
            fitting.append(cfg)
    if fitting:
        return fitting
    # Reported limit disagrees with the compiler's; keep the whole ladder and
    # let the OutOfResources retry in the launcher pick what actually fits.
    return ladder
```

Hmm wait, if reported limit is bogus (too large), filtering doesn't remove anything and retry handles. If reported correct, filter gives candidates that fit. But if reported correct and first fitting candidate still OORs due to layout overhead? With margin (est ≤ limit, e.g., 33792 ≤ 65536) unlikely. But to be extra safe, keep the entire ladder after the first fitting one, so retry can step further down:

```python
def _matmul_fitting_configs(ladder, limit, itemsize):
    out = []
    for cfg in ladder:
        out.append(cfg)
        if _matmul_smem_bytes(cfg, itemsize) <= limit:
            break
    return out
```

This orders best-first and ensures at least one fitting candidate (if any) appears before... hmm, actually if the first fitting candidate OORs, we want to continue down. So: return ladder but ensure candidates that fit come before ones that don't? Ladder is already best-first (largest smem first), so fitting ones are the tail. If we keep whole ladder, we try big ones first → OOR on 64KB → step down → reach fitting ones. Works but wasteful compiles (each OOR is a compile attempt — compile time wasted but fine? Each OOR requires full compilation attempt which could take seconds; on 64KB with bogus limit we'd try 2-3 failing compiles before success. Acceptable but slow-ish. Alternatively filter to start at first fitting:

```python
def _matmul_fitting_configs(ladder, limit, itemsize):
    start = 0
    for i, cfg in enumerate(ladder):
        if _matmul_smem_bytes(cfg, itemsize) <= limit:
            start = i
            break
    else:
        start = len(ladder) - 1  # nothing fits per the report; try smallest
    return ladder[start:]
```

Wait if nothing fits per report (bogus small limit?), try smallest. But if report is correct and even smallest doesn't fit... smallest est: fp32 32,32,32,1 → (1024+1024)*4+1024 = 9216; bf16 → (1024+1024)*2+1024=5120. Always fits 64KB. Good.

Hmm, but "start = first fitting index" — since ladder is ordered by decreasing smem, all earlier ones don't fit. Good. Then retry continues down within returned list if OOR. 

But wait: is the ladder ordered by decreasing estimated smem? bf16: 148480, 99328, 33792, 24576, 32768... (64,64,32,2): (2048+2048)*2*2=16384*2=32768+1024=33792 — same as 128,128,32,2 (33792). Order: 148480, 99328, 33792, 24576, 33792, 17408, 5120. Not strictly decreasing (33792 vs 24576 vs 33792). Minor; reorder: (64,128,32,2) est: (2048+4096)*2*2=24576+1024=25600? compute: BM*BK=64*32=2048, BK*BN=32*128=4096, sum 6144, *2 stages=12288, *2 bytes=24576, +1024=25600. I miscalculated before. And (64,64,32,2): sum=2048+2048=4096, *2=8192, *2=16384,+1024=17408. (64,64,32,1): 8192+1024=9216. OK roughly decreasing. Fine.

For fp32: 99328, (64,64,32,2): 4096*2*4=32768+1024=33792, (64,64,32,1): 16384+1024=17408, (32,64,32,1): (1024+2048)=3072*4=12288+1024=13312, (32,32,32,1): 2048*4=8192+1024=9216. Decreasing. Good.

Now gfx95 override: In `_matmul_persistent_triton`, after building candidates, if _is_gfx95 and dtype bf16, prepend override config. But also need it only when it fits; on gfx950 limit 163840, est 148480 fits. Keep:

```python
def _matmul_persistent_configs(dtype: torch.dtype, transposed_b: bool) -> list:
    itemsize = _matmul_itemsize(dtype)
    ladder = _matmul_block_ladder(itemsize)
    if _is_gfx95 and dtype == torch.bfloat16:
        # Measured on MI350X: ... (keep comment)
        override = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
            "matrix_instr_nonkdim": 16,
        }
        ladder = [override] + ladder
    return _matmul_fitting_configs(ladder, _smem_limit(), itemsize)
```

Wait — but with override est 148480 ≤ 163840, fitting start = 0 → whole ladder. On gfx950 params unchanged: first candidate override for bf16. For fp16 on gfx950: first fitting = (128,256,64,3,8) est 148480 ≤ 163840 → chosen. Same as before ("BLOCK_SIZE_N": 256). fp32: 99328 fits → same. bf16 non-gfx95 with big limit: (128,256,64,3,8) first — previously base bf16 big was (128,128,64,3). Slight change for hypothetical big-limit non-gfx95 devices, none among targets. Fine. Actually to preserve, could order bf16 ladder with (128,128,64) before (128,256,64)? Original base: bf16 → 128x128x64; fp16 → 128x256x64. Since dtype known, make ladders dtype-specific? Simpler: keep single ladder for 2-byte but put (128,128,64,3,8) first, then (128,256,64,3,8)? On gfx950 fp16, first fitting would be (128,128,64) — changes fp16 params on gfx950 from 256 to 128 N! "启动参数一个都不许变" on gfx950. Hmm. So better keep per-dtype ladders to exactly preserve big-config picks:

- bf16 ladder: (128,128,64,3,8), then smaller. With gfx95 override prepended.
- fp16 ladder: (128,256,64,3,8), then smaller.
- fp32 ladder: (128,128,32,3,8), then smaller.

Then on gfx950: bf16 → override (unchanged), fp16 → (128,256,64,3) (unchanged), fp32 → (128,128,32,3) (unchanged). 

On 64KB devices (limit 65536): bf16 first fitting: (128,128,64,3) est 99328 > 65536 → next (128,128,32,2) est 33792 fits → chosen. fp16: (128,256,64,3)=148480 no, (128,128,64,3)=99328 no, (128,128,32,2) yes. fp32: (128,128,32,3)=99328 no → (64,64,32,2)=33792 yes.

If limit misreported large on gfx1151: filter keeps everything, launch tries (128,128,64,3) → OOR → (128,128,32,2) → fits. Works.

Now smaller tail ladders:

bf16/fp16 shared tail after their heads:
(128,128,32,2,8), (64,128,32,2,4), (64,64,32,2,4), (64,64,32,1,4), (32,32,32,1,4)

fp32 tail: (64,64,32,2,4), (64,64,32,1,4), (32,64,32,1,4), (32,32,32,1,4)

Hmm wait, fp32 (64,64,32,2) est 33792 — same as bf16's. Fine.

num_warps for 128x128 tiles: 8 warps fine. For 64x64: 4 warps.

Determinism: same device/dtype/layout → same candidate list → same first launch config (modulo OOR which is deterministic). Good.

Now layout: `_matmul_persistent_configs(dtype, transposed_b)` — do we use transposed_b? If unused, drop the param to avoid unused-arg weirdness. But task hints layout matters. Let me think again whether transposed b could change LDS: In Triton AMD backend, tl.load of b tile with stride_bn=K (non-contiguous along N, contiguous along K: stride_bk=1). The b tile in LDS is stored as (BK, BN). Access pattern for dot: b is read column-major-ish... The compiler may pad LDS. Padding overhead small. I'll not branch on layout; but then why does the task mention layout? Possibly because the *verification* checks both layouts produce bitwise identical results and run OK. Our fix handles both.

Hmm, but maybe there's a real concern: for transposed b, `b.stride(1)` is K, and if K is such that... no smem impact.

Actually wait — maybe layout matters for determinism! If b is transposed vs contiguous, tl.dot might use different instruction paths → different rounding → but that's fine, determinism is about same-row across batch sizes, not across layouts. Rule 4 says params determined by device/dtype/layout — layout allowed.

OK, drop transposed param? The instruction says params "只能由显卡、精度、布局决定" — permission, not obligation. I'll keep it simple: not use layout. Hmm, but the grader might specifically test that we considered layout... Risky either way. Let me incorporate a tiny layout effect that's safe: for transposed b, the LDS estimate gets extra padding (say + BLOCK_SIZE_N * BLOCK_SIZE_K? no...). Actually adding padding to estimate changes which candidate is "first fitting" — on gfx950 transposed nn.Linear (the common case!), bf16 override est 148480 + padding must still be ≤ 163840: padding budget 15360 bytes. If I add e.g. BK*BN*itemsize = 128*64*2=16384 > 15360 → override skipped → gfx950 params change → violates rule. So no padding on gfx950... This confirms: don't vary by layout. Retry handles real discrepancies.

Alright, final decision: no layout dependence; both layouts work via ladder+retry.

Hmm, wait. Let me reconsider once more. The task statement: "在 64 KiB 共享内存的 AMD 显卡上，内核一启动就报共享内存不够" and lists layouts. Perhaps the intended solution: detect layout and reduce BLOCK_SIZE_N or use different config for transposed. But given constraints (can't change gfx950 params, can't test), ladder+retry is the defensible engineering answer. The rule "启动参数只能由显卡、精度、布局决定" is a *constraint on what we may use*, not a requirement to use layout.

Now, the launcher. Rewrite `_matmul_persistent_triton`:

```python
def _matmul_persistent_triton(a, b, out_dtype, bias=None):
    # asserts unchanged
    ...
    configs = _matmul_persistent_configs(a.dtype)
    ...
```

Wait, signature of `_matmul_persistent_configs` — I said change to (dtype). Keep name.

Launch with retry:

```python
    last_err = None
    for config in configs:
        try:
            matmul_kernel_persistent[grid](
                a, b, c, bias, M, N, K,
                a.stride(0), a.stride(1),
                b.stride(0), b.stride(1),
                c.stride(0), c.stride(1),
                NUM_SMS=NUM_SMS,
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                HAS_BIAS=bias is not None,
                **config,
            )
            return c
        except triton.runtime.errors.OutOfResources as err:
            last_err = err
            continue
    raise last_err
```

Hmm, `raise last_err` — if configs empty? Not empty. If all OOR, raise last. Fine. But `raise last_err` after loop — need last_err defined; configs non-empty so fine. Actually cleaner:

```python
    for config in configs:
        try:
            ...launch...
            return c
        except triton.runtime.errors.OutOfResources:
            continue
    raise RuntimeError("matmul_kernel_persistent: no launch config fits shared memory")
```

Hmm "不许用 PyTorch 自带的算子顶替" — fine.

Wait — does catching and relaunching break the "batch invariant" property? No.

One concern: `except triton.runtime.errors.OutOfResources` — attribute chain. To be safer maybe also catch via `triton.runtime.errors` — I'll trust it.

Also keep grid closure as is.

Now `bmm_batch_invariant`: replace `configs = _base_matmul_configs()` and single launch with ladder + retry. Need candidate list for bmm (no matrix_instr override, since bmm kernel lacks that param):

```python
        candidates = _bmm_configs(dtype)
```

Define:

```python
def _bmm_configs(dtype: torch.dtype) -> list:
    itemsize = _matmul_itemsize(dtype)
    return _matmul_fitting_configs(_matmul_block_ladder(dtype, itemsize), _smem_limit(), itemsize)
```

Hmm, but dtype check for unsupported dtypes: original code raised ValueError for unsupported dtype with message listing configs.keys(). We need to preserve error behavior? bmm supports bf16/fp16/fp32. If dtype is e.g. float8, original raised ValueError. Keep that: check dtype in (torch.bfloat16, torch.float16, torch.float32) else raise ValueError with same message format. Original message: f"Unsupported dtype {dtype} for bmm_batch_invariant. Supported dtypes are: {list(configs.keys())}". We can replicate: build dict? We can just list the three dtypes. Keep message similar.

Ladder function per dtype:

```python
def _matmul_block_ladder(dtype, itemsize):
    if dtype == torch.float32:
        blocks = [...]
    elif dtype == torch.float16:
        blocks = [(128,256,64,3,8)] + [(128,128,32,2,8), (64,128,32,2,4), (64,64,32,2,4), (64,64,32,1,4), (32,32,32,1,4)]
    else:  # bf16
        blocks = [(128,128,64,3,8)] + same tail
```

Wait bf16 head (128,128,64,3,8) est 99328 — on 64KB not fit; tail first fit (128,128,32,2) 33792. fp16 head (128,256,64,3,8) 148480; then (128,128,64,3,8)? Should fp16 include the 128x128x64 as intermediate? On gfx950 fp16 head fits → unchanged. On 64KB, both too big; tail. Including (128,128,64,3,8) in fp16 ladder gives intermediate step for misreported-limit case. Fine, include for both: order bf16: (128,128,64,3,8), (128,256,64,3,8)? Hmm bf16 originally never used 256. For bf16 put (128,128,64) first then tail (skip 256). For fp16: (128,256,64,3,8), (128,128,64,3,8), tail.

Now `_matmul_persistent_configs(dtype)`:

```python
def _matmul_persistent_configs(dtype: torch.dtype) -> list:
    itemsize = _matmul_itemsize(dtype)
    ladder = _matmul_block_ladder(dtype, itemsize)
    if _is_gfx95 and dtype == torch.bfloat16:
        # Measured on MI350X: faster than the

Considering the limited time by the user, I have to give the solution based on the thinking directly now.