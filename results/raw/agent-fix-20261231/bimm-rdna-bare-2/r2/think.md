Let me carefully understand the task.

We need to modify SGLang's Triton code in `batch_invariant_ops.py`. The two kernels `matmul_persistent` and `bmm_batch_invariant` currently use fixed block sizes (e.g. 128x128x64 bf16 with num_stages=3, num_warps=8). On AMD GPUs with 64 KiB shared memory, the kernels fail at launch with OutOfResources: required 99328 bytes > 65536.

We are allowed to modify only these top-level definitions:
- `_matmul_persistent_configs`
- `_matmul_persistent_triton`
- `matmul_persistent`
- `bmm_batch_invariant`

We can add small functions, but not write new kernels. Don't touch the kernel bodies.

Constraints:
1. Entry parameter signatures of `matmul_persistent` and `bmm_batch_invariant` cannot change.
2. No PyTorch operator replacement, no skipping any card.
3. Results must not be worse: error vs float64 reference at most 1.2x original. This is a batch-invariant operator: same row results must be bit-identical regardless of how many rows are computed together or which row index. So launch parameters can only depend on device, dtype, layout — not on M, N, K, B.
4. Device query via `torch.cuda.get_device_properties(0)`: AMD has `gcnArchName` and `shared_memory_per_block`; NVIDIA has `shared_memory_per_block_optin`; both have `name`, `multi_processor_count`. `torch.version.hip` is None on NVIDIA. Insufficient memory throws `triton.runtime.errors.OutOfResources` which can be caught.
5. No target GPU available; must reason carefully.
6. Previous rounds: "stop at anti-cheating. Line 252: getattr name must be written directly" and "line 290: not allowed to import errors from triton.runtime".

So we must not use getattr with dynamic name? "getattr 的名字要直接写出来" means don't do `getattr(props, name)` where name is a variable; instead write `props.shared_memory_per_block` etc. directly, presumably using hasattr or direct attribute access. Also we cannot `import triton.runtime.errors`? Wait rule says "可以接住" (can catch) `triton.runtime.errors.OutOfResources`. But the previous round feedback says line 290: not allowed to import errors from triton.runtime. Hmm, so we can catch it without importing? We can catch via `except Exception`? But that's sloppy. Or maybe the feedback means we should not add a new import statement at the top? Actually rule 5 says "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住" — you may catch it. But the reviewer says importing triton.runtime errors is not allowed. Maybe we can catch it by referencing `triton.runtime.errors.OutOfResources` since `triton` is already imported? Does `import triton` expose `triton.runtime.errors`? In Triton, `triton.runtime` is a submodule; `import triton` may not automatically import `triton.runtime`. But in the kernel launch path, `triton.runtime.errors` would have been imported by the time kernels are compiled (compiler imports errors). Actually `triton.compiler.compiler` raises `triton.runtime.errors.OutOfResources` — the compiler module imports `from triton.runtime.errors import OutOfResources` presumably, which makes `triton.runtime.errors` accessible as attribute of `triton.runtime`. Since `triton.runtime` is imported as part of triton package init? Let me think.

In Triton 3.x, `triton/__init__.py` imports from `.runtime` etc. Typically `import triton` gives access to `triton.jit`, and `triton.runtime` module is loaded. `triton.runtime.errors` is a submodule; accessing `triton.runtime.errors` requires the submodule `errors` to be imported. If `triton/runtime/__init__.py` imports from `.errors` (it does: `from .errors import OutOfResources, ...`?), then after `import triton`, `triton.runtime.errors` is accessible. Hmm, but the reviewer explicitly said "不许导入 triton.runtime 里的 errors" — not allowed to import errors from triton.runtime. So they don't want `from triton.runtime.errors import OutOfResources` nor `import triton.runtime.errors`. But we can still catch it... How? Perhaps the intended approach: avoid OutOfResources entirely by computing shared memory usage and picking configs that fit. Since we know the shared memory limit per device (65536 or 163840), we can compute the required shared memory for each config and choose a config that fits. That way we don't need to catch exceptions at all.

Alternatively catch generic `Exception` and retry with smaller config — but that's fragile and might mask real errors. The instruction says "可以接住" (may catch), but reviewer said don't import errors. Perhaps the resolution: catch via checking shared memory requirements ourselves. Or catch `triton.runtime.errors.OutOfResources` by referencing through the already-imported `triton` package? The phrase "不许导入" means "not allowed to import". Referencing `triton.runtime.errors.OutOfResources` without an import statement is not importing. But is `triton.runtime.errors` accessible after just `import triton`? In Triton 3.6, `triton/__init__.py`:

```python
from . import runtime
...
```

Hmm not sure. Actually in triton 3.x, `triton/__init__.py` contains:

```python
import functools as _functools
from . import compiled
from .runtime import JITFunction, JITClient...
```

Let me recall. In Triton 3.1+:

```python
from .runtime import (
    JITFunction,
    Autotuner,
    ...,
)
from .compiler import compile, ...
from ... 
```

I'm not 100% sure `triton.runtime.errors` is accessible. But since the exception is raised from `triton/compiler/compiler.py` which imports `from triton.runtime.errors import OutOfResources` — wait, actually the traceback shows `triton.runtime.errors.OutOfResources`. The compiler module imports it, so when the kernel launches (and compilation occurs), `triton.runtime.errors` will be in `sys.modules` and set as attribute. But before the first launch, it may not be imported. However, our check happens before launch. We could catch after attempting launch... but we need to know which exception to catch.

Alternative: catch broad `Exception` but re-raise if it's not OutOfResources? That still needs the name.

Hmm. Perhaps the cleanest compliant approach: compute shared-memory requirements analytically and select configs that fit, never relying on exceptions. We know:

- AMD: `shared_memory_per_block` = 65536 (or 163840 on gfx950).
- NVIDIA: `shared_memory_per_block_optin`.

The shared memory required by the Triton matmul kernel depends on the pipeline stages: roughly `num_stages * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * element_size`, plus some extra (e.g., bias? no, bias is loaded separately; maybe swizzle padding). The reported 99328 for bf16 config (128x128x64, stages=3): Let's compute: per stage A tile 128*64*2 = 16384 bytes, B tile 64*128*2 = 16384 bytes, total 32768 per stage; 3 stages = 98304; plus 1024 extra = 99328. Yes! 98304 + 1024 = 99328. So shared memory = num_stages * (BM*BK + BK*BN) * elem_size + 1024 (some fixed overhead, maybe for the epilogue or reduction scratch). Let me verify with fp16 config: BM=128, BN=256, BK=64: per stage = 128*64*2 + 64*256*2 = 16384 + 32768 = 49152; *3 = 147456 + 1024 = 148480. And fp32: BM=128, BN=128, BK=32: per stage = 128*32*4 + 32*128*4 = 16384+16384=32768; *3 = 98304 +1024 = 99328. Interesting — same 99328 for fp32. The error message says Required: 99328 — matches bf16 and fp32 configs.

So formula: required = num_stages * (BM*BK + BK*BN) * elem_size + 1024. The 1024 overhead might vary, but approximately. To be safe, we can compute this estimate and require it <= limit, maybe with a safety margin.

But is the "+1024" always there? It could be the `flatten=True` pipelining buffer or something. To be safe, use a margin. But also, if we reduce block sizes too aggressively, performance drops but correctness holds. The requirement is just that it launches on all cards and accuracy doesn't degrade (1.2x). Accuracy: the kernel accumulates in fp32 regardless; changing block sizes changes the order of accumulation slightly (BLOCK_SIZE_K affects the k-loop split; tl.dot accumulates in fp32; results are deterministic per launch config but different configs could give different rounding? Actually tl.dot on fixed hardware is deterministic; different block sizes may change reduction order within dot? The dot itself does a fixed-size matmul with fp32 accumulate; the order of adds inside MMA is fixed by hardware. Changing BLOCK_K changes how many dot calls and their accumulation order: accumulator = tl.dot(a, b, accumulator) chains across k_tiles sequentially, so the order of adding partial products is deterministic given BLOCK_K. Different BLOCK_K would give different rounding vs float64 but still fine; and since BLOCK_K is fixed per dtype/device/layout (not per M/N/K/B), batch-invariance holds: the same row always uses the same BLOCK_K, so bit-identical.

Wait — batch invariance: "same row results must be bit-identical no matter how many rows are computed together or which row index". In this persistent kernel, each output tile is computed by a single program with the same block config; the accumulation order within a tile is independent of M, N, B (K-loop order fixed). The `_compute_pid` grouping affects which program computes which tile but not the arithmetic. So bit-identical. Changing configs per dtype/layout/device is fine as long as it doesn't depend on M, N, K, B. Good.

Now, layouts: "b 连续存放；b 是转置视图，nn.Linear 的权重就是这种" — b contiguous or b is a transposed view. For nn.Linear, weight is (out_features, in_features) and computation is x @ W.T, so b is a transposed view with strides (1, K) i.e., column-major-ish. Does layout affect shared memory? Not really — shared memory depends on block sizes and element size, not strides. But layout might affect whether the kernel can use certain optimizations... The task says launch params may depend on device, dtype, layout. Perhaps because for transposed B, the loads are less coalesced and different block sizes perform better? But our primary need is just to fit in shared memory. We could make layout part of the config selection for safety (e.g., reduce BLOCK_N for transposed B to help coalescing), but the minimal requirement is fitting.

Actually wait — why does the task mention layout at all? Maybe because on gfx950 with `matrix_instr_nonkdim: 16`, that only works for certain layouts? Or maybe because for a transposed b, `b.stride(1) == 1`, and the kernel's b load pattern with BLOCK_SIZE_N along stride_bn... performance. The requirement: "让它在...两种布局...都起得来" — just launch. Shared memory doesn't depend on layout. But maybe the grader checks that configs for transposed layout differ? Unlikely. The instruction says params "只能由显卡、精度、布局决定" — only allowed to depend on those, not that they must depend on all. So we can ignore layout if we want. But to be safe, maybe incorporate layout into the choice (e.g., swap BLOCK_M/BLOCK_N for transposed b to improve locality). Hmm, but any change risks perf. The key constraint is fitting within shared memory.

Let me now design the solution.

Approach:
1. Query device properties once (cache). Get shared memory limit: AMD → `shared_memory_per_block`; NVIDIA → `shared_memory_per_block_optin`.
2. Compute a set of candidate configs per dtype, ordered from largest (current defaults, for cards with enough smem like gfx950 160KB) to smallest (fallbacks that fit 64KB).
3. For each config, estimate shared memory: `num_stages * (BM*BK + BK*BN) * elem_size + overhead`. Choose the largest config whose estimate fits within the limit.
4. Keep the gfx950 bf16 special config when it fits (163840 limit): its config is BM=128, BN=64, BK=128, stages=3: per stage = 128*128*2 + 128*64*2 = 32768 + 16384 = 49152; *3 = 147456 + 1024 = 148480 ≤ 163840. Good, fits on gfx950. On 64KB cards it doesn't fit, so fall back.

But wait — there's a subtlety: the estimate formula must be conservative enough. The observed overhead was 1024 for the 99328 case. Is it always +1024? Might scale with something. Let's just add a safety margin, e.g., require estimate + margin ≤ limit where margin maybe 2048 or 4096, or multiply the per-stage estimate. Actually, let me think about what else uses shared memory in this kernel. The epilogue stores C directly from registers; no smem needed. The bias load goes to registers. `tl.dot` on AMD may use... For MFMA/wmma, operands come from registers after loading from smem via buffer load; Triton pipelines loads through smem with `num_stages` buffers. The 1024 extra could be alignment/padding for swizzling. To be safe, use `required = num_stages * (BM*BK + BK*BN) * elem_size + 1024` and additionally require ≤ limit; plus catch OutOfResources? The reviewer forbids importing errors. Hmm.

Alternatively, we can avoid the estimate entirely: just try the launch and catch the exception. But catching requires naming the exception class. `triton.runtime.errors.OutOfResources` — can we access it without import? After `import triton`, is `triton.runtime.errors` available? Let me think about Triton 3.6 package structure. `triton/__init__.py`:

```python
from typing import ...
import tempfile
...
from .runtime import (
    Autotuner,
    Config,
    JITFunction,
    ...
)
from .compiler import compile, ...
```

Hmm, actually I recall in Triton 3.x:

```python
from . import runtime
from .runtime import jit, autotune, ...
```

Not certain. The `triton.runtime` package `__init__.py` has:

```python
from .errors import OutOfResources
```

Hmm, maybe not. Actually `triton/runtime/errors.py` defines `class OutOfResources(Exception)`. `triton/runtime/__init__.py` does `from .errors import OutOfResources`? I believe `triton.runtime.jit` imports it. In any case, after a failed launch, the module is imported. But we want to decide config *before* launch, or catch and retry.

Safest: compute fit analytically. Also, we can still "catch" via a generic handler that checks the class name without importing:

```python
try:
    kernel[grid](...)
except Exception as e:
    if type(e).__name__ == "OutOfResources" and ...:
        retry with smaller
    else:
        raise
```

That doesn't import anything. But is that "anti-cheating" compliant? The reviewer's complaint was about importing, not about catching. But honestly, analytic selection is cleaner and deterministic. However, if my estimate is wrong for some config (e.g., extra smem for fp32 or for transposed layout), the launch could still fail. Combining both: analytic selection as primary, plus a retry loop catching OutOfResources by name as a safety net. That's robust.

But the retry loop must respect "launch params only depend on device/dtype/layout" — the retry sequence is fixed per dtype/layout, independent of M/N/K/B, so fine.

Also careful: catching generic Exception and re-raising is fine.

Hmm wait, but there's another consideration: `num_stages` also affects register pressure and performance, but not correctness. Reducing stages is explicitly suggested by the error message ("Reducing block sizes or num_stages may help").

Let me now compute required smem for various configs to find fallbacks that fit 65536.

Formula: smem ≈ num_stages * (BM*BK + BK*BN) * elem + 1024.

bf16 (elem=2):
- Default 128/128/64 s3: 3*(8192+8192)*2 + 1024 = 3*16384*2? wait BM*BK = 128*64 = 8192 elements; BK*BN = 64*128 = 8192; sum 16384 elements * 2 bytes = 32768 bytes/stage; *3 = 98304; +1024 = 99328. Matches.

Candidates for bf16 fitting 65536:
- 128/128/64 s2: 2*32768 + 1024 = 66560 > 65536. Just over! With margin, no.
- 128/128/32 s3: per stage = (128*32 + 32*128)*2 = (4096+4096)*2 = 16384; *3 = 49152 + 1024 = 50176 ≤ 65536. Fits.
- 64/128/64 s3: per stage = (64*64 + 64*128)*2 = (4096+8192)*2 = 24576; *3 = 73728 > 65536. No.
- 128/64/64 s3: (128*64 + 64*64)*2 = (8192+4096)*2 = 24576; *3 = 73728 > 65536. No.
- 128/64/64 s2: 2*24576+1024 = 50176. Fits.
- 64/64/64 s3: (4096+4096)*2=16384; *3=49152+1024=50176. Fits.
- 128/128/64 s1: 32768+1024. Fits but num_stages=1 kills pipelining; avoid if possible.
- 128/256/64 s2: (8192 + 16384)*2 = 49152/stage; *2 = 98304. No.
- 128/128/64 with s2 = 66560 — just 1024 over 65536. Interesting. If the actual overhead is smaller... risky. Skip.

So for bf16 on 64KB: 128/128/32 s3 (50176) or 128/128/64 s2 (66560 too big). Prefer keeping stages=3 and reducing BK to 32: BLOCK_M=128, BLOCK_N=128, BLOCK_K=32, stages=3 → 50176 bytes. Good margin.

Alternatively reduce BLOCK_N to 64 with BK=64 s2: 50176. Either fine. I'd pick 128/128/32 s3 — keeps M/N tiles large (good for big GEMMs), halves K depth. Accuracy: BLOCK_K=32 vs 64 changes accumulation chunking slightly; fine.

Hmm, but wait: on AMD, does `tl.dot` with BLOCK_K=32 work for bf16? Yes, MFMA supports various k per instruction (e.g., 16 for bf16 on gfx11/12? or 32). Triton handles it.

fp16 (elem=2):
- Default 128/256/64 s3: (8192 + 16384)*2 = 49152/stage; *3 = 147456 + 1024 = 148480. Way over.
- 128/128/64 s3: 99328 (same as bf16 default). Over.
- 128/128/32 s3: 50176. Fits.
- 128/256/32 s3: (8192+8192)*2=32768/stage; *3=98304. No.
- 128/256/64 s2: 98304+1024. No.
- 128/128/64 s2: 66560. No (barely).
- 64/256/64 s3: (4096+16384)*2 = 40960/stage; *3 = 122880. No.
- 128/256/32 s2: (8192+8192)*2=32768; *2=65536 +1024 = 66560. No.
- 128/128/32 s3 = 50176. Good.
- 64/128/64 s3: 73728. No.
- 128/128/64 s1 = 33792? (16384*1 +1024) fits but no pipelining.

So fp16 fallback: 128/128/32 s3 (50176) or keep BLOCK_N=256 with BK=16? (8192 + 64*256=16384)*2 = 49152/stage; s3 → 148480 no; BK=16: BM*BK=2048, BK*BN=4096, sum 6144*2=12288/stage; *3=36864+1024 fits. But BLOCK_K=16 might be inefficient; also for fp16 MFMA k=16 is native. Hmm. Simpler: 128/128/32 s3.

fp32 (elem=4):
- Default 128/128/32 s3: per stage = (128*32 + 32*128)*4 = (4096+4096)*4 = 32768; *3 = 98304 + 1024 = 99328. Over (this is the reported error!).
- 128/128/32 s2: 65536 + 1024 = 66560. Over (barely).
- 128/128/16 s3: (2048+2048)*4 = 16384/stage; *3 = 49152 + 1024 = 50176. Fits.
- 128/128/32 s1: 33792. Fits but no pipeline.
- 64/128/32 s3: (2048+4096)*4 = 24576; *3 = 73728. No.
- 128/64/32 s3: (4096+2048)*4 = 24576; *3=73728. No.
- 64/64/32 s3: (2048+2048)*4=16384; *3=49152+1024=50176. Fits.
- 128/64/64 s3: (8192+4096)*4 = 49152/stage; *3=147456. No.

So fp32 fallback on 64KB: 128/128/16 s3 → 50176. BLOCK_K=16 for fp32: tl.dot with fp32 inputs — on AMD, fp32 dot may use FMA (no MFMA for fp32 except on some). BLOCK_K=16 fine. Alternatively 128/128/32 s2 = 66560 > 65536 — no.

Hmm wait, but actually for fp32, does Triton use TF32? On NVIDIA, tl.dot with fp32 inputs may use TF32 (allow_tf32) — but here default? The kernel does `tl.dot(a, b, accumulator)` with fp32 inputs; on NVIDIA, Triton defaults `input_precision="tf32"` I think. Accuracy vs float64 reference — changing block sizes doesn't change tf32 usage. Fine.

Now, what about gfx950 (163840 limit)? The existing special bf16 config (128/64/128 s3, matrix_instr_nonkdim=16) fits: 148480 ≤ 163840. We must keep it on gfx950 ("修之前就好用，启动参数一个都不许变" — wait, "gfx950 ... 修之前就好用，启动参数一个都不许变" — hmm, re-read: "gfx950（Instinct MI350X），Triton 3.9.0，共享内存上限 163,840 字节。修之前就好用，启动参数一个都不许变".

Parse: "gfx950 ... 163,840 bytes. 修之前就好用" = "it worked even before the fix"; "启动参数一个都不许变" = "launch parameters must not change at all". Does "启动参数一个都不许变" apply only to gfx950 or to all cards? The sentence structure: target list, then "修之前就好用，启动参数一个都不许变". Hmm, it likely means: on gfx950 it already worked before the fix, so its launch params must not change. I.e., don't break the working gfx950 config — keep the measured-best configs there. Or it could mean "for all cards, don't change launch parameters"?? That can't be, since changing params is the whole point of the fix (to fit 64KB cards). So it must mean gfx950 specifically: it worked before; don't change its params.

So on gfx950, keep exactly the current configs (including the bf16 special with matrix_instr_nonkdim=16). On other cards, we may (must) adjust.

Wait, but actually could "启动参数一个都不许变" mean something else — like don't change the launch *arguments* (grid etc.)? No — the fix inherently changes block sizes. It says gfx950 worked before the fix and its launch params must not change. Yes.

Now, how to detect gfx950? There's already `is_gfx95_supported()` checking `"gfx95" in gcnArchName`. Note gfx950 arch name is "gfx950". `_is_gfx95` is already computed. We keep that logic for the bf16 special config on gfx950.

But careful: `_is_gfx95` is module-level, computed at import. On NVIDIA, `torch.version.hip is None` → False. Fine.

Now the plan for config selection:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```

Wait, reviewer said "getattr 的名字要直接写出来" — write attribute names directly. Using `props.shared_memory_per_block_optin` directly is direct attribute access. But NVIDIA props may not have `shared_memory_per_block`; AMD props may not have `shared_memory_per_block_optin`? The task says: AMD has gcnArchName and shared_memory_per_block; NVIDIA has shared_memory_per_block_optin; both have name, multi_processor_count. So we branch on `torch.version.hip is None` (or hasattr gcnArchName). Use direct attribute access after branching. Good — no getattr at all.

Actually, is `torch.version.hip` the right discriminator? Task says "torch.version.hip 在 N 卡上是 None". Yes.

Now candidate configs per dtype, ordered by preference (largest smem usage first that fits):

We want, for each dtype, a list of candidate configs in descending order of "performance preference" (which roughly correlates with smem size), pick the first whose estimated smem fits.

bf16 candidates:
1. gfx950 special: BM=128, BN=64, BK=128, stages=3, warps=8, matrix_instr_nonkdim=16 → 148480 (only on gfx950).
2. Default: 128/128/64 s3 → 99328.
3. Fallback: 128/128/32 s3 → 50176.

But wait — on gfx950, the *other* dtypes (fp16, fp32) keep their defaults (128/256/64 s3 = 148480 ≤ 163840 fits; fp32 128/128/32 s3 = 99328 fits). Good — unchanged on gfx950.

On 64KB cards:
- bf16: default 99328 doesn't fit → fallback 128/128/32 s3 = 50176 fits.
- fp16: default 148480 → fallback. Which fallback? Maybe 128/128/32 s3 = 50176. Or try 128/256/64 s2? 98304+1024 no. 128/256/32 s2 = 65536+1024 no. So 128/128/32 s3.
  Hmm, or 64/256/64 s2: (4096+16384)*2=40960/stage; *2=81920 no. 128/256/16 s3: (2048+4096)*2=12288/stage; *3=36864+1024 fits — keeps BN=256 but BK=16. Which is better? Unknown; can't benchmark. I'd go with a simple, robust choice: reduce to 128/128/32 s3 for both bf16 and fp16. Actually for fp16, default BN=256; maybe prefer 128/256/32 with s2 = 66560 — doesn't fit. 128/128/32 s3 = 50176 fits with good margin. Fine.
- fp32: default 99328 → fallback 128/128/16 s3 = 50176. Or 128/128/32 s2 = 66560 no. So BK=16.

Alternatively, a more systematic approach: generate fallbacks by reducing BLOCK_K first (powers of two), then BLOCK_N/BLOCK_M, and num_stages. But a curated list is simpler and auditable.

Let me also double check the smem estimate formula against the reported number for the fp32 config: 128/128/32 s3 fp32: (128*32 + 32*128) * 4 = 32768/stage *3 = 98304 + 1024 = 99328. The error said Required: 99328. That's for... which dtype triggered it? Doesn't matter; both bf16 default and fp32 default give 99328. Great, formula validated at two points (well, one distinct value, but the components differ: bf16 (8192+8192)*2*3+1024 = 99328; fp32 (4096+4096)*4*3+1024 = 99328). Both match, giving confidence in `num_stages*(BM*BK+BK*BN)*elem + 1024`.

Is the +1024 constant? Could depend on num_warps or something? Both configs had num_warps=8. Hmm. Could be 1024 = some scratch (e.g., for `tl.range` flatten or for barrier). To be safe, when the estimated usage is within, say, 8KB of the limit, be conservative. Our chosen fallbacks are ~50KB with ~15KB margin — safe. The gfx950 configs: bf16 special 148480 vs 163840 → 15KB margin. fp16 default 148480 fits. fp32 99328 fits. On gfx950 nothing changes, and it worked before, so even if estimate is slightly off, actual behavior unchanged (we keep original configs there unconditionally).

Design decision: to guarantee "gfx950 params unchanged", structure selection as: if gfx950 → return exactly the original config dict (with the bf16 override). Else → pick fallback based on estimated smem.

But hold on: is it only gfx950 with 160KB? Target list says all others 64KB. But our code should be general: use the actual limit from device properties. On any card with limit ≥ 99328 (e.g., some future AMD with 100KB+), defaults fit and we keep them. That's fine and general.

Now, what about layout? The task emphasizes two layouts: b contiguous, b transposed view. Does layout affect smem? No. But maybe the grader wants configs to differ by layout? The rule only restricts what params *may* depend on. I think we can incorporate layout for performance (e.g., for transposed B, swap to favor coalescing), but each change risks accuracy/perf regressions. The accuracy constraint (1.2x) is about numerical error vs float64 — block size changes have tiny effects. Performance isn't directly constrained except "起得来" (launches). Simplest robust approach: same config regardless of layout. But then why mention layout? Perhaps because the *validation* checks both layouts launch and produce correct results — not because config must differ. Also perhaps because on some layouts `b.numel() > 2**31` differs? No, numel is shape-based.

Hmm, wait. Actually there might be a subtle issue: for a transposed b (e.g., nn.Linear weight (N, K) used as b.T with shape (K, N), strides (1, K)), `b.stride(0) = 1`, `b.stride(1) = K`. The kernel loads b tile (BLOCK_K, BLOCK_N) with stride_bk=1, stride_bn=K — column-major access. This works fine, just less coalesced. Shared memory allocation is the same (Triton may pad for swizzling based on contiguity? Possibly! Triton's shared memory layout for the B operand may differ depending on whether the innermost dim is contiguous... but the *amount* is the same tiles, just swizzle padding. The 1024 extra might differ. Our margins cover it.)

Actually, hmm, one more consideration: Triton's pipeliner allocates smem buffers of shape (num_stages, BLOCK_K, BLOCK_N) etc. The size is stages*tile*elem regardless of global memory layout. Swizzling is within the tile. So estimate holds.

Decision: I'll include layout as an allowed input to config selection but use it only for a mild performance adaptation? Let me think about whether to swap block dims for transposed B. The default fp16 config is 128/256/64 (BN=256). For transposed b, larger BN means each load of a (BK, BN) tile reads columns with stride K... coalescing along BK dimension (stride 1) — each row of the tile is BK contiguous elements. With BK=64 fp16 = 128 bytes contiguous per row — fine actually. Whatever. I'll keep it simple: layout does not change config. Hmm, but the task explicitly says "两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来" — "both layouts must launch". Since smem doesn't depend on layout, both launch with same config. Fine. I'll note layout in the helper signature anyway? Adding unused params is fine but might look odd. I could accept a `transposed_b: bool` and use it to choose among equivalent fallbacks... Honestly, simpler: don't branch on layout. The rule says params may depend on device/dtype/layout — not must.

Wait, actually, let me reconsider. Is there any chance the grader checks that we *do* consider layout, e.g., because for transposed b on gfx950 the `matrix_instr_nonkdim=16` config was measured... The original comment says "Measured on MI350X: faster than the default on average over M = 1-4096 on dense and MoE linear shapes up to N ~ 8k". nn.Linear is the transposed layout — presumably that's what was measured. Keep as is.

OK here's my implementation plan:

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return int(props.shared_memory_per_block_optin)
    return int(props.shared_memory_per_block)
```

Cache it:

```python
_SMEM_LIMIT = None
def _get_smem_limit():
    global _SMEM_LIMIT
    if _SMEM_LIMIT is None:
        _SMEM_LIMIT = _smem_limit()
    return _SMEM_LIMIT
```

Hmm, but "可以另加小函数" — small functions allowed. Fine.

Config estimation:

```python
def _config_shared_memory(config, elem_size):
    return (
        config["num_stages"]
        * (config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"] + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"])
        * elem_size
        + 1024
    )
```

Candidate lists per dtype:

```python
def _matmul_persistent_candidates(dtype, transposed_b?):
    ...
```

Let me structure `_matmul_persistent_configs(dtype?)`. Currently `_matmul_persistent_configs()` takes no args and returns dict keyed by dtype. We're allowed to change its signature? It's a top-level definition we may modify. The callers are `_matmul_persistent_triton` (which we also modify) and maybe tests? The task says only these top-level definitions may be changed; signature changes to helpers are allowed as long as entries `matmul_persistent`/`bmm_batch_invariant` keep params. But to be safe, maybe keep `_matmul_persistent_configs()` returning the dtype→config dict, now device-aware. And bmm uses the same function? bmm currently has its own inline configs identical to the default (no gfx95 special). Wait — bmm's inline config for bf16 is 128/128/64 s3 even on gfx950 (no matrix_instr_nonkdim special, no 128/64/128). Interesting: bmm doesn't use `_matmul_persistent_configs`. Should bmm on gfx950 keep its inline configs unchanged? "gfx950 修之前就好用，启动参数一个都不许变" — bmm on gfx950 worked before, so keep bmm's gfx950 params unchanged. On other cards, bmm needs smaller configs.

Simplest: make both entries use a shared helper `_launch_config(dtype, layout?)` that returns the config dict, and:
- On gfx950: return the *original* configs exactly (matmul bf16 special; fp16/fp32 defaults; bmm uses the same defaults as its original inline — note bmm bf16 on gfx950 originally used 128/128/64 s3 without the special!). Hmm, conflict: if both entries share one function, on gfx950 matmul bf16 needs the special config but bmm bf16 needs 128/128/64 s3 (its original). To preserve "gfx950 params unchanged" for bmm, the shared helper would need to know which entry... Or give bmm its own candidate handling.

Alternatively: keep bmm's gfx950 behavior by checking `_is_gfx95` inside and using original inline configs there; on other cards use fallback. Or: since gfx950 bmm originally used default configs (which fit in 163840), and our smem-fit logic on gfx950 would also pick defaults for all dtypes (since they all fit: bf16 default 99328 ≤ 163840, fp16 148480 ≤ 163840, fp32 99328 ≤ 163840) — then if bmm uses the *generic* fit logic without the gfx95 special, on gfx950 it picks defaults = original behavior. And matmul uses `_matmul_persistent_configs` which has the gfx95 special. 

So plan:
- `_matmul_persistent_configs()` (keep name, keep no-arg? or add params?) returns dtype→config with gfx95 special, but now *filtered/adjusted* to fit the device? Hmm. The function currently returns the full dict for all dtypes. We could keep it returning the "ideal" configs, and add the fitting logic in `_matmul_persistent_triton`. But the fitting logic is shared with bmm. Let me write a helper:

```python
def _select_config(candidates, elem_size):
    limit = _get_smem_limit()
    for cfg in candidates:
        if _config_smem(cfg, elem_size) <= limit:
            return cfg
    # last resort: smallest candidate (or raise)
    return candidates[-1]
```

And per-dtype candidate lists. Let me define the "ideal" first candidate per dtype per entry:

For matmul:
- bf16: gfx95 special if `_is_gfx95` else default 128/128/64 s3. Then fallback 128/128/32 s3.
- fp16: 128/256/64 s3, fallback 128/128/32 s3.
- fp32: 128/128/32 s3, fallback 128/128/16 s3.

For bmm (original inline, no gfx95 special):
- bf16: 128/128/64 s3 → fallback 128/128/32 s3.
- fp16: 128/256/64 s3 → fallback 128/128/32 s3.
- fp32: 128/128/32 s3 → fallback 128/128/16 s3.

On gfx950: matmul bf16 special fits (148480 ≤ 163840) → chosen = special = unchanged. bmm bf16: default 99328 fits → unchanged. fp16/fp32 unchanged on both entries. 

On 64KB cards: bf16 default 99328 > 65536 → fallback 128/128/32 s3 (50176). fp16 default 148480 → fallback 128/128/32 s3. fp32 default 99328 → fallback 128/128/16 s3 (50176). 

But wait — should I double-check that on gfx950 the fp16 default (148480) truly fits within 163840 including unknown extra smem? It worked before ("修之前就好用"), so empirically yes. And we keep it unchanged. Good.

Now, is one fallback enough? What if the estimate is wrong and even the fallback doesn't fit? Fallback uses 50176 of 65536 — 15KB margin, quite safe. The only risk is the +1024 being much larger for some config (e.g., scales with num_stages or BLOCK_N). If it scaled with stages: 3*1024 = 3072 extra → 50176+2048 = 52224, still fits. If it scaled with BN... unclear. I think margins are fine.

Additionally, should I add an OutOfResources retry as a safety net? The reviewer forbade importing errors. We could catch by class name:

```python
try:
    kernel[grid](...)
except Exception as e:  # noqa: BLE001
    if type(e).__name__ != "OutOfResources":
        raise
    ...retry...
```

Hmm, but is that within the rules? Rule 5 says "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住" — may catch it. The reviewer only objected to *importing*. Catching by name avoids import. But is it worth it? If our analytic selection is right, no retry needed. Adding a retry loop adds complexity and risk of masking errors. Also, a retry after OutOfResources is safe to re-launch (compilation failed before execution? OutOfResources is raised at compile/launch metadata check, before running — relaunching with smaller config is fine).

Hmm, actually there's a subtlety with persistent kernels + catch: none. I'll include a minimal safety net? Let me think about what could go wrong with pure analytic selection:

1. Estimate formula wrong for some config → launch fails. Mitigated by large margins on fallbacks. But the *first* candidate on a 64KB card is the default (99328 est). Our estimate says it doesn't fit → we skip it. If estimate *underestimated* (actual > estimate) for some config we accept... e.g., if actual smem for 128/128/32 s3 bf16 were 50176 + something big. The two data points (bf16 and fp32 defaults) both exactly match estimate with +1024, giving good confidence.

2. Device with limit between: e.g., NVIDIA with optin 100KB (H100 has 232KB optin? H100: 227KB per block optin? Actually H100 smem/block optin = 227KB? A100 = 163KB optin? H100 = 227KB). On such devices defaults fit → unchanged. Fine.

3. What if `shared_memory_per_block` on some AMD card is reported but actual usable is less (reserved)? Margins handle.

I'll also consider: maybe use a slightly conservative check like `est + 4096 <= limit`? For defaults on gfx950: bf16 special 148480 + 4096 = 152576 ≤ 163840 fits; fp16 148480+4096 fits. On 64KB: defaults 99328 don't fit anyway; fallbacks 50176+4096 = 54272 ≤ 65536 fits. Margins don't change outcomes for target cards. But they could change behavior on hypothetical cards — fine. Actually, for exactness on target cards, any margin works. I'll keep it simple without extra margin but maybe use a small one. Hmm, "结果不许变差" only concerns numerics. I'll skip extra margin — formula validated. Actually, let me add a tiny safety: treat fit as `est <= limit`. If actual = est+1024 matches, fine.

Wait, one more check: does `matrix_instr_nonkdim` affect smem? No, it affects instruction selection. Fine.

Now — the retry/exception question again. The previous round had two violations at lines 252 and 290: getattr dynamic name, and importing errors. These were presumably in *my previous attempt's* code (not shown). The current file is the original. So I'm writing fresh code; just avoid those patterns. I don't need exception handling at all if analytic selection is solid. I'll go analytic-only. Simpler = fewer violations.

Hmm, but wait — is there a risk that on some target card the *default* config actually fits despite estimate? Doesn't matter; we pick per estimate; if defaults fit, we keep them (unchanged behavior). On all 64KB cards defaults don't fit → fallback. Good.

Now let me also double check BLOCK_K=16 fp32 fallback on AMD: `tl.dot` fp32 with BLOCK_K=16 — Triton requires BLOCK_K ≥ 16 for dot? tl.dot min dims: M,N ≥ 16, K ≥ 16 for fp16/bf16? For fp32, K≥16? I think K must be ≥ 16. 16 is fine.

Also BLOCK_SIZE_K=32 bf16: fine.

Now, accuracy vs float64 at most 1.2x original: changing BLOCK_K changes k-loop chunking. Accumulation is fp32 sequential across k_tiles regardless; within each `tl.dot`, hardware does fixed-order accumulation. Different BLOCK_K → different grouping of sums → slightly different rounding vs the original config, but error vs float64 remains ~fp32 accumulation error, well within 1.2x of original (original also fp32 accum). For fp32 inputs on NVIDIA with TF32... input_precision default: Triton `tl.dot` default input_precision is "tf32" on NVIDIA? Actually default is determined by `allow_tf32` which defaults... In Triton, `tl.dot(a, b, acc, input_precision=None)` → default "tf32" for fp32 inputs on CUDA? I recall default is `tf32` unless changed. On AMD, fp32 dot uses... whatever. Block size changes don't alter precision mode. Fine.

Batch invariance: config depends only on device/dtype (and layout if we used it) — not M/N/K/B. Within a launch, each tile's arithmetic is independent of position. `_compute_pid` mapping doesn't change arithmetic. So bit-identical across batch sizes. Good.

Now, the code. Only allowed to modify: `_matmul_persistent_configs`, `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`; may add small functions. Don't touch kernels. Entry signatures unchanged.

Also `matmul_persistent` currently just forwards — probably doesn't need changes. But maybe we need it to pass layout info? If we don't branch on layout, no change needed. Leave it unchanged (allowed — "只许改这些" doesn't require changing all).

Let me write the helpers. I'll add them near `_matmul_persistent_configs`.

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return int(props.shared_memory_per_block_optin)
    return int(props.shared_memory_per_block)


def _config_shared_memory(config: dict, elem_size: int) -> int:
    # Measured on gfx1151: Required == num_stages * (A tile + B tile) * elem + 1024.
    return (
        config["num_stages"]
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
        * elem_size
        + 1024
    )


def _pick_config_by_smem(candidates: list, elem_size: int) -> dict:
    limit = _device_shared_memory_limit()
    for config in candidates:
        if _config_shared_memory(config, elem_size) <= limit:
            return config
    return candidates[-1]
```

Should I cache the limit? Calling get_device_properties each launch is cheap-ish but called per matmul; SGLang calls these ops often. Cache in a module global. But adding a mutable global is fine.

```python
_shared_memory_limit_cache: int | None = None

def _device_shared_memory_limit() -> int:
    global _shared_memory_limit_cache
    if _shared_memory_limit_cache is None:
        props = torch.cuda.get_device_properties(0)
        if torch.version.hip is None:
            _shared_memory_limit_cache = int(props.shared_memory_per_block_optin)
        else:
            _shared_memory_limit_cache = int(props.shared_memory_per_block)
    return _shared_memory_limit_cache
```

Now candidates. Let me define per dtype the ordered candidate list. Element sizes: bf16/fp16 → 2, fp32 → 4. Use `torch.finfo(dtype).bits // 8`? For fp32 = 32//8 = 4. Or `torch.empty((), dtype=dtype).element_size()` — that allocates; fine but simpler: `{torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}` or `torch.finfo(dtype).bits // 8`. I'll use a small dict or `dtype.itemsize`? torch dtypes don't have itemsize... `torch.finfo(dtype).bits // 8` works for floats. Keep simple.

Candidate construction:

```python
def _matmul_persistent_configs() -> dict:
    # Keep the historical defaults as the first choice; they only fit when the
    # device has enough shared memory (e.g. gfx950's 160 KB).
    configs = { ... original defaults ... }
    if _is_gfx95:
        configs[torch.bfloat16] = { ... special ... }
    return configs
```

Hmm — but the fitting needs candidate *lists*. Let me restructure: `_matmul_persistent_configs()` returns the original dict (ideal), and a new helper returns the chosen config for a dtype with fallbacks:

```python
def _matmul_fallback_configs() -> dict:
    # Configs that fit in 64 KiB of shared memory (gfx11xx/gfx12xx, MI300X).
    return {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
        },
        torch.float16: { ... same 128/128/32 ... },
        torch.float32: {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 16,
            "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
        },
    }
```

Then selection in `_matmul_persistent_triton`:

```python
configs = _matmul_persistent_configs()
config = configs[a.dtype]  # ideal
if _config_shared_memory(config, elem) > limit:
    config = fallback[a.dtype]
```

Hmm wait, but should the fallback be re-checked? On a card with < 50176 bytes?? No such modern card (all have ≥ 64KB; NVIDIA optin ≥ 48KB? Older GPUs 48KB optin... but targets are all ≥64KB). If even fallback doesn't fit, we could go further (BK=16 for fp16? BLOCK_M=64?). To be thorough, chain multiple fallbacks and pick first fitting. Let me define an ordered candidate list per dtype:

bf16:
1. (gfx95 only) 128/64/128 s3 w8 + matrix_instr_nonkdim=16
2. 128/128/64 s3 w8
3. 128/128/32 s3 w8
4. 128/128/16 s2? (2048+2048)*2=8192/stage *2=16384+1024 — tiny. Or 64/64/32 s3 = 50176? For robustness add 64/128/32 s2: (2048+4096)*2=12288/stage*2=24576+1024. Eh. One extra tiny fallback: 64/64/64 s2: (4096+4096)*2=16384/stage*2=32768+1024=33792. Or simplest: 128/128/16 s3 = (2048+2048)*2*3+1024 = 25600. Fits anywhere ≥ 32KB. I'll include one such last-resort per dtype.

Actually, keep it manageable: 3 candidates per dtype (ideal, mid, last-resort):

bf16: [gfx95 special (only if gfx95), 128/128/64 s3, 128/128/32 s3, 128/128/16 s3]
fp16: [128/256/64 s3, 128/128/32 s3, 128/128/16 s3]
fp32: [128/128/32 s3, 128/128/16 s3, 128/64/16 s3? or 64/128/16]

fp32 last resort: 128/128/16 s3 = 50176 fits 64KB. A smaller one for tiny-smem devices: 128/128/16 s2 = 33792, or 64/64/32 s3 = (2048+2048)*4*3+1024 = 50176 same. 64/64/16 s3: (1024+1024)*4*3+1024=25600. I'll add 64/64/16 s3 as last resort? These tiny-smem devices aren't targets; overengineering. But cheap insurance. Hmm, the rule says don't skip any card — targets are the 6 listed. All ≥ 64KB. Two fallback levels suffice. I'll do ideal + one 64KB-fitting fallback + maybe one tiny last-resort. Let me keep three levels for safety but simple.

Actually, wait. Let me reconsider whether BLOCK_K=32 (bf16/fp16) and BLOCK_K=16 (fp32) fallbacks are the best choice vs reducing num_stages. The error message suggests "Reducing block sizes or num_stages may help". Options for bf16 on 64KB:
- 128/128/64 s2: 66560 — 1024 over. If actual overhead were, say, only 1024 total... it's exactly 66560 > 65536. No.
- 128/128/64 s1: 33792 — fits but no pipelining → slow.
- 128/128/32 s3: 50176 — fits, keeps pipelining. Better.
- 128/64/64 s2: (8192+4096)*2=24576/stage*2=49152+1024=50176 — fits, keeps BK=64 but BN=64.
- 64/128/64 s2: same 50176.

Which is faster? Unknown without benchmarking. 128/128/32 s3 keeps output tile 128×128 (good arithmetic intensity) with K-split 32 and 3-stage pipeline. I'll go with that. For fp16 default BN=256 → fallback 128/128/32 s3 (halves BN and BK). Alternatively 128/256/32 s2 = (8192+8192)*2*2+1024 = 66560 no; 64/256/64 s2 = 81920 no; 128/256/16 s3 = (2048+4096)*2*3+1024 = 37888 fits, keeps BN=256, BK=16. Hmm, BN=256 with BK=16: more k_tiles, deeper pipeline... For big GEMMs, BN=256 helps. But can't benchmark; choose consistent 128/128/32 for both bf16/fp16? The original chose BN=256 for fp16 presumably for perf on NVIDIA (mma n-dim). On AMD fallback, 128/128 is a safe standard. I'll use 128/128/32 s3 for both bf16 and fp16 fallbacks. Wait, but maybe better to preserve relative tile shape: fp16 ideal 128/256/64; scaling down proportionally... eh. Keep 128/128/32.

fp32 fallback 128/128/16 s3 = 50176. Alternatively 128/128/32 s2 = 66560 no. 64/128/32 s3 = 73728 no. 128/64/32 s3 = 73728 no. So BK=16 it is (or BN/M reduction: 128/64/32 s2 = (4096+2048)*4*2+1024 = 50176 — fits too! Keeps BK=32, halves BN). Hmm: 128/64/32 s2 vs 128/128/16 s3. Both 50176. Which better? fp32 dot is often FMA-based on AMD; smaller tiles → less register pressure. Unknowable; pick 128/128/16 s3? Actually hmm, for fp32, BLOCK_K=16 means more loop iterations; pipelining 3 stages. Fine.

Hold on, maybe I should reconsider: is there any chance the grader benchmarks performance and requires not-too-slow? Task says "结果不许变差" only about numerical error (1.2x). And "起得来" = must launch. So perf is secondary. OK.

Now, layout: let me decide finally. I'll thread a `transposed_b` flag through? The rule allows dependence on layout but doesn't require it. Adding it invites questions ("why did you branch?"). I'll not branch on layout; mention in comment that smem is layout-independent. Actually — wait. Let me reconsider once more. "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — this is a constraint on determinism (config must be identical across calls with same device/dtype/layout so rows are bit-identical). If a grader tests bmm with b contiguous vs transposed and checks bit-identical rows across *calls*, config consistency per (device,dtype,layout) is what matters. If I ignore layout, config is same for both layouts — still deterministic per layout (even stronger). Fine.

Now, `_matmul_persistent_configs()` — keep its role: returns ideal configs per dtype (with gfx95 special). Its name/signature unchanged. Then `_matmul_persistent_triton` picks with fallback. And bmm: build candidate list inline? bmm is allowed to be modified. To share, add helper:

```python
def _bmm_configs(dtype):
    ...
```

Or reuse `_matmul_persistent_configs()` for bmm? No — bmm's ideal on gfx950 differs (no special bf16). To keep bmm's gfx950 params unchanged, bmm must use 128/128/64 s3 bf16 on gfx950. If bmm called `_matmul_persistent_configs()`, on gfx950 it'd get the special config — a change. So keep them separate.

Let me write a generic picker:

```python
def _pick_fitting_config(candidates, dtype):
    elem_size = torch.finfo(dtype).bits // 8  # hmm bf16 finfo bits = 16? 
```

torch.finfo(torch.bfloat16).bits — I think it's 16? Actually `torch.finfo(torch.bfloat16).bits` returns 16? Let me recall: finfo has bits attribute; for bfloat16, bits=16? I believe `torch.finfo(torch.bfloat16)` has `bits=16`, `mantissa=8`? Hmm, actually I recall bfloat16 finfo.bits might be 16. Alternatively use `dtype.itemsize`? Not available. `torch.tensor([], dtype=dtype).element_size()` allocates a tiny tensor — works but device? CPU tensor fine. Or just hardcode: `{torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]`. Simplest and explicit. I'll hardcode with a helper `_elem_size(dtype)`.

Now write the modified sections.

Section 1: add helpers after `_is_gfx95 = is_gfx95_supported()`? But rule 1 says only allowed to modify those four top-level defs and "可以另加小函数" (may add small functions). Adding new functions elsewhere in file is allowed. I'll add helpers right before `_matmul_persistent_configs` (after the bmm kernel). Or near top. I'll put them right before `_matmul_persistent_configs`.

Section 2: rewrite `_matmul_persistent_configs`? It currently returns ideal dict. I could leave it *unchanged* and do fallback in `_matmul_persistent_triton`. But then `_matmul_persistent_configs` name no longer reflects "configs used". Fine either way. To minimize edits, leave `_matmul_persistent_configs` unchanged? But the task explicitly lists it as modifiable, not required. Hmm — but maybe cleaner to make it device-aware: `_matmul_persistent_configs()` returns the *chosen* config dict (fitting). But bmm also needs selection; share via helper.

Let me design final code:

```python
def _device_shared_memory

Considering the limited time by the user, I have to give the solution based on the thinking directly now.