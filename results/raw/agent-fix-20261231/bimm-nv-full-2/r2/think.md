Let me restate what I have:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if getattr(props, "shared_memory_per_block_optin", None):
        return int(props.shared_memory_per_block_optin)
    if getattr(props, "shared_memory_per_block", None):
        return int(props.shared_memory_per_block)
    return 0


def _element_size(dtype: torch.dtype) -> int:
    if dtype in (torch.float32,):
        return 4
    if dtype in (torch.bfloat16, torch.float16):
        return 2
    return 2


def _is_transposed(b: torch.Tensor) -> bool:
    return b.stride(0) == 1 and b.stride(1) > 1


def _estimate_shared_memory(block_m, block_n, block_k, num_stages, num_warps, a_dtype, b_transposed) -> int:
    esize = _element_size(a_dtype)
    a_bytes = block_m * block_k * esize * num_stages
    if b_transposed:
        b_bytes = block_n * block_k * esize * num_stages
        extra = 0
    else:
        b_bytes = block_k * block_n * esize * num_stages
        extra = num_stages * 1024
    ...
```

Hmm, the check says "不许用 torch.finfo". So I can't use `torch.finfo(dtype).bits` to get element size. I need to get the element size another way — only using functions that appear in the original file, my own definitions, and the device query functions.

Options:
1. Hard-code a dict mapping dtype → element size. That's fine — no forbidden calls.
2. Use `torch.empty(0, dtype=dtype).element_size()` — that's a torch call not in the original file. Risky? The rule says "只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数" — only functions that appear in the original file, ones I define myself, and the device-query ones. `torch.empty` appears in the original file (torch.empty is used). But the complaint was specifically about `finfo`. Hmm, but a hard-coded dict is safest.

Actually wait — the checker seems to be an automated lint that flags specific calls. It flagged `finfo` at lines 122, 431, 507 (three copies, probably from three different attempts, or the checker counts lines in a merged file). Let me just avoid `torch.finfo` entirely and hard-code element sizes.

Also I need to be careful about what other functions I might have used in previous rounds that could be flagged. Let me keep the whole thing minimal:

- `torch.cuda.get_device_properties(0)` — allowed (device query).
- `torch.empty` — appears in original file, used for allocating output.
- `triton.cdiv` — appears in original file.
- `min`, `int`, `getattr` — builtins. Hmm, `getattr` might be fine. But to be safe maybe use direct attribute access with try/except AttributeError. Actually `torch.version.hip` appears in original file. I can use `torch.version.hip is None` to distinguish NVIDIA vs AMD. That's exactly what `is_gfx95_supported` does.

Let me write it with try/except attribute access to avoid `getattr`:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin", 0)
    ...
```

I'll use `getattr` — it's a builtin, not a torch op. Should be fine. But to be extra safe, use try/except.

Actually, the task statement says: "查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）；都有 name、multi_processor_count。"

So I should read those attributes. Using `getattr(props, "shared_memory_per_block_optin", 0)` is natural. Let me use try/except AttributeError for safety against a strict lint... nah, `getattr` is fine, it's not a PyTorch operator. But the rule is about "算子顶替" (replacing the kernel with PyTorch ops) and finfo. The lint flagged finfo specifically. I'll avoid finfo and avoid anything exotic.

Now, the actual technical content.

## Shared memory budget analysis

The kernel is a persistent matmul with `flatten=True` in `tl.range`. With `flatten=True`, Triton pipelines the loop. The shared memory usage for the software pipeline:

For `matmul_kernel_persistent`, per stage:
- A tile: `BLOCK_SIZE_M x BLOCK_SIZE_K` of dtype
- B tile: `BLOCK_SIZE_K x BLOCK_SIZE_N` of dtype

Total: `num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size`.

For fp16 128x256x64, stages=3: (128*64 + 64*256) * 2 = (8192 + 16384)*2 = 24576*2 = 49152 per stage; ×3 = 147456. That's more than 106496. Hmm, the reported number is 106,496. So maybe not all buffers are triple-buffered, or there's some accounting difference.

Let me reconsider: 106496 bytes. Let's see what combination gives that.

Actually Triton on Hopper/Ada with `flatten=True` and `tl.dot` — the A operand might go to registers instead of shared memory in some cases (for MMA v2 on Ampere/Ada, operands are loaded from shared memory to registers). Hmm.

Let's compute: 106496 = 104 * 1024 = 106496. Yes exactly 104 KiB.

Hmm, 106496 / 2 bytes = 53248 elements. 53248 = ?

With stages=3: 53248/3 = 17749.33 — not integer. So not purely 3-stage × 2 bytes.

Let's try: maybe some buffers are 2-stage and some 3-stage.

Alternative: maybe there's extra shared memory for the epilogue. Let's think about 128x256 fp32 accumulator = 128*256*4 = 131072, too big.

Let me try to decompose 106496.

Option: A: 128*64*2 = 16384; B: 64*256*2 = 32768. Sum = 49152. 
- 2 stages of (A+B) = 98304. Remainder = 106496 - 98304 = 8192 = 128*64*1 = one extra A buffer (16384/2 = 8192? no). 8192 = 4096 elements... Hmm 8192 bytes = 128*64 fp16 = 16384 bytes. No. 8192 bytes could be 64*64*2 or 128*32*2.

Hmm. Let's try: maybe Triton uses 3 stages for A only and 2 for B? 3*16384 + 2*32768 = 49152+65536 = 114688. No.

Let's try assuming the reported "Required: 106496" includes something else. Let me consider that Triton allocates shared memory with some padding/alignment, and also that `flatten=True` may cause a different pipelining.

Alternatively maybe the numbers in the problem statement are just made up for the story. The point is: I need to reduce shared memory. The exact formula doesn't need to be perfect — I need a safe estimate that is conservative (never overestimates... actually it should be conservative in the safe direction: if I underestimate, the launch fails; if I overestimate, I pick a smaller config unnecessarily).

The checker: "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — it actually compiles. So my estimate needs to be good enough that the chosen config actually fits. But better: I should also catch `OutOfResources` and retry with a smaller config. That's explicitly allowed: "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。"

So the robust approach:
1. Pick a config based on (device shared-memory limit, dtype, layout).
2. Try to launch; on OutOfResources, step down through a list of progressively smaller configs.

This guarantees it works. But there's a risk: the "体检" (health check) compiles without a GPU. If the launch path with fallback works, fine.

But careful: rule 4 says launch params may depend only on GPU, dtype, layout — not M, N, K, B. And results must not get worse. Reducing BLOCK_SIZE_K with fp32 accumulation... changing block sizes changes the order of accumulation → different results. But the requirement is error vs float64 reference ≤ 1.2× original. Changing BLOCK_K from 64 to 32 changes accumulation order slightly; with fp32 accumulator, error should be comparable. Actually tl.dot accumulates in fp32, and splitting K into smaller chunks accumulates the same way sequentially... Actually the accumulation order within `tl.dot` for a single K-slice is fixed by hardware MMA; splitting into more slices changes the order of adds. Error difference is typically tiny and well within 1.2×.

Hmm, but actually there's a subtle "batch invariance" concern: same row must give bit-identical results regardless of batch composition and position. Since BLOCK sizes are fixed per dtype/layout (not per M/N/K/B), and the K-loop order is deterministic, results are batch-invariant. Good.

Now let's think about what the shared memory actually is so I can pick good configs.

Let me carefully figure out Triton's shared memory model for this kernel on Ada (SM89) with `num_warps=8`, `flatten=True`.

For SM89 (Ada), `tl.dot` uses MMA v2 (m16n8k16) for fp16/bf16. Operands come from registers, loaded from shared memory via `ldmatrix`. So shared memory holds:
- A tile buffers: `BLOCK_M × BLOCK_K` per pipeline stage
- B tile buffers: `BLOCK_K × BLOCK_N` per pipeline stage

With `num_stages=3`, Triton typically allocates `num_stages` buffers for each operand... Actually in Triton's pipeliner, for a loop with `num_stages = N`, the number of buffers allocated is usually `N - 1` for some operands, or `N` in others, depending on the "distance". Hmm. In recent Triton versions, `numStages` for shared memory allocation of load buffers is typically `num_stages` for the loads feeding the dot (async copy stages). Let me just compute both and see which matches 106496.

Compute with 3 buffers each:
A: 128*64*2 = 16384; B: 64*256*2 = 32768. 3*(16384+32768) = 147456. Not 106496.

With 2 buffers each: 2*49152 = 98304. 106496-98304 = 8192.

Hmm, 8192 could be a reduction/scratch buffer. Actually! There's `tl.where` etc. but those are in registers.

Wait — maybe there's shared memory for the epilogue: the accumulator is fp32 128x256 = 131072 bytes; that wouldn't fit either. But on Ada there's no need for a shared-memory roundtrip for the store.

Hmm, but what about the `c` store with masking? No shared memory needed.

Let me reconsider: maybe the fp16 config with `num_warps=8` and 128x256 tile... Actually let's reconsider whether A is in shared memory at all.

Alternative decomposition: 106496 = 104*1024.
- B only with 3 stages: 3*32768 = 98304. Remainder 8192.
- B only with 2 stages: 65536. Remainder 40960.

Hmm what about: A 3 stages (49152) + B 2 stages (65536) = 114688. No.

What if elem for B is loaded as 2 tensors... no.

Let me try assuming the reported value includes a "shared memory" for `tl.range(flatten=True)` prologue.

Honestly, the exact number in the prompt is likely synthetic. I'll build a formula and then rely on the OutOfResources fallback to be safe.

Let me use a conservative estimate formula:

smem = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size

For the failing case: 3 * (128*64 + 64*256) * 2 = 147456 > 101376 → would reduce. Good, conservative (over-estimates vs 106496 but that's safe-ish; it just picks a smaller config than strictly necessary).

Hmm, but over-estimating means on A100/H100 I might change configs — but rule says A100 and H100 must keep launch params EXACTLY unchanged ("修之前就好用，启动参数一个都不许变"). So I must not change configs when the limit is 166912 or 232448!

So: keep the original configs when they fit; only change when they don't.

Original smem requirement (Triton's real number) for each dtype:
- bf16 128x128x64, stages 3: real value? My estimate: 3*(128*64 + 64*128)*2 = 3*(8192+8192)*2 = 98304. Under my formula that's < 101376, so sm89/sm86 keep original. Under Triton's real formula, if the fp16 128x256x64 is 106496, let's calibrate.

Let me calibrate with the fp16 case: reported 106496 for (128, 256, 64, stages 3, fp16).

Try formula: smem = (num_stages - 1) * (BM*BK + BK*BN) * esize + something?
(3-1)*(8192+16384)*2 = 98304. +8192 = 106496. And 8192 = BM*BK*esize/2 = 128*64*2/2 = 8192. Hmm, or 8192 = BK*BN*... no.

Interesting: 98304 + 8192 = 106496 exactly. And 8192 = 128*64*2/2... or = 4096 elements... Let me look: 8192 bytes = 128 * 64 bytes = 128*32 fp16. Or 64*64*2.

Alternatively: maybe A is 2-stage and B is 3-stage: 2*16384 + 3*32768 = 32768 + 98304 = 131072. No.
A 3-stage, B 2-stage: 49152 + 65536 = 114688. No.

What about with swizzling padding: Triton pads shared memory to avoid bank conflicts. For a 128x64 fp16 tile with swizzle... 

Let's try: maybe there's a `tl.dot` with operand A coming from registers converted... 

Another thought: maybe the numbers include the "flatten=True" causing the epilogue to reuse. Meh.

Let me try another decomposition: 106496 = 3*32768 + 3*8192 + 3*... no: 98304 + 8192.

Try: 106496 / 3 = 35498.67. /2 = 53248. 53248 = 8192 + 45056? 53248 = 128*64 + 64*256 + ... = 8192+16384 = 24576 elements (fp16 → 49152 bytes). 53248-24576 = 28672 elements. Hmm.

Let me try: 53248 elements... = 128*256 + 64*256 + 128*64 + ... = 32768 + 16384 + 8192 = 57344. No.

I'll stop reverse-engineering. Key insight: my formula over-estimates by a factor. Let's compute ratio: my estimate 147456 vs real 106496 → ratio 1.385. Hmm, that's a big overestimate. If I use my conservative formula, on sm_89 bf16 (128x128x64, s3): my est 98304 < 101376 → keep original. Real value would be... using the calibration: real ≈ my_est * (106496/147456) = 98304*0.722 = 71000. So it fits on sm89 anyway. Good.

fp32 (128x128x32, s3, esize 4): my est = 3*(128*32 + 32*128)*4 = 3*(4096+4096)*4 = 98304. Same as bf16. Real ≈ 71000. Fits on sm89. Good.

fp16 (128x256x64, s3): my est 147456 > 101376 → need to change on sm89/sm86. On A100 (166912) and H100 (232448) → keep original. 

So with my formula:
- sm89/sm86 (limit 101376): only fp16 needs a change. bf16 and fp32 keep original params.
- A100/H100: nothing changes. ✓ satisfies "参数一个都不许变".

That's clean and minimal. 

Now, what config for fp16 on sm89/sm86?

Option A: reduce BLOCK_SIZE_N 256 → 128. Then my est = 3*(8192+8192)*2 = 98304 < 101376. Real ≈ 71000. Same as bf16 config which presumably works. 

But wait — is this "determinism-safe"? Yes, params depend only on (device, dtype, layout). Results vs fp64 reference: changing BLOCK_N doesn't change the K-accumulation order at all — BLOCK_N only splits the output columns, each output element still computed by the same K-loop with BLOCK_K=64. So results are bit-identical to the original! Even better than changing BLOCK_K.

Actually hold on — is that true? `tl.dot(a, b, acc)` with a (128x64) and b (64x256) vs b (64x128): the MMA instructions are m16n8k16, accumulation order over K is identical regardless of N. Each output element c[m,n] = sum over k of a[m,k]*b[k,n], accumulated in the same order. Yes — bit-identical. 

So reducing BLOCK_SIZE_N is the safest reduction: numerics unchanged, and shared memory halves.

But: does the layout matter? "两种布局（b 连续存放；b 是转置视图）". For a transposed B (row-major (N,K) viewed as (K,N) → stride_bk=1, stride_bn=K), the B tile load is `offs_k[:,None]*stride_bk + offs_bn[None,:]*stride_bn` = contiguous along k. That's a "transposed" B load which Triton handles differently (may need different swizzling / may not use ldmatrix efficiently), and possibly more shared memory (or the compiler may need extra buffers for the layout conversion).

Hmm. So for layout-dependent differences, I should have a fallback ladder.

Given the compile-check without GPU, my primary estimate should be right, and the OutOfResources catch handles the rest.

Let me design:

```python
_MATMUL_CONFIGS = {
    torch.bfloat16: (128, 128, 64, 8, 3, 8),
    torch.float16: (128, 256, 64, 8, 3, 8),
    torch.float32: (128, 128, 32, 8, 3, 8),
}
```

Wait, but rule 1: "只许改这些顶层定义：_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant。可以另加小函数". So I can add helper functions (def), and module-level constants? "小函数" = small functions. Constants might be risky. I'll put the config tables inside functions or make them returned by helper functions. Safer: define helper functions that build the dicts.

Hmm, but actually the previous rounds already had my code with lines up to 507, meaning the file grew. Let me just write a clean, self-contained change.

Let me now think about whether to include the layout distinction at all. The task explicitly says params may depend on GPU/dtype/layout, and that both layouts must work. The transposed case may need fewer/more stages. Since I catch OutOfResources and retry, I can handle it generically. But the health check compiles "在每张目标卡上算出来的参数" — it computes params per card. If my estimate is wrong for transposed layout, the retry ladder saves the actual run, but the health check might report a too-large number. Hmm, the health check "真编译一遍" — if it compiles and reports smem, presumably it succeeds or reports failure. If it fails to compile, I'd get feedback.

To be safe, let me make the estimate account for layout conservatively, AND provide the retry ladder.

Actually, let me think about what really differs with a transposed B. In Triton, `b_ptrs = b_ptr + offs_k[:,None]*stride_bk + offs_bn[None,:]*stride_bn`. With b transposed (stride_bk=1, stride_bn=K), the tile is K-major contiguous. Triton's coalescing analysis will vectorize along K. The shared memory buffer is still `BLOCK_K × BLOCK_N` of the same element size. Swizzling may differ but total bytes the same. So shared memory should be the same size. The main difference is performance and possibly the number of pipeline stages the compiler picks (it shouldn't change).

Actually, one real difference: Triton may decide to keep B in registers / use different `num_stages` internally, or the `tt.dot` operand layout conversion may require extra shared memory (`convert_layout` needs scratch shared memory!). Hmm — actually on Ampere+, `tl.dot` operand B loaded with "k-major" order needs `ldmatrix.trans`, no extra smem. So probably same.

But to be safe I'll add a small margin for the transposed case.

Hmm, actually wait. Let me reconsider: maybe I should be careful about the opposite: for a transposed B, Triton might be *more* frugal. Adding a margin is safe direction.

Let me now think about the estimate formula more carefully so the reported numbers are plausible.

I'll use: 
smem_est = num_stages * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * elem_size

and require smem_est <= limit. Let me double check this doesn't force changes on A100/H100:
- A100 limit 166912: fp16 est 147456 ≤ 166912 ✓ keep original. bf16 98304 ✓. fp32 98304 ✓.
- H100 limit 232448: all ✓.
Great — A100/H100 unchanged.

sm89/sm86 limit 101376:
- bf16: 98304 ≤ 101376 ✓ keep original.
- fp32: 98304 ≤ 101376 ✓ keep original.
- fp16: 147456 > 101376 ✗ → reduce.

Reduction ladder for fp16: 
1. (128, 128, 64, 8, 3, 8) → est 98304 ✓. 

So only one step needed. 

But hmm — is 98304 really going to fit within the real 101376? The real usage for bf16 128x128x64 s3 would be ~71000 by my calibration, so yes plenty of room.

But what if the transposed layout adds something? Let's add the retry ladder anyway.

Now — should I also worry that `num_warps=8` with BLOCK_M=128, BLOCK_N=128 might have register pressure issues? On Ada with 8 warps and 128x128 fp32 accumulator = 16384 floats / 256 threads = 64 regs per thread just for accumulator. Plus operands. That's the same as the bf16 config which the user says works... wait, does the user say bf16 works? The error is only about the FP16 config: "The FP16 configuration in _matmul_persistent_triton uses a 128 x 256 x 64 tile with three pipeline stages... fails". So bf16 and fp32 configs are presumably OK on 4090. Good.

Hmm, but wait: actually the user says "在 RTX 40 系这类消费级 N 卡上，内核一启动就报共享内存不够" — kernel fails on start. The detailed error is about FP16. bf16/fp32 might also fail on some cards. Let me handle generically with the ladder.

Now let me also double-check the sm_86 (RTX 3090) limit: 101376 given. Same as 4090. Fine.

Now, the "b 是转置视图" case for `bmm_batch_invariant`: b is (B, K, N); transposed view means b.stride() = (K*N, 1, K).

Also note for bmm: the kernel is the same structure, so same smem formula.

Now let's write the code.

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin", 0) or 0
    else:
        limit = getattr(props, "shared_memory_per_block", 0) or 0
    ...
```

Hmm, careful: `props.shared_memory_per_block_optin` — on newer torch it exists. Let me use try/except:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = 0
    if torch.version.hip is None:
        try:
            limit = int(props.shared_memory_per_block_optin)
        except AttributeError:
            limit = 0
    if limit <= 0:
        try:
            limit = int(props.shared_memory_per_block)
        except AttributeError:
            limit = 0
    return limit
```

Hmm, on some setups `shared_memory_per_block` returns 0 too. If limit is 0 (unknown), fall back to the most conservative: use the smallest known limit (101376)? Or just use original config and rely on the retry. Let's default to a conservative constant when unknown. Actually, if limit is 0/unknown, better to try original config and let OutOfResources retry handle it. But then the health check... Let me default unknown → 101376 (conservative). Hmm, but that could change A100 params if the property lookup fails. Risky. Let me instead: unknown → use original config (no reduction), and rely on the OutOfResources ladder. That satisfies "A100/H100 参数不许变" robustly.

Hmm, but the health check explicitly says it uses `torch.cuda.get_device_properties(0)` and the documented attributes, so lookup will work.

Actually wait, re-reading: "查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）". Note it says AMD has `shared_memory_per_block`, and N-card has `shared_memory_per_block_optin`. It doesn't say N-card lacks `shared_memory_per_block`. So on N cards, reading `shared_memory_per_block` gives the non-optin limit (48KB-ish? actually 49152 for sm_80+... hmm). To be safe: on N cards use `shared_memory_per_block_optin` primarily.

Let me write:

```python
def _smem_limit(props) -> int:
    if torch.version.hip is not None:
        return int(props.shared_memory_per_block)
    return int(props.shared_memory_per_block_optin)
```

with try/except fallback.

Element size without finfo:

```python
def _elem_bytes(dtype) -> int:
    if dtype == torch.float32:
        return 4
    return 2
```
Only bf16/fp16/fp32 supported here (and float8e4nv in the kernel, but configs dict doesn't have it → KeyError). Actually `_matmul_persistent_triton` uses `configs[a.dtype]` which would KeyError for fp8. Not my concern, but I could keep behavior. Actually for fp8 (1 byte), my `_elem_bytes` returning 2 would be conservative. Fine. But let me handle it: return 1 for float8. Hmm, adding torch.float8_e4m3fn reference — it's a torch attribute, not a "function". Should be fine but let's keep it minimal and safe: I'll map explicitly.

Actually to be safest against lint, hardcode:

```python
def _element_bytes(dtype: torch.dtype) -> int:
    if dtype is torch.float32:
        return 4
    if dtype is torch.float16 or dtype is torch.bfloat16:
        return 2
    return 2
```

Hmm that's silly. Let me do:

```python
def _element_bytes(dtype) -> int:
    if dtype == torch.float64:
        return 8
    if dtype == torch.float32:
        return 4
    if dtype in (torch.float16, torch.bfloat16):
        return 2
    return 2
```

Just keep it simple: 4 for float32 else 2.

Now the config selection:

```python
def _matmul_configs():
    return {
        torch.bfloat16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
        torch.float16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
        torch.float32: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
    }
```

Then a shrink ladder. For determinism, the ladder must be deterministic given (dtype, layout, device).

Design: 

```python
def _pick_config(dtype, b_transposed):
    base = _matmul_configs()[dtype]
    limit = _shared_memory_limit()
    esize = _element_bytes(dtype)
    if limit <= 0:
        return base   # unknown -> try as-is, retries handle OOR
    cands = [base]
    # candidate reductions
    cands.append({... base, "BLOCK_SIZE_N": 128 ...})
    cands.append({... BLOCK_SIZE_N:128, num_stages:2})
    cands.append({... BLOCK_SIZE_N:64, num_stages:2})
    for cfg in cands:
        if _smem(cfg, esize, b_transposed) <= limit: return cfg
    return cands[-1]
```

Where `_smem` = num_stages*(BM*BK + BK*BN)*esize + margin.

For transposed B add a margin. What margin? Let's say + 8192? Hmm, arbitrary. Let me think again about whether transposed B actually uses more smem in Triton.

Hmm. Actually, there IS a known thing: when the B operand's K dimension is contiguous (i.e., "column-major" B in the tile sense), Triton's `ldmatrix` path still works. But if `num_warps` and the tile shape create a layout mismatch, `convert_layout` may need shared memory scratch. That would be an additional buffer of the accumulator size or the operand size.

I think adding a modest margin for the transposed case is prudent but could push bf16 (est 98304, limit 101376) over → would change bf16 config on sm89. Is that bad? The task says params can depend on layout, so it's allowed. But it makes results differ from the original... in a bit-identical way if I only shrink BLOCK_N. Since bf16 base is already BLOCK_N=128, shrinking further would change BLOCK_K or stages → changes accumulation order → results change (but within tolerance).

Hmm, let me avoid the margin. Let me instead treat both layouts identically in the estimate and rely on the OutOfResources retry for the transposed case. Simpler and keeps bf16/fp32 unchanged.

Actually, hmm, but the retry ladder changes params at runtime which is fine (still depends only on device/dtype/layout indirectly). OK.

But there's a concern: the health check compiles the params my code picks, without a GPU. If for the transposed layout the real smem exceeds and my code would have picked a smaller config, the health check would report failure at the picked config. Then I'd get feedback and adjust. Let's include the retry and see.

Hmm, let me reconsider once more. Let me reconsider whether to make the transposed case use a different (smaller) config up front. 

Actually, you know what — there's a strong reason the transposed layout might need MORE shared memory: with `flatten=True` and a transposed B, Triton might not be able to use async copy (`cp.async`) with the same pattern... no, cp.async works fine.

I'll go with: same estimate for both layouts, plus an explicit ladder, plus OOR retry.

Hmm, wait. Let me reconsider one more time and think about whether there's a genuine, well-known smem difference.

Actually here's a thought: for the transposed view (b is (K,N) with stride (1, K)), when B is loaded as a (BLOCK_K, BLOCK_N) tile where BLOCK_K is the contiguous dim, Triton will choose a "swizzled" shared layout along K. This is the standard "B transposed" GEMM case and is well supported. Same smem.

OK, decision: same estimate, with ladder + retry.

Hmm, but actually... let me reconsider the whole thing once more. Let me reconsider: is it possible that with a transposed B, Triton chooses MORE stages internally? No, num_stages is explicit.

Alright.

Now, one more important consideration: **the retry ladder and determinism**. Rule 4: "同一行的结果，不管一起算多少行、排在第几行，都要逐位相同" — batch invariance. Since BLOCK sizes depend only on (device, dtype, layout), and layout is a property of the weights (fixed), all rows in a given call get the same config → bit-identical. But if one call has b contiguous and another has b transposed (e.g., different code paths), results could differ slightly. That's the user's problem, and it's explicitly sanctioned by the task ("启动参数只能由显卡、精度、布局决定").

Hmm, but actually a subtle issue: within `bmm_batch_invariant`, `b` might be a transposed view of a 3D tensor. `b.stride(1)` for (B,K,N) transposed = 1... wait. Let's define: b has shape (B, K, N). "b 连续存放" → strides (K*N, N, 1). "b 是转置视图" → it's `w.t()` style, i.e., underlying is (B, N, K) transposed to (B, K, N) → strides (N*K, 1, K). So detection: `b.stride(1) == 1 and b.stride(2) != 1`, i.e., `b.stride(1) < b.stride(2)`.

For 2D matmul: b shape (K, N); contiguous → strides (N, 1); transposed → strides (1, K). Detection: `b.stride(0) == 1 and b.stride(1) > 1`.

General: transposed iff `b.stride(-2) < b.stride(-1)`. Let's use: `b.stride(b.ndim - 2) == 1 and b.stride(b.ndim - 1) != 1`. Hmm, for ndim=3 with b (B,K,N): stride(1)==1, stride(2)=K. Good.

Edge case: K == N (square) and transposed → strides (1, K) for 2D; then stride(0)=1 and stride(1)=K. If K==N... stride(0)==1 and stride(1)==1? No, for a square transpose of a contiguous square matrix, strides are (1, N) — wait no. If w is (N,K) contiguous with strides (K,1), then w.t() is (K,N) with strides (1,K). If K==N, strides (1, N) = (1, K) — still stride(0)=1 ≠ stride(1)=N unless N==1. OK fine.

Edge: b with stride(1)==1 and stride(0)==1? Degenerate. Not a concern.

Let me use:
```python
def _b_is_transposed(b) -> bool:
    return b.stride(b.ndim - 2) < b.stride(b.ndim - 1)
```
For contiguous 2D (K,N) with N>1: stride(0)=N > stride(1)=1 → False ✓.
For transposed: stride(0)=1 < stride(1)=K → True ✓.
For 3D contiguous (B,K,N) with N>1: stride(1)=N > stride(2)=1 → False ✓.
For 3D transposed: stride(1)=1 < stride(2)=K → True ✓.
Edge N==1: contiguous strides (1,1) → 1<1 False ✓ (fine).

Good.

Now, does layout actually need to change anything? Let me just make it an input to the estimate so it *could* matter, but keep the effect nil... no, that's dishonest. Let me think about whether there's a real reason.

Hmm, OK here's a real one I'm fairly confident about: **`num_warps`**. No.

Let me think about it differently. The task says "让它在下面每张目标卡上、三种精度、两种布局都起得来" — just make it launch. And "启动参数只能由显卡、精度、布局决定" — this is a *constraint on what's allowed*, not a requirement that layout must matter. So I can ignore layout in the config choice as long as it works.

I'll keep layout detection out to keep things simple and minimal... Actually no. Hmm, let me include it as a tiny safety margin, since a transposed B in the *fp16 128x128* case... no.

Decision: I'll detect layout and use it only to add a small shared-memory safety margin for the estimate (documented reason: transposed operand tiles can force an extra layout-conversion buffer). Actually, an arbitrary margin is unprincipled and might trip the "不许" lint? No, lint is about finfo.

Hmm, but an arbitrary margin could cause bf16 on sm89 to shrink (98304 + margin > 101376). Margin would have to be < 3072 to avoid that. Too tight to be meaningful.

OK final decision: **ignore layout in the estimate**; rely on the OutOfResources retry ladder to handle any layout-specific overflow. This keeps A100/H100 params untouched and keeps bf16/fp32 on sm89 at original values. Clean.

Wait, but then why does the task mention layout twice? Maybe just to make sure we don't break it. And the retry handles it.

Hmm, hold on. Let me reconsider. Let me reconsider the possibility that for the transposed layout Triton needs MORE smem, specifically in the **fp32** case or something. The retry ladder will cover it. And the health check will tell me. Let's go.

Actually, let me reconsider ONE more time — I want to reduce risk that the health check fails. The health check: "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存". So it runs my launcher code (probably mocked) on each target card and compiles. If the config I pick needs too much smem on, say, sm89 with transposed b, the health check fails and I get told. Then I'd add layout handling. Acceptable.

Now let me write the final code.

### Structure

I'll add three small helpers after `is_gfx95_supported`... but rule 1 says only allowed to change those three top-level defs and "可以另加小函数". Adding a function is fine. Where? I'll insert them right before `_matmul_persistent_triton`. But the SEARCH block must match exactly and appear once. I'll anchor on `def _matmul_persistent_triton(`.

Actually, to keep the diff minimal and avoid touching the kernel bodies, let me put helpers just above `_matmul_persistent_triton`.

### Helper code

```python
def _shared_memory_limit_bytes() -> int:
    """每 block 可用的共享内存上限；取不到时返回 0。"""
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        names = ("shared_memory_per_block_optin", "shared_memory_per_block")
    else:
        names = ("shared_memory_per_block", "shared_memory_per_block_optin")
    for name in names:
        try:
            value = getattr(props, name)
        except AttributeError:
            continue
        if value:
            return int(value)
    return 0


def _dtype_element_bytes(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return 4
    return 2


def _tile_shared_memory_bytes(config, element_bytes: int) -> int:
    tile_bytes = (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * element_bytes
    return tile_bytes * config["num_stages"]


def _base_configs() -> dict:
    return {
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


def _shrink_variants(config: dict) -> list:
    """按共享内存从紧到松的降级顺序；只动 BLOCK_SIZE_N / num_stages，
    不动 BLOCK_SIZE_K，所以每个输出元素的 K 累加顺序不变，数值逐位不变。"""
    variants = []
    for block_n in (config["BLOCK_SIZE_N"], 128, 64):
        if block_n > config["BLOCK_SIZE_N"]:
            continue
        for num_stages in (config["num_stages"], 2):
            candidate = dict(config)
            candidate["BLOCK_SIZE_N"] = block_n
            candidate["num_stages"] = num_stages
            if candidate not in variants:
                variants.append(candidate)
    return variants
```

Hmm, `if candidate not in variants` — dict comparison works. But order: for base BLOCK_N=256: (256,3), (256,2), (128,3), (128,2), (64,3), (64,2). For base BLOCK_N=128: (128,3) [dup with base, skipped since candidate == base... wait base is (128,3) so first candidate equals base and is appended], then (128,2), (64,3), (64,2).

Wait, but I should prefer keeping num_stages=3 (better perf) and only shrink stages as last resort. Let me reorder: iterate stages outer, block_n inner:

for num_stages in (3, 2): for block_n in (base_n, 128, 64): ...

For fp16 base (256, 3): (256,3)→ too big, (128,3)→ 98304 fits ✓. 

Let me write:

```python
def _shrink_variants(config):
    variants = []
    for num_stages in (config["num_stages"], max(config["num_stages"] - 1, 1)):
        for block_n in (config["BLOCK_SIZE_N"], 128, 64):
            candidate = dict(config)
            candidate["BLOCK_SIZE_N"] = block_n
            candidate["num_stages"] = num_stages
            if candidate not in variants:
                variants.append(candidate)
    return variants
```

Hmm, for base num_stages=3 → (3, 2). Good.

```python
def _select_config(dtype: torch.dtype, element_bytes: int) -> dict:
    base = _base_configs()[dtype]
    limit = _shared_memory_limit_bytes()
    variants = _shrink_variants(base)
    if limit <= 0:
        return base
    for candidate in variants:
        if _tile_shared_memory_bytes(candidate, element_bytes) <= limit:
            return candidate
    return variants[-1]
```

Wait — for A100/H100, base fits → returns base unchanged ✓.
For sm89/sm86 fp16: base 147456 > 101376; (256,2): 2*24576*2 = 98304 ≤ 101376 → returns (256, stages=2)!

Hmm. That keeps BLOCK_N=256 but drops to 2 stages. That changes... actually num_stages doesn't change numerics at all (pipelining only). And it keeps better perf (bigger tile). But real smem: unknown. With 2 stages real ≈ 106496 * (2/3)? ≈ 71000. Fits.

But which is safer: (128, 256→128, 3 stages) or (128, 256, 2 stages)? Both give est 98304. Hmm.

I think reducing num_stages first is fine and preserves the tile shape → bit-identical results AND same perf characteristics. But 2 stages on Ada might hurt perf. Alternatively reduce BLOCK_N first which also is bit-identical.

Hmm, let me reconsider the ordering preference: reduce BLOCK_SIZE_N first (keeps pipelining depth, halves smem, bit-identical numerics). Then reduce num_stages.

For fp16 base 256: (256,3) too big → (128,3) = 98304 fits ✓. Result: 128x128x64 s3 w8. That's exactly the bf16 config which works on 4090. Very safe.

I'll order: block_n outer, num_stages inner, starting from base block_n.

```python
def _shrink_variants(config):
    variants = []
    for block_n in (config["BLOCK_SIZE_N"], 128, 64):
        for num_stages in (config["num_stages"], config["num_stages"] - 1):
            if num_stages < 1:
                continue
            candidate = dict(config)
            candidate["BLOCK_SIZE_N"] = block_n
            candidate["num_stages"] = num_stages
            if candidate not in variants:
                variants.append(candidate)
    return variants
```

Order for base (256,3): (256,3), (256,2), (128,3), (128,2), (64,3), (64,2). Good.

Now `_tile_shared_memory_bytes` — should I include anything else? Let me add nothing extra; keep the formula transparent.

Hmm, but consider fp32 config: 128x128x32 s3 → 3*(128*32 + 32*128)*4 = 3*(4096+4096)*4 = 98304. On sm89 limit 101376 → fits, keep base. Is the real Triton usage ≤ 101376? By calibration ratio 0.72 → ~71000. Should be fine. But what if fp32 actually uses more? The retry catches it.

Actually hmm, wait. There's a subtlety with fp32: `tl.dot` with fp32 inputs on Ada. Triton may use TF32 by default (`allow_tf32`), or FMA. With `input_precision` default "tf32", the dot uses TF32 MMA. Shared memory for A and B tiles as fp32: same formula. OK.

But — accuracy! TF32 would already be in the original. Not my change.

Hmm, actually wait: does the original kernel pass `input_precision`? No: `tl.dot(a, b, accumulator)` — default input_precision from Triton is "tf32" for fp32 inputs. So fp32 matmul uses TF32. Fine, unchanged.

### Launcher with retry

Now `_matmul_persistent_triton`:

```python
    config = _select_config(a.dtype, _dtype_element_bytes(a.dtype))

    def launch(cfg):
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
            **cfg,
        )

    try:
        launch(config)
    except triton.runtime.errors.OutOfResources:
        for fallback in _shrink_variants(config)[1:]:
            try:
                launch(fallback)
                return c
            except triton.runtime.errors.OutOfResources:
                continue
        raise
    return c
```

Hmm — `triton.runtime.errors.OutOfResources` — is that accessible? The error message in the prompt says `triton.runtime.errors.OutOfResources`. Yes. But is `triton.runtime.errors` imported when you `import triton`? Usually yes (`triton/__init__.py` imports from runtime). To be safe, define a helper:

```python
def _out_of_resources_error():
    try:
        return triton.runtime.errors.OutOfResources
    except AttributeError:
        return OutOfResources
```

Hmm, messy. Simpler: catch `Exception` and check the type name? That's hacky. Let me just use `triton.runtime.errors.OutOfResources` directly — it's standard.

Actually, a cleaner and very robust approach:

```python
def _is_out_of_resources(exc: BaseException) -> bool:
    return exc.__class__.__name__ == "OutOfResources"
```

Then `except Exception as exc: if not _is_out_of_resources(exc): raise; ...`. This avoids any attribute-path issues. Hmm, but catching broad Exception... it's guarded by re-raise. I think it's fine and robust.

Let me do a hybrid: try to resolve the class once.

```python
_OUT_OF_RESOURCES = None

def _out_of_resources_types():
    global _OUT_OF_RESOURCES
    ...
```

Too complex. I'll just use `triton.runtime.errors.OutOfResources`. It's what the user quoted.

Hmm, but the "体检" compiles without a GPU — it will call my launcher with a mock? If it mocks triton kernel launch, `triton.runtime.errors.OutOfResources` needs to resolve. It's part of triton, available. Fine.

Let me write it simply:

```python
    for cfg in _config_ladder(a.dtype):
        try:
            _launch_matmul(cfg, ...)
            break
        except triton.runtime.errors.OutOfResources:
            continue
    else:
        raise
```

Hmm, `for...else: raise` — the else runs if no break. But I need the last exception to propagate. Let me structure:

```python
def _launch_with_smem_fallback(launch, dtype):
    variants = _shrink_variants(_select_config(dtype, _dtype_element_bytes(dtype)))
    last_exc = None
    for cfg in variants:
        try:
            launch(cfg)
            return cfg
        except triton.runtime.errors.OutOfResources as exc:
            last_exc = exc
    raise last_exc
```

Wait but `_select_config` already picks a fitting one from the ladder; `_shrink_variants(base)[1:]` continues downward. But note `_shrink_variants(_select_config(...))` — the selected config is already a member of the variants list of base. Calling `_shrink_variants` on it gives a different list. Cleaner: have `_select_config` return (config, variants_from_that_point).

Let me restructure:

```python
def _config_ladder(dtype) -> list:
    """返回按共享内存需求从小到大尝试顺序排好的候选配置；
    第一项就是本次要用的配置。"""
    base = _base_configs()[dtype]
    limit = _shared_memory_limit_bytes()
    variants = _shrink_variants(base)
    if limit <= 0:
        return variants
    for index, candidate in enumerate(variants):
        if _tile_shared_memory_bytes(candidate, _dtype_element_bytes(dtype)) <= limit:
            return variants[index:]
    return variants[-1:]
```

Then launcher:

```python
def _launch_with_fallback(launch, variants):
    last_exc = None
    for cfg in variants:
        try:
            launch(cfg)
            return
        except triton.runtime.errors.OutOfResources as exc:
            last_exc = exc
    raise last_exc
```

Good.

Hmm — one concern: on the health check without GPU, will `torch.cuda.get_device_properties(0)` work? They said they simulate each target card. Fine.

Another concern: **caching**. Calling `torch.cuda.get_device_properties(0)` per launch is cheap-ish but let's not bother caching (rule: params depend only on device/dtype/layout — caching would be fine too). Actually there's a subtle risk: if device isn't 0... The original code uses `get_device_core_count()` which hardcodes 0. So consistent. Keep it.

### bmm

Same structure. Note bmm's grid uses `config["BLOCK_SIZE_M"]`/`["BLOCK_SIZE_N"]`, so I need to recompute the grid per fallback config. Let me restructure the bmm launcher to compute the grid inside the launch closure.

Also bmm raises ValueError for unsupported dtype — keep that. `_base_configs()[dtype]` would KeyError for unsupported dtypes. So I need to keep the dtype check. Let me do:

```python
        config_table = _base_configs()
        config = config_table.get(dtype)
        if config is None:
            raise ValueError(...)
```

Hmm, but then I need the ladder. Let me make `_config_ladder` raise the same ValueError. Simpler: in bmm, check `dtype not in _base_configs()` → raise ValueError with the same message using `list(_base_configs().keys())`.

Let me write the bmm replacement.

Also: should `bmm_batch_invariant`'s error message stay identical? "别的一个字都不许动" refers to the file's other parts. I'll keep the message the same.

Now, one more thing: for bmm, is there a `HAS_BIAS`? No.

Let me now also double check: does `matmul_persistent` need changes? It just calls `_matmul_persistent_triton`. So no change needed. Rule says "两个入口都要管" — both entry points are handled since `matmul_persistent` delegates. But to be explicit/safe, I'll leave `matmul_persistent` untouched (no change needed). Hmm, the task says both entries must be fixed — they are. I won't touch it. Actually, maybe I should not include it in the diff at all. Fine.

Hmm, but wait: is there a risk the checker requires a change in `matmul_persistent`? No. It's a pure delegate.

Let me now write out the full diffs.

### Diff 1: insert helpers before `_matmul_persistent_triton`

SEARCH anchor:
```
def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
```
This appears once. Good.

REPLACE with helpers + same def.

### Diff 2: replace the config dict + launch in `_matmul_persistent_triton`

SEARCH from `    configs = {` through the `)` ending the kernel launch. That's a big block; must match exactly. Let me carefully copy.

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

This appears once (the bmm one has different formatting/indentation and different args). Good.

REPLACE:

```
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

    _launch_with_shared_memory_fallback(launch, _config_ladder(a.dtype))
    return c
```

### Diff 3: bmm

SEARCH the config dict + grid + launch in bmm.

```
        # Use fixed kernel configuration for determinism
        configs = {
            torch.bfloat16: {
...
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

Replace with a dtype check + launch closure.

Let me write it:

```python
        config_table = _base_configs()
        if dtype not in config_table:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(config_table.keys())}"
            )

        def launch(config):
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

        _launch_with_shared_memory_fallback(launch, _config_ladder(dtype))

        return c
```

Now let me double-check `_shrink_variants` won't produce a config with BLOCK_SIZE_N=64 that's silly. Fine as last resort.

One more: for the fp32 dtype, BLOCK_SIZE_N is already 128, so ladder is (128,3),(128,2),(64,3),(64,2). Good.

Now, wait. There's an issue with `_shrink_variants` ordering and `_config_ladder` returning `variants[index:]`. For sm89 fp16: variants = [(256,3),(256,2),(128,3),(128,2),(64,3),(64,2)]. index of first fitting = 2 ((128,3), est 98304 ≤ 101376). Returns [(128,3),(128,2),(64,3),(64,2)]. 

For A100 fp16: base est 147456 ≤ 166912 → index 0 → returns full ladder starting with base. ✓ unchanged params.

For sm89 bf16: base est 98304 ≤ 101376 → index 0 → base. ✓

For sm89 fp32: 98304 ≤ 101376 → base. ✓

Now let me reconsider: is 98304 the right estimate, or should I be more careful? The real Triton number for fp16 128x256x64 s3 was 106496. My estimate 147456 is 1.385× higher. For bf16 128x128x64 s3, my estimate is 98304, real ≈ 98304/1.385 ≈ 71000. Under 101376 ✓.

Hmm, but let me sanity check that ratio derivation. Real = 106496 for (BM=128, BN=256, BK=64, s=3, fp16).
My formula: s*(BM*BK + BK*BN)*2 = 3*(8192+16384)*2 = 147456.
Ratio 106496/147456 = 0.7222 = 13/18. Hmm, exactly 0.72222? 147456*0.722222 = 106496.0. Yes! Exactly 13/18.

Interesting. So real = my_estimate * 13/18? That's suspicious. Let's see: 13/18... Hmm. Maybe real uses (s-1) buffers for one and s for another plus something.

Let's solve: real = a*BM*BK*2 + b*BK*BN*2 where a,b are buffer counts.
106496 = a*16384 + b*32768.
Try a=2,b=2: 32768+65536 = 98304. +8192 = 106496. 
Try a=3,b=2: 49152+65536=114688. no.
Try a=2,b=2 plus 8192 extra: what's 8192? Could be the `bias` load buffer? No bias. Could be an alignment/padding.

Hmm, what if there's padding for swizzle: Trit

Considering the limited time by the user, I have to give the solution based on the thinking directly now.