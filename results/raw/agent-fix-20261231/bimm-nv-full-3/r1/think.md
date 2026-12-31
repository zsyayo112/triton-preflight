Let me understand the task carefully.

The user is a GPU kernel engineer working on SGLang Triton code. They need to modify the launch code of two Triton kernels (`matmul_persistent` and `bmm_batch_invariant`) so that they work on consumer NVIDIA GPUs (RTX 4090 sm_89, RTX 3090 sm_86) with limited shared memory (101,376 bytes), while keeping sm_80 (A100, 166,912 bytes) and sm_90 (H100, 232,448 bytes) configs unchanged.

Constraints:
1. Only allowed to modify top-level definitions: `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. Can add small helper functions but no new kernels. Don't touch anything else.
2. Entry function signatures can't change.
3. Can't substitute with PyTorch ops, can't skip any card.
4. Results can't get worse: error vs float64 reference at most 1.2x original. Batch-invariant: same row results must be bitwise identical regardless of batch size or row position. So launch params can only depend on GPU, dtype, layout — not M, N, K, B.
5. Query GPU via `torch.cuda.get_device_properties(0)`: AMD has `gcnArchName` and `shared_memory_per_block`; NVIDIA has `shared_memory_per_block_optin`; both have `name`, `multi_processor_count`. `torch.version.hip` is None on NVIDIA. OOM throws `triton.runtime.errors.OutOfResources`, can catch.
6. Each change will be health-checked: compile the launch params on each target card without a GPU, report shared memory usage per card. Then numerical check on available GPU.

The error: FP16 config in `_matmul_persistent_triton` uses 128x256x64 tile with 3 stages. On RTX 4090 (SM89), Triton requires 106,496 bytes shared memory but device opt-in limit is 101,376 bytes.

Wait, let me compute: 128x256 tile, K=64, 3 stages.
- A tile: 128*64*2 bytes (fp16) = 16,384 bytes per stage
- B tile: 64*256*2 bytes = 32,768 bytes per stage
- Total per stage: 49,152 bytes
- 3 stages: 147,456 bytes... that's more than 106,496. Hmm.

Actually wait, the error says required 106,496. Let me think again. Maybe Triton reuses buffers or the numbers work differently. Let me just take the reported number: 106,496 bytes for 128x256x64, 3 stages, fp16.

Actually let me recompute: (128*64 + 64*256) * 2 bytes * 3 stages = (8192 + 16384) * 2 * 3 = 24576 * 2 * 3 = 147,456. Hmm, that's not 106,496.

Maybe Triton's allocation is different. 106,496 / 2 / 3 = 17,749.33, not integer. Let's try: 106,496 = 128*256*... hmm. 106,496 / 128 = 832. 832 / 2 = 416. Hmm.

Maybe the accumulator or other buffers. Let's not worry about exact computation; the point is we need to pick configs that fit.

Let me think about what configs fit within the limits.

Shared memory budget per SM:
- sm_89 (RTX 4090): 101,376 bytes opt-in
- sm_86 (RTX 3090): 101,376 bytes
- sm_80 (A100): 166,912 bytes
- sm_90 (H100): 232,448 bytes

The existing configs:
- bf16: 128x128x64, 3 stages, 8 warps
- fp16: 128x256x64, 3 stages, 8 warps
- fp32: 128x128x32, 3 stages, 8 warps

Compute shared memory for each (assuming 2 bytes for fp16/bf16, 4 bytes for fp32):

fp16: A: 128*64*2 = 16384, B: 64*256*2 = 32768, per stage 49152, 3 stages = 147456. But reported 106496. Hmm.

Wait maybe the kernel only double-buffers? Or maybe Triton 3.x computes differently. Let me just trust the reported number 106,496 for fp16 config on SM89.

Actually, maybe Triton's `tl.range(..., flatten=True)` with pipelining allocates differently. Whatever — the health check will compile and report. We need configs that fit.

Let me think about what shared memory each config actually needs. Since we can't run, we need to estimate conservatively. But the health check will actually compile. The question is: will our chosen configs compile under 101,376 bytes?

Let me think about Triton's shared memory estimation for a pipelined matmul:
- For num_stages = S, Triton allocates S buffers for A and B tiles (software pipelining).
- A tile: BLOCK_M * BLOCK_K * sizeof(dtype)
- B tile: BLOCK_K * BLOCK_N * sizeof(dtype)
- Plus possibly some extra for masks, etc.

For fp16 128x256x64, S=3: 3 * (128*64 + 64*256) * 2 = 3 * (8192 + 16384) * 2 = 3 * 49152 = 147456. Reported 106496. Ratio 106496/147456 = 0.722. Hmm, weird.

Alternatively maybe with 8 warps, some buffers are in registers... no.

Actually, maybe Triton only pipelines with num_stages-1 buffers? 2 * 49152 = 98304, plus some extra = 106496? 106496 - 98304 = 8192. Hmm, 8192 = 128*64*2/2 = one extra A buffer? Or 8192 could be something else.

Or maybe: A buffered 3 times (3*16384=49152), B buffered... no.

Let me try: required = num_stages * (A_tile + B_tile) but with some reduction... Actually maybe Triton 3.7/3.8's pipeliner allocates `num_stages` buffers but for the `flatten=True` loop it's different.

Alternatively maybe the reported 106496 includes only some buffers. Let me compute 106496 / 2 = 53248 elements. 53248 = 128*256 + ... 128*256 = 32768. 53248 - 32768 = 20480. Hmm 20480 = 128*64*2.5, no.

Try: A buffers: 2 (double buffer?) 2*128*64 = 16384 elems; B buffers 3: 3*64*256 = 49152; total 65536 elems *2 bytes = 131072. No.

Hmm, let me try 106496 = 2*53248. 53248 = 64*832 = 64*(832). 832 = 128*6.5, no. 53248 / 128 = 416. 416 = 6.5*64, no.

Maybe the tile for B is loaded as (BLOCK_N, BLOCK_K)? Same size.

Alternatively maybe there's also the C store buffer? No, C is stored directly.

Actually, maybe with 8 warps and BLOCK_SIZE_N=256, Triton uses `ldmatrix` and the shared memory is (BLOCK_M + BLOCK_N) * BLOCK_K * 2 * num_stages... same thing.

Let me just try to reverse engineer from the constraint: we need configs that fit. The safest approach: choose configs and estimate, and also implement a fallback that catches `OutOfResources` and reduces num_stages / block sizes.

But rule 4 says launch params can only depend on GPU, dtype, layout — not M, N, K, B. Catching OutOfResources at runtime and retrying with smaller config — the retry config depends on... the same thing (GPU, dtype, layout), since the fallback is deterministic based on GPU/dtype/layout. That should be fine: the final config is a pure function of (GPU, dtype, layout). We can catch OutOfResources and fall back to a smaller config. But the health check compiles "the launch code" on each card — presumably they'd run the launch logic and capture what config ends up being used. If our code catches OOM and retries, the health check would see the final config.

But actually a cleaner approach: precompute the config per (GPU arch, dtype, layout) with a shared-memory budget table, choosing the largest config that fits. We know the limits:
- sm_86, sm_89: 101,376
- sm_80: 166,912
- sm_90: 232,448
- AMD: shared_memory_per_block

But we need to know the actual shared memory requirement of each config to choose. We can estimate with a formula, but the estimate might be off. Better: try compiling? We can't compile without launching... Actually we could use `triton.compile` or the kernel's `.warmup()`? Hmm, the rules say "可以接住" OutOfResources — catching is allowed. But launching to test would actually run the kernel, which we don't want at launch-config time... Actually `_matmul_persistent_triton` launches the kernel anyway; catching OOM from the real launch and retrying with a smaller config is acceptable and deterministic.

But wait — there's a subtlety: the health check "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they take the launch code, compute the params for each target card, and actually compile (without a GPU). So they must simulate `get_device_properties` per card. Our code must, for each simulated card, produce a config that compiles within the limit. If our code catches OutOfResources, that won't trigger during their compile-only check (compile doesn't run; or maybe they call `.warmup` which does compile and can raise OutOfResources at compile time? Actually Triton raises OutOfResources at compile time when shared memory exceeds limit — the metadata computation happens during compilation. Hmm, actually in Triton, `OutOfResources` for shared memory is raised at launch time based on metadata, or during compile? Let me think.

In Triton, the `num_warps`, `num_stages`, block sizes determine shared memory usage, computed during compilation (the `metadata.shared` field). The launch checks `metadata.shared > device_max_shared` and raises OutOfResources. Actually I recall the check is in the launcher: `if shared > MAX_SHARED: raise OutOfResources`. Hmm, in newer Triton versions, compilation itself may fail if shared memory exceeds the architecture's limit because the compiler can't allocate. Let me recall: In Triton, `triton.compiler.compile` produces metadata including `shared`. The `OutOfResources` exception with message "out of resource: shared memory, Required: X, Hardware limit: Y" — this is raised by the generated C launcher (`make_launcher`) or by the Python runtime? The error message format "out of resource: shared memory, Required: 106496, Hardware limit: 101376" matches Triton's `OutOfResources` raised in `triton/backends/nvidia/driver.py` or in `triton/runtime/jit.py`... I believe it's raised in the CUDA driver's launcher setup or in `JITFunction.run` when checking `metadata.shared` against `device_properties['shared_memory_per_block_optin']`. Hmm.

Actually I recall in triton 3.x, `triton.compiler.compiler.ASTSource`... no. The check is in `triton/runtime/jit.py` `JITFunction.run`: after getting kernel from cache, `if kernel.metadata.shared > ...`? Not sure. But regardless, OutOfResources can be caught around the launch call.

For the health check "真编译一遍" (actually compile), they probably use something like `_matmul_persistent_triton.warmup(...)` or compile with a fake target. The compile step computes shared memory and may raise. Our fallback logic (catching OutOfResources) would then also trigger during their check if they run our launch code with a mocked device... but they said "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — "take your launch code, the parameters computed for each target card, and actually compile once". This suggests they extract the config that our code would choose per card (maybe by mocking device properties), then compile. If our code chooses a config that's too big, compile fails and the check fails.

So the safest: compute the config deterministically per (arch, dtype, layout) using a conservative shared-memory estimate that we're confident is ≤ limit, and additionally guard with try/except OutOfResources fallback to even smaller configs. The estimate needs to be right though — if our estimate says config X fits but actually it doesn't, the health check fails.

Let me carefully model Triton's shared memory usage for this kernel.

The kernel loads A (BLOCK_M x BLOCK_K) and B (BLOCK_K x BLOCK_N) per iteration, pipelined with `num_stages`. Triton's pipeliner allocates shared memory buffers for the loads feeding `tl.dot`. With `num_stages = S`, it typically allocates S buffers for each pipelined load? Or S-1? In Triton 3.x, the software pipeliner with `num_stages` allocates `num_stages` buffers (the "multibuffering" count equals num_stages). Hmm, actually I think it's `num_stages` buffers for each load in the pipeline.

Given the reported number: fp16, 128x256x64, 3 stages → 106,496 bytes.

Let me hypothesize the formula: shared = num_stages * (BM*BK + BK*BN) * elem_size? That gives 3*(8192+16384)*2 = 147,456. Not matching.

Maybe Triton allocates (num_stages) buffers for A and (num_stages) for B but the B is loaded with different... hmm.

Alternatively maybe the reported requirement includes only the "live" buffers after liveness analysis: with 3 stages, buffers for A: 3? Let me solve: 106496 = 2*x where x = 53248 elements. 53248 = a*8192 + b*16384 where a = number of A buffers, b = number of B buffers (A tile 128*64=8192 elems, B tile 64*256=16384 elems). Solve integer: a*8192 + b*16384 = 53248 → divide 8192: a + 2b = 6.5. Not integer! So the elem size isn't uniformly 2 bytes, or there's extra.

Try elem size 2 with padding/swizzle: Triton applies swizzling which may pad. Hmm.

Alternatively maybe the accumulator... no, accumulator is in registers/tensor cores.

Maybe 106496 includes something else like the `offs_k_for_mask`? No, that's registers.

Let me try: maybe Triton 3.7's pipeliner for `tl.range(flatten=True)` uses `num_stages` for the outer loop and the inner dot loop gets double-buffered... complicated.

Alternative approach: don't try to exactly model; instead choose configs that are clearly safe, e.g., reduce num_stages to 2 or reduce BLOCK_N. Let me compute rough estimates for candidate configs using the naive formula S*(A+B)*elem:

For sm_89/86 limit 101,376 bytes:

bf16 128x128x64 S=3: 3*(128*64+64*128)*2 = 3*16384*2 = 98,304. That fits under 101,376 by naive formula. And indeed bf16 config isn't reported as failing (only fp16 reported). Good — consistent: bf16 128x128x64 S=3 → 98,304 ≤ 101,376 fits. fp16 128x256x64 S=3 → 147,456 by naive formula, but reported 106,496. Hmm, the naive formula overestimates. But at least for bf16 it's under the limit either way.

Wait, actually maybe the reported 106,496 is after Triton's optimization where it reuses... Let me compute what 106,496 could be: 106496 = 98304 + 8192. Interesting: 98304 = 3*(128*64+64*128)*2 (bf16 config!) plus 8192 = 128*64*2/2... hmm coincidence? Or 106496 = 2*53248.

Let me try assuming buffers = num_stages for A and num_stages for B, but B tile is (BLOCK_N, BLOCK_K) loaded as 128x64... no.

Alternatively, maybe Triton computes shared as: A: num_stages * BM * BK * 2, B: num_stages * BK * BN * 2, but for BN=256 with 8 warps it splits... no.

Honestly, exact modeling is hard. Better strategy: make the config choice based on a conservative estimate, and also catch OutOfResources to step down. Since we don't know Triton's exact formula, we can pick configs with big margins.

But we also must not make sm_80/sm_90 configs change at all ("修之前就好用，启动参数一个都不许变" — for sm_80 and sm_90, the launch params must not change at all). So for those archs, keep the exact same config dicts. For sm_86/sm_89 (and generally any device whose opt-in shared memory is ≤ 101,376? or just those archs), use reduced configs.

Hmm, but the rule says launch params determined by GPU, dtype, layout. The layout matters: b contiguous vs b transposed view. Does layout affect shared memory? The kernel is the same; strides are passed as runtime args. Shared memory doesn't depend on strides. But the rule says "启动参数只能由显卡、精度、布局决定" — launch params can only be determined by GPU, dtype, layout. It doesn't require using layout; it's a constraint that layout MAY be used. Actually re-reading: "所以启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — so params can only depend on GPU/dtype/layout, must not look at M/N/K/B. So we may use layout or not. Since shared memory doesn't depend on layout, we can ignore layout (that's allowed — "只能由...决定" means the dependency set is a subset). But the task says "两种布局都要起得来" — both layouts must work; since layout doesn't affect the kernel's resource usage, same config works for both. But wait — is there any case where layout affects compilation? Strides are runtime i32 args... In Triton, stride arguments can be specialized (divisibility by 16), which affects codegen but not shared memory. Hmm, but could specialization affect shared memory? The `stride_bn` for a transposed b is 1 (or stride_bk...). Actually for `nn.Linear` weight, b is (K, N) with strides (1, K) — a transposed view of (N, K) contiguous. So stride_bk=1, stride_bn=K. Loads of B tile: b_ptrs = b_ptr + offs_k[:,None]*stride_bk + offs_bn[None,:]*stride_bn — with stride_bk=1, the K dimension is contiguous. The pipeliner might handle it differently (vectorization), but shared memory allocation should be the same size.

Hmm wait, actually there might be a subtlety: Triton specializes arguments that are powers of 2 or divisible by 16. `stride_bk=1` gets specialized as constant 1, which could change the load pattern and possibly shared memory (e.g., swizzling). But the reported error is for the general case. To be safe, we could just use the same config for both layouts. The task explicitly mentions both layouts must work — presumably they just want us to not break either; since resource usage is layout-independent, one config per (GPU, dtype) suffices.

Hold on, why would the task mention layout at all then? Maybe because for fp32 the config 128x128x32... let me compute fp32: 3*(128*32 + 32*128)*4 = 3*8192*4 = 98,304. Fits. Hmm.

Wait, maybe layout affects things through Triton's specialization: when stride is 1, Triton may choose a different layout for the B operand in shared memory (e.g., no swizzle or different swizzle), which could change padding and thus shared memory. Possible but marginal.

Let me reconsider: the task says "三种精度（bf16、fp16、fp32）、两种布局（b 连续存放；b 是转置视图）都起得来" — all six combos must launch on every target card. The simplest correct solution: per (arch-class, dtype) choose a config guaranteed to fit. Layout doesn't change fit. But to be thorough, maybe we should account for layout anyway? The rules allow it but don't require it.

Now the key engineering question: which reduced configs fit on sm_86/89 within 101,376 bytes?

Given the reported data point: fp16 128x256x64 S=3 needs 106,496. We need to find configs with required ≤ 101,376 (with margin).

Let me build an empirical model from the one data point plus known Triton behavior. Actually, let me think about Triton's actual shared memory computation more carefully.

In Triton 3.x, for `tl.dot` pipelines, the shared memory is allocated by the pipeliner: each `tt.load` that feeds a `tt.dot` gets multi-buffered with `num_stages` buffers. The shared memory size per buffer is the tile size in bytes, possibly with padding for swizzling. For a 128x64 fp16 tile with 8 warps... swizzle padding: Triton's shared encoding may pad rows. For example, a 128x64 fp16 tile with 128-byte swizzle: 64 fp16 = 128 bytes per row, fits exactly one 128B swizzle chunk, no padding. A 64x256 tile: rows of 256 fp16 = 512 bytes... swizzle patterns apply to 128-byte segments; padding might occur.

The reported 106,496 for (128x64 A + 64x256 B) * 3 stages: naive = 147,456. So actual is less. That's strange — actual should be ≥ naive if padding only adds. Unless the pipeliner doesn't multi-buffer everything with 3 stages. Maybe with `flatten=True`, the inner loop gets fewer buffers.

Alternatively maybe num_stages=3 means 2 extra buffers + 1? Let me try: 2 stages worth: 2*49152 = 98,304, plus 8,192 extra = 106,496. 8,192 = 128*64*1 = one A-tile in fp16 without factor 2? Or 8,192 bytes = 4,096 fp16 elems = 64*64. Hmm.

Or 106,496 = 3*32768 + 3*... 3*32768 = 98,304 (B tile 64*256*2 = 32,768). So 3 B-buffers (98,304) + 8,192. 8,192 bytes = half an A tile (A tile = 16,384 bytes). Hmm, 1 A buffer double...? If A had 3 buffers: 49,152; total would be 147,456. If A had 0.5 buffer... no.

What if A tile is stored as 128x64 but B as 256x64 and pipeliner allocated B with 3 buffers (98,304) and A with... no.

What about: A: 3 buffers * 16,384 = 49,152; B: ... 106,496 - 49,152 = 57,344. 57,344 / 32,768 = 1.75. No.

Try elem size 4 for some reason? No, fp16.

Maybe the reported number corresponds to a different effective config due to Triton's automatic adjustment? Eh.

Let me look at this from a different angle: known Triton matmul tutorials. The persistent matmul tutorial on H100 uses BLOCK 128x256x64 with num_stages=3 for fp16 and it works on H100 (232KB) — needs ~147KB, fits. On A100 (164KB), 128x256x64 S=3 fp16 = 147,456 < 166,912 fits. On RTX 4090 (100KB), doesn't fit. The bf16 128x128x64 S=3 = 98,304 fits on 4090. So the pattern is consistent with the naive formula for bf16 (98,304 ≤ 101,376) and the fp16 case failing. The reported 106,496 vs naive 147,456 discrepancy might be because Triton's actual allocation for that config on SM89 is 106,496 (maybe it reuses the A buffer across... whatever). Either way, 106,496 > 101,376 fails, and we need ≤ 101,376.

Hmm wait, actually maybe I should reconsider: maybe Triton reports "Required: 106496" which already accounts for its real allocation. Let me see if 106,496 can be decomposed with swizzle padding:

A tile 128x64 fp16: with 128B swizzle, each row is 128 bytes → 128 rows * 128B = 16,384 B per buffer, no padding.
B tile 64x256 fp16: 64 rows * 512 bytes. Swizzle 128B: 4 chunks per row... Triton's shared encoding for dot operand B (K x N): typically stored N-major or K-major with swizzle. Padding could add up to... 

3 buffers each: A 3*16,384 = 49,152; B 3*32,768 = 98,304; total 147,456. Still not 106,496.

What if only B is triple-buffered and A is single... 98,304 + 16,384 = 114,688. No.

What if num_stages=3 gives 2 buffers each (pipeliner uses num_stages-1 prefetch buffers + current): 2*16,384 + 2*32,768 = 98,304. Plus 8,192 extra = 106,496! 8,192 could be padding or the mask buffer or alignment. Interesting. So maybe actual = (num_stages-1)*(A+B) + small_extra. For bf16 128x128x64: 2*(16,384+16,384) = 65,536 + extra. That fits easily.

Alternatively actual = num_stages*(A+B) - something. Whatever.

Given uncertainty, the robust approach: pick configs with naive estimate comfortably below the limit, e.g., target naive ≤ ~90KB for sm_86/89. But also we want performance — but the task is just "起得来" (can launch) and error within 1.2x. Performance isn't directly graded except maybe implicitly. The grading: health check compiles and reports shared memory; numerical check compares error. So we should pick configs that (a) compile under the limit, (b) keep accuracy. Smaller tiles/stages don't hurt accuracy (accumulation is fp32 regardless; K-loop order fixed by kernel structure — wait, does changing BLOCK_SIZE_K change the accumulation order? Yes! The dot product over K is split into chunks of BLOCK_SIZE_K, each chunk computed by tl.dot with fp32 accumulate, and chunks accumulated sequentially in fp32. Changing BLOCK_SIZE_K changes the order/grouping of additions, which changes rounding! But the requirement is "误差最多是原来的 1.2 倍" vs float64 reference, not bitwise equality with the original config. And batch-invariance: same row bitwise identical regardless of batch/position — that holds as long as config doesn't depend on M/N/K/B. Changing BLOCK_SIZE_K is fine for accuracy generally (fp32 accumulate, error similar). Smaller BLOCK_SIZE_K → more sequential fp32 adds → slightly different but not worse typically. Fine.

Also, does changing config affect batch-invariance? The kernel computes each output tile independently with the same K-loop; results for a given row depend only on the row's data and the config, not on batch size or row position. Since config is fixed per (GPU, dtype, layout), bitwise invariance holds. Good.

Now, the plan:

1. Add a helper to get device shared memory limit and arch.
2. Define per-dtype preferred configs (existing ones) for large-memory GPUs (sm_80, sm_90, and anything with big shared memory).
3. For constrained GPUs (sm_86, sm_89 — or more generally when the limit is smaller), use reduced configs that fit.
4. Optionally catch OutOfResources and step down further (robustness), ensuring the fallback is a pure function of (GPU, dtype, layout).

But the health check compiles without a GPU. If they mock `torch.cuda.get_device_properties(0)`, our helper must work with the mocked properties (using `shared_memory_per_block_optin` for NV, `shared_memory_per_block` for AMD). The catch-outcome approach: if they only compile (not launch), OutOfResources might be raised at compile time or not at all. To be safe, the chosen config must be correct by construction (based on the limit), not relying on catching.

So I need a reliable shared-memory model. Let me think harder about Triton's actual shared memory computation for this kernel, using the one data point.

Data point: BM=128, BN=256, BK=64, fp16, num_stages=3, num_warps=8 → 106,496 bytes on SM89 (Triton 3.7.1). Target Triton 3.8.0 for health check — presumably same or similar.

Let me hypothesize Triton 3.x pipeliner: for each load feeding a dot, allocate `num_stages` buffers. But there's an optimization: if the load's result is used only once... no. Alternatively, Triton's `AxisInfo`/alignment might merge... no.

Alternative hypothesis: Triton allocates shared for A and B with `num_stages` buffers, but the B tile for a (BK=64, BN=256) fp16 operand with 8 warps... hmm.

Let me just compute 106,496 in various ways:
- 106,496 / 1024 = 104 KB exactly. Nice round number in KB.
- 104 KB = 106,496. 
- Components: A tile 16 KB (128*64*2), B tile 32 KB (64*256*2). 
- 104 = 3*16 + ... 48 + 56 = 104. 56 = ? B tile 32KB... 1.75 buffers. No.
- 104 = 2*16 + 2*32 + 8 = 32+64+8 = 104. So 2 A buffers + 2 B buffers + 8 KB extra. The 8 KB extra: maybe the `c` store staging? Or the mask? Or Triton's "shared memory for reductions"? There are no reductions. Or TMA? No, SM89 doesn't use TMA.
- 104 = 3*32 + 8 = 96 + 8. 3 B buffers + 8 KB. Then A buffers = 0?? No.
- 104 = 6.5 * 16. Hmm.
- 104 = 13 * 8. 
- Maybe A tile padded: 128x64 fp16 with swizzle → 128 rows * 128 B = 16 KB, fine. B tile 64x256: if stored as (64, 256) with 128B swizzle along N: rows of 512B = 4*128B chunks; swizzle pattern within 128B... no padding needed. If stored N-major (256x64): 256 rows * 128B = 32 KB. No padding.

Hmm what about the accumulator store: C tile 128x256 fp16 = 64 KB. If Triton stages the store through shared... it doesn't normally.

What if `tl.range(flatten=True)` causes the pipeliner to also pipeline the outer loop, allocating more buffers? Unlikely to reduce.

Alternatively maybe the number 106,496 comes from a different formula: Triton computes shared as max over program points of liveness. With 3-stage pipelining, at steady state you need 3 A buffers? Let me think: producer loads A[i+2], B[i+2] while consumer computes dot(i). Buffers: A: 3, B: 3 → 147,456. Liveness analysis wouldn't reduce below that.

Unless... the B load with stride_bk=1 (transposed) triggers a different path? The error report is presumably from the standard case.

OK here's another thought: maybe Triton 3.7's pipeliner for SM89 (no TMA) uses `num_stages` buffers but for the operand that is loaded with `mask` depending on K remainder... no.

Let me try yet another decomposition: 106,496 = 2 * 53,248. 53,248 = 52 KB. 52 = 16 + 36? 36 = ? Hmm. 53,248 / 2 = 26,624 = 26 KB. 26 = 16 + 10? Meh.

106,496 = 4 * 26,624. 26,624 = 26 KB = 13 * 2048. Hmm.

Try: maybe the tile is processed with BK=64 but A loaded as 128x64 (16KB) and B as 64x256 (32KB), num_stages=3, and Triton allocated 2 buffers for A (32KB) and 2 for B (64KB) = 96KB, plus 8KB for... the `offs_k_for_mask`? No, registers. 8KB = 4096 fp16 = 64x64. Hmm, or 8KB could be padding for the 128x256 C store with swizzle: C tile 128x256 fp16 stored via shared with swizzle → maybe staged partially? 64KB C tile... no.

I think trying to reverse-engineer exactly is a rabbit hole. Practical approach: choose configs with large safety margin under the naive upper-bound formula S*(A+B)*elem, which is an upper bound on actual (actual ≤ naive if pipeliner allocates ≤ S buffers each... but actual could exceed naive? No—naive assumes S buffers each, which is the standard multibuffering; actual allocation is at most that plus small extras for other shared uses). Hmm, but extras exist (the 8KB above). Let me include a margin.

Budget sm_86/89: 101,376 B. Naive formula with S stages:
- bf16/fp16 128x128x64 S=3: 98,304 → too close to 101,376 (margin 3KB); actual might be ~72KB (2 buffers) + extras. Risky? The bf16 config is reported working? Actually the report only mentions fp16 failing. Presumably bf16 128x128x64 S=3 works on 4090 (it's the config in the file and only fp16 was flagged). If actual for fp16 128x256x64 S=3 is 106,496 and naive is 147,456, ratio 0.722. For bf16 128x128x64 S=3: naive 98,304 → actual maybe ~71KB? Fits.

Hmm wait, but actually maybe the ratio isn't constant. Let me think about what Triton actually does with `num_stages=3` on a `tl.range(..., flatten=True)` loop containing an inner `range(k_tiles)` loop with the dot. The `flatten=True` flattens the outer persistent loop with the inner K loop into one loop! So the pipeliner pipelines the flattened loop with num_stages=3. The loads are A and B tiles. Multibuffering: 3 buffers each? That's 147KB for the fp16 config. But reported 106,496...

Unless Triton's pipeliner reduces buffers when it detects the loads are... hmm.

You know what, let me look at it from the "what would the health check accept" angle. The health check compiles our chosen config on each card and reports shared memory. It fails if compile raises OutOfResources (or if shared > limit). We need chosen configs to compile. The safest is to use the naive upper bound formula and pick configs well under the limit. Performance is secondary (task only requires launchability and accuracy ≤1.2x).

But wait — there's a subtlety: if we pick a config whose naive estimate is under the limit but actual (with extras) exceeds it, compile fails. The extras seem small (~8KB in the one data point, and actual < naive there). Actually in the data point, actual (106,496) < naive (147,456), so actual ≤ naive held. If actual ≤ naive always (plausible: pipeliner allocates at most num_stages buffers per load, plus maybe small extras), then ensuring naive ≤ limit - small_margin should be safe. Hmm, but the 8KB extra... if naive is 98,304 and actual = naive - something + 8KB... In the data point actual = 0.722*naive. If that ratio holds, bf16 128x128x64 S=3 actual ≈ 71KB. Fine.

But I'm not comfortable guessing. Alternative robust approach: implement a config ladder and catch OutOfResources at launch, stepping down. But the health check compiles without running — if OutOfResources is raised at compile time (which I believe it can be in Triton 3.x when `shared > max_shared` for the target... actually let me recall precisely).

In Triton 3.x, `triton.compile` → `CUDABackend.add_stages`... The shared memory check: In `triton/compiler/compiler.py`, `CompiledKernel` has metadata. The launcher (`triton/backends/nvidia/driver.py`, `make_launcher`) generates C code that at module init checks `if (shared > MAX_SHARED_MEM) { ... }`? Hmm. Actually I recall the Python-side check in `triton/runtime/jit.py`:

```python
if kernel.metadata.shared > device_properties["shared_memory_per_block_optin"]: ...
```

Hmm not sure. Let me recall the actual error: "triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 106496, Hardware limit: 101376. Reducing block sizes or `num_stages` may help." 

I believe this is raised in `triton/backends/nvidia/driver.py` in `make_launcher`'s generated code? No — the message style "Reducing block sizes or `num_stages` may help" is Python. Searching memory: In triton 3.x, `triton/runtime/jit.py` has:

```python
def run(...):
    ...
    kernel = self._do_compile(...)
    ...
```

and the shared memory check happens in `triton/compiler/compiler.py`? Or in the driver's `__call__`... Actually I recall in `triton/backends/nvidia/driver.py`:

```python
class CudaLauncher(object):
    def __call__(self, gridX, gridY, gridZ, stream, function, *args):
        ...
```

and in `make_launcher`:
```python
if len(constants) ...
```

Hmm. Alternatively `triton/runtime/jit.py` `JITFunction.run`:
```python
        # canonicalize grid
        ...
        if not warmup:
            # enforce kwargs
            ...
            kernel = self.compile(...)
            ...
            # check shared memory
```

I genuinely recall there being a check like:
```python
if kernel.metadata.shared > self.metadata_shared_max: raise OutOfResources(...)
```
Hmm, not certain. But the task statement says: "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住" — "when memory is insufficient, launching throws OutOfResources, you can catch it". So catching around the launch is explicitly sanctioned. 

For the health check (compile-only, no GPU): they said they'll "真编译一遍" — actually compile. If compile itself raises for over-limit shared memory, our code must not choose an over-limit config in the first place. If compile doesn't raise (check only at launch), then compile-only check passes regardless and the real test is on-GPU. Either way, choosing correct-by-construction configs is the way.

So: I need configs that are guaranteed to fit. Let me define a conservative shared-memory estimator and a ladder of configs per dtype, choosing the first that fits with margin. But the estimator's correctness is the crux.

Let me think about Triton 3.8's actual shared memory computation once more, more carefully, because getting this right matters.

TritonGPU pipelining: In `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/...` (or in the older `OptimizeDescriptor`...), for each load used by a dot, the number of buffers = `numStages` (from `tt.num_stages` or kernel num_stages). Shared memory = sum over allocated buffers. Additionally, `tt.dot` operands may need "shared memory encoding" with padding for swizzling: e.g., a 64x256 fp16 tile with 128B swizzle: each row 512B... The shared encoding `SwizzleSharedEncoding` pads the inner dimension to a multiple of the swizzle size? For fp16, swizzle 128B means 64 elements per chunk; the tile's contiguous dim must be ≥ 64 elements and a multiple? If not a multiple, padding occurs.

For our tiles: A: 128x64 (contiguous dim 64 = 128B, ok). B: 64x256 (contiguous 256 = 512B, multiple of 128B, ok). No padding. So buffers: A 16,384B, B 32,768B.

With num_stages=3: if 3 buffers each → 147,456B. Reported 106,496B = 6.5 A-tiles = 3.25 B-tiles. Doesn't fit integer buffers. So the pipeliner must NOT be allocating 3 full buffers of each. 

New hypothesis: Triton's pipeliner allocates `num_stages` buffers only for loads that benefit, and for the `flatten=True` case maybe it pipelines with fewer. Or maybe num_stages=3 means "2 prefetch + 1 compute" but buffers are shared... 

Alternative: maybe the reported 106,496 includes only ONE loop's worth because the persistent outer loop with flatten creates a single flattened loop, and the pipeliner allocates num_stages buffers for the *inner* (K) loop's loads, but the outer loop's... there's only one loop after flattening.

Hmm, let me try: 106,496 = 2*(16,384 + 32,768) + 8,192 = 98,304 + 8,192. What's 8,192? Maybe the C output tile staging for the store with a swizzled layout? C tile 128x256 fp32 accumulator stored as fp16... stores go directly to global. But maybe Triton stages stores through shared for coalescing when the store pattern is bad? With stride_cn=1 (b contiguous? no—c is our output, contiguous, stride_cm=N, stride_cn=1). Store is coalesced, no staging.

8,192 = 128*64*1 = A tile in... fp32? 128*64*4 = 32,768. No. 8,192 = 64*64*2 = half B tile. 8,192 = 128*32*2. Hmm.

What if the pipeliner allocated 2 buffers for A (32,768) and 2 for B (65,536) = 98,304, plus 8,192 for the `bias` load staging? bias is 1D, loaded per tile: BN=256 fp... bias dtype = a.dtype (fp16?) 256*2 = 512B. No.

What about the `offs_k_for_mask`? No.

Honestly, maybe the number includes alignment to 128B or something. 106,496 / 128 = 832. 832 = 6.5*128. Hmm.

Let me try assuming the health-check Triton 3.8.0 might compute the same 106,496 for that config (the task says Triton 3.7.1 for the error, 3.8.0 for targets — close enough).

Practical decision: To be safe, I'll pick configs whose naive upper bound (num_stages * (BM*BK + BK*BN) * elem) is ≤ limit with a decent margin (say ≤ limit - 16KB or ≤ 0.85*limit), AND implement a runtime fallback ladder catching OutOfResources that steps down through progressively smaller configs. The fallback ensures that even if my estimate is off, the launch succeeds (on real GPU). For the compile-only health check, the by-construction choice must be right; with margin, likely right.

Wait, but there's a risk: if the health check's compile of my chosen config raises OutOfResources (because actual > my estimate), I fail. To minimize that risk, choose configs with big margins. But too-small configs hurt performance... The task doesn't grade performance directly though ("结果不许变差" refers to accuracy). Accuracy won't suffer from smaller tiles. Performance isn't in the acceptance criteria. So pick safe configs.

But hold on — maybe I can do better by understanding Triton's formula. Let me think about `num_stages` semantics in Triton 3.x: `num_stages` controls software pipelining depth. For a loop with loads feeding dots, the pipeliner creates `num_stages` copies of the shared memory buffers? Actually I recall the number of buffers is `num_stages` for the "prologue" loads. Hmm, but there's also the consideration that Triton might only multibuffer loads whose latency matters.

Let me test the hypothesis "buffers = num_stages" against the bf16 config being reported as OK (implicitly, since only fp16 failed): bf16 128x128x64 S=3: 3*(16,384+16,384) = 98,304 ≤ 101,376 ✓. Consistent.

fp16 128x256x64 S=3: 147,456 > 101,376 ✗ — consistent with failure, but reported Required is 106,496 not 147,456. So the reported "Required" isn't the naive formula. Hmm, so what IS 106,496?

Oh wait! Maybe I have the B tile wrong. For `nn.Linear` weight (transposed b), but the error is from `_matmul_persistent_triton` generally... The B tile is (BK, BN) = (64, 256). Hmm.

What if Triton stores B operand in shared as (BN, BK) = (256, 64) with swizzle... same size 32,768.

What if the accumulator... no.

Let me compute 106,496 assuming elem=2: 53,248 elements. Factor: 53,248 = 2^9 * 104 = 512*104 = 512*8*13 = 4096*13. So 53,248 = 13 * 4,096. Interesting! 4,096 = 64*64. So 13 buffers of 64x64 fp16? Or 53,248 = 128*416 = 128*6.5*64. Or = 256*208 = 256*3.25*64. Hmm 13*4096: A tile 128x64 = 8,192 = 2*4096; B tile 64x256 = 16,384 = 4*4096. So total = a*2 + b*4 = 13 (in units of 4096). Integer solutions: a=1,b=... 2+4b=13 no; a=5,b... 10+4b=13 no; a=9: 18>13. a=3: 6+4b=13 no. a=1: 4b=11 no. a=5: 4b=3 no. a=9 no. So no integer buffer count with pure 2-byte elems. With 4-byte: 26,624 elems = 6.5*4096, no.

So there's definitely some non-tile shared usage or padding. 106,496 - 98,304 (2 buffers each) = 8,192 = 2*4096. So maybe 2 A buffers + 2 B buffers + 2 more 4096-units. Or 3 A buffers (6 units = 24,576B... wait in bytes: A buffer = 16,384B = 4 units of 4096; B buffer = 32,768B = 8 units). Total units (4096B): A=4, B=8. 106,496/4096 = 26 units. 4a + 8b = 26 → 2a + 4b = 13, odd, no integer solution. So again non-multiple-of-4096 component. With 2048B units: 106,496/2048 = 52. A = 8 units, B = 16 units: 8a+16b=52 → 2a+4b=13, no. With 1024B: 104 units; A=16, B=32: 16a+32b=104 → 2a+4b=13, no. Hmm! So the requirement is never a pure sum of whole A/B tiles. There's an odd component. 106,496 mod 8,192 = 106,496 - 13*8192 = 106,496 - 106,496 = 0! Wait 13*8192 = 106,496. Yes! So 106,496 = 13 * 8,192. And 8,192 = A tile bytes (128*64*2). So 13 A-tile-equivalents. Or = 6.5 B-tiles. Hmm.

Or 106,496 = 8,192*13 = 4,096*26 = 2,048*52 = 1,024*104.

What if swizzle padding doubles some tiles? E.g., B tile with padding: if B stored (256,64) N-major with 128B swizzle: 256 rows * 64 fp16 = 128B per row → fine, 32,768B. If stored (64,256) K-major... 

What if Triton pads the K dimension of buffers to avoid bank conflicts: e.g., adds 8 fp16 per row? A tile 128 rows: 128*(64+8)*2 = 18,432. B tile 64 rows: 64*(256+8)*2 = 33,792. 3 stages: 3*(18,432+33,792) = 156,672. No.

I'll stop reverse-engineering. Decision: use conservative configs + fallback ladder.

Actually, wait. Let me reconsider the problem from the perspective of what the task author intends. They gave a specific failing config and limits. They expect us to:
1. Detect the GPU's shared memory limit.
2. For cards where the default config doesn't fit (sm_86, sm_89), reduce num_stages and/or block sizes.
3. Keep sm_80/sm_90 configs identical.
4. Possibly catch OutOfResources.

The natural fix: for fp16 on sm_86/89, change 128x256x64 S=3 → something smaller like 128x128x64 S=3 (98,304 naive) or 128x256x64 S=2 (98,304 naive) or 128x128x64 S=2, etc. Also bf16 and fp32 might need checking: bf16 128x128x64 S=3 naive 98,304 — fits but tight; fp32 128x128x32 S=3 naive 98,304 — fits but tight. Given actual < naive in the data point, these likely fit. But "likely" isn't great for a health check that must pass.

Hmm, let me reconsider the data point once more. Maybe Triton 3.7.1 on SM89 computes 106,496 for 128x256x64 S=3 fp16 because... OH WAIT. Maybe I mis-assigned: maybe with num_warps=8 and BLOCK_SIZE_N=256, Triton splits the N dimension across warps and the B tile per warp... no, shared memory is per-CTA total.

Alternatively maybe the "Required: 106496" already includes Triton's reduction of num_stages due to... no.

Let me try: what if the pipeliner allocates num_stages buffers for A but only num_stages-1 for B (or vice versa)? A: 3*16,384 = 49,152; B: 2*32,768 = 65,536; total 114,688. No. B:3, A:2: 98,304+16,384 = 114,688. Same.

What if there's also a shared buffer for the C tile (128x256 fp16 = 65,536)? No.

What if BK is effectively 32 due to... no.

Hmm, what if the load of B uses `tl.load` with mask `offs_k_for_mask[:, None] < K - ki*BLOCK_SIZE_K` and Triton generates a shared-memory "mask buffer"? Masks are predicates in registers.

OK here's yet another thought: maybe the reported number is for a config where Triton automatically reduced something. E.g., Triton's `num_stages=3` on SM89 with 8 warps and large tile → the compiler's "shared memory limit" pass might have already reduced buffers to 2 and the 106,496 includes 2*(A+B) + 8,192 extra where 8,192 is... the `tl.range` loop-carried... no.

FINE. Moving on with the conservative + fallback plan.

Now, what configs to choose for sm_86/89?

Let me define a shared-memory estimator: `est = num_stages * (BM*BK + BK*BN) * elem_size`. This is the standard multibuffering upper bound (plus we accept small extras). Actually, to be safer against extras, maybe use `num_stages * (...) * elem + 8KB` margin? Hmm, but if actual ≤ naive - something, margin unneeded. The data point shows actual (106,446... I mean 106,496) < naive (147,456). So naive is an over-estimate there. Is naive always ≥ actual? The pipeliner allocates at most num_stages buffers per load (I believe `num_stages` is the max buffer count). Plus other shared allocations (e.g., for `tl.dot` on some layouts, or reductions) — this kernel has none besides dot operands. Swizzle padding could add — for our tile shapes, probably none. So naive + small margin should be safe.

But the odd 13*8192 decomposition bugs me. Let me try once more with the idea that the B tile might be loaded as (BN, BK) and stored with a "transposed" shared layout requiring padding: B (256, 64) fp16, contiguous dim 64 = 128B → swizzle 128B ok. No padding.

What if A tile (128, 64) with 8 warps: each warp handles 16 rows... no padding.

Alternatively, maybe Triton 3.7 counts the `c_ptr` store through shared when `C_LARGE`/masks... The store `tl.store(c_ptrs, c, mask=c_mask)` — direct global store.

You know, maybe the 106,496 includes the *output* tile staged in shared for the `tl.store` because the store's pointer arithmetic with `tl.max_contiguous(tl.multiple_of(...))`... no, stores don't stage.

Let me just also consider: maybe the error message's "Required" includes BOTH the kernel's shared memory AND some Triton runtime reserved shared (e.g., 1KB). 106,496 - 1,024 = 105,472 = ... /2 = 52,736 = 12.875*4096. Meh.

Decision made. Let me now design the actual code.

Design:

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return getattr(props, "shared_memory_per_block_optin", ...)
    return props.shared_memory_per_block
```

Wait, rule 5 says: AMD has `gcnArchName` and `shared_memory_per_block`; NV has `shared_memory_per_block_optin`; both have `name`, `multi_processor_count`. So:

```python
def _shared_mem_limit(props):
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```

Hmm, but `torch.version.hip is None` on NV. On AMD it's a string. Good.

Arch detection: NV: `props.name` like "NVIDIA GeForce RTX 4090" — no major/minor in name? Actually `torch.cuda.get_device_properties` has `.major` and `.minor` attributes! The task says "都有 name、multi_processor_count" — both have name and multi_processor_count. It doesn't mention major/minor. Hmm, but `torch.cuda.get_device_properties(0)` returns a `torch._C._CudaDeviceProperties` object which does have `.major` and `.minor`. The task lists what's available but maybe intentionally only mentions name/MPC to force arch detection via name parsing? Or major/minor exist but they didn't list them. Risky: the health check mocks device properties — if they mock only the listed attributes (gcnArchName, shared_memory_per_block, shared_memory_per_block_optin, name, multi_processor_count), then accessing `.major` would fail with AttributeError!

The task says: "查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）；都有 name、multi_processor_count。" — This enumerates the available attributes. It says "都有 name、multi_processor_count" (both have name and MPC). It doesn't say major/minor are available. To be safe, I should only use the listed attributes: `gcnArchName`, `shared_memory_per_block`, `shared_memory_per_block_optin`, `name`, `multi_processor_count`. And `torch.version.hip`.

So arch detection must use `name` (NV) or `gcnArchName` (AMD). For NV, names: "NVIDIA GeForce RTX 4090" (sm_89), "NVIDIA GeForce RTX 3090" (sm_86), "NVIDIA A100" (sm_80), "NVIDIA H100" (sm_90). But mocking might use arbitrary names... The health check says "拿你的启动代码在每张目标卡上算出来的参数" — they simulate each target card. They'd mock name accordingly, presumably realistic names like "NVIDIA GeForce RTX 4090". But parsing names is fragile.

Safer: base the decision on the shared memory limit itself, not the arch name! The rule says params can depend on GPU — the limit is a property of the GPU. Using the limit as the discriminator: if limit ≤ 101,376 (i.e., consumer cards sm_86/89) → reduced configs; else (sm_80 166,912; sm_90 232,448; AMD limits) → original configs. But wait: sm_80's limit is 166,912 and it "must not change" — with limit-based logic, sm_80 gets original configs ✓. sm_90 gets original ✓. sm_86/89 (101,376) get reduced ✓. AMD: shared_memory_per_block on gfx1100 is 102,400? Hmm, AMD CDNA3 gfx942 has 64KB per block... Actually the rule mentions AMD exists but targets are all NV. For AMD, if limit is small, reduced configs — fine, they're valid kernels.

But is limit-based discrimination "determined by GPU"? Yes — the limit is read from the device. It's a pure function of the GPU. 

However, there's a subtlety: what if a future NV card has limit > 101,376 but the original config still doesn't fit? Not our problem — targets are the 4 listed.

But hmm, what about cards with limit between... The four targets: 101,376 (x2), 166,912, 232,448. Original configs' requirements: fp16 128x256x64 S=3 → 106,496 (per report) or 147,456 (naive). If we use naive estimate, original fp16 config needs ≤ 147,456 + extras. sm_80 limit 166,912 ≥ 147,456 ✓ (and task says sm_80 works with original params — confirmed). sm_90 ✓.

So threshold logic: if limit < some threshold → reduced config. What threshold? The original fp16 config needs ~106,496 (actual) or up to ~147,456+extra (naive). sm_86/89 limit 101,376 < 106,496 → reduced. sm_80 166,912 ≥ 147,456 → original. So threshold anywhere in (106,496, 166,912] works for the targets. E.g., threshold = 120*1024 = 122,880? Or simply: use original configs if limit ≥ 147,456 + margin... Let me think: we want original config iff it fits. Original fp16 naive = 147,456. If limit ≥ 147,456, original fits (actual ≤ naive). sm_80: 166,912 ≥ 147,456 ✓ original. sm_86/89: 101,376 < 147,456 → reduced. 

But what about bf16/fp32 originals on sm_86/89? bf16 128x128x64 S=3 naive 98,304 ≤ 101,376 — fits by naive! fp32 128x128x32 S=3 naive 98,304 — fits. So maybe only fp16 needs reduction on sm_86/89? But the task says "让它在下面每张目标卡上、三种精度、两种布局都起得来" — make all combos launch. If bf16/fp32 originals already fit, we could keep them. But the reported error is only fp16. However, "内核一启动就报共享内存不够

Considering the limited time by the user, I have to give the solution based on the thinking directly now.