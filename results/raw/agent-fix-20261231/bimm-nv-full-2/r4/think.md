Let me carefully think about the constraints.

1. Only allowed to modify top-level definitions: `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. Can add small helper functions, no new kernels. Nothing else can change, kernel bodies unchanged.

2. Entry points' params unchanged.

3. No PyTorch operators replacing kernel, no skipping cards.

4. Numerical accuracy: error at most 1.2x vs float64 reference. "Batch-invariant" op: same row results bit-identical regardless of batch size or row position. So launch params can only depend on GPU, dtype, layout — not M, N, K, B.

5. Card query: `torch.cuda.get_device_properties(0)` has `gcnArchName` and `shared_memory_per_block` on AMD; `shared_memory_per_block_optin` on NVIDIA; `name`, `multi_processor_count`. `torch.version.hip` is None on NVIDIA. OutOfResources is `triton.runtime.errors.OutOfResources`, can catch.

6. Check: compile on each card without GPU, report shared memory. Then numerical check on one card.

Previous rounds:
- Round 1: stopped at anti-cheat. Line 122: no `finfo` calls. Only can use functions that appeared in original file, my own defined ones, and the card-info query functions.
- Round 2: stopped at anti-cheat. Line 254: getattr name must be written out directly.
- Round 3: format issue. The 3rd change block's SEARCH appeared 0 times; the most similar line in the file is `def _launch_persistent(kernel, grid, args, num_warps, dtype, transpose`... wait, that line doesn't exist in the current file! That's odd — the "most similar line" is `def _launch_persistent(kernel, grid, args, num_warps, dtype, transposed):` — but that's from MY previous answer, apparently. Hmm, actually the checker says "文件里最像的一行是" — the most similar line in the file is `def _launch_persistent(...)`. But that line is not in the current file shown. Wait, maybe the checker is comparing against my last submitted (attempted) file? Actually the current file is the original. The "most similar line" hint seems to be from the file that would result... Hmm.

Actually I think what happened: my last reply was rejected due to format, and the changes didn't take effect. The checker said the 3rd SEARCH block didn't match; the closest line it found is `def _launch_persistent(kernel, grid, args, num_warps, dtype, transposed):` — which suggests that line exists somewhere... but it's not in the current file. Unless the hint tool found the closest match to my SEARCH text among... hmm, confusing. Maybe the closest-line finder searched my SEARCH block text against the current file and found the most similar line, which happened to be... but `def _launch_persistent` is not in the current file.

Wait, maybe the current file shown IS the current file, and the "most similar line" hint comes from comparing against my intended change. That doesn't matter. Let me just make sure all my SEARCH blocks are verbatim from the current file and unique.

Let me design the fix.

Goal: Choose launch configs so that shared memory usage fits within the limit on each target card:
- sm_89 (4090): 101,376 bytes
- sm_86 (3090): 101,376 bytes
- sm_80 (A100): 166,912 — params must not change (it worked before)
- sm_90 (H100): 232,448 — params must not change

So we must detect card and pick config. On sm_80/sm_90, use original configs unchanged. On sm_86/sm_89 (and any card with limited shared memory), use reduced configs.

The error message says: FP16 config uses 128x256x64 tile, 3 stages, needs 106,496 bytes, limit 101,376. So we need to reduce. Options: reduce num_stages from 3 to 2, or reduce block sizes.

Let's compute shared memory for the kernel. Shared memory per block: for matmul with A tile (BLOCK_M x BLOCK_K) and B tile (BLOCK_K x BLOCK_N), num_stages=3 means pipelined: shared memory = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * dtype_size, possibly plus extras.

For fp16: 128*64 + 64*256 = 8192 + 16384 = 24576 elements * 2 bytes = 49152 bytes per stage. 3 stages → 147,456? That's more than 106,496. Hmm, Triton's pipeliner might allocate num_stages buffers for A and B... Actually 106,496 = 104 KiB. Let me think: 128*256 fp16 accumulator is in registers. Shared memory: A tile 128x64 fp16 = 16KB, B tile 64x256 fp16 = 32KB; per stage 48KB; 2 stages = 96KB = 98,304; plus something = 106,496? 106,496 - 98,304 = 8,192 = 8KB. Hmm.

Actually with flatten=True and num_stages=3, maybe it uses 2 buffers for the loads plus 1 extra? Or maybe the reported 106,496 includes some extra. 106,496 = 104*1024 = 106,496. 104 KiB. 48KB per stage * 2 = 96 KiB; plus 8 KiB (maybe for the epilogue conversion or mask?). Alternatively, 106,496 could be 2 stages of A/B (96KB) + 8KB for something else.

Let me just compute: if num_stages=2, requirement would be about 106,496 - 49,152 = 57,344? Not sure. Let's not overthink; the checker will compile and tell us. But I need to be reasonably confident that chosen configs fit within limits.

Better approach: compute shared memory estimate and pick configs, then catch OutOfResources as fallback? The rules say we can catch OutOfResources. But we shouldn't rely on catching to "work" — the health check compiles on each card without GPU and reports shared memory. If we rely on catching at launch time, the check might still pass since it just compiles. Hmm, but the check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — compile the params computed by your launch code on each card. So the params must be computable without a GPU (device properties may be mocked). The compile must succeed presumably.

Safest: pick configs that fit in 101,376 bytes for sm_86/89, and keep original for sm_80/90.

Let me estimate Triton shared memory usage. For a persistent matmul with tl.dot, pipelined loads via `tl.range(..., flatten=True)` and num_stages=N, Triton allocates N-1? or N buffers? Historically, num_stages = number of buffers allocated for software pipelining (including the current one?). Actually in Triton, `num_stages` controls the number of stages in the pipeline; shared memory allocation is roughly num_stages * (bytes per stage of loads). Let me verify with the given number: fp16 config 128x256x64, num_stages=3 → 106,496 bytes.

A per stage: BLOCK_M * BLOCK_K * 2 = 128*64*2 = 16,384.
B per stage: BLOCK_K * BLOCK_N * 2 = 64*256*2 = 32,768.
Sum = 49,152 per stage.

106,496 / 49,152 ≈ 2.166. Hmm not integer. So maybe there's extra. 2 stages = 98,304; remainder 8,192. Maybe epilogue uses shared memory for storing C? Actually the store is direct; maybe the bias or the layout conversion. 8,192 bytes... For 128x256 fp16 output tile = 65,536 bytes, no.

Alternatively, maybe Triton pads. Or maybe shared memory also includes the `tl.arange` stuff? Unlikely.

Maybe num_stages=3 → 3 buffers for A only and 2 for B? Eh.

Let's try another combination: maybe the reported number is for sm_89 where Triton adds extra 8KB for... Actually 106,496 = 98,304 + 8,192. And 8,192 could be the `b` mask? No.

Alternatively, perhaps shared memory = (num_stages) * (A + B) but with num_stages interpreted as pipeline depth where last stage doesn't need buffer: (num_stages - 1) * 49,152 = 98,304 for num_stages=3? That gives 98,304, plus 8,192 = 106,496. So maybe 2 load buffers + 8KB of something else (e.g., reduction scratch or the `tl.range` flatten). 8,192 bytes could be a 128*64*1 int8? Or maybe it's for the epilogue's fp32→fp16 conversion staging? 128*256*2 = 65,536, no. 8,192 = 128*32*2? Hmm.

Let me check bf16 config: 128x128x64, 3 stages. Per stage: A 128*64*2=16,384; B 64*128*2=16,384; sum=32,768. 2 stages = 65,536; +8,192 = 73,728 < 101,376. Fine. The error was only reported for fp16. fp32 config: 128x128x32: A 128*32*4=16,384; B 32*128*4=16,384; sum=32,768 per stage; 2 stages = 65,536 + 8,192 = 73,728. Fine.

So only fp16 (128x256x64) overflows on sm_86/89: 106,496 > 101,376 by 5,120 bytes.

Options to fit:
- num_stages 3→2: per-stage buffers 2→? If formula is (num_stages-1)*49,152 + 8,192, then num_stages=2 → 49,152+8,192 = 57,344. Fits. But that changes pipelining; fine.
- BLOCK_SIZE_N 256→128: per stage 49,152→32,768; 2 stages → 65,536+8,192=73,728. Fits.
- BLOCK_SIZE_K 64→32: per stage 16,384+16,384=... A 128*32*2=8,192, B 32*256*2=16,384; sum 24,576; 2 stages → 49,152+8,192=57,344. Fits.

But also "结果不许变差：误差最多是原来的1.2倍" — reducing block sizes changes accumulation order? In this kernel, the K-loop accumulates in fp32 sequentially over k_tiles; changing BLOCK_SIZE_K changes the summation order! That could change results bitwise and potentially error. Hmm. BLOCK_SIZE_M/N changes don't change the K accumulation order per element (each output element accumulates over k in the same order regardless of M/N tile sizes). Actually the K loop: `for ki in range(k_tiles)` with accumulator = tl.dot(a, b, accumulator). The dot over BLOCK_SIZE_K is done in fp32 (tensor cores accumulate in fp32). The order of accumulation across k_tiles is sequential; within a tile, tl.dot sums BLOCK_SIZE_K products — the order inside the dot may depend on BLOCK_SIZE_K (hardware mma instructions do fixed-size reductions, e.g., 16 for fp16). Changing BLOCK_SIZE_K from 64 to 32 changes how partial sums are grouped? Actually tl.dot with K=64 vs K=32: the accumulator accumulates sequentially; for K=64, the dot is computed via 4 mma steps (k=16 each) chained; for K=32, 2 steps. The result may differ in rounding? The mma instructions accumulate in fp32 with some rounding per step; chaining 4 steps vs 2 steps of 16 gives same number of fp32 additions? Hmm, mma.sync does D = A*B + D with fp32 accumulate; each mma.k16 does a full reduction of 16 products into fp32... Actually the fp32 accumulation inside mma is done in a fixed order, possibly with intermediate rounding. Changing BLOCK_SIZE_K from 64 to 32 would produce identical results if the k=16 chunks are accumulated in the same order — the total sequence of fp32 additions is the same: ((sum of 16) + (sum of next 16)) + ... Each mma.k16 computes sum of 16 products with some internal precision. As long as BLOCK_SIZE_K is a multiple of 16 and chunks are processed in order, results should be bitwise identical. But not guaranteed.

Safer: change num_stages (pipelining doesn't affect arithmetic) or BLOCK_SIZE_N (doesn't affect arithmetic per element). num_stages only affects scheduling, not results. BLOCK_SIZE_N doesn't affect per-element K accumulation. So prefer reducing num_stages or BLOCK_SIZE_N.

But careful: batch-invariance requires that the result for a given row be bit-identical regardless of batch position etc. num_stages and BLOCK_SIZE_N are fixed constants per dtype/layout, so determinism holds.

However, the 1.2x error bound vs float64: since fp32 accumulation unchanged (same K order), error identical. Good.

Now, layout: b contiguous vs b transposed view. Does layout affect shared memory? The kernel loads b via strides; shared memory allocation depends on block sizes, not strides. But layout may affect performance and possibly Triton's vectorization/shared memory swizzling? The required shared memory could differ based on whether loads are contiguous (ldmatrix needs certain alignment). Triton might allocate different shared memory for transposed loads? Possibly the same. But the task explicitly says both layouts must work. The config choice can depend on layout (rules say launch params can depend on GPU, dtype, layout — not M,N,K,B). So we may pick different configs per layout if needed. But simplest: same config works for both since shared memory depends only on tile sizes.

Wait — but there's a subtlety: for the transposed layout (b is (K, N) but stored as N-major? Actually nn.Linear weight is (out_features, in_features), i.e., b would be (N, K) viewed transposed... The entry `matmul_persistent(a, b)` asserts `a.shape[1] == b.shape[0]`, so b is (K, N) logically. For nn.Linear weight (N, K), the call would be `matmul_persistent(x, weight.t())`, giving b with shape (K, N) but strides (1, K) — a transposed view. The kernel handles arbitrary strides. Shared memory same.

So plan:

Add helper functions:
- `_shared_memory_limit(device?) -> int`: query props. On AMD: `props.shared_memory_per_block`; on NVIDIA: `props.shared_memory_per_block_optin`. Rule from round 1: only functions that appeared in the original file, my own defined, and card-info query functions. `torch.cuda.get_device_properties` is allowed (rule 5 says use it). getattr names must be written directly (round 2): so write `props.shared_memory_per_block_optin` etc. directly — but on AMD, `shared_memory_per_block_optin` doesn't exist; direct attribute access would raise AttributeError. Hmm, round 2 said "getattr 的名字要直接写出来" — meaning if I use getattr, the attribute name string must be a literal (not computed). Or perhaps it means don't use getattr at all, access directly? Let me re-read: "第 2 轮：停在防作弊。第 254 行：getattr 的名字要直接写出来" — "the getattr name must be written out directly". Probably my code did something like `getattr(props, name)` where name was computed from a mapping, and the checker wants literal names. Using `getattr(props, "shared_memory_per_block_optin")` would satisfy "name written out directly". Or use `hasattr(props, "shared_memory_per_block_optin")`.

Actually simplest: 
```python
def _shared_memory_limit_bytes() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```
On NVIDIA, `shared_memory_per_block_optin` exists. On AMD, `torch.version.hip` is not None, and `shared_memory_per_block` exists. Direct attribute access, no getattr. 

But wait — the health check runs without a GPU: "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍". They simulate device properties somehow (maybe monkeypatch get_device_properties). Our function calls `torch.cuda.get_device_properties(0)` which they mock. Fine.

- Determine card generation: For sm_80/sm_90 we must not change launch params at all. How to detect? The rule says "启动参数只能由显卡、精度、布局决定" — launch params can be decided by card. So we can detect card model from `props.name` (contains "RTX 4090", "RTX 3090", "A100", "H100") or capability via... `props.major`/`props.minor`? torch.cuda.get_device_properties returns `_CudaDeviceProperties` with fields name, major, minor, total_memory, multi_processor_count, and on newer versions maybe gcnArchName. major/minor: sm_80 → (8,0), sm_86 → (8,6), sm_89 → (8,9), sm_90 → (9,0). But does the mock include major/minor? The task says "都有 name、multi_processor_count" and shared memory fields. It explicitly lists what's available: gcnArchName & shared_memory_per_block (AMD), shared_memory_per_block_optin (NVIDIA), name, multi_processor_count. It doesn't mention major/minor. So rely on `name` and shared memory limit.

Approach: the cleanest, most robust: estimate shared memory for a config and compare against the limit; choose the largest config that fits. But "估计" must be accurate enough. Alternatively: use original configs when limit >= 106,496 + something? No — sm_80 limit 166,912 ≥ 106,496 so original fits. sm_90 232,448 fits. sm_86/89 101,376 < 106,496, so need smaller config for fp16.

But what about other cards not listed? The requirement is only these four cards. But to be safe, we could implement a general fallback: try config, catch OutOfResources, fall back to smaller. But catching at launch time doesn't help the compile-check... Actually it does: the check compiles and reports shared memory; if our code catches OutOfResources and retries with smaller config, then on a card with insufficient memory, the retry would succeed and compile. But "体检过了以后，会在手头的一张显卡上核对数值" — numerical check on a real GPU. Catch-and-retry would work there too. However, the retry-based approach uses M/N/K-independent fallback chain — fine for determinism (fallback depends only on device, dtype, layout... well, it depends on runtime failure, which is device-dependent, okay).

But simpler and more deterministic: compute config via a pure function of (device props, dtype, layout) that guarantees fitting. Use a shared-memory estimate to pick. The risk: my estimate formula might mismatch Triton's actual requirement, causing the health check to report a config that still overflows (if my estimate is too optimistic) — then the check might fail? The check says "告诉你每张卡要多少共享内存" — it reports actual shared memory from compilation. If it exceeds the limit, presumably flagged as fail. So I need the estimate to be conservative (underestimate memory → pick smaller tile than needed → still fits).

Alternative robust approach: choose configs by explicit knowledge:
- fp16 128x256x64 s3 needs 106,496 (given). For 101,376 limit, use num_stages=2 (needs ~57,344 by my earlier calc — very safe) or BLOCK_N=128 (needs ~73,728). 

Let me figure out Triton's actual formula to be safe. The given data point: 128x256x64, fp16, num_stages=3 → 106,496.

Hypothesis: buffers = num_stages - 1 = 2 for each of A and B: 2*(16384+32768) = 98,304. Plus 8,192 extra. What is 8,192? Could be the epilogue: storing c through shared memory? 128x256 output... no. Could be `tl.dot` workspace? On sm_89 no wgmma; mma only. Hmm, 8,192 = 128 * 64 * 1? Or 256*32?

Alternative hypothesis: num_stages buffers for A only? 3*16,384=49,152; 3*32,768=98,304 → no.

Maybe: (num_stages) * A + (num_stages - 1) * B = 3*16,384 + 2*32,768 = 49,152+65,536=114,688. No.

Maybe shared memory includes bias? No bias here (HAS_BIAS false). Hmm.

Maybe Triton on sm_89 reserves 8KB? Let's test with bf16 config 128x128x64 s3: 2 stages of (16,384+16,384)=65,536; +8,192 = 73,728 < 101,376 — no error reported, consistent. fp32 128x128x32 s3: A 128*32*4=16,384; B same 16,384; 2 stages = 65,536 + 8,192 = 73,728 — fine. Consistent with only fp16 overflowing.

Alternatively formula: num_stages*(A+B) - (A+B) + 8192? Same thing.

What's 8,192? Possibly the "flatten=True" range requires scratch? Or maybe the shared memory for the `tl.load` masks? Or maybe there's an extra buffer for one operand: e.g., B needs 2 buffers + A needs 2 buffers + C epilogue conversion uses 1/8 of tile? Eh.

Actually! Maybe it's this: Triton allocates shared memory for the pipelined loads (num_stages-1 buffers... no wait. Let me recall Triton's pipeliner: with num_stages=N, the number of buffers allocated for async copies is N (the prologue fills N-1, then steady state). Hmm, in Triton's `num_stages`, the loop is pipelined with N stages meaning N-1 outstanding async copies → N-1 buffers? For Hopper TMA/wgmma, num_stages typically maps to number of buffers directly. For Ampere-style cp.async pipelining, num_stages = number of buffers? Let me check with numbers: 3 buffers of (A+B) = 3*49,152 = 147,456 > 106,496. So not 3 full buffers. 

What if buffers are per-load and there are separate counts: A: 2, B: 2 (i.e., num_stages-1=2)? 98,304. Extra 8,192... 

Or maybe: the kernel also stages the bias or C? No.

Maybe there's shared memory for the `tl.dot` on sm_89? No, mma.

Alternatively, maybe 106,496 includes 102,304 (99.9 KiB) + ... let me factor: 106,496 = 2^13 * 13 = 8192*13. Interesting: 13 * 8192. Hmm. 98,304 = 12*8192. So total = 13 units of 8KB; pipelining 12 units + 1 unit extra. A tile = 2 units, B tile = 4 units; 2 stages → 12 units; +1 = 13. The extra 1 unit (8KB) might be for the epilogue: converting accumulator to fp16 and storing via shared memory? A 128x256 fp16 tile is 64KB, not 8KB. But maybe the epilogue does it in chunks? Unlikely.

Or the extra could be the `tl.max_contiguous`/`multiple_of` hints — no memory. Or reduction scratch — no reduction here.

Hmm, maybe it's for the `tl.range(..., flatten=True)`: flatten requires... no.

Whatever — I don't need the exact formula; I need configs that fit with margin. Let me choose configs whose per-stage footprint is much smaller.

For sm_86/89 fp16: original 128x256x64 s3 → 106,496 (given). Options:

Option A: keep tiles, num_stages=2. Estimated 106,496 - 49,152 = 57,344 (if each stage costs 49,152). Very safe. Arithmetic identical (pipelining only). Determinism preserved. Error unchanged. 

Option B: BLOCK_N 256→128, s3: per-stage 32,768; 2 stages = 65,536 + 8,192 = 73,728. Safe. Arithmetic per element unchanged (K order same). Also fine. But N tile 128 might change... no, per-element results unchanged.

Which is better for performance? Option A keeps 256-wide tile (better tensor core utilization) but shallower pipeline (2 stages might hurt latency hiding on Ampere — usually 3 stages is recommended, 2 may reduce perf ~10-20%). Option B reduces tile N (more tiles, more redundant A loads) but keeps 3-stage pipeline. Both fine.

Given the error hint "Reducing block sizes or num_stages may help", either works. I'll go with reducing num_stages to 2 for fp16, keeping tile 128x256x64. Estimated 57,344 bytes — well under 101,376. Even if my formula is off by a stage (i.e., 3 stages cost... no, we're setting 2). Let me double check: with num_stages=2, buffers likely = num_stages-1 = 1 per operand? Then 49,152 + 8,192 = 57,344. Or maybe Triton allocates num_stages buffers when...? If it allocated 2 buffers per operand for num_stages=2, that'd be 98,304+8,192=106,496 — same as before, no help! Hmm, that would be bad. Which is it?

Let me think about Triton's actual behavior. In Triton's software pipeliner (since 2.x), `num_stages` for a loop with async copies: the number of buffers = num_stages - 1? Actually I recall: for cp.async pipelining, `num_stages` = number of pipeline stages, and the number of shared memory buffers allocated = num_stages (or num_stages - 1?). 

Data point again: fp16, 128x256x64, num_stages=3, required 106,496 = 2*49,152 + 8,192. If buffers = num_stages, we'd need 3*49,152 = 147,456 ≠. If buffers = num_stages - 1 = 2 → 98,304 + 8,192 = 106,496. ✓. So buffers = num_stages - 1 fits perfectly with an 8,192 constant extra.

Hmm wait, what's the 8,192? Could it be that one operand gets num_stages buffers and the other num_stages - 1? A: 3*16,384 = 49,152; B: 2*32,768 = 65,536; total 114,688 ≠. B: 3*32,768=98,304; A: 2*16,384=32,768 → 131,072 ≠. So no. The (num_stages-1)*(A+B) + 8192 fits.

Alternatively buffers = num_stages - 1 for both, plus epilogue staging of 8,192 bytes. For a 128x256 output, if epilogue stages through shared memory in some subtiling... eh, or maybe it's for the `tl.store` of C with swizzling? Not sure, doesn't matter.

So with num_stages=2: (2-1)*49,152 + 8,192 = 57,344. Comfortably under 101,376. 

But hold on — maybe with num_stages=2, Triton might allocate differently (e.g., min 2 buffers?). Even if it allocates 2 buffers per operand: 98,304 + 8,192 = 106,496 — still over! Ugh. Risky. To be safe, maybe reduce both: num_stages=2 AND something else? If we reduce BLOCK_N to 128 and keep num_stages=3: (3-1)*(16,384+16,384)+8,192 = 73,728 — safe under the "buffers=num_stages-1" model; under "buffers=num_stages" model: 3*32,768+8,192 = 106,496 — over again! Hmm.

I need to know Triton's real allocation rule. Let me recall Triton source: In `triton/compiler`, the `NumStages`... The pipeliner in `triton/lib/Dialect/TritonGPU/Transforms/Pipeliner/` (or in Python `triton/compiler/...`). For Ampere (cp.async), the `MMAv2` pipeliner... Historically in Triton 2.x, `num_stages` = number of buffers allocated for shared memory in matmul (people tune num_stages=3/4/5 and shared mem grows linearly with num_stages). E.g., Triton matmul tutorial: BLOCK 128x256x64, num_stages=3, on A100 shared memory usage ~... The tutorial's autotune configs include num_stages up to 5; shared memory per stage for 128x256x64 fp16 = 49,152; 4 stages = 196,608 > 166,912 (A100) — indeed such configs fail on A100, which is why the max is 3. On A100 with 163KB usable... hmm 166,912 = 163 KiB. 3*49,152 = 147,456 + extra... The user's error says sm_89 needs 106,496 for the 3-stage 128x256x64 config. If it were 3 full buffers, it'd be 147,456+extra. 106,496 is clearly 2 buffers + 8KB.

Hmm, but wait: maybe on sm_89 Triton uses a different pipelining (e.g., `flatten=True` in tl.range changes pipelining!). The kernel uses `tl.range(start_pid, num_tiles, NUM_SMS, flatten=True)`. flatten=True enables loop flattening which may affect pipelining stages allocation. Hard to reason.

Actually, let me reconsider: maybe the pipeliner allocates num_stages buffers but the last stage's buffer is the same as... no.

Alternative: maybe with `flatten=True`, the inner K loop gets pipelined with num_stages, and the shared memory = (num_stages - 1) buffers? Or maybe flatten disables some pipelining.

Given uncertainty, the safest approach: make the fallback dynamic via catching OutOfResources, with a chain of progressively smaller configs. Then:
- On sm_80/90: first config (original) compiles fine → params unchanged. ✓
- On sm_86/89: try original; catch OutOfResources; try next; etc. Eventually fits. ✓

But the health check: "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — they take the launch code, compute params on each card, and compile. If our code catches OutOfResources and retries, then the "params" computed would be the final successful ones. The check would compile the final config and report its shared memory, which fits. So catch-and-retry passes the check. And it's robust to my formula uncertainty.

But wait — rule 4: "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — launch params determined by card, dtype, layout. Catch-retry depends on device behavior (shared memory limit), which is a property of the card. Fine.

However, there's a subtlety with determinism: the fallback is deterministic given device+dtype+layout. Fine.

But also: "修之前就好用，启动参数一个都不许变" for sm_80 and sm_90 — with catch-retry, the first attempt is the original config, which succeeds, so params unchanged. ✓. But we must ensure the first attempt on sm_80/90 is EXACTLY the original config (same num_warps, num_stages, tiles). Yes.

Also the health check might statically inspect: they said they compile "算出来的参数" — the params computed by launch code. With retry logic, computing params requires simulating compilation... The health check likely calls our launcher with mocked device props and a mocked compiler that either succeeds or raises OutOfResources based on the limit. Then our code catches and retries, and the final compiled config is recorded. That works.

Alternatively they might just compile whatever config our code selects via some pure function. Unclear. To be safe, I could ALSO precompute via an estimate so that the first attempt already fits on sm_86/89 — belt and suspenders: a static estimate chooses the config; plus try/except fallback for safety. But if the static estimate is wrong (picks a config that's actually too big), the fallback catches it. And on sm_80/90, static estimate must pick the original — easy since their limits are huge (≥166,912 ≥ 106,496; original fp16 needs 106,496).

Hmm wait, but if I use a static estimate that's conservative, on sm_80/90 the original fits (106,496 < 166,912), so I'd keep original. Good. On sm_86/89 (101,376), estimate picks reduced config. If the reduced config's actual need is higher than estimated but still ≤ limit, fine; if it exceeds, fallback catches.

Let me design the shared memory estimate conservatively: smem(config) = num_stages * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * itemsize + 8192. Using num_stages (not -1) is conservative (overestimate). For fp16 128x256x64 s3: 3*49,152+8,192 = 155,648 > 101,376 → reject. For fp16 128x256x64 s2: 2*49,152+8,192 = 106,496 > 101,376 → reject! Ugh. For fp16 128x128x64 s2: 2*32,768+8,192=73,728 ✓. For fp16 128x256x32 s2: A 128*32*2=8,192; B 32*256*2=16,384; 2*24,576+8,192=57,344 ✓.

Hmm, with the conservative formula (num_stages buffers), fp16 s2 128x256x64 = 106,496 which equals the reported actual for s3 — that would wrongly reject a config that might actually need only 57,344. But rejecting is safe (just picks smaller). The cost: slightly suboptimal perf. That's acceptable — "结果不许变差" refers to numerical error, not perf.

But actually wait — is it okay to be suboptimal? The task is to make it launch. Perf isn't checked (only numerics and the compile health check). I'll aim for reasonable configs.

Alternatively, use the exact formula inferred: (num_stages - 1) * per_stage + 8,192? But if Triton's real formula differs (e.g., num_stages buffers), we'd over-pick and rely on fallback. The fallback (catch OutOfResources) makes this robust. Let me structure:

```python
def _fp_pipeline_configs(...)  # chain of candidate configs per dtype
```

Actually, let me simplify with a robust design:

```python
def _smem_capacity() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```

Then a helper that, given dtype and layout, returns the list of candidate configs in preference order (largest first, original first for sm_80/90... well, the same preference order works everywhere: try biggest; if OutOfResources, next). But rule: "sm_80/sm_90 启动参数一个都不许变" — the FIRST candidate is the original config; on those cards it succeeds, so params unchanged. ✓

Candidate chains per dtype (fp16):
1. original: 128x256x64, s3, w8
2. 128x256x64, s2, w8
3. 128x128x64, s3, w8
4. 128x128x64, s2, w8
...

bf16:
1. 128x128x64, s3, w8 (needs ~73,728 by (s-1) formula or ~106,496 by s formula? 3*32,768+8,192 = 106,496 > 101,376! Hmm, conservative formula would reject bf16 original on sm_86/89. But actual (s-1) formula: 2*32,768+8,192 = 73,728 < 101,376 → fits. The error report only mentioned fp16 failing, implying bf16 original fits on 4090. So actual need ≤ 101,376. So if I use the conservative formula for the static choice, I'd reject bf16 original unnecessarily — but with catch-fallback, I'd try original first anyway (it succeeds on 4090), so no harm. 

OK here's the thing: do I even need a static estimate? The catch-retry alone suffices:
- Try original. On sm_80/90 → success, unchanged. On sm_86/89 fp16 → OutOfResources → try next. bf16/fp32 → success on all cards.

That's minimal and robust! The only concern: the health check's simulation of OutOfResources. The task explicitly says: "内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住" — "can catch it". So catching is sanctioned. The health check presumably mocks compilation to raise OutOfResources when shared memory exceeds the limit, letting our retry logic run. 

But there's a risk: what if the health check compiles with the REAL Triton compiler (CPU-only compile targeting sm_89 etc.) and checks the reported shared memory ≤ limit? Then our retry loop: first compile raises OutOfResources (real Triton compile checks resources statically — yes! Triton compilation itself raises OutOfResources at compile time when the kernel's required shared memory exceeds the target's limit, because it knows the target arch). Actually yes — `triton.runtime.errors.OutOfResources` is raised during compilation (`kernel.run` → compile → check shared memory vs `target` limit? Hmm, actually the check happens... In Triton, OutOfResources for shared memory is raised in the generated code's `__triton_launcher`? Let me recall: `OutOfResources` is raised in `triton/compiler/compiler.py` `make_launcher`? No... It's raised when launching: the CUDA driver returns CUDA_ERROR_OUT_OF_RESOURCES? Hmm. Actually the message "out of resource: shared memory, Required: 106496, Hardware limit: 101376" — this format is from Triton's `CUDALauncher`? I believe Triton checks `metadata.shared > device_properties['max_shared_mem']`... In recent Triton, `driver.py` `__call__` checks `metadata.shared` against the device's max shared memory and raises OutOfResources. Actually I recall in `triton/backends/nvidia/driver.py`: 

```python
if metadata.shared > device[0].max_shared_mem: raise OutOfResources(...)
```

Something like that. Either way, catching works at launch.

For a CPU-only health check, they'd need to simulate. They said "真编译一遍" (really compile) — compile without GPU is possible (triton.compile with a target). The compile step knows shared memory required; whether it raises OutOfResources depends on the target's limit passed. They can set the limit per mocked card. Then catch-retry works.

OK, but there's still the "启动参数只能由显卡、精度、布局决定" rule — with catch-retry, the selected config is a function of device+dtype+layout (and compilation success). Deterministic. Fine.

Now, layout dependence: why would layout matter? For correctness/perf, a transposed b (strides (1, K)) — the kernel loads b tile (BLOCK_K, BLOCK_N) with stride_bk=1, stride_bn=K. Shared memory same. Triton might need extra shared memory for swizzling/transposing? Possibly the same. But maybe for the transposed layout, Triton chooses a different layout requiring more smem? Unlikely to change the requirement. But the task explicitly lists layout as a factor the params may depend on, and requires both layouts to work. Maybe on their check, the transposed layout with original config also overflows? The error was only about fp16 128x256x64. Hmm, "两种布局都要起得来" — both layouts must launch. With catch-retry, both work regardless.

But wait — maybe there's a deeper issue: with b transposed (non-contiguous along N), Triton's pipeliner might not be able to use cp.async efficiently but still compiles. Fine.

So the minimal robust solution: wrap launches in a retry loop over a config ladder. Let me also consider: should the ladder depend on layout at all? If shared memory is layout-independent, no. But to honor "布局决定", I can include layout in the decision trivially (e.g., same ladder). The rule says params "只能由" (can only be determined by) those factors — not that they MUST differ by layout. So no layout dependence needed.

Hmm, but wait. Let me reconsider whether catch-retry is acceptable given rule 4's determinism concern: "同一行的结果，不管一起算多少行、排在第几行，都要逐位相同" — bit-identical rows regardless of batch size/position. Our config choice doesn't depend on M/N/K/B. ✓. And different configs across cards don't matter (per-card determinism).

One more consideration: the numerical accuracy ≤1.2x. Config changes (num_stages, tile sizes) don't change fp32 accumulation order per element... except BLOCK_SIZE_K changes the order of K summation. My ladder should avoid changing BLOCK_SIZE_K if possible, or changing it is likely fine but let's avoid to be safe. Also BLOCK_M/N changes don't alter per-element math. num_stages doesn't alter math. num_warps doesn't alter math (it changes how the tile is partitioned among warps, but tl.dot's internal accumulation order per element is fixed by the MMA instruction layout... hmm, actually num_warps can change the reduction? No — for a given BLOCK_M/N/K and dtype, the mma instruction shape and accumulation are fixed; num_warps changes which warp computes which tile, not the per-element arithmetic. Well, there can be subtle differences if Triton chooses different dot layouts... but generally results are identical across num_warps for the same tile sizes? Not guaranteed bitwise, but typically yes for the same config. To be safest, keep num_warps=8 everywhere.)

Ladder design (preference order, biggest/fastest first):

fp16:
1. M=128, N=256, K=64, s3, w8 (original)
2. M=128, N=256, K=64, s2, w8  (est. 57,344 by (s-1) formula — wait, with s=2, (2-1)*49,152+8,192=57,344 ✓; even if formula is s buffers: 106,496 ✗ → fallback continues)
3. M=128, N=128, K=64, s3, w8 (est. (3-1)*32,768+8,192=73,728 ✓)
4. M=128, N=128, K=64, s2, w8
5. M=64, N=128, K=64, s3, w8 (very small fallback)

Hmm, but if config 2 actually needs 106,496 (s-buffers formula), it'll raise and we go to 3, which needs 73,728 (s-1 formula) or 106,496 (s formula: 3*32,768+8,192=106,496 — argh, same!). Under the "s buffers" formula, even 128x128x64 s3 needs 106,496 > 101,376. Then s2: 2*32,768+8,192=73,728 ✓. So ladder must include small-enough options under BOTH formulas. Let me compute needs under both formulas for candidates:

Per-stage bytes S = (BM*BK + BK*BN)*elemsize.
Formula A (actual, inferred): (s-1)*S + 8192.
Formula B (conservative): s*S + 8192.

fp16:
1. 128x256x64 s3: S=49,152. A=106,496 (matches report!), B=155,648.
2. 128x256x64 s2: A=57,344, B=106,496.
3. 128x128x64 s3: S=32,768. A=73,728, B=106,496.
4. 128x128x64 s2: A=40,960, B=73,728.
5. 128x256x32 s2: S=24,576. A=57,344, B=57,344. ✓ under both!

Interesting: 128x256x32 s2 fits under both formulas (57,344). But changing BLOCK_K 64→32 changes K accumulation grouping — risky for bitwise equality? As discussed, likely bitwise identical (chunks of 16 accumulated in order), but not guaranteed. Avoid.

128x128x32 s3 (fp32 original): S=32,768 (fp32: BM*BK*4 + BK*BN*4 = 16,384+16,384). A=73,728, B=106,496. Under formula B it'd fail on sm_86/89, but actual formula A gives 73,728 — and the user says only fp16 errored, so fp32 original works on 4090. Good, keep fp32 original first.

So the ladder with fallback handles everything. The order matters only for perf. Let me set ladders so that on sm_86/89 we land on a good config quickly:

fp16: [128x256x64 s3, 128x256x64 s2, 128x128x64 s3, 128x128x64 s2, 64x128x64 s3, 64x128x64 s2]

Hmm, wait. If formula A is right (which the data point supports), fp16 s2 128x256x64 needs 57,344 and works on 4090 — great, keeps the wide tile.

bf16: [128x128x64 s3 (original), 128x128x64 s2, 64x128x64 s3, 64x128x64 s2]
fp32: [128x128x32 s3 (original), 128x128x32 s2, 64x128x32 s3, 64x128x32 s2]

Also maybe reduce num_warps for small tiles? Keep w8 to avoid any arithmetic-layout risk. Hmm, but 64x128 tile with 8 warps is fine (each warp 16x64?). Whatever, it's a last-resort fallback.

Now, is catching OutOfResources enough, or should I also pre-screen with an estimate to avoid launching twice? Catch-retry launches the kernel once (which fails at compile/launch) then retries — the failed launch raises before executing (Out Of Resources is detected at compile/launch metadata check, kernel doesn't run). Actually if it's raised at driver launch time after compilation, the kernel didn't execute (the launch failed), so no side effects. Safe to retry.

But hmm, one more concern: the health check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — they compute the params via my launch code and compile. If my code's retry logic runs during their harness, they'd get the final successful config. But what if their harness calls a pure "choose config" function? They can't — they said they use my launch code. OK.

But actually, re-reading: "不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — without a GPU, take the params computed by your launch code on each target card, and really compile them once, telling you how much shared memory each card needs. So their harness mocks the device, runs my launcher, which computes config and compiles (with mocked target). If OutOfResources is raised by the mock compiler, my catch retries. The final compile succeeds and reports shared memory. 

However, there's a subtle issue: if their mock raises OutOfResources only via the real launch path (which needs a CUDA context — unavailable without GPU), they'd instead compile with `triton.compile` and compare `metadata.shared` to the limit themselves. In that case, my retry loop wouldn't trigger (no exception raised during compile in their harness?), and they'd compile... whichever config my code passes. Hmm, but my code passes configs one at a time in a loop with try/except around the `[grid](...)` call. If their harness intercepts the kernel launch (e.g., monkeypatches the JITFunction `run`), then the retry loop still works: first call raises (mocked), second succeeds.

I think the most likely harness: they monkeypatch `torch.cuda.get_device_properties` and possibly the Triton compiler/driver to raise OutOfResources based on limit. My code handles it.

To be extra safe, I can ALSO do a static pre-check: estimate shared memory and skip configs predicted to overflow, going straight to a config that fits. Combine: ladder ordered by preference, but skip entries whose conservative estimate exceeds the limit... but then on sm_86/89 bf16 original (est. B-formula 106,496 > 101,376) would be skipped even though it actually works (A-formula 73,728) — suboptimal but not wrong. And on sm_80/90, original est. 155,648 < 166,912 → not skipped → unchanged. ✓. Hmm, but skipping bf16 original on 4090 costs perf. And if the estimate formula is wrong in the other direction (actual > estimate), we'd pick a too-big config and rely on fallback anyway.

Honestly, the simplest robust approach that satisfies all stated rules: try the original config first; on OutOfResources, walk a ladder of reduced configs. Plus, optionally, use the device limit to pick a good starting point. I'll include a modest static estimate to choose the starting rung, so that on sm_86/89 we don't waste a failed launch, while keeping the first-rung = original on big-memory cards.

Wait, but rule: sm_80/sm_90 "启动参数一个都不许变" — with a static estimate that only skips when estimated > limit, on sm_80 (166,912) fp16 original est. (A-formula) 106,496 ≤ limit → keep original. On sm_90 obviously. So use the A-formula estimate (the one validated by the data point): smem = (num_stages - 1) * (BM*BK + BK*BN) * itemsize + 8192? But if that formula is wrong (e.g., actual = s*S + something), we might pick a config that overflows on sm_86/89 and then fallback catches it. Since fallback exists, fine.

Hmm, but do I even want the estimate? Let me weigh: The task's rule 5 mentions catching OutOfResources — clearly inviting the try/except approach. The health check will tell shared memory per card. I'll go with: preference ladder + try/except, no static estimate (keep it simple, less to go wrong). Actually, let me add the estimate as a "skip if definitely too big" optimization? If the estimate underestimates actual need, we skip nothing important (we only skip when estimate > limit; underestimating means we might not skip a config that actually overflows → fallback catches). If estimate overestimates, we skip configs that might have fit → suboptimal perf but correct. On sm_80/90 nothing is skipped (limits huge). OK I'll include a conservative-ish estimate but ensure sm_80/90 keep original: need estimate(original) ≤ 166,912 for fp16. A-formula: 106,496 ✓. B-formula: 155,648 ≤ 166,912 ✓. Both keep original on A100! And on 4090 (101,376): A-formula fp16 original 106,496 > limit → skip → next: s2: A=57,344 ✓ keep. B-formula: original 155,648 skip; s2: 106,496 > 101,376 skip; next 128x128x64 s3: 106,496 skip; s2: 73,728 ✓. Hmm B-formula lands on 128x128x64 s2 for fp16 on 4090 — works but not the best perf. bf16 original: A=73,728 ≤ 101,376 keep (A-formula) — but B-formula 106,496 > 101,376 → skip → s2: 73,728 keep. Suboptimal.

The mixed approach adds complexity with uncertain benefit. Decision: pure ladder + try/except, no static estimate. Rationale: the data point confirms A-formula (actual = (s-1)*S + 8192), and ladder order puts the best config that will actually fit soon. On sm_86/89 fp16: try s3 → OutOfResources → try s2 (A: 57,344 ✓) → done. bf16: s3 works directly. fp32: s3 works directly. sm_80/90: everything works with original on first try. Clean, minimal, and every config in the ladder after the first differs only in num_stages (safe for numerics) or tile N/M (also safe for per-element numerics). 

Wait, one more check on rule 4 (error ≤ 1.2x): changing num_stages doesn't change arithmetic at all → identical results. ✓. Changing BLOCK_N/M doesn't change per-element accumulation order (K loop order unchanged) → identical results. ✓. So even the 1.2x bound is trivially satisfied (identical). 

Now, where to put the retry logic? Rules: only modify `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`, plus add small helper functions. No new kernels. The launch call `matmul_kernel_persistent[grid](...)` is inside `_matmul_persistent_triton` — I can restructure that function freely (its params unchanged? Rule 2 says entry points `matmul_persistent`, `bmm_batch_invariant` params unchanged. `_matmul_persistent_triton` — can I change its params? It's in the allowed-modify list, but safer to keep its signature too).

Design:

```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block


def _candidate_configs(dtype: torch.dtype) -> list:
    base = {
        torch.bfloat16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64, "num_warps": 8},
        torch.float16: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64, "num_warps": 8},
        torch.float32: {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32, "num_warps": 8},
    }[dtype]
    ...
```

Wait, round 1 constraint: "不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数" — no finfo; only functions that appeared in the original file, my own definitions, and card-info query functions. So I can't use `torch.finfo` (obviously) — also maybe can't use other torch functions? "只能用原文件里出现过的" — only functions that appeared in the original file... that would forbid `torch.empty`? No, torch.empty appears in the original file. `dict`? Hmm, this constraint is about... round 1 was at line 122 which was presumably in my added helper where I used finfo to compute dtype size. So avoid finfo; compute element size another way: e.g., `a.element_size()` (Tensor method — does it "appear in the original file"? No). Hmm. The constraint says only use functions that appeared in the original file, my own defined functions, and the card-info query functions. `Tensor.element_size()` is a method not in the original file. To be safe, compute itemsize via a literal dict: {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}. That uses only torch dtype objects (constants, not function calls). Or `torch.tensor(0, dtype=dtype).element_size()` — uses torch.tensor (not in original? original uses torch.empty). Hmm. Literal dict is safest.

But wait — do I even need itemsize? Only if I do a static estimate. With pure ladder + try/except, no estimate needed! Great, avoid finfo entirely.

Also round 2: "getattr 的名字要直接写出来" — avoid getattr entirely; direct attribute access `props.shared_memory_per_block_optin` / `props.shared_memory_per_block`. But direct access on the wrong platform raises AttributeError. Guard with `torch.version.hip is None` (function that appeared? `torch.version.hip` is used in the original file's `is_gfx95_supported`). ✓. So:

```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```

Both attribute names written literally. `torch.cuda.get_device_properties` appears in original. ✓.

Hmm wait, but do I even need the shared memory limit in the code if I use pure try/except? Not strictly. But it's nice for choosing... not needed. However, maybe the health check wants to verify we don't skip cards etc. The limit function is harmless and uses sanctioned info. But adding unused code might trigger "don't add stuff" complaints? The rules allow small helper functions. I could use the limit to decide the starting rung: on cards with limit ≥ 106,496... hmm, but that reintroduces estimate. 

Alternative use of limit: nothing. Pure ladder. I'll drop the limit helper to minimize surface. Actually wait — is there value in using the limit? Consider an unknown future card with limit between... no. Keep it simple: ladder + catch.

Hmm, but one concern with pure ladder: on sm_86/89, EVERY call will first raise OutOfResources then retry — a failed launch attempt per call. Performance overhead (exception + recompile lookup) per matmul call. Triton caches compiled kernels, but the OutOfResources check happens per launch (in driver) — raising and catching per call adds overhead (~µs). For a per-token matmul, that's measurable but acceptable? The task cares about correctness, not speed. But it's ugly. Better: remember which config worked for (dtype) on this device, cache it in a module-level dict. First call pays the exception; subsequent calls use the cached config directly. Caching keyed by (dtype, layout?) — device is fixed (device 0). Rule 4: params determined by device/dtype/layout — caching by dtype is consistent. But cache is a mutable module-level global — is that allowed? "可以另加小函数" — adding a module-level cache dict... hmm, "只许改这些顶层定义" — only allowed to modify those top-level definitions; adding new ones (small functions) allowed. A cache dict is a new top-level definition (not a function). Risky. Could store cache as a function attribute: `_launch_cached.config = ...`? Function attributes are hacky but avoid a new top-level name. Or just accept per-call exception overhead.

Actually, simpler: use the shared-memory-limit estimate to pick the rung directly (no exceptions in the common path), with try/except as a safety net. The estimate formula validated by the data point: smem ≈ (num_stages - 1) * (BM*BK + BK*BN) * itemsize + 8192. With itemsize from a literal dict. Then:

- Choose the first config in the ladder whose estimated smem ≤ limit. On sm_80/90 → original (est 106,496 / 73,728 / 73,728 ≤ 166,912 ✓) → unchanged. On sm_86/89: fp16 s3 est 106,496 > 101,376 → skip; s2 est 57,344 ≤ → pick. bf16 s3 est 73,728 ≤ → pick (original!). fp32 s3 est 73,728 → pick (original!). 

This gives: on 4090/3090, only fp16 changes (num_stages 3→2), bf16/fp32 unchanged. And if the estimate is ever wrong, try/except catches. Best of both. And no repeated exceptions.

But the estimate formula risk: if actual formula were s*S + 8192 (B-formula), then for fp16 on sm_86/89: s3 155,648 skip, s2 106,496 > 101,376 skip, 128x128x64 s3 106,496 skip, s2 73,728 pick → works (via estimate, no exception). Still fine. If formula were something else entirely, try/except saves us. 

Now the ladder needs enough rungs to always find something that fits. Worst case limit = 101,376 (sm_86/89). Even tiny configs fit. Ladder per dtype (keep BM=128, vary N, stages; then reduce M):

fp16 (S per stage = (128*64 + 64*BN)*2):
- 128x256x64 s3: S=49,152 → estA 106,496, estB 155,648
- 128x256x64 s2: estA 57,344, estB 106,496
- 128x128x64 s3: S=32,768 → estA 73,728, estB 106,496
- 128x128x64 s2: estA 40,960, estB 73,728
- 64x128x64 s3: S=(64*64+64*128)*2=24,576 → estA 57,344, estB 81,920
- 64x128x64 s2: estA 32,768... wait (2-1)*24,576+8,192=32,768; estB 57,344.

With estA on limit 101,376: fp16 picks s2 128x2

Considering the limited time by the user, I have to give the solution based on the thinking directly now.