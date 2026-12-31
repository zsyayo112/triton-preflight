The previous round passed everything. Let me re-verify the shared memory math for each target card.

Let me check the ladder logic.

`_smem_budget_bytes()` = limit - 4096.

For gfx950: limit = 163840, budget = 159744.
For others: limit = 65536, budget = 61440.

Now compute the base configs.

bf16 base: BM=128, BN=128, BK=64, stages=3, itemsize=2.
Pipeline bytes = 3 * (128*64 + 64*128) * 2 = 3 * (8192+8192)*2 = 3*16384*2 = 98304. Budget 61440 → doesn't fit. Good, that matches the error (99328 required ≈ 98304 + 1024).

Ladder iteration order: num_stages in (3,2,1); block_n in (base BN, 128, 64, 32); block_k in (base BK, 64, 32, 16).

For bf16 on 64 KiB cards:
- stages=3: block_n=128, block_k=64 → 98304 > budget, skip. block_k=32 → 3*(128*32+32*128)*2 = 3*(4096+4096)*2=49152 ≤ 61440 → fits! First ladder entry: {BM=128, BN=128, BK=32, stages=3}. smem = 49152. Plus Triton's ~1KiB overhead → 50176, well under 61440. Good.

fp16 base: BN=256, BK=64, stages=3 → 3*(128*64+64*256)*2 = 3*(8192+16384)*2 = 3*24576*2 = 147456. Doesn't fit.
- stages=3, block_n=256, block_k=64: no. block_k=32: 3*(128*32+32*256)*2 = 3*(4096+8192)*2 = 3*12288*2 = 73728 > 61440. no. block_k=16: 3*(128*16+16*256)*2 = 3*(2048+4096)*2 = 3*6144*2 = 36864 ≤ budget → fits. First entry: BN=256, BK=16, stages=3.

Hmm, BK=16 with stages=3. Is BLOCK_SIZE_K=16 valid for tl.dot? For fp16/bf16, minimum K for the dot is 16, which is allowed. On AMD CDNA, mfma instructions require K=16 for fp16... actually for bf16/fp16 the mfma is m16n16k16 or similar. Triton should handle BK=16. It's legal.

Actually wait — is there a concern about performance? The task says "结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍" — only error, not perf. Actually error: smaller BK means more accumulation steps but accumulator is fp32 throughout, so error is actually fine/better (more fp32 additions... actually accumulating in fp32 sequentially, error grows slightly with more steps but the error tolerance is about fp64 reference; more steps of fp32 accumulation → slightly more error but negligible, ~1e-7 relative). Fine.

Next: block_n=128 (dup with base? base BN=256 for fp16, so 128 is new): stages=3, BN=128, BK=64: 3*(128*64+64*128)*2 = 98304 > 61440 no. BK=32: 49152 fits. etc. But the first entry already fits so we use BK=16/BN=256.

Hmm, but is BN=256 with BK=16 going to fit in registers? BLOCK_M=128 x BLOCK_N=256 accumulator fp32 = 32768 floats per block, with 8 warps = 256 threads → 128 registers per thread just for the accumulator. That's over the 256 register limit? 128 registers for accumulator plus operands. Might spill or fail with OutOfResources for registers? Hmm, on AMD, register limit is 256 per thread (VGPR). Triton might report OutOfResources for... actually the OutOfResources exception for shared memory is what we saw. For registers, Triton/ROCm typically just spills (no error). Actually ptxas can error "register limit exceeded" but Triton on AMD... Hmm.

But note the original upstream fp16 config is BM=128, BN=256, BK=64, stages=3, num_warps=8 — that's the same accumulator size (128x256 fp32 = 32768). So on NVIDIA that config works with 8 warps (that's from a tuned config, and on NVIDIA 128x256 fp32 acc with 8 warps = 128 regs/thread which is what the config targets). So register pressure is the same as the original config; it's fine. The only change is BK and stages.

Actually wait, hold on: with BK=16 and stages=3, smem = 36864, fine.

fp32 base: BM=128, BN=128, BK=32, stages=3, itemsize=4 → 3*(128*32+32*128)*4 = 3*(4096+4096)*4 = 3*8192*4 = 98304 > 61440. Doesn't fit.
- stages=3, BN=128, BK=32: 98304 no. BK=16: 3*(128*16+16*128)*4 = 3*(2048+2048)*4 = 3*4096*4 = 49152 ≤ 61440 → fits. First entry: BN=128, BK=16, stages=3.

Is BK=16 valid for fp32 tl.dot? tl.dot with fp32 inputs — by default Triton uses tf32 for fp32 inputs (input_precision default is "tf32" on NVIDIA, and on AMD... for fp32, `tl.dot` with fp32 → allowed? In Triton, fp32 dot requires input_precision; default allow_tf32. On AMD CDNA, tf32 isn't native for fp16 era... gfx90a supports bf16. For fp32, Triton typically does FMA fallback or tf32 via v_dot? Actually Triton on AMD supports fp32 dot with "tf32" emulated? Hmm.

But that's the original config's behavior — original fp32 config is BK=32 with the same dot. Changing BK from 32 to 16 doesn't change validity of fp32 dot. tl.dot with fp32 and BK=16: is there a minimum? For tl.dot, the constraint is typically M,N ≥ 16 and K ≥ 16 for fp16/bf16 (mfma k=16). For fp32 FMA-based dots, no minimum K beyond 1? Actually Triton requires the shapes to be at least 16x16x16 generally. BK=16 is fine.

Hmm, but one concern: with fp32 and BLOCK_K=16, the dot might be less efficient but that's OK.

Now, wait. Is there an important subtlety: does the ladder's ordering break batch invariance? No, the config depends only on dtype and GPU.

Another concern: determinism/bitwise equality across different configs — not relevant since config is fixed per dtype/GPU.

Now, the deeper question the reviewer asks: "请再核对一遍每张目标卡、每种精度和布局的共享内存" — layouts: b contiguous vs b transposed view. The smem estimate `_pipeline_smem_bytes` assumes BK*BN for b tile regardless of layout, which is right since b is loaded as (BK, BN) either way.

But wait — is there a layout-dependent issue? For a transposed b view (nn.Linear weight: weight shape (N, K), used as b with shape (K, N) being weight.t() → strides (1, K)), the load of b tile is strided along N. Triton handles this. Smem usage same. So no issue.

Hmm, but hold on. There's another consideration: on AMD, Triton may allocate additional LDS for the "shared memory" of the dot operands plus possibly swizzling padding. The margin is 4096 bytes which should cover ~1 KiB observed overhead. Fine.

But wait — a bigger question: is `_fits_smem` accurate enough that the first fitting config actually launches? For the bf16 case: first entry smem 49152 + overhead ~1024 → 50176 < 61440. Good. And even if it fails, the ladder continues to next candidates and eventually the fallback (stages=1, BN=32, BK=16): smem = 1*(128*16+16*32)*2 = 1*(2048+512)*2 = 5120 bytes. That fits everything. Good.

Hmm, but the fallback also isn't checked for fitting... 5120 fits.

Now, does the ladder ever produce a config that fails for a reason other than smem (e.g., invalid shape) and thus wastes? Not important.

Now, one important thing to double check: gfx950 (MI350X) has 163840 limit → budget 159744. Base bf16 config was overridden for gfx95: BM=128, BN=64, BK=128, stages=3, num_warps=8, matrix_instr_nonkdim=16. smem = 3*(128*128 + 128*64)*2 = 3*(16384+8192)*2 = 3*24576*2 = 147456 ≤ 159744 → fits, used as-is. Good, "修之前就好用" preserved for gfx950.

But wait: `matrix_instr_nonkdim` — is that a valid kwarg for the kernel launch? In newer Triton, extra kwargs like `matrix_instr_nonkdim` are passed... Hmm, in Triton, unknown kwargs to a kernel launch get treated as... Actually in the JITFunction.run, extra kwargs not in the signature are passed to the compiler? Let me think: Triton's JITFunction.run accepts `**kwargs` and passes them to the backend options? Actually there's a mechanism: `triton.runtime.jit.JITFunction.run(*args, grid, warmup, **kwargs)` where kwargs includes constexprs and options like num_warps, num_stages, and also backend-specific options. In Triton 3.x, `matrix_instr_nonkdim` is indeed an AMD-specific option (used for mfma). Hmm, but it was in the original file, and the task says gfx950 worked before and "启动参数一个都不许变" — wait, that rule says "启动参数一个都不许变"? Let me re-read: "gfx950（Instinct MI350X），Triton 3.9.0，共享内存上限 163,840 字节。修之前就好用，启动参数一个都不许变". Hmm, ambiguous — I think it means: don't change launch parameters... but the whole task is about changing block sizes. Hmm. Maybe it means the gfx95 special-case config (measured on MI350X) must be preserved. Actually it more likely means "don't change [the launch behavior on gfx950]" i.e., gfx950's config must remain as is. With my analysis, gfx950's base bf16 config fits within 159744 budget, so the first ladder entry is the base config unchanged.

But careful: the ladder includes `matrix_instr_nonkdim` key in the config dict (copied via dict(base)), and it's passed as **config. That's fine, preserved.

Wait — one issue: `_pipeline_smem_bytes` doesn't account for `matrix_instr_nonkdim`, fine.

Now also check the fp16 and fp32 on gfx950: budget 159744.
- fp16 base: 147456 ≤ 159744 → fits, first entry = base config unchanged.
- fp32 base: 98304 ≤ 159744 → fits, unchanged.
Good, gfx950 completely unchanged behavior.

Now, on gfx942 (MI300X) with 65536 limit: the base bf16 (128x128x64, stages 3) = 98304 → doesn't fit either. Hmm, but the file says "修之前就好用" only for gfx950. The problem statement says on 64 KiB cards the kernel fails at launch. gfx942 has 65536 → also fails → ladder fixes it. Good.

Hmm wait, but on MI300X, gfx942, the upstream SGLang config works? Actually gfx942's LDS per block max is 64KB. The config with 98KB LDS would fail. Whatever — our ladder handles it.

Now, is there a subtlety: does the ladder's first-fitting config for bf16 on 64 KiB = BM128/BN128/BK32/stages3 use 49152 bytes. But Triton on AMD might also need LDS for reductions? No reductions here. OK.

Now consider a potential issue: BLOCK_SIZE_K=16 for fp32 — is `tl.dot` with fp32 and K=16 going to compile? Let me think harder about AMD fp32. In Triton, `tl.dot(a, b)` where a,b are float32: on the AMD backend, the DotOpLowering for f32 → it may use "FMA" lowering (since no mfma for f32 except on gfx90a? no). Actually AMD's mfma supports f32 accumulate with f16/bf16/i8 inputs. For f32 inputs, there's no mfma; Triton lowers to FMA loop. That works with any block sizes ≥ 1? Probably requires 16x16 output at least, which we have (128x128). K=16 is fine.

Actually, hmm: does Triton require K ≥ 16 for tl.dot? The check in Triton semantics: "Default expected shape is (M, K) x (K, N)" and there's an assertion that shapes must be ≥ 16 in each dim? In `triton/language/semantic.py`, dot checks `assert a.shape[-1] >= 16` maybe? Let me recall: there's a check that M >= 16, N >= 16, K >= 16 for dot. Yes, I believe Triton requires all dims ≥ 16 for tl.dot. BK=16 satisfies that.

So all good.

Now — one more consideration: the fp16 first entry has BN=256 and BK=16 with stages=3: smem = 36864. But also the a-tile: BM*BK*itemsize = 128*16*2 = 4096 per stage; b-tile 16*256*2 = 8192 per stage; total per stage 12288, ×3 = 36864. Fine.

Now let me reconsider whether the ladder's first-fit is "reasonable" performance-wise but that's not graded.

However, there might be an issue with num_stages and flatten=True in tl.range — no.

Another consideration: the exception catch. `_out_of_resources()` returns () if attribute missing — then `except ()` catches nothing, fine (no OutOfResources raised then anyway).

But wait: the retry loop catches OutOfResources which happens at launch/compile time. Triton compiles lazily; OutOfResources raised at first launch. Good.

Now, the question about "起不起得来" — is there something I've missed regarding the actual reported error "Required: 99328"? 98304 + 1024 = 99328. So overhead is exactly 1024 bytes. Budget margin 4096 covers it. Good.

For the bf16 first entry: 49152 + 1024 = 50176 ≤ 65536. ✓.
fp16: 36864 + 1024 = 37888 ✓.
fp32: 49152 + 1024 = 50176 ✓.

Hmm, but wait: for fp32, does Triton's pipelining allocate smem for fp32 operands as 4 bytes each? Yes.

But actually — there's a subtlety on AMD: Triton on CDNA may use "buffer load" and LDS swizzling requiring power-of-two padding. With BK=16 and itemsize=4, the b tile row is 16 floats = 64 bytes; swizzle patterns might pad. The 4096 margin should cover.

Actually, hmm, let me reconsider more carefully: could there be an additional LDS requirement when the operand is not contiguous in the "fast" dimension? For the transposed b view (stride_bn = K, stride_bk = 1), the load of b tile (BK, BN) is contiguous along K (stride 1) and strided along N. Triton's async copy / global load → LDS store. Size same. Fine.

Now, another potential failure: `num_warps` remains 8 in all configs. With BN reduced to 32 in fallback, 8 warps with 128x32 output = 4096 elements / 256 threads = 16 per thread. Fine.

So everything checks out. But hold on — the reviewer said "请再核对一遍每张目标卡、每种精度和布局的共享内存。确定就只回 FINAL". Previous round passed. I should double-check whether there's something subtly wrong that I should fix.

Let me carefully re-read the ladder function and the code as given for any bug.

```python
def _launch_ladder(base: dict, dtype: torch.dtype) -> list:
    itemsize = _dtype_itemsize(dtype)
    ladder = []
    for num_stages in (base["num_stages"], 2, 1):
        for block_n in (base["BLOCK_SIZE_N"], 128, 64, 32):
            for block_k in (base["BLOCK_SIZE_K"], 64, 32, 16):
                config = dict(base)
                ...
```

For bf16 base: BN base =128, BK base=64. Iteration: (3,128,64) no; (3,128,64)-dup? block_k tuple is (64, 32, 16): first 64 (dup, skipped by `config in ladder`? Actually (3,128,64) failed the fit test so it wasn't added; then block_k=32 → fits → added). Good.

Then next block_n=128 (same as base) → all configs duplicate → skipped. block_n=64: stages=3, BN=64, BK=64: 3*(128*64+64*64)*2 = 3*(8192+4096)*2 = 3*12288*2 = 73728 > 61440 no. BK=32: 3*(8192+2048)*2 = 3*10240*2=61440 ≤ 61440 → fits exactly! Nice. Etc. Ladder has plenty.

The dedupe `config in ladder` uses dict equality — fine.

Now, is the ladder list potentially long (up to 48 entries)? Fine.

One risk: for a card where the first-fitting config still fails to launch for a non-smem reason... covered by retry.

Another: The `_fits_smem` uses budget = limit - 4096. On gfx950, limit=163840 → budget 159744; base bf16 gfx95 config = 147456 fits. ✓

Now, hmm, what about a card where `shared_memory_per_block` might be reported as 0 or missing → `_smem_limit_bytes` returns 65536 default. Fine.

Now let me reconsider: is there any issue with the fp32 case on gfx950? The `_matmul_persistent_configs` gfx95 override only replaces bf16. fp32 base = 98304 ≤ 159744 ✓ unchanged.

One more: on gfx950, does `matrix_instr_nonkdim=16` with BN=64 still get used? Yes, first ladder entry is a copy of base including that key. ✓

Now let me also double check: `_launch_ladder` for gfx95 bf16: first entry = base with BN=64, BK=128, stages=3 → 147456 ≤ 159744 → fits → ladder[0] = base. ✓ Behavior unchanged on MI350X.

Hmm, but careful: is 147456 + 1024 = 148480 ≤ 163840 ✓.

Now, what about the bmm path: it uses the same base configs (its own dict), same ladder. Same math. ✓

Also for bmm with a transposed b (b is (B, K, N) view of (B, N, K) transposed) — same smem.

One thing: bmm's configs dict doesn't have the gfx95 special case, but that's original behavior; not to change.

Now, let me consider whether there could be a compile-time issue with BLOCK_SIZE_K=16 on AMD for bf16 with `tl.dot` — mfma requires k=16 for bf16/fp16 (v_dot_mfma with k=16? Actually for bf16 mfma on gfx90a/ggfx942: mfma_f32_16x16x16_bf16 exists; on gfx11/gfx12: wfma or v_dot). BK=16 fine.

For fp32 on AMD with input_precision default... In Triton 3.x, `tl.dot` default input_precision is "tf32" (from `TRITON_F32_DEFAULT`). On AMD, tf32 for f32 dot — hmm, does the AMD backend support tf32? There's `mfma_f32_..._xf32`? Actually AMD CDNA has no tf32; Triton's AMD backend may emulate tf32 by truncating to bf16 (there's "tf32x3"?). Hmm. But again — original config also uses fp32 dot with BK=32, and the task says only the launch fails due to smem. If fp32 dot compiles with BK=32 it compiles with BK=16 (both use the same lowering path, just different unrolled K). Actually wait: does Triton's dot lowering require K ≥ some multiple? For FMA-based dot, the K loop is over BK. For a tf32 path on AMD... it's the same regardless of BK value being 16 vs 32 (both ≥ 16, both multiples of anything relevant). Fine.

Hmm, but one thing worth double-checking: is there a minimum BLOCK_SIZE_K for the pipeliner / async copy on AMD? With BK=16 and itemsize 2, each row of the a tile is 32 bytes; LDS swizzling with 128-byte granularity might require padding... The reported overhead on gfx1151 was 1024 bytes total for a config with 98304 pipeline bytes. For smaller tiles the overhead could differ but 4096 margin is generous.

Actually hold on. Let me reconsider the possibility that the required smem on AMD is not simply stages*(A+B)*itemsize. The error says Required: 99328 = 98304 + 1024. Great, confirms the formula.

Now what about the fp32 case where Triton might store the fp32 tile as-is (4 bytes). Yes.

So my conclusion: everything is fine → reply FINAL.

But wait — the instruction says "能查的都过了以后会再问你一次，确定就只回 FINAL". Previous round already passed. I've re-verified. Let me do one more sanity check on a potential trap: the rule "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — the ladder only uses base config and dtype. ✓ And `grid` uses M,N but grid doesn't affect the K reduction order per row... hmm, actually does grid affect determinism? NUM_SMS is constexpr and the loop stride is NUM_SMS, and the tile decomposition is independent of grid. The mapping of tile_id → (pid_m, pid_n) is independent of the number of programs launched (start_pid ranges over grid, but each tile_id maps to exactly one tile, and the accumulation order within a tile is over k_tiles sequentially). So bitwise deterministic regardless of grid. ✓

Also `_compute_pid` uses `min(num_pid_m - first_pid_m, GROUP_SIZE_M)` — for the last group, tile decomposition uses `group_size_m` for modulo which can produce collisions... but that's original kernel code, unchanged, and it's the upstream behavior. Actually hmm, wait: there's a known bug in this Liger-style pid computation when the last group is smaller — but it's in the original kernel, not my concern (and it's "batch invariant" as long as deterministic — same inputs → same output; but duplicates could cause missing tiles... not my problem; can't modify kernel).

One more consideration: the requirement says the two entry points' signatures must not change — unchanged. And only allowed top-level definitions modified: I added `_dtype_itemsize`, `_smem_limit_bytes`, `_smem_budget_bytes`, `_pipeline_smem_bytes`, `_fits_smem`, `_launch_ladder`, `_out_of_resources` — these are "另加小函数", allowed.

Hmm, but "不许调用 insert"、"不许调用 finfo"、"getattr 的名字要直接写出来" were earlier complaints — the current file uses `try/except AttributeError` with direct attribute names (`props.shared_memory_per_block_optin`), no getattr, no insert, no finfo. ✓ And `_dtype_itemsize` uses a plain if. ✓

Everything passes. Answer FINAL.

Wait, but let me double check one more scenario that could actually break: what if on some card the first fitting ladder config triggers a *different* exception at compile time, e.g. shared memory over the *hardware* limit but the OutOfResources... no, we handle.

What about the scenario where `err = _out_of_resources()` returns a tuple `()` and `except err` — if OutOfResources exists, err is a class. Fine.

One last: could the ladder's chosen config be invalid because BLOCK_SIZE_N=32 with num_warps=8 on AMD... only in the fallback case, unlikely reached.

Also potential issue: does Triton require BLOCK_SIZE_M/N to be powers of 2 for tl.dot / arange? 128, 64, 32, 16 all powers of 2. ✓

FINAL.