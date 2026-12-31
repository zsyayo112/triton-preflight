We need to debug the failing cases: new tokens = 1, prefix 4095/4097, head 32x8x128, single request (batch 1).

Let's think. With Lq=1 (new=1), BLOCK_M = min(64, next_power_of_2(Lq)) = min(64, 1) = 1. Wait, BLOCK_M = min(64, next_power_of_2(1)) = 1. num_m_tiles = cdiv(1, 1) = 1. base_wgs = 1*1*32 = 32. prefix 4095, BLOCK_N=64, max_useful = 4095//64 = 63. target_wgs=384, splits = min(63, ceil(384/32)=12) = 12. SPLITS1=13.

Now in split kernel: chunk = (4095+12)//12 = 343 rounded up to multiple of 64 = 384. lo = split_id*384. For split 0..10, hi=min(lo+384,4095). Split 11: lo=4224 > 4095, hi=4095, empty range — fine, deno=0, e_max=-inf stored as -1e20. OK.

Problem: BLOCK_M=1. tl.dot with M=1? Triton requires M>=16 for MMA typically; but it may pad. Actually the failure: the reduce kernel. Let's check the reduce: deno==0 → no_kv. But rows where deno==0... For rows with mask_m false, e_max not stored → mask. Fine.

Hmm the errors are massive. With BLOCK_M=1, the split kernel: `mask_m = (cur_block_m*BLOCK_M + offs_m) < cur_seq_len_extend` fine.

Wait — the causal branch: BLOCK_M=1, BLOCK_N=64. For the causal part, the loop `for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N)` where cur_block_m_end = min(1, 1) = 1. mask_n = offs_n < 1. That's fine.

Hmm, but where's the error? Let's check the buffer allocation. p_acc shape: batch*num_m_tiles*head_num*SPLITS1*BLOCK_M*BLOCK_DV. base*(SPLITS1*BLOCK_M*BLOCK_DV). base = (cur_seq*num_m_tiles + cur_block_m)*head_num + cur_head. Fine.

But wait — for the reduce, P_ML stores m and l at split_id*BLOCK_M and SPLITS1*BLOCK_M + split_id*BLOCK_M. ml_off = base*(2*SPLITS1*BLOCK_M) + ... buffer size batch*num_m_tiles*head_num*SPLITS1*BLOCK_M*2. base*(2*SPLITS1*BLOCK_M) max = (num_m_tiles*head_num-1)*... fine.

Hmm, what about the split kernel with BLOCK_M=1: the tl.dot(q[1,128], k[128,64]) — Triton might have issues but correctness... Actually with num_warps=4 and M=1, the dot may be wrong? Actually known issue: tl.dot requires shapes >= 16. Triton would raise a compile error, not wrong results. Since these tests compiled and ran, presumably fine.

Let me reconsider: chunk computation: `chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1`. That's ceil. OK.

Actually maybe the bug: BLOCK_M=1 with `offs_m = tl.arange(0, BLOCK_M)` — fine.

Wait — maybe the issue is `deno` and `e_max` for split ranges that are empty (split 11): e_max = -inf → stored as -1e20. In reduce, g_max = max over m_s. For splits where prefix empty... g_max fine. w = exp(m_s - g_max). If m_s = -1e20 (stored), and g_max = e.g. 5, w = exp(-1e20) = 0. Fine. But if g_max itself... fine.

Hmm but deno for empty split = 0, times w=0 → 0. Fine.

Actually wait: in the split kernel the causal part: e_max initialized -inf, and the loop runs. For a row in the causal section, deno>=1. So the last split's acc includes causal contribution. OK.

So why is the error huge for prefix 4095 but presumably other cases pass? Only 4 of 90 checked failed and they said "90 cases checked 4, wrong 4" — maybe they checked all 90? "90 个用例查了 4 个" ambiguous. Probably 4 failed. The failing pattern: new=1 (Lq=1), prefix ~4095.

Let me compute: prefix 4095, splits=12, chunk=384. 11 splits cover 4224 > 4095. Split 11: lo=4224, hi=min(4608,4095)=4095. lo > hi → range(4224, 4095, 64) empty. OK.

prefix 4097: chunk = ceil(4097/12)=342→384. Same.

Hmm what else with new=1... BLOCK_M=1 → num_m_tiles=1 → base_wgs=32 → splits=12. For other tests new tokens 16/64/256 with prefix presumably different lengths, they might pass? The failing ones are exactly new=1.

So the bug is with BLOCK_M=1 in the split kernel. Possibly tl.dot with M=1 gives wrong results on this backend? Or... `tl.load(P_ML + ..., mask=mask_m, other=float("-inf"))` fine.

Wait, actually maybe the issue: q loaded with mask_d where BLOCK_DMODEL=128=Lq, fine.

Hmm, alternatively the issue is in the causal branch when e_max stays -inf for... no, new=1 causal loop runs once.

Actually! Look at the split kernel stage for prefix: `acc = acc * re_scale[:, None] + tl.dot(p.to(v.dtype), v) * v_scale`. In the original kernel same. Fine.

Hmm wait, maybe the real bug: for BLOCK_M=1, `tl.dot(q.to(k.dtype), k)` where q is [1,128] and k [128,64]. Triton may internally handle but with num_warps=4... Actually known Triton behavior: dot with M < 16 is allowed (pads). Correctness should hold.

Let me reconsider the reduce kernel more carefully. The P_ML layout: `ml_off = base * (2*SPLITS1*BLOCK_M) + split_id*BLOCK_M + offs_m`, store e_max; `ml_off + SPLITS1*BLOCK_M` store deno. Reduce reads consistently.

Hmm, is the issue integer overflow in base*(2*SPLITS1*BLOCK_M)? No, tiny.

What about `hi` computed as tl.minimum(lo+chunk, cur_seq_len_prefix).to(tl.int64) — lo already int64.

Hmm, maybe the issue is the `if split_id < SPLITS1 - 1` branch with `chunk` when prefix < ... Actually wait, another thought: when new=1 and BLOCK_M=1, mask_m etc fine.

Let me think about the test name: "新1-前缀4095-平/尖" — "尖" maybe sharp distribution. RMSE ratio ~112-190x. Huge errors, like reading garbage.

Possibility: the grid for split kernel is (batch, num_m_tiles, head_num*SPLITS1) = (1, 1, 32*13=416). num_warps=4, that's fine.

Hmm wait — maybe the bug: in the split kernel for the causal part, `q` is loaded and `tl.dot(q, k, out_dtype=tl.float32)` — q dtype bf16. Fine.

Alternatively the bug could be a race: reduce kernel launched right after split kernel without sync? Triton launches on same stream, ordered. Fine.

Hmm, what about `P_Acc` and `P_ML` allocated with torch.empty — uninitialized. In reduce, all SPLITS1 slots read. Split kernel writes for all splits including empty (stores with mask_m; for empty split e_max=-inf→-1e20 stored, deno=0 stored, acc=0 stored). mask_m covers rows < len. All rows written. Fine.

Wait, actually: does the split kernel store when cur_block_m*BLOCK_M >= cur_seq_len_extend? returns early, no store. But num_m_tiles exactly covers. Fine.

Hmm. Let me reconsider: maybe the failing cases have new tokens = 1 → Lq=1 → but `_get_block_sizes_for_extend_attention` isn't used in split path; BLOCK_M = min(64, next_power_of_2(Lq)) = 1. But tl.dot requires min dim 16 for the MMA; Triton 3.x might silently produce wrong results for M=1 dot with num_warps=4 on AMD? Possibly.

Actually, wait. Let me reconsider the math: BLOCK_N=64 and prefix chunk=384 for both splits... hmm no.

Alternative: The `tl.multiple_of(start_n, BLOCK_N)` in the prefix loop with lo possibly not multiple? lo = split_id*chunk, chunk is multiple of BLOCK_N, so lo multiple of 64. Fine.

Let me think about the causal branch more: `for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N)`. cur_block_m_end is a tensor; .to(tl.int64) fine.

Hmm, what about `mask_causual` in split kernel: same as original.

Maybe the real bug: in the split kernel, `q` is loaded OUTSIDE the `if` per-branch... it's inside each branch. OK.

Let me reconsider — could the issue be in reduce `tl.exp(m_s - g_max)` where m_s=-inf for... no.

Hmm, think about prefix=4095 with 32 heads but only 12 splits... target_wgs=384. Actually the error being ~100x suggests the output is essentially wrong, like the reduce combined wrong partial sums, e.g., deno computed from wrong split or missing.

Wait! I see it: in the split kernel, the causal branch uses `acc` and `e_max` initialized before the if. Fine. But `deno` for split... fine.

Let me look at the store offsets again:

ml_off = base * (2 * SPLITS1 * BLOCK_M) + split_id * BLOCK_M + offs_m.

But wait: base includes head_num. Buffer p_ml size = batch * num_m_tiles * head_num * SPLITS1 * BLOCK_M * 2. base max = (batch*num_m_tiles)*head_num - 1. ml_off max = base*2*SPLITS1*BLOCK_M + (SPLITS1-1)*BLOCK_M + BLOCK_M-1 + SPLITS1*BLOCK_M ≈ base*2*S*BM + 2*S*BM. OK.

Hmm. Maybe the problem is `tl.dot` with M=1, K=128, N=64 with num_warps=4: Triton pads M to 16, the extra rows compute garbage but masked at store. Should be fine.

Let me reconsider: maybe the failing tests are not batch=1... "32x8x128-新1-前缀4095" — single head config. The 4 failed cases all new=1. So new=1 path.

Actually! I bet the issue is that with Lq=1, in the split kernel the prefix loop's `qk = tl.where(final_mask, qk, float("-inf"))` fine...

Hold on, maybe the issue is in `_split_launch_config`: it doesn't check that... For new=1, BLOCK_M=1. But the ORIGINAL kernel would use BLOCK_M=64 for Lq=1 (from _get_block_sizes... returns 64 always). The split config uses BLOCK_M = min(64, next_power_of_2(Lq)) = 1. With BLOCK_M=1, tl.dot shapes [1,128]x[128,64]. I recall Triton requires M>=16 for dot; it raises "unsupported shape". But the test says results computed (RMSE ratio finite), so it ran.

Alternatively the bug: `offs_m = tl.arange(0, BLOCK_M)` with BLOCK_M=1 fine.

Hmm, let me look for an indexing bug that only manifests when... For prefix 4095, chunk=384, 11 splits * 384 = 4224. Split 10: lo=3840, hi=4095. mask_n = start_n+offs_n < hi. Fine.

Actually WAIT. I see it now! In the split kernel, `hi = tl.minimum(lo + chunk, cur_seq_len_prefix)`. But `lo` and `hi` — loop `for start_n in range(lo, hi, BLOCK_N)`. If lo >= hi (empty), Triton for-loop with dynamic bounds... fine, zero iterations.

Hmm, let me reconsider whether `cur_seq_len_prefix` includes only prefix. kv_indptr covers prefix only? In SGLang, kv_indptr for extend includes the extend tokens too? Actually in SGLang's extend_attention, kv_indices includes prefix + extend tokens (the kv cache indices for the new tokens are appended). Let me check the original kernel: stage 1 loops over cur_seq_len_prefix reading K_Buffer via kv_indices; stage 2 reads K_Extend directly for causal. So kv_indices presumably only covers prefix... In SGLang, actually kv_indptr covers prefix_len only for this kernel? The docstring says kv_indptr: 每个请求的历史在 kv_indices 里从哪开始 — history. OK.

So what's wrong? Let me simulate the reduce math: final = sum_s acc_s * exp(m_s - g_max) / sum_s l_s * exp(m_s-g_max). Standard. Correct.

Unless... the stores to P_ML/P_Acc and loads in reduce use different `base`? Both compute base = (cur_seq*num_m_tiles + cur_block_m)*head_num + cur_head with same num_m_tiles. Yes.

Hmm, so maybe the numerical issue: with new=1 and BLOCK_M=1... no, errors are 100x.

Wait, maybe the issue is `tl.dot(p.to(v.dtype), v)` where p is [1,64] and v is [64,128]: dot with M=1, K=64. Fine.

Let me reconsider the possibility that the bug is the q load in split kernel using `stride_qbs` etc. — same as original.

Hmm, actually maybe the bug is that for BLOCK_M=1, `mask_dv`... no.

Let me think about "前缀4095" vs others: maybe other passing tests had new=16/64/256. With new=16, BLOCK_M=16. Hmm, dot M=16 fine. With BLOCK_M=1... 

Actually, I recall Triton's `tl.dot` on AMD CDNA... this is RDNA3. With M=1 and num_warps=4, the MMA layout might break. Actually there's a known issue: tl.dot requires all dims >= 16, otherwise "Value does not dominate" or compile error. Triton 3.x: dot operand shapes must be at least 16x16? Let me recall: `tl.dot` docs: "Both matrices must be 2-D... input shapes must have M >= 16, N >= 16, K >= 16". Yes, I believe Triton asserts M, N, K >= 16. So BLOCK_M=1 would fail to compile... but then the test wouldn't produce wrong results, it would error. Unless Triton 3.6 allows smaller with FMA fallback? Hmm.

Given the test harness compiled it (results were produced), maybe it did compile. Let me instead search for a logic bug more carefully.

Look at the split kernel prefix branch again... 

`chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1` — cur_seq_len_prefix is int32 loaded. SPLITS1 constexpr. chunk rounded to BLOCK_N multiple. lo int64.

Hmm what about `deno` dtype... fine.

OK here's another thought: maybe the bug is that with Lq=1, next_power_of_2(1)=1, BLOCK_M=1, and in the reduce kernel... BLOCK_M=1, `offs_m=arange(0,1)`. Fine.

Wait, actually — maybe the issue is in the launch: grid = (batch_size, num_m_tiles, head_num * SPLITS1). With batch=1, num_m_tiles=1: grid (1,1,416). pid2 // SPLITS1 = head. Fine.

Hmm, but SPLITS1 = 13, which is not a power of 2; `pid2 % SPLITS1` fine.

Let me reconsider the numerical error claim: "均方根误差是比较对象的 112.65 倍" — compared to the baseline kernel's RMSE. Baseline RMSE vs float64 is small (bf16 rounding), so 112x that is still smallish in absolute terms but clearly wrong. "最大误差多了 33.83 ULP".

Maybe the issue: for prefix 4095 with 12 splits and chunk 384: splits 0..10 cover 0..4095 (4224 clipped). Fine.

Hmm wait, is it possible that some splits have lo >= cur_seq_len_prefix and thus hi < lo, and `range(lo, hi, BLOCK_N)` with lo,hi int64 but... `tl.minimum(lo + chunk, cur_seq_len_prefix)` — cur_seq_len_prefix is int32 tensor, lo int64 → promoted to int64. Fine.

Let me look again at the failing case name: "新1" = 1 new token. Also maybe the harness tests use batch=1. Hmm.

Alternatively maybe the bug is q for BLOCK_M... Actually! I found it, maybe: in the split kernel, the `q` load uses `offs_d` of size BLOCK_DMODEL and mask_d. Then in the prefix branch `tl.dot(q.to(k.dtype), k)`. k loaded from buffer. Fine.

OK let me think about the causal branch with SPLITS1-1 slot: e_max starts -inf; the loop adds. Then stores. Fine.

Hmm, what about the reduce kernel when `deno == 0.0` — for a row where... deno can't be 0 since causal always has at least the diagonal. Unless Lq... fine.

Let me reconsider: is it possible the failing cases have prefix 4095 but the actual kv length... "前缀4095-平/尖" maybe two distributions. Both fail. So deterministic bug.

What is special about 4095 vs, say, 4096? 4095 % 64 = 63. 4095 not divisible by 64. Maybe other passing tests have prefixes divisible by 64? If the bug were in tail masking, then prefix 4097 also fails (4097%64=1). And maybe tests with prefix divisible by BLOCK_N pass. So the bug is in the tail/mask handling of the prefix loop!

In the split kernel prefix branch: mask_n = (start_n + offs_n) < hi. Loads kv_indices with mask, other=0. k loaded with mask_n. qk masked with final_mask = mask_m & mask_n. So tail handled... 

BUT: the chunk boundaries! chunk is rounded up to multiple of 64, and each split covers [lo, min(lo+chunk, prefix)). With prefix=4095, chunk=384: split 0: [0,384), ..., split 10: [3840, 4095). Union covers all. Tail masked. Seems right.

Hmm wait, but what if chunk*split... Let me recompute chunk for prefix=4095: (4095+12)//12 = 4107//12 = 342. Then ((342+63)//64)*64 = (405//64)*64 = 6*64=384. Yes.

Hmm so union covers [0, 4095). Fine.

Let me reconsider: maybe the bug is not prefix-specific; maybe all new=1 cases fail and those are the only new=1 cases in the test set. The failing list shows only 4 cases, maybe because only 4 were checked? "90 个用例查了 4 个，错了 4 个" — reads like "of 90 cases, checked 4, all 4 wrong"? Or "checked 90, found 4 wrong"? Chinese ambiguous: "90 个用例查了 4 个" likely means checked 4 (stopped early?) Hmm "90 个用例查了 4 个，错了 4 个" = "checked 4 out of 90 cases, 4 wrong". Maybe the harness stops after first failures? Earlier round 1 said "6 格里有 6 处问题" (health check). So round 2: checked 4 of 90 and all 4 failed? But then why only those 4? Maybe the harness reports all failures. Unclear. Either way, new=1 is the suspect.

For new=1: Lq=1. BLOCK_M = min(64, next_power_of_2(1)) = min(64,1) = 1. tl.dot with M=1. I'm fairly confident Triton raises an error for M<16 in tl.dot... Actually in Triton 3.x, `tl.dot` requires shapes M>=16, N>=16, K>=16? Let me recall the verifier: `assertDimIsSupported`? There's `verify` that checks "dot operand #0 must be at least 16x16"? I think Triton's semantic.dot checks: `assert_(... "First input must be a matrix"` and shape checks via `getShapes`... In older versions there was an assertion M >= 16. In newer versions, small dots are supported via FMA? Hmm.

Actually, in Triton, tl.dot with M=1: I believe it works (it pads). There were issues where results are wrong for small M on some backends.

Alternatively, maybe the bug: with BLOCK_M=1, `acc = tl.zeros([BLOCK_M, BLOCK_DV])` fine.

Hmm, let me look at the store of e_max: `e_max_safe = tl.maximum(e_max, -1e20)`. For the causal split, e_max is finite. For empty prefix splits, -inf → -1e20. In reduce, w = exp(m_s - g_max). For split with m_s = -1e20 and g_max finite, exp(-1e20 - g) → exp of very negative → 0. Fine. But what if ALL m_s are -1e20? Not possible (causal has data).

Hmm OK here's another candidate: integer division `pid2 // SPLITS1` with SPLITS1=13 — fine.

Wait, actually maybe the real bug: `_extend_reduce_kernel` grid is (batch_size, num_m_tiles, head_num) — fine.

Let me reconsider the P_Acc layout vs reduce load: store acc at base*(SPLITS1*BLOCK_M*BLOCK_DV) + split_id*(BLOCK_M*BLOCK_DV) + offs_m[:,None]*BLOCK_DV + offs_dv. Reduce loads same. Fine.

Hmm, so where's the bug?? Let me think about `tl.dot(q.to(k.dtype), k)` — in the original kernel, same. But original kernel for new=1 uses BLOCK_M=64 (from _get_block_sizes). In split kernel BLOCK_M=1.

Actually you know what, let me reconsider: maybe with BLOCK_M=1, the issue is `tl.arange(0, BLOCK_M)` = arange(0,1) — allowed (power of 2). Fine.

Let me think about num_warps=4 with BLOCK_M=1, BLOCK_N=64, BLOCK_DMODEL=128: the dot [1,128]x[128,64] distributed across 4 warps... Triton might replicate. Should still be correct.

Alternatively, maybe the bug is that with new=1, `mask_m` is all true, and... 

Hmm, let me look at the causal branch in the split kernel once more:

```
cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
...
for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N):
```

For BLOCK_M=1, cur_block_m=0, len=1: end=1. Loop start_n=0. mask_n = offs_n < 1. Loads K_Extend for token 0 only. qk masked. Good.

Everything seems right. Let me reconsider the launch config: is it possible that for these failing cases, `_split_launch_config` returns splits such that... prefix 4095: splits=12. But hold on — maybe the bug is that `total_prefix = kv_indices.numel()` and for batch 1 prefix 4095, max_useful = 4095//64 = 63, splits = min(63, ceil(384/32)) = 12. SPLITS1 = 13.

Hmm wait, actually maybe the problem is in the reduce kernel: it reads P_ML with `other=float("-inf")` for masked rows, computes g_max, then `g_max = tl.maximum(g_max, -1e20)`. Then for masked rows (mask_m false) it doesn't store. Fine.

OK, let me step back and consider that maybe the bug is a race condition: the split kernel and reduce kernel... same stream, fine.

Or maybe `torch.empty` for p_acc/p_ml with huge size? batch*num_m_tiles*head*SPLITS*BM*DV = 1*1*32*13*1*128 = 53248 floats. Fine.

Hmm, wait. Actually maybe the issue is the `if cur_block_m * BLOCK_M >= cur_seq_len_extend: return` in split kernel — early return without storing. num_m_tiles = cdiv(1,1)=1 so no early return.

Let me reconsider: is it possible that the harness's "new 1" cases have batch > 1? "32x8x128-新1-前缀4095" no batch info; probably batch 1.

Hmm, let me think about `tl.dot` M=1 again. Actually I now recall: Triton's tl.dot supports M>=1? The constraint is that all dims must be >= 16 for MMA, but Triton handles smaller via... In triton/language/semantic.py `dot`: it checks `assert_dtypes_valid`, and there's a check "Input shape mismatch". I don't recall a min-16 assertion in recent versions; instead the compiler may fail layout inference or produce wrong results. Given the test produced numbers, it compiled.

Given uncertainty, the safest fix: make BLOCK_M at least 16 in the split config (BLOCK_M = min(64, max(16, next_power_of_2(Lq)))). But wait, would that fix correctness? If dot with M=1 is buggy, yes.

But hold on — maybe the actual bug is different: with Lq=1, `BLOCK_DMODEL = next_power_of_2(1) = 1`?? No wait — BLOCK_DMODEL in split config is `triton.next_power_of_2(Lq)` where Lq is head dim = 128. Yes Lq is head dim (q_extend.shape[-1]). So BLOCK_DMODEL=128. BLOCK_M = min(64, next_power_of_2(Lq))?? Wait, that's a bug! BLOCK_M should be based on the extend length, not the head dim! Look:

```
BLOCK_M = min(64, triton.next_power_of_2(Lq))
```

Lq = head dimension = 128! So BLOCK_M = min(64, 128) = 64 always. Hmm, so BLOCK_M=64 even for new=1. OK so that's not it — BLOCK_M is always 64. (Weird but consistent: for Lq=1... wait Lq is head dim 128 always here. In the failing case head dim is 128, so BLOCK_M=64.)

Hmm wait, but then for new=1, num_m_tiles = cdiv(1,64) = 1, BLOCK_M=64, and rows 1..63 are masked. dot M=64 fine.

OK so with BLOCK_M=64, new=1: mask_m has only row 0 valid. The split kernel stores with mask_m. Reduce stores masked. Fine.

So what's wrong? Let me recompute splits for the failing case: same as before, splits=12, SPLITS1=13.

Hmm! Wait, maybe the bug: `base_wgs = batch_size * num_m_tiles * head_num` = 1*1*32 = 32. splits = min(max_useful=63, ceil(384/32)=12) = 12.

Now in the split kernel, chunk = ceil(4095/13) = ceil(315) = 315? Wait SPLITS1 = 13, not 12! chunk = (4095 + 13 - 1)//13 = 4107//13 = 315 (13*315=4095 exactly!). Then rounded to multiple of 64: (315+63)//64*64 = 378//64 = 5 → 5*64 = 320. So chunk=320. Splits 0..11 cover [0, 320*11=3520) clipped; split 11: lo=3520, hi=4095. Total coverage [0,4095). Split 12 is causal. OK fine.

Still seems correct. Ugh.

Let me look at the reduce kernel once more, very carefully:

```
g_max = -inf
for split_id in range(SPLITS1): m_s = load P_ML[...+split_id*BLOCK_M+offs_m]; g_max = max
```

Wait — P_ML stores e_max at `ml_off = base*(2*SPLITS1*BLOCK_M) + split_id*BLOCK_M + offs_m` and deno at `ml_off + SPLITS1*BLOCK_M`. Reduce loads m from same, l from `+ SPLITS1*BLOCK_M + split_id*BLOCK_M`. Consistent.

Hmm, so mathematically correct. Unless... the split kernel's stores use `base` computed with `num_m_tiles` — passed as runtime arg. Reduce also. Fine.

Wait, wait. Let me recheck the split kernel store offsets:

```
ml_off = base * (2 * SPLITS1 * BLOCK_M) + split_id * BLOCK_M + offs_m
tl.store(P_ML + ml_off, e_max_safe, mask=mask_m)
tl.store(P_ML + ml_off + SPLITS1 * BLOCK_M, deno, mask=mask_m)
```

Hmm, `base * (2 * SPLITS1 * BLOCK_M)`: base is int32 (program ids * head_num + ...). 2*13*64 = 1664. base max = 32. product small.

acc_off = base * (SPLITS1*BLOCK_M*BLOCK_DV) = 32 * (13*64*128=106496) = 3.4M. int32 fine.

OK so I can't find the bug by inspection of indexing. Let me think about numerical issues: "平" and "尖" (flat and sharp distributions) both fail with huge errors. So it's structural.

New idea: maybe the issue is that with new tokens = 1 and BLOCK_M=64, the causal branch processes BLOCK_N=64 columns for row 0 only... fine.

Hmm, what about `tl.dot(q, k, out_dtype=tl.float32)` in causal branch where q is bf16 [64,128], k bf16 [128,64]. Fine.

Let me reconsider the prefix branch: `q = tl.load(...)` then inside loop `tl.dot(q.to(k.dtype), k)`. Fine.

Hmm, is it possible that the bug is in `hi` when lo > prefix: `range(lo, hi, BLOCK_N)` with lo int64, hi int64 where hi < lo — Triton for loop with dynamic bounds: it computes trip count = max(0, ...)? Should be zero.

OK, alternative approach: maybe the bug is that the reduce kernel is launched with grid (batch, num_m_tiles, head_num) but reads P_Acc written by split kernel — but the split kernel early-returns for blocks beyond len... no.

Hmm, hold on. Let me re-read the failing case names: "32x8x128-新1-前缀4095-平". Maybe "新1" means 1 new token, and the test compares against... The RMSE ratio 112x. If the output were, e.g., missing the causal contribution or double-counting... 

Let me think: what if `kv_indices` for these tests includes the new tokens too (prefix + new)? No, same for original kernel.

What if the bug is in `_split_launch_config` using `kv_indices.numel()` as total_prefix — for batch 1, prefix 4095, kv_indices.numel()=4095. Fine.

Hmm, let me reconsider the possibility that the problem is `num_stages=1, waves_per_eu=1, matrix_instr_nonkdim=16, kpack=2` on the split kernel causing wrong codegen for the dynamic loop bounds... Possibly! The original kernel uses these too but with static-ish loops. The split kernel has `range(lo, hi, BLOCK_N)` with lo,hi int64 dynamic. With num_stages=1... shouldn't break correctness.

Actually, wait! I think I might have found it: in the split kernel, `for start_n in range(lo, hi, BLOCK_N)` — `lo` is int64, but `start_n = tl.multiple_of(start_n, BLOCK_N)` then `mask_n = (start_n + offs_n) < hi`. `offs_n` int32. `start_n + offs_n` int64. Fine.

Hmm, `offs_kv_loc = tl.load(kv_indices + cur_seq_kv_start_idx + start_n + offs_n, ...)`. cur_seq_kv_start_idx int32, start_n int64 → int64. Fine.

OK let me think differently: what tests passed? We don't know which passed. Only 4 failed and maybe only 4 were checked (the harness might check a subset first). Round 2 message: "90 个用例查了 4 个，错了 4 个" — I now think it means: of the 90 cases, 4 were checked (maybe the harness checks until first failure? no, it lists 4). Possibly the harness ran all 90 and 4 failed. The 4 failures are all new=1. So new=1 is special.

For new=1 with BLOCK_M=64: num_m_tiles=1. base_wgs = 32. Everything as computed.

Hmm, what's different for new=1 vs new=16? For new=16, BLOCK_M still 64 (since based on Lq=128). num_m_tiles = cdiv(16,64)=1. Same structure! So new=1 and new=16 would take identical paths (modulo lengths). So if new=1 fails, new=16 with similar prefix should fail too... unless the passing tests have different prefixes.

Unless the failing tests are "前缀4095/4097" specifically and other tests use different prefixes (e.g., divisible by something). So the bug relates to prefix length 4095/4097 — not divisible by 64? 4095 = 63*64 + 63. 4096 would be 64*64. So maybe prefixes that are multiples of 64 pass, others fail. Tail handling bug!

Where's the tail bug? In the split kernel prefix branch, tail is masked via mask_n. Hmm... unless `chunk` computation causes overlap or gap for non-multiple prefixes? chunk=320 (multiple of 64). Splits cover [s*320, min((s+1)*320, 4095)). Union = [0,4095). No gap.

Wait, unless SPLITS1 used in chunk is wrong: chunk uses SPLITS1 (=13) but there are SPLITS1-1 = 12 prefix splits. Using SPLITS1 in the divisor is conservative (chunk smaller), fine.

Hmm, tail in the causal branch? For new=1, causal has 1 token. Fine.

Let me reconsider: maybe the tests that passed had prefix also non-multiple... we just don't know.

Alternatively maybe the 4 failures are the only 4 checked because the harness checks cases in some order and stops... "查了 4 个" strongly suggests only 4 were checked. Maybe the harness checks a quick subset (e.g., the first 4) and reports. In round 1 health check: "6 格里有 6 处问题" — 6 slots checked. So this round maybe it checks all 90 but only reports failures... "90 个用例查了  4 个" hmm.

If only 4 checked and all failed, maybe the 4 checked are a specific subset (3 head configs × 15 shapes = 45? no). Round 2 says "对错没过。90 个用例查了 4 个，错了 4 个" then lists 4 cases all 32x8x128. Maybe the harness checks cases one by one and stops after 4 consecutive failures? Or it checks a random sample?

Given the listed failures are all 32x8x128 (the benchmark config) with new=1 and prefix 4095/4097, these are likely edge cases: new=1, prefix odd.

Let me now really scrutinize for new=1 + BLOCK_M=64. 

In the split kernel, `offs_m = tl.arange(0, BLOCK_M)` (64). mask_m = offs_m < 1 (only row 0). 

Causal branch: cur_block_m_end = min(1, 64) = 1. Loop start_n=0 only. mask_n = offs_n < 1. mask_causual: row >= col. For row 0, col 0 only. qk[0,0] valid. Others -inf. row_max for rows 1..63: all -inf → fixed to -1e20. n_e_max = max(-1e20, e_max=-inf) = -1e20. re_scale = exp(-inf - (-1e20)) = exp(-inf) = 0. p = exp(qk - (-1e20)) = exp(-inf + 1e20)... wait qk for masked = -inf. -inf - (-1e20) = -inf. exp(-inf) = 0. OK. deno = 0*0 + sum(p) = 0 for rows 1-63, row 0: qk[0,0] finite, p=exp(qk - max)... fine.

Stores masked by mask_m so only row 0 stored. Fine.

Hmm OK. What about the prefix branch for new=1: rows 1..63 have q=0 (masked load other=0). qk=0 for valid n. row_max=0. Fine, masked at store.

So where's the error?!

Let me reconsider the reduce kernel for new=1: BLOCK_M=64, mask_m row 0 only. Reads all 13 splits' m, l, acc for row 0. Computes weighted sum. Stores row 0. 

Unless... P_ML/P_Acc for row 0 were never written because the split kernel... no, written.

Hmm, wait — maybe the bug is the `torch.empty` buffers are shared between... no.

Let me reconsider `_split_launch_config` return: `BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits`. BLOCK_M = min(64, next_power_of_2(Lq)) = 64 for Lq=128. But what if Lq (head dim) is small in some test? Not our failing case.

Hmm, hold on: maybe the bug is that `num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)` in the launcher, but `max_len_extend` might be... for new=1, max_len_extend=1, num_m_tiles=1. Fine.

OK, let me look at the split kernel signature and launch argument order! That's a classic bug source.

Kernel params:
Q_Extend, K_Extend, V_Extend, K_Buffer, V_Buffer, P_Acc, P_ML, qo_indptr, kv_indptr, kv_indices, sm_scale, k_scale, v_scale, kv_group_num, stride_qbs, stride_qh, stride_kbs, stride_kh, stride_vbs, stride_vh, stride_buf_kbs, stride_buf_kh, stride_buf_vbs, stride_buf_vh, num_m_tiles, head_num, then constexprs.

Launch: q_extend, k_extend, v_extend, k_buffer, v_buffer, p_acc, p_ml, qo_indptr, kv_indptr, kv_indices, sm_scale, k_scale, v_scale, kv_group_num, q strides (2), k strides (2), v strides (2), k_buffer strides (2), v_buffer strides (2), num_m_tiles, head_num. Matches.

Reduce kernel: P_Acc, P_ML, O_Extend, qo_indptr, stride_obs, stride_oh, num_m_tiles, head_num. Launch: p_acc, p_ml, o_extend, qo_indptr, o_extend.stride(0), o_extend.stride(1), num_m_tiles, head_num. Matches.

Hmm. So what is it?!

Let me reconsider the numerical magnitude: RMSE 112x baseline. Baseline bf16 RMSE vs fp64 maybe ~1e-3 relative. 112x → ~0.1. That's like missing one split's contribution or a wrong weight. 

Idea: maybe `re_scale = tl.exp(e_max - n_e_max)` when e_max = -inf and n_e_max = -1e20: exp(-inf + 1e20) = exp(-inf) = 0. acc = acc*0 + ... = 0. Fine. But what about when e_max=-inf and n_e_max finite: exp(-inf)=0. Fine.

Hmm, what about `row_max_fixed = tl.where(row_max == float("-inf"), -1e20, row_max)` — same as original.

OK here's another thought: maybe the issue is that the split kernel writes P_ML and P_Acc, but the reduce kernel is launched with `num_warps=4` and default num_stages... fine.

Wait, actually — maybe the real bug: in the split kernel, the stores to P_ML happen OUTSIDE the if/else, using `e_max`, `deno`, `acc` — but for the causal branch (split_id == SPLITS1-1), the variables are also defined. Fine.

Hmm, let me reconsider the possibility that the bug is in `hi` computation producing OVERLAP: `chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N`. For prefix=4095, chunk=320. 12 splits * 320 = 3840 < 4095! Wait: splits 0..11 (12 splits). Split 11 covers [3520, min(3840, 4095)) = [3520, 3840). Then [3840, 4095) is NOT covered! Because chunk=320 and only 12 prefix splits: 12*320 = 3840 < 4095!!

Let me recompute: chunk = ceil(prefix / SPLITS1) where SPLITS1=13: (4095+12)//13 = 4107//13 = 315.9 → 315 (integer floor: 13*315=4095, so exactly 315). Then round up to multiple of 64: 315 → 320 (since 320 = 5*64, and 4*64=256 < 315). So chunk=320. Prefix splits: 12 (split_id 0..11). Coverage: 12*320 = 3840. But prefix = 4095! The last 255 tokens (3840..4094) are NEVER processed!

Because chunk was rounded UP from 315 to 320, but divided by SPLITS1=13 while only 12 splits do the work. ceil(4095/12) = 342 → round to 384 → 11*384=4224 ≥ 4095, covered. But with SPLITS1=13 in the divisor: 320*12 = 3840 < 4095. GAP! Tokens 3840..4094 dropped → wrong results!

Yes! That's the bug. The chunk should be computed as ceil(prefix / (SPLITS1-1)) to cover with the SPLITS1-1 prefix splits. The original code divides by SPLITS1 (including the causal slot), which under-provisions when rounding up pushes coverage short.

Check: prefix=4095, SPLITS1=13, need chunk such that (SPLITS1-1)*chunk >= prefix → chunk >= ceil(4095/12)=342 → 384. With divisor 13: 320 → gap.

For prefix divisible nicely, e.g., prefix=4096: ceil(4096/13)=316 → round 320; 12*320=3840 < 4096 → gap too! So any prefix > (SPLITS1-1)*rounded_chunk fails. When does it not fail? If ceil(prefix/13) rounds up to a multiple of 64 that's >= prefix/12. E.g., prefix=1024: ceil(1024/13)=79→128; 12*128=1536≥1024 OK. prefix=2048: ceil=158→192; 12*192=2304≥2048 OK. prefix=3072: ceil=237→256; 12*256=3072 = 3072 OK (exactly covered). prefix=4095 fails. So yes, bug confirmed for certain prefixes.

Fix: `chunk = (cur_seq_len_prefix + SPLITS1 - 2) // (SPLITS1 - 1)` (ceil division by number of prefix splits = SPLITS1-1), then round up to BLOCK_N multiple. Or safer: compute chunk = ceil(prefix / (SPLITS1-1)) with constexpr SPLITS1-1.

In Triton: `chunk = (cur_seq_len_prefix + (SPLITS1 - 1) - 1) // (SPLITS1 - 1)`. SPLITS1 is constexpr so SPLITS1-1 is fine. Since SPLITS1 >= 2 guaranteed (splits>=2 → SPLITS1>=3).

Also the reduce kernel loops range(0, SPLITS1) including causal — fine.

Also need to double check: with chunk rounded up, splits where lo >= prefix produce empty ranges — fine.

Additionally, maybe improve: use fewer splits or ensure coverage. The fix: divisor = SPLITS1 - 1.

Let me write the SEARCH/REPLACE:

```
        chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
```
→
```
        chunk = (cur_seq_len_prefix + (SPLITS1 - 1) - 1) // (SPLITS1 - 1)
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
```

That's the minimal fix. Should I also make other improvements? The task says fix the failing version. Keep minimal to not introduce new bugs. But maybe also consider: the health check passed in round 1? Round 1 stopped at health check with 6 issues; round 2 presumably passed health (since it got to correctness). So just fix correctness.

Also, one more check: `cur_seq_len_prefix + (SPLITS1 - 1) - 1` — int32 arithmetic, prefix up to maybe large; fine.

Also verify the causal slot still handles the triangle. Yes.

Let me also double check there's no second bug: with the fix, prefix=4095: chunk = (4095+11)//12 = 4106//12 = 342 → 384. 11*384 = 4224 ≥ 4095. Split 10: [3840, 4095). Split 11: lo=4224 > 4095 → empty. Covered. 

prefix=4097: chunk=(4097+11)//12=4108//12=342→384. 11*384=4224≥4097. Split 10: [3840,4097). Good.

Edge: prefix very small, e.g., 1: chunk = (1+11)//12 = 1 → round to 64. Split 0: [0, min(64,1)) = [0,1). Good. Splits>=2 required by config so SPLITS1>=3.

Also what if prefix=0? Then splits config: max_useful = max(1, prefix_per_req//BLOCK_N); if total_prefix=0, prefix_per_req = max(1, 0)=1, max_useful = max(1, 0)=1 → splits=min(1,...)=1 <2 → returns None → original kernel. Fine. But if batch>1 with some requests having 0 prefix, those get empty range in split kernel — fine (deno=0, but causal provides values).

Wait, but there's a subtlety: in reduce, `no_kv = deno == 0.0` — for rows where prefix empty but causal has data, deno>0. Fine.

So the single fix. Let me produce the answer with the search/replace block. The SEARCH must match exactly and appear once:

```
        chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
```

This appears once (only in split kernel). Good.

Should I also consider making the fix more robust, e.g., also guard that the last prefix split covers the remainder? The ceil division by (SPLITS1-1) plus round-up guarantees (SPLITS1-1)*chunk >= prefix? Let's verify: chunk0 = ceil(p/(S-1)) where S-1 = number of prefix splits. chunk >= chunk0, so (S-1)*chunk >= (S-1)*ceil(p/(S-1)) >= p. Yes guaranteed.

Done. Also mention next round: bring health check + correctness results.