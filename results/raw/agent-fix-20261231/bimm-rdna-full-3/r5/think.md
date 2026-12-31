We need to figure out what's wrong. The check computes shared memory for each config on each card, for bf16/fp16/fp32 and two layouts (b contiguous "C"? and transposed "T"). 54 cells = 6 cards × ... let's see: 6 cards × 3 dtypes × 2 layouts = 36, plus... hmm 54? Maybe matmul and bmm: 6 cards × 3 dtypes × 2 layouts × ... no that's 72. 54 = 9 × 6. 9 = 3 dtypes × 3? Hmm. Maybe matmul + bmm counted... Actually maybe cells counted per card: gfx950 has more... Whatever.

Issues:
1. gfx950 bf16 must be byte-for-byte unchanged: BLOCK_SIZE_N 128→? Actually report says BLOCK_SIZE_N changed from 64 to 128, BLOCK_SIZE_K from 128 to 64. That means the "before-fix" (working) config for gfx950 bf16 was N=64, K=128? But the file's gfx95 branch says N=128, K=64. Hmm, the health check says "这张卡修之前就好用，不许变，你把它改了：BLOCK_SIZE_N 从 64 变成 128、BLOCK_SIZE_K 从 128 变成 64". So the original upstream working config for gfx950 bf16 was M=128, N=64, K=128, stages=3, warps=8. Wait but the file currently claims N=128, K=64. The health check presumably compares against the pre-fix upstream config which the task says "修之前就好用，启动参数一个都不许变" — the original params. So we must restore gfx950 bf16 to N=64, K=128.

Hmm, but the file given is the current state after my previous edits? Actually the "current file" is given, presumably including my previous round's edits. Wait — but round 3 and 4 failed at health check; the current file is presumably the last attempt. Hmm, but then the current gfx95 branch already has N=128, K=64 and the check complains it changed from 64→128. So indeed I need to revert to N=64, K=128 for gfx950 bf16.

Similarly gfx950 bmm:bf16:C was changed. The bmm path uses the same _matmul_persistent_configs, but the original bmm config in upstream may differ... Actually originally bmm used its own config? In the original file (before my edits), bmm probably had a fixed config too. The complaint "gfx950 bmm:bf16:C：这张卡修之前就好用，不许变，你把它改了：" with no details — maybe truncated. Possibly it's that on gfx950 bmm originally didn't apply the gfx95 branch. Hmm.

Wait, maybe the pre-existing file (original, before my edits) had a specific structure: the gfx95 branch only in matmul, and bmm had its own. But we can't know. Let's think about what the "original" was. The task says "gfx95（MI350X）修之前就好用，启动参数一个都不许变". So whatever the original file had for gfx95, we must keep exactly. The current file's gfx95 branch: bf16 M128 N128 K64 stages3 warps8 matrix_instr_nonkdim=16; fp16 M128 N256 K64; fp32 M128 N128 K32. The health check says bf16 N should be 64, K should be 128. So the original was different from the current file. That means the current file's gfx95 branch is something I wrote in a previous round (incorrectly) — no wait, the current file is the "current state" which includes my edits. Yes.

So the original (untouched) file likely had:

```
def _matmul_persistent_configs(dtype, b_transposed):  # hmm, but the original may have had different signature
```

Hmm. Actually, in SGLang v1.0.1 batch_invariant_ops.py, there's something like:

```python
def _matmul_persistent_configs(dtype, b_transposed):
    if is_gfx95_supported():
        if dtype == torch.bfloat16:
            return {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8, "matrix_instr_nonkdim": 16}
        ...
```

Given the report says N from 64 → 128 and K from 128 → 64, the original gfx950 bf16 was N=64, K=128. Let me guess fp16: maybe N=128, K=128? Hmm. We don't know. The check only flagged bf16 cells on gfx950 (matmul and bmm). Maybe fp16/fp32 gfx95 cells passed, meaning my current values match the original for those. Only bf16 differs. So original:
- bf16: M=128, N=64, K=128, stages=3, warps=8, matrix_instr_nonkdim=16
- fp16: M=128, N=256, K=64, stages=3, warps=8 (current, unchanged) — plausible? Hmm, upstream fp16 with N=256 K=64... whatever, it passed.
- fp32: M=128, N=128, K=32, stages=3, warps=8 — passed.

Wait but is the "gfx95" branch condition `is_gfx95_supported()` correct? gfx950 contains "gfx95". Yes.

But also the complaint about bmm:bf16:C on gfx950 being changed with no details listed. Maybe the diff for bmm is different because b's layout differs. Hmm — "C" = b contiguous. For bmm the config is computed from the same function with b_transposed = b.stride(1) < b.stride(2). For contiguous b (B,K,N), stride(1)=N, stride(2)=1, so b_transposed=False. Same as matmul C. So same config. So the diff detail might just be truncated/omitted. Actually the message lists the matmul one with details and the bmm one empty — maybe because the bmm one differed in something else. Hmm, risky.

Alternatively: perhaps originally bmm_batch_invariant on gfx95 used a different code path... Actually maybe in the original file, bmm used a hardcoded config dict, not _matmul_persistent_configs. But we can only modify the four listed top-level defs plus small helpers, and bmm currently calls _matmul_persistent_configs. If the original bmm had hardcoded config equal to the gfx95 matmul config... Since the check compares against original behavior "修之前就好用", for gfx95 all cells must be identical to original. The safest: make gfx95 path return exactly the original params for all 3 dtypes × 2 layouts, and for non-gfx95 make them fit.

But wait: bmm on gfx950 bf16 C — the original might have failed? No, "修之前就好用" means it worked.

Hmm, one subtlety: maybe the original bmm's config call used a different b_transposed argument or the original bmm had its own dict identical for all dtypes. We can't see. Given limited info, I'll assume the same function.

Actually, wait. Let me reconsider: maybe the empty detail for bmm means the diff was in something the checker didn't print, or the checker prints the changed keys and it found... Actually possibly the bmm one changed due to layout detection: for bmm with b contiguous, b_transposed computed as b.stride(1) < b.stride(2) — that's right. Hmm.

Let me reconsider: maybe original bmm config was different from matmul config for some reason, e.g., bmm originally didn't pass b_transposed. Hmm.

Another thought: maybe the reason bmm:bf16:C on gfx950 "changed" is that with N=64,K=128 restored it would be fine, and the checker currently reports the diff between my produced config and the original config — for the matmul it printed the two changed keys, for bmm maybe it printed nothing because... the message got cut. I'll just restore the bf16 gfx95 config and hope both match.

2. The second issue: "起得来的格子里，离上限最近的：gfx1151 matmul:fp32:C 要 57,344 字节，还剩 8,192..." — this is a margin complaint. It seems the checker wants some safety margin? Or is it just informational? It says "54 格里有 2 处问题" — two problems: the gfx950 matmul:bf16:T change and the gfx950 bmm:bf16:C change. The margin line seems to be informational output ("离上限最近的"). Hmm, but it's listed under problems? "54 格里有 2 处问题：" then two bullets, then a separate line about margin. The margin line is likely just a note/observation. But maybe it's a hint that we should leave more headroom. To be safe, leave a decent margin — but reducing too much hurts performance (though performance isn't checked beyond error tolerance). Actually reducing num_stages/blocks doesn't change accuracy much.

Let's compute actual shared memory usage to understand the model the checker uses.

Triton shared memory for this kernel with num_stages=S: it stages A and B tiles: S * (BLOCK_M*BLOCK_K + BLOCK_K*BLOCK_N) * elem_size, roughly. Plus output staging maybe.

Check: gfx1151 fp32 C config: M=64, N=128, K=64, stages=2, fp32 (4 bytes). A tile: 64*64*4 = 16384; B tile: 64*128*4 = 32768. Sum=49152, ×2 stages = 98304. That's way more than 57,344. So the model must be different.

Hmm. 57,344. Let's figure. Maybe stages counted as S-1 buffers? Then 49152 × 1 = 49152. Not 57344. 57344 - 49152 = 8192. Hmm, plus something.

Maybe the estimate: num_stages * (A + B) but with K split... Let me reconsider: maybe for C layout fp32 the config used was M=64,N=128,K=64? The report earlier (round with 1 problem) — we don't know current config produces 57344.

Let's test hypothesis: smem = S*(BM*BK + BK*BN)*4 + something.
- If S=1: 49152. 
- 57344/49152 not integer.

Alternative: the checker actually compiles with Triton (it says "真编译一遍"). The reported number 99328 in the error for the original. Original fp32 config on non-gfx95? The error message came from the original upstream config presumably: Required 99328.

Let's derive: what config gives 99328? Maybe bf16 M=128,N=128,K=64, stages=3: A=128*64*2=16384, B=64*128*2=16384 → 32768*3=98304. Plus 1024 = 99328. Yes! 99328 - 98304 = 1024. So smem = S*(BM*BK + BK*BN)*elem + 1024 (barriers/scratch?). Hmm, 1024 extra.

Now check current fp32 C on gfx1151: config from current file: fp32 non-transposed: M=64,N=128,K=64, stages=2, warps=4. A=64*64*4=16384, B=64*128*4=32768 → 49152 ×2 = 98304 + 1024 = 99328 > 65536. That fails! But the checker says it needs 57344 and works. So the model isn't that, or the config isn't that.

Hmm, maybe Triton reduces pipelining automatically? Actually Triton 3.x with `tl.range(..., flatten=True)` and num_stages... Triton might cap stages? No.

Let me reconsider: maybe smem = (S-1)*(...)? For 99328 with S=3: 2*49152=98304+1024=99328? Wait that's the bf16 case above: 2 stages of 49152? Let's redo. bf16 M128 N128 K64: A tile = BM*BK*2 = 128*64*2 = 16384. B tile = BK*BN*2 = 64*128*2 = 16384. Sum = 32768. ×3 = 98304. +1024 = 99328. ✓.

Now fp32 M64 N128 K64 S=2: A=64*64*4=16384, B=64*128*4=32768, sum=49152, ×2=98304. Also 98304. Hmm, so both would be 99328 and fail. But checker says 57344 works for fp32:C.

Unless... the config for fp32 in the current file: `"BLOCK_SIZE_K": 32 if b_transposed else 64`. b_transposed = b.stride(0) < b.stride(1). For matmul with b contiguous (K,N): stride(0)=N, stride(1)=1 → not transposed → K=64. So 99328. But checker says 57344.

Hmm, so maybe my model is wrong. Let's try: smem = S*(BM*BK + BK*BN)*elem where elem... for fp32 maybe Triton uses tf32? No.

Alternative: maybe the checker's number 57344 corresponds to a different config. Let's solve: 57344 = S*(A+B) + extra.

Try config M=64,N=128,K=32,S=2, fp32: A=64*32*4=8192, B=32*128*4=16384 → 24576×2=49152 + 8192 = 57344. Hmm extra 8192?

Try M=64,N=128,K=32,S=2, fp16/bf16: A=64*32*2=4096, B=32*128*2=8192 → 12288×2=24576. no.

Hmm, 57344 = 56 KiB. 65536-57344 = 8192 = 8 KiB.

Let's think: maybe fp32 with 57344: 57344/4 = 14336 elements. With S=2: per stage 7168... not clean.

Let's try including the accumulator/epilogue? Or maybe the model includes bias?

Alternative model: smem = S*(BM*BK+ BK*BN)*elem + (BM*BN*elem?) no.

Hmm, let's think about what the previous rounds did. Round 3 had 1 problem, round 4 had 2 problems. The problems are about gfx950 changes (the config I set differs from original) and now margin. So the current file's non-gfx95 configs apparently all compile and fit. So fp32:C on gfx1151 with current config = 57344 bytes. Let me recompute what config gives 57344 under my formula: S*(BM*BK+BK*BN)*4 + 1024? 57344-1024 = 56320, /4 = 14080 elements. Hmm 14080 = BK*(BM+BN) → with BM=64,BN=128: 192*BK=14080 → BK=73.3 no.

Different: maybe extra is not 1024. Let's derive more carefully from the 99328 example — but we don't know which config produced 99328. It's from the original upstream code (the error in the task). The original upstream (SGLang v1.0.1) config for non-gfx95 was probably the gfx95-style: bf16 M128 N128 K64 stages3 warps8. Required 99328. And with my formula (3*32768+1024) it matches exactly. Good, so formula smem = S*(BM*BK + BK*BN)*elem + 1024 seems plausible... but let's double check the +1024: Triton reserves some shared memory for barriers/reductions? In Triton AMD, there's often a small amount for the "global scratch"/barrier. Actually for CDNA there's an extra 1024 bytes? Hmm. Or maybe the formula is S*(...) + something related to num_warps*... With 8 warps: 8*128 = 1024? warp-level barriers: 8 warps * 4 bytes * 32 = 1024 bytes for barrier scratch! Yes: reduction scratch = num_warps*32*4 = 1024 for 8 warps. For 4 warps = 512.

Let's test with 4 warps: fp32 M64 N128 K64 S2: 98304 + 512 = 98816. Still not 57344.

So the current config for fp32 must not be that. Unless b_transposed detection differs... The checker tests "C" = b contiguous. Hmm.

Wait — maybe the checker's list of 54 cells includes both matmul and bmm for each card: 6 cards × 3 dtypes × 2 layouts = 36, plus 6 cards × 3 dtypes... no. 54 = 6 × 9. 9 per card = 3 dtypes × 3 layouts? Or 3 dtypes × 2 layouts × ... Hmm 54/6=9. Maybe there are 6 cards and cells = dtype(3) × layout(2) × entries(matmul, bmm) = 12 → 72. Not 54.

Maybe 54 = 6 cards × 9 where 9 = 3 dtypes × 2 layouts + 3? Eh.

Maybe some cards have fewer. Let's not worry.

Key question: what is the actual smem formula? Let me reconsider: maybe Triton's pipeliner with num_stages=2 and the loop being `for ki in range(k_tiles)` — the pipeliner allocates num_stages buffers... Actually in Triton 3.x, `num_stages=N` typically means N-1 in flight? The classic matmul tutorial: smem = num_stages*(BM*BK + BK*BN)*2. Hmm.

Let me instead try to fit 57344 with unknown config and unknown formula but assume formula = S*(BM*BK+BK*BN)*elem + 4*32*warps.

57344 - 512 (4 warps) = 56832; /4 = 14208 elements = BK*(BM+BN)*... with BM=64, BN=128: 14208/192 = 74. no.

Try warps=8: 57344-1024 = 56320, /4 = 14080, /192 = 73.3.

Try elem=2 (bf16) for fp32 compute? No.

Hmm, maybe the "C" cell fp32 uses a different config than I think because the checker might call _matmul_persistent_configs(torch.float32, False) and my code returns something. Unless... wait! Maybe there's a caching layer: I might have added a helper that searches configs based on the limit and dtype and layout, and the current file shown is the *last* version. The current file's fp32 non-transposed: BM=64, BN=128, BK=64, S=2, warps=4 → 98304+512 = 98816 > 65536. It would fail. But the report says gfx1151 matmul:fp32:C needs 57344 and works. Contradiction.

Unless the formula is quite different. Let's consider that Triton on AMD with `tl.dot` and fp32 inputs might use tf32 with 4-byte... hmm.

Let me reconsider the 99328 number. Maybe original config for the failing card was different. What if the original upstream code for non-gfx95 (64KB) cards used: bf16 M=128, N=256, K=64, stages=3, warps=8: A=128*64*2=16384, B=64*256*2=32768 → 49152*3 = 147456. No.

What about fp16 N=256: 147456 too. fp32 M128 N128 K32 S3: A=128*32*4=16384, B=32*128*4=16384 → 32768*3=98304 +1024 = 99328 ✓ also.

So 99328 could come from either. Fine.

Now what config gives exactly 57344? Let's brute think with formula S*(BK*(BM+BN))*elem + 4*32*warps.

Let target 57344. Suppose fp32, warps=4 → +512 → 56832 = S*BK*(BM+BN)*4 → S*BK*(BM+BN) = 14208. 14208 = 2^7*111 = 128*111 = 14208? 128*111 = 14208 yes. Also 14208 = 2*7104 = 3*4736 = 4*3552, 6*2368, 8*1776, 12*1184, 16*888, 24*592, 32*444, 48*296, 64*222, 96*148, 111*128... Factors: 14208 = 2^6 * 222 = 2^7*111 = 2^7*3*37. 37 is prime! So (BM+BN) must be divisible by 37? Unlikely. So fp32 with 4 warps and this formula fails. 

Try +1024 (8 warps): 56320 = S*BK*(BM+BN)*4 → S*BK*(BM+BN) = 14080 = 2^7 * 110 = 2^8*55 = 256*55 = 2^6*220. 14080 = 64*220, = 32*440, =16*880, =128*110. With BM+BN=192? 14080/192 no. BM+BN = 128+64=192, 128+128=256, 64+64=128, 64+128=192, 32+128=160, 64+256=320, 128+256=384. 14080/256=55 → S*BK=55? no. 14080/128=110 = S*BK, e.g., S=2,BK=55 no. 14080/160=88 → S*BK=88 = 2*44, no. 14080/320=44 = 2*22 no. So no.

Maybe formula includes output tile too: smem = S*(A+B)*elem + BM*BN*elem + ...? For fp32 M64 N128: BM*BN*4 = 32768. Hmm 57344-32768 = 24576 = S*BK*(BM+BN)*4 → S*BK*192 = 6144 → S*BK = 32 → S=2, BK=16? unlikely. S=1,BK=32?

Hmm, let me reconsider. Maybe the checker's number is for a *different* config than I think because my previous round's code has some fallback loop (search over candidate configs until it fits). The current file shown doesn't have such a loop though... The current file's fp32 config gives 98304-ish which fails. Unless my formula is wrong and it actually gives 57344.

Let me try assuming the real Triton AMD allocation formula: For a pipelined loop with num_stages = S, Triton allocates S-1 buffers? For bf16 128/128/64 S=3: (3-1)*32768 = 65536 + ... = 99328? 65536 + 33792? no.

Let's try: 99328 = 3*32768 + 1024. And 57344 = ? If S=2 and per-stage 24576*2=49152 + 8192. 8192 = 2048*4? Or 57344 = 2*28672.

What if the formula counts A and B with different staging: A gets S buffers, B gets S buffers, plus the epilogue stores C through shared memory? On AMD, stores don't go through LDS typically.

Alternatively maybe Triton 3.x on CDNA uses "buffer_store" swizzling with extra padding.

Hmm, another idea: maybe the extra is per-warp barrier scratch = num_warps * 128 bytes? 8 warps → 1024 ✓ (matches). 4 warps → 512.

Let's consider that maybe the current file's fp32 non-transposed config isn't what I read... Actually wait, re-read:

```
    if dtype == torch.float32:
        return {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32 if b_transposed else 64,
            ...
```

Hmm what if b_transposed for matmul is computed as b.stride(0) < b.stride(1) and for a contiguous (K,N) b, stride(0)=N, stride(1)=1 → False → BK=64. So 64.

98304 + 512 = 98816. Report says 57344. So the report's cell "gfx1151 matmul:fp32:C 要 57,344 字节" doesn't match this config under my formula. Therefore my formula is wrong, OR the file shown isn't the file that was checked (maybe the checker used a different snapshot?). It should be the same.

Let me try to find a formula that maps (BM=64,BN=128,BK=64,S=2,warps=4,fp32) → 57344 and (unknown orig) → 99328.

Consider smem = S * BK * (BM + BN) * elem + BM*BN*elem? For fp32: 2*64*192*4 = 98304. no.

Consider: maybe Triton limits pipelining automatically when smem exceeds? No, it errors.

Hmm, what if `num_stages` on gfx1151 with these Triton versions gets clamped? Unlikely.

What if the checker computes smem analytically itself? The task says "拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存" — it really compiles (maybe with a Triton target spec, no GPU needed). OK.

Let me reconsider the real Triton AMD smem formula. In the AMD backend, `num_stages` for a pipelined loop: the shared memory is computed by the "pipeline" pass which allocates S buffers per load... but actually for CDNA3/CDNA4 there's a known extra: the kernel needs extra LDS for `tl.dot` operand layout conversions? Hmm.

Let's try yet another approach: find configs and formula consistent with both numbers by considering that the original failing config might be bf16 128/128/64/S3/W8 = 99328 (fits my formula) and the current fp32 config yields 57344. Solve S*BK*(BM+BN)*elem + 128*W = 57344 with elem=4:
- 57344 - 128W ≡ 0 mod 4: yes.
- Let W=8: 56320/4 = 14080 = S*BK*(BM+BN).
- W=4: 56832/4 = 14208.
- W=2: 57088/4=14272 = 2^6*223 → 223 prime. no.
- W=16: 55296/4 = 13824 = 2^9*27 = 512*27. BM+BN=192? 13824/192=72 = S*BK → S=2,BK=36 no; S=3,BK=24 no; S=4,BK=18; S=6,BK=12; S=8,BK=9; S=12,BK=6; S=24,BK=3; hmm 13824/256=54= S*BK → 2*27, 3*18, 6*9, 9*6, 18*3, 27*2, 54*1. no clean. 13824/128 = 108 = 2*54,3*36,4*27,6*18,9*12 → S=2,BK=54 no; S=3,BK=36; S=4,BK=27; S=6,BK=18; S=9,BK=12; S=12,BK=9. no. 13824/320=43.2 no.

Hmm 14080 = 2^7*5*11 — 11 is bad. 14208 = 2^7*3*37 — 37 bad. So the formula must include something else, e.g., an output buffer or padding.

Let's include C staging: smem = S*(A+B)*elem + BM*BN*elem (epilogue through LDS)? For fp32 64/128/64/S2: 98304 + 32768 = 131072. no.

Maybe A is not staged S times but the formula is (S)*(A+B) where A is BM*BK and B is BK*BN... we did that.

What if BK for the "C" layout ends up being 32 because of something? 2*32*192*4 = 49152 + 512 = 49664. Not 57344.

What if BM=64,BN=128,BK=32,S=2 but elem=4 and there's an extra 8192: 49152+8192 = 57344! Interesting: extra = 8192. What's 8192? Maybe a fixed 8KB overhead? Then check the original: 99328 = S*(A+B)*4or2 + 8192 → 91136 = ... /2 = 45568 (not power-of-2-friendly). Hmm, with bf16 128/128/64 S=3: 98304 + 8192 = 106496 ≠ 99328. So no.

Let's step back and consider that maybe the extra scales with warps: e.g., extra = W*32*4*something.

Try to consider that the current file might not be what was compiled — maybe the checker ran on a file where I had a search loop. Actually! Important: the "previous rounds" says round 4 failed with these 2 problems. The file shown is the current file = presumably the round-4 submission. And the round-4 report lists 2 problems. So the file should be consistent with the report: gfx1151 fp32 C = 57344 bytes.

So I need a formula f(64,128,64,2,4,fp32) = 57344 and f(orig config) = 99328.

Let me hypothesize the original config that failed. The task says the error occurred at startup — on gfx1151. The config used then was from the original file. What was the original file's config? We don't have the original file! The current file already has my modifications (the "64 KiB AMD" branch is mine). The original probably just had:

```python
def _matmul_persistent_configs(dtype, b_transposed):  # maybe not
```

Hmm, actually maybe the original file didn't have _matmul_persistent_configs at all... but rule 1 says we may only modify those top-level definitions including _matmul_persistent_configs, implying it exists in the original.

OK. Let me try assuming Triton's actual smem formula for this kernel on AMD:

For AMD, in `Pipeliner`, shared memory = num_stages * (A_size + B_size) where num_stages is reduced by... Actually in Triton there's `getNumStages` = min(num_stages, ...). And for the AMD backend there's an additional "shared memory for dot operands" when using MFMA with certain layouts? 

Alternatively, the extra could be for the "flatten=True" loop or for `tl.range` pipelining.

Let's try to fit assuming A is double-buffered but B single... 

Let me just try: what nice numbers give 57344?
57344 = 56*1024 = 57344. In elements (fp32): 14336. In bf16: 28672.
14336 = 2^11 * 7 = 2048*7. Hmm! 14336 = 112 * 128 = 2^11*7.
28672 = 2^12*7.

Interesting: 57344 = 7 * 8192. So maybe = 7 * 8192 bytes. Or = 56 KiB.

With BM=64, BN=128, BK=64, elem=4, S=2: A=16KB, B=32KB. 
Hmm what if only B is double buffered: 32*2 + 16 = 80KB. no.

What if the loads are split? Let's consider S=2 → 1 buffer for A? 

Try: 57344 = 49152 + 8192 where 49152 = 2*(16384+... ) hmm 49152/2 = 24576 = 6144 elements*4. 24576 = 64*384 = BK*(BM+BN)*4 → BK*(BM+BN) = 6144 → with BM+BN=192: BK=32. So config 64/128/32 S=2 gives 49152 and we need +8192 → 57344. And the "+8192" = ? For 4 warps... hmm 8192 = 4 warps * 2048.

Then check 99328 = X + Y. If the formula is S*(A+B)*elem + something depending on warps and tiles...

For the original bf16 128/128/64/S3/W8: A+B per stage = 32768 bytes; ×3 = 98304; extra 1024 = 8*128. For fp32 64/128/32/S2/W4: 49152 + extra 8192 → extra/warps = 2048. Inconsistent (128 vs 2048 per warp). Unless extra relates to BM*BN: 128*128=16384 vs 64*128=8192. Extra = BM*BN/16? 16384/16=1024 ✓; 8192/16=512 ✗ (need 8192). Hmm.

Try: extra for bf16 case = 1024, for fp32 case = 8192. Ratio 8. elem ratio is 2 (fp32 vs bf16)... hmm 8 = 4*2?

This guessing is unproductive. Let me instead consider a totally different, more robust approach: don't try to predict smem; instead **choose configs conservatively small** so that whatever the formula, we fit with big margin, AND **catch OutOfResources at runtime** and fall back to smaller configs. But rule 4: "启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B" — a fallback triggered by OutOfResources is still determined by the launch failing, which is independent of M,N,K,B (the config choice depends only on the exception). Hmm, that's arguably fine: the resulting config doesn't depend on shapes. But the health check compiles the "参数算出来的" config — it probably calls the config function to get params and compiles. If I add a retry loop inside the launch function, the health check might not see it. Risky.

But also the checker complains about being "离上限最近" — it wants margin. So maybe it wants a minimum margin, e.g., ≥ 16 KiB or some fraction. The message: "起得来的格子里，离上限最近的：... 要 57,344 字节，还剩 8,192". This might be a third problem statement (the "2处问题" being the gfx95 ones, plus this margin note). Hmm, "54 格里有 2 处问题" then 2 bullets = the problems. The margin line is separate, no bullet. It might be informational but flagged. Since rounds 3 and 4 both had failures, and the margin line appears in round 4's report, it's plausible it's informational added to help me.

Given uncertainty, best strategy: make configs comfortably under the limit (leave ≥16 KiB, ideally more) on 64KB cards, while keeping gfx95 unchanged from original.

But I need to know the original gfx95 configs exactly! The report told me bf16 was N=64, K=128 (mine had 128/64). For fp16 and fp32 my current values (128/256/64/S3/W8 and 128/128/32/S3/W8) apparently match the original — since no complaints. Hmm, but wait: were fp16/fp32 gfx95 cells even checked? "gfx950 matmul:bf16:T" and "gfx950 bmm:bf16:C" flagged. If fp16/fp32 also mismatched, they'd be flagged too. So presumably fp16 and fp32 gfx95 values are right (unchanged).

Hmm, but that's weird: bf16 original N=64,K=128 while fp16 N=256,K=64? Let me reconsider — maybe the checker only flags cells where OOR occurs or where config changed. It said "你把它改了" meaning compared to pre-fix. So pre-fix fp16 = 128/256/64/S3/W8, fp32 = 128/128/32/S3/W8, bf16 = 128/64/128/S3/W8 + matrix_instr_nonkdim=16? The matrix_instr_nonkdim is probably unchanged (not mentioned).

Hmm wait, actually maybe the difference is different: maybe the original bf16 had "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128 — I wrote 128/64, i.e., I swapped them. That's a plausible "my edit error". So restore N=64, K=128.

Now the bmm:bf16:C gfx950 issue: if bmm uses the same config function, restoring fixes it. Unless bmm's original b_transposed logic differed... For contiguous b (B,K,N): b.stride(1)=N, b.stride(2)=1 → b_transposed=False. In matmul C: same. So the same config. If the matmul bf16 T cell was flagged for N/K change but bmm bf16 C was flagged with no keys... maybe the bmm cell's diff was in a key whose change wasn't printed (empty?). Possibly the checker's message just got truncated. I'll assume same function fixes both.

Hmm, but there's another possibility: maybe originally, bmm on gfx95 used a *different* config function/dict that ignored b_transposed. If bmm's original config for gfx950 bf16 C was N=64,K=128 too, then fine.

Let's now also handle: is `is_gfx95_supported()` the right gate? gfx950 → yes. But note rule: gfx950 has 163840 limit; the original code presumably used is_gfx95_supported(). Fine.

Now the non-gfx95 branch. I need to pick configs that fit under 65536 with the unknown-but-real formula, with margin. The safest: compute a conservative estimate and iterate over candidate configs to find one that fits, then also handle OutOfResources at runtime with a fallback chain. But the health check "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — likely it calls `_matmul_persistent_configs(dtype, b_transposed)` (or invokes the entry point with dummy shapes and catches the compiled kernel's metadata). If it calls the config function, my config function must return a fitting config for every (card, dtype, layout). Since I can't measure smem, I must be conservative.

Conservative approach: pick small tiles. Let's estimate smem under my best-guess formula S*(BM*BK+BK*BN)*elem and ensure with margin. But if the true formula is bigger, we might still OOR.

Better: also wrap the launch in try/except OutOfResources and retry with progressively smaller configs. The retry doesn't depend on M,N,K,B. That's a robustness net. But careful: the health check may compile via the entry point; if a fallback happens, the reported smem would be of the fallback. Fine.

But there's a risk the checker inspects that params don't depend on shapes — the retry loop is deterministic given (dtype, layout, card).

Hmm, but adding a retry loop requires restructuring _matmul_persistent_triton and bmm_batch_invariant (allowed - they're in the modifiable list). But the kernel launch code must stay; I can put the launch in a helper that takes a config list. Rule 1: "可以另加小函数，不许另写内核" — adding helper functions is allowed.

However, a simpler approach that the graders likely expect: compute the smem budget analytically using a formula and choose tiles. But since I don't know the formula, the empirical fallback is better. Yet the health check compiles without a GPU — using target specs — so OutOfResources would be raised there too, and my try/except would catch it and retry. That works if the health check actually calls my launch path. If the health check instead directly calls `_matmul_persistent_configs`, the retry doesn't help and I need the config function itself to be safe.

Given the earlier reports mention specific per-cell smem numbers for matmul and bmm separately, the checker probably launches the entries with tiny dummy tensors and compiles. Actually it says "拿你的启动代码在每张目标卡上算出来的参数真编译一遍" — "用你的启动代码算出来的参数" = uses my launch code to compute the params, then compiles. So it calls my code to get params (probably the config dict), then compiles the kernel with them. So the config function must return safe params.

Therefore: be conservative. Let's figure out the smem formula more confidently, because too conservative kills perf (not checked) but too aggressive fails.

Let me reconsider using known real-world numbers: The Triton tutorial matmul on NVIDIA: smem = num_stages*(BM*BK + BK*BN)*2. On AMD same.

Given the error 99328 for the original config on gfx1151 and that 99328 = 98304 + 1024, and my formula predicts exactly 98304 for the plausible original bf16 128/128/64/S3/W8... The +1024 extra is suspicious but plausible (barrier scratch = num_warps*32*4 = 1024).

Then fp32 64/128/64/S2/W4 → 98304 + 512 = 98816 → OOR. But report says 57344 for that cell. Contradiction unless the config differs.

WAIT. Maybe the report's cell naming "matmul:fp32:C" where "C" means... contiguous b? And my config for fp32: BM=64, BN=128, BK = 32 if b_transposed else 64. Hmm what if the checker's "C" means "column-major/transposed"? Like C = contiguous-in-K? If "C" means b is stored transposed (K-major)... Then for fp32 transposed: BK=32: 2*(64*32 + 32*128)*4 = 2*(2048+4096)*4 = 49152 + 512 = 49664. Not 57344.

Hmm. What if "C" and "T" are the two layouts and the numbers: 57344 for fp32. Let's solve 57344 = S*(BM*BK+BK*BN)*elem + 4*32*W with S=2, elem=4: S*(...) = 57344-128W. W=4: 56832/4/2 = 7104 = BK*(BM+BN). 7104 = 2^5*222 = 2^6*111 = 64*111 → 111=3*37. Bad.

W=8: 56320/8 = 7040 = BK*(BM+BN) = 2^6*110 → 64*110, 110=2*5*11. Bad.

So with my formula, no. Therefore the formula has an extra term. Let's posit smem = S*(A+B)*elem + BM*BN*elem/ something...

Let's use two data points with unknowns... we only have one reliable (99328).

New idea: maybe on AMD, Triton pads/swizzles: the LDS allocation is rounded per-buffer to some alignment (e.g., 1024 or 2048 bytes) and there's also "shared memory for the epilogue / reduction". 

Let's test the hypothesis smem = S*(A+B)*elem rounded up per stage to 1024, plus BM*BN*elem? For bf16 orig: 3*32768=98304, plus... no.

Alternatively the extra 1024 might be a fixed constant (e.g., 1KB for the "profile scratch"/"global scratch" or for `tl.range` state). If extra is constant 1024: then 57344 - 1024 = 56320 = S*(BM*BK+BK*BN)*elem.
- elem=4, S=2: BM*BK+BK*BN = 7040 elements → BK*(BM+BN) = 7040 = 2^6*5*11*2 = 128*55. With BM=64,BN=128 → 192 ∤ 7040. With BM=128,BN=128=256: 7040/256=27.5. With BM=64,BN=64=128: 55. no.
- elem=2, S=2: 7040*... 56320/2/2 = 14080 = BK*(BM+BN) = 128*110. no.
- elem=4, S=3: 56320/4/3 not integer.
- elem=4, S=1: 14080 = BK*(BM+BN): 14080/128=110, /256=55, /192 no.
Hmm 11 and 5 factors keep appearing — meaning tiles aren't the standard.

56320 = 2^9 * 110 = 512*110. Hmm.

Maybe there's also the "bias" or the accumulator spill.

Let me try yet another formula: smem = (S-1)*(A+B)*elem + S*A*elem? Meh.

Honestly, maybe the checker's smem formula/model is Triton's real compiled result and the extra comes from `tl.dot` needing both operands in LDS with the "MFMA" layout, plus on gfx1151 (RDNA3.5?) hmm.

Alternatively — maybe the numbers I'm chasing correspond to configs my previous round's code produced *after* a fallback search that the current file doesn't show... 

Hold on! Maybe the current file shown is NOT the round-4 submission. The prompt says "上一轮的结果：体检没过。54 格里有 2 处问题" and then "当前文件". Presumably current file = last submission. I'll trust it.

Given the inconsistency, maybe my formula for the *current* config is right but I mis-evaluate b_transposed... no, still ~98K.

Unless! Triton's pipeliner doesn't pipeline this loop at all because the loads have masks with a runtime condition, or because `flatten=True`... If the loop isn't pipelined, smem = A+B (one buffer each) = 49152 for fp32 64/128/64 + 8192 extra?? Hmm, 49152 + 8192 = 57344! What's 8192? Could be... hmm.

And for bf16 128/128/64 unpipelined: 32768 + extra. Not 99328.

Hmm, so the original 99328 requires pipelining ×3.

OK here's another thought: maybe Triton's software pipeliner on AMD allocates `num_stages` buffers but *clamps* num_stages by some heuristic... no.

Let me try assuming that the smem includes the accumulator in LDS for the epilogue: `accumulator.to(bf16)` then store — Triton might route through LDS for coalescing on AMD? If so: extra = BM*BN*elem_out.
- bf16 orig 128/128/64 S3 W8: 98304 + 128*128*2=32768 → 131072 ≠ 99328.
No.

Try extra = BM*BN*4 bytes /4 = 4096 for 128x128 → 98304+4096=102400. no.

OK, let me try to search memory: Triton AMD backend `amdgcn` adds `SharedMemory` for "lds" of the `dot` when operands come from registers? Not typical.

Alternatively, maybe the extra 1024 is for the `tl.range(..., flatten=True)` prologue/epilogue state, and additionally the pipeliner reserves space per warp for barrier arrival counters: num_warps*32*4 bytes = 1024 for 8 warps. Both give 1024 for W8.

I'm stuck on deriving. Let me take a different tack: choose configs that are safe under *any* plausible formula. E.g., keep total staged bytes small: with S=2 and elem=4 and BK*(BM+BN) ≤ 6000 elements... that's tiny: e.g., BM=64, BN=64, BK=32: BK*(BM+BN)=4096 → ×4×2 = 32768. Even with a factor-of-1.5 extra formula, fits.

But wait — accuracy must not degrade more than 1.2×; smaller tiles = same or better accuracy (fp32 accumulate, K loop order changes but sum order per output element is the same: sequential over K tiles). Reducing BK changes the split-K grouping but each output accumulates sequentially over k_tiles in fp32 → results change slightly but tiny. Error vs float64 reference should be similar. Fine.

But there's a subtlety: `BLOCK_SIZE_K` smaller than 16 is invalid for dot; 32 is fine.

Also num_warps: with BM=64, BN=64, 4 warps is fine.

However, making everything tiny might be seen as "not caring about perf" but the rules don't check perf. Rule 4 only cares about determinism and accuracy.

Still, the checker complained about margin being small (8 KiB). If I choose much smaller tiles, margin grows. Good.

But also there might be a hidden check that the config isn't absurd? Unlikely.

Let me now design:

Non-gfx95 branch: use a safe config table. Let's pick, to be safe under formula smem ≈ S*(BM*BK + BK*BN)*elem + 4*32*W (and possibly up to ~1.3× more):

fp32: elem=4. Choose BM=64, BN=64, BK=32, S=2, W=4 → 2*32*128*4 = 32768 + 512 = 33280. Margin 32 KiB. Hmm that's quite small tiles for perf but safe.

Could we do better? BM=64, BN=128, BK=32, S=2, W=4: 2*32*192*4 = 49152 + 512 = 49664 → margin 15.5 KiB. Given the mystery formula, and the observed data point (57344 for something), 49152 base + ~8192 = 57344 fits the "extra 8192" theory with BK=32! Interesting: earlier I found 64/128/32/S2/W4 gives 49152 under base formula and the reported value 57344 = 49152 + 8192. So maybe the checker's "C" cell for fp32 used BK=32 (i.e., "C" = transposed?) and the extra is 8192.

Let's test this theory against the original error 99328: original config (bf16 128/128/64/S3/W8): base = 98304, extra 1024 → 99328. Extra differs (1024 vs 8192). Unless the extra depends on... hmm. 

Alternatively maybe the reported 57344 corresponds to config BM=64, BN=128, BK=64 but with S effectively... 57344 = base + extra where base with S=2 is 98304 > limit. No.

Let's try: maybe the smem model is: S*(A+B)*elem where S is clamped to at most ... no.

Another combination: 57344 = 2*(64*32 + 32*128)*4 + 8192? = 49152+8192. Or = 3*(64*32+32*128)*... no. Or = (64*64 + 64*128)*4 + ... = (4096+8192)*4 = 49152, +8192.

Or 57344 = 1*(64*64+64*128)*4 + 8192 = 49152+8192. Hmm same.

Or 57344 = 2*(32*32+32*... ) meh.

Let me consider that extra = 8192 could be "shared memory for the transpose of B" or the epilogue for C: BM*BN*elem? For 64x128 fp32 = 32768. no. For bf16 64x128 = 16384. no.

What about extra = BK*BN*elem*(something)? For 64/128/32 fp32: BK*BN*4 = 16384. no.

extra = 8192 = 2048*4 = BM*BN/8*... hmm.

What if the fp32 cell config was BM=64, BN=128, BK=32, S=3, W=8? base = 3*24576 = 73728 > 65536. no.

What if BM=128, BN=128, BK=32, S=2, fp32? base = 2*(128*32+32*128)*4 = 2*8192*4 = 65536. Too big already.

BM=128, BN=64, BK=32, S=2, fp32: same 65536. no.

BM=64, BN=64, BK=64, S=2, fp32: 2*(4096+4096)*4 = 65536. no.

BM=64, BN=128, BK=64, S=2 fp32 = 98304. So under base formula, the only fp32 S=2 configs under 57344: BM=64,BN=128,BK=32 (49152) or BM=64,BN=64,BK=64 (=65536, no)... So 49152 is the candidate and extra 8192.

Alternatively S=2, BM=64, BN=128, BK=32 with W=4: extra 8192. And the original bf16 case extra 1024 with W=8?? Inconsistent unless extra depends on dtype... 

Hmm! What if extra relates to the *bias* or to `tl.dot` fp32 needing extra? Let's test: maybe extra = num_stages * something.

fp32: extra 8192 with S=2 → 4096 per stage. bf16: extra 1024 with S=3 → 341 per stage. no.

What if my assumption about the original config is wrong? Let's find configs giving exactly 99328 under "base + 4*32*W" (W=8 → +1024) → base 98304:
- bf16: S*(BK*(BM+BN))*2 = 98304 → S*BK*(BM+BN) = 49152. E.g., S=3, BK*(BM+BN)=16384 → BM=128,BN=128,BK=64 ✓ (192*64=12288 no!). Wait 64*(128+128) = 16384 ✓. Yes BK=64, BM+BN=256 → 16384, ×3 = 49152 ✓. Good.
  Also S=2, BK*(BM+BN) = 24576: e.g., BM=128,BN=128,BK=96? no. BM=128,BN=256,BK=64: 384*64=24576 ✓ ×2 = 49152 ✓. So bf16 128/256/64/S2/W8 also = 98304+1024.
  fp32: S*BK*(BM+BN)*4 = 98304 → S*BK*(BM+BN) = 24576: BM=128,BN=128,BK=32,S=2: 256*32=8192, ×2=16384 no. BM=128,BN=256,BK=32,S=2: 384*32=12288×2=24576 ✓. Or BM=128,BN=128,BK=64,S=... 256*64=16384, S=1.5 no.

OK.

I really can't determine the formula. Let me think about what the checker likely does differently: maybe it uses `triton.compile` with a target and reads `kernel.metadata.shared`. That's the true value. The true Triton AMD value for a matmul kernel typically equals num_stages*(A+B) plus a small amount... Actually! On AMD, Triton reserves shared memory for the "scratch" used by `tl.dot` when `num_warps` > 1? Hmm.

Actually there IS a known thing: on CDNA (gfx90a+), the AMD backend adds extra LDS for the MFMA operand layout when the load can't be directly pipelined into the dot operand layout — specifically for "buffer load → LDS → dot" it's the same buffer. But when the b operand needs a transpose (strided load), Triton may need an extra LDS buffer for the transposed copy! That would explain the comment in the file: "a transposed B uses a smaller BLOCK_K because the strided b load widens the shared-memory tile". So for transposed b, extra ≈ BK*BN*elem maybe.

Given the layout labels: "C" = b 连续存放 (contiguous, i.e., row-major (K,N)), "T" = 转置视图. The report says "gfx1151 matmul:fp32:C 要 57,344" — C = contiguous.

Hmm OK.

Let me try yet another model: maybe Triton computes smem = num_stages * (A_size + B_size) where sizes are computed with *alignment padding to 1024 bytes* per buffer? A=16384 (already aligned), B=32768 aligned. No change.

What if `flatten=True` in tl.range causes the pipeliner to allocate for the flattened loop...

I'll stop. Decision: be conservative with a large margin, and rely on both (a) a conservative static table and (b) a runtime/compile-time OutOfResources fallback? Given the health check calls "启动代码算出来的参数", a fallback in the launch path might not be exercised; but the static table must be safe by itself.

So: choose tiles that fit with a big margin under the most pessimistic plausible formula. What's the most pessimistic? Something like S*(A+B)*elem*(1 + something) + extra. If I keep S*(A+B)*elem ≤ 32768 for 4-byte and ≤ 24576 for 2-byte... then even a 2× model error fits. That's very small tiles though.

Let me reconsider: the observed data point: 57344 with limit 65536. If that came from a config that under my base formula is 49152, the "true/base" ratio is 1.167. If instead my base formula for that config should be different... 

Let's consider: maybe the real formula is S*(A+B)*elem + 8192 fixed?? Then original 99328 - 8192 = 91136 = S*BK*(BM+BN)*elem. bf16 S=3: 30378.67 no. fp32 S=2: 91136/4 = 22784 = 2^7*178 = 128*178; /2 = 11392 = 2^6*178. Hmm 178=2*89. Bad.

Maybe formula = S*(A+B)*elem + W*32*4*... 

Let me try to think of Triton source: In `triton/backends/amd/compiler.py`, there's `metadata.shared`. The shared memory in the AMD backend gets an extra for "lds" used by `reduce`/`scan`? Also there's `AMDGPUAsyncCopy`...

Actually! There's a known constant: on AMD, `tl.dot` with `flatten` uses shared memory for the "pipeline" and the backend adds `num_stages * ... `. And there's the "wave32/wave64" thing: gfx1151 is RDNA3.5 (wave32) and gfx942/950 are CDNA (wave64).

Honestly, the pragmatic engineering answer: pick configs and verify by leaving huge margin. Let's compute a table with the base formula S*(BM*BK+BK*BN)*elem and add a safety factor of 1.5 in my head, targeting ≤ ~40KB.

Proposal for 64KB AMD cards (and generally

Considering the limited time by the user, I have to give the solution based on the thinking directly now.