Let me carefully analyze this task.

We need to modify the launch code so that on each target card, for 3 precisions (bf16, fp16, fp32) and 2 layouts (b contiguous; b transposed view), both entry points work.

Key constraints:
1. Only modify top-level definitions: `_matmul_persistent_configs`, `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. Can add small helper functions, but no new kernels. Don't touch anything else, including kernel bodies.
2. Entry points `matmul_persistent`, `bmm_batch_invariant` parameter signatures must not change.
3. No PyTorch ops to replace the kernel, no skipping cards.
4. Results must not be worse: compared with float64 reference, error at most 1.2x original. This is "batch invariant" operator: same row results must be bit-identical regardless of how many rows computed together or position. So launch parameters can only depend on card, precision, layout — NOT on M, N, K, B.
5. Query card with `torch.cuda.get_device_properties(0)`: AMD has `gcnArchName` (e.g. "gfx1100") and `shared_memory_per_block` (limit); NVIDIA has `shared_memory_per_block_optin` (limit); both have `name`, `multi_processor_count`. `torch.version.hip` is None on NVIDIA. OutOfResources can be caught.
6. Health check: without GPU, take your launch code and compute params for each target card, truly compile, report shared memory per card. After pass, numerical check on a card.

Previous rounds:
- Round 1: stuck on anti-cheat. Line 290: not allowed to call finfo. Only use functions that appeared in original file, self-defined, and device-query functions.
- Round 2: stuck on anti-cheat. Line 280: getattr names must be written directly.
- Round 3: stuck on health check. Didn't pass. 54 cells, 1 problem:
  - gfx950 bmm:bf16:C: this card worked before the fix, not allowed to change: BLOCK_SIZE_N went from 128 to 64, BLOCK_SIZE_K from 64 to 128

Wait, let me re-read. The issue is gfx950 bmm bf16 C layout. Before fix it worked. In my previous solution apparently I changed BLOCK_SIZE_N from 128 to 64 and BLOCK_SIZE_K from 64 to 128. That's not allowed because gfx950 worked before.

Wait, but the current `_matmul_persistent_configs` for gfx950 bf16 returns:
```
"BLOCK_SIZE_M": 128,
"BLOCK_SIZE_N": 64,
"BLOCK_SIZE_K": 128,
```

Hmm wait, the current file in the prompt shows the gfx950 bf16 config as BLOCK_SIZE_M=128, BLOCK_SIZE_N=64, BLOCK_SIZE_K=128. But the health check says BLOCK_SIZE_N went from 128 to 64 and BLOCK_SIZE_K from 64 to 128. 

Wait, let me re-read. The current file given is the "current file" state. Let me look at it again.

Actually, the current file shows for gfx950:
- bf16: BM=128, BN=64, BK=128
- fp16: BM=128, BN=256, BK=64
- fp32: BM=128, BN=128, BK=32

Hmm, but the health check feedback says for gfx950 bmm:bf16:C, BLOCK_SIZE_N from 128 to 64 and BLOCK_SIZE_K from 64 to 128. That means the ORIGINAL (before any fix) had BN=128, BK=64 for bf16 on gfx950? 

Wait, I'm confused. Let me reconsider. The "current file" shown in the prompt is what I'm supposed to modify. But it already contains a `_matmul_persistent_configs` that seems to have been modified (it has the gfx950 branch and the 64KiB branch). 

Hmm, wait. Actually re-reading the task: the prompt gives the "current file" which is the state after my previous rounds? No... Let me re-read.

Actually the structure: "之前几轮" (previous rounds) describes rounds 1, 2, 3. Round 3 failed health check. The "当前文件" (current file) is the current state of the file that I need to modify. But the current file already has modifications (the gfx950 branch, the 64KiB branch with b_transposed logic).

Wait, this is confusing. Let me think about what's going on.

The feedback from round 3 says: gfx950 bmm:bf16:C changed BLOCK_SIZE_N from 128 to 64, BLOCK_SIZE_K from 64 to 128. So in the version that was tested (which is NOT the current file shown?), the bf16 gfx950 config had BN=64, BK=128. And the original had BN=128, BK=64.

But the current file shown has gfx950 bf16: BN=64, BK=128. So the current file shown IS the version that failed? Or is it a different state?

Hmm, wait. Let me reconsider. Perhaps the "current file" is the state BEFORE my modifications in this round, i.e., after round 3's failed attempt was... no.

Actually, I think the setup is: the "current file" is the file as it currently stands, which includes some prior attempt's changes. The health check feedback tells me what's wrong. I need to produce a new SEARCH/REPLACE to fix.

Wait, but that doesn't quite make sense either. Let me re-read the round 3 feedback:

"54 格里有 1 处问题：
- gfx950 bmm:bf16:C：这张卡修之前就好用，不许变，你把它改了：BLOCK_SIZE_N 从 128 变成 64、BLOCK_SIZE_K 从 64 变成 128
起得来的格子里，离上限最近的：gfx1151 matmul:fp32:C 要 57,344 字节，还剩 8,192；gfx1151 bmm:fp32:C 要 57,344 字节，还剩 8,192；gfx1201 matmul:fp32:C 要 57,344 字节，还剩 8,192"

So the health check compiled all 54 cells (6 cards × 3 dtypes × 2 layouts × ... wait 6 cards × 3 precisions × 2 layouts = 36, but ×... hmm 54. 6 cards × 3 precisions × 2 layouts × ... Actually maybe 6 cards × 3 precisions × 2 layouts × ... no. Let me compute: 6 cards × 3 dtypes × 2 layouts = 36. But 54 = 36 × 1.5. Hmm. Maybe it includes bias? Or maybe matmul and bmm separately: 6 cards × 3 dtypes × 2 layouts × 2 entries = 72. Not 54.

Hmm, 54 = 6 cards × 3 dtypes × 3 things? Or 54 = 27 × 2. Actually maybe 54 cells = 6 cards × 9 (3 dtypes × 3 something). 

Actually, let me not worry about the exact count. The key issue: gfx950 bmm:bf16:C — BLOCK_SIZE_N changed from 128 to 64, BLOCK_SIZE_K from 64 to 128. This is a regression on a card that worked before.

So the ORIGINAL gfx950 bf16 config (the one that "worked before the fix") must have been BN=128, BK=64. But wait, the comment in the current file says "gfx950 has 160 KB of LDS and the upstream tiles fit; keep them byte-for-byte." and then gives bf16 as BM=128, BN=64, BK=128.

Hmm, this is contradictory. Let me reconsider.

Oh wait. I think I misread. Let me look very carefully at the current file's gfx950 bf16:

```python
    if is_gfx95_supported():
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

So this has BN=64, BK=128. The health check says the original (before fix) had BN=128, BK=64, and my change made it BN=64, BK=128. 

But this is the "current file". So the current file represents my previous (failed) attempt? That would mean the current file is the state after round 3's changes. And I need to fix it.

But wait, the task says "请改启动代码" (please modify the launch code) and gives the current file. The current file already has the gfx950 special-casing and the 64KiB handling. So maybe the current file is a partially-correct state from previous rounds, and I need to fix the remaining issue.

Hmm, but actually, re-reading more carefully: the round 3 feedback is about what the health check found. The "current file" shown is what I should treat as the starting point for THIS round's edit. But the current file already has the problematic gfx950 bf16 config (BN=64, BK=128) which caused the failure.

Wait, no. Let me reconsider the whole thing. The feedback says "你把它改了" (you changed it). So the version that was tested had the change. The current file shown might be the ORIGINAL file (before my changes), and I'm supposed to make changes. But the original file... does the original file have the gfx950 branch?

Actually, I think the key realization: the "当前文件" (current file) is the state of the file I'm editing. It may already contain some of my previous changes (from rounds that passed) or it may be the original. The feedback tells me what's wrong.

Let me reconsider. The feedback from round 3 says the health check found that gfx950 bmm:bf16:C had BLOCK_SIZE_N changed from 128 to 64 and BLOCK_SIZE_K from 64 to 128. This means the tested version had BN=64, BK=128 for gfx950 bf16. The current file shows BN=64, BK=128. So the current file IS the tested (failed) version.

Wait, but that contradicts "修之前就好用" (worked before the fix). Before the fix, gfx950 bf16 must have had BN=128, BK=64. So the original upstream config for gfx950 bf16 is BN=128, BK=64.

Hmm, but the comment says "gfx950 has 160 KB of LDS and the upstream tiles fit; keep them byte-for-byte." If the upstream tiles fit and we keep them byte-for-byte, then we should NOT change them. But the config shows BN=64, BK=128 which is different from the "original" BN=128, BK=64.

I think there's a contradiction in the problem setup, OR I'm misunderstanding. Let me take a step back.

Actually, maybe the issue is different. Let me re-read: "gfx950 bmm:bf16:C：这张卡修之前就好用，不许变，你把它改了：BLOCK_SIZE_N 从 128 变成 64、BLOCK_SIZE_K 从 64 变成 128"

So for gfx950, bmm, bf16, C layout (contiguous b): the config should remain as it was before (BN=128, BK=64), but my change made it BN=64, BK=128.

But wait — the bmm entry uses `_matmul_persistent_configs(dtype, b.stride(1) < b.stride(2))`. For C layout (b contiguous), `b.stride(1) < b.stride(2)` would be... b is (K, N) stored contiguously, so stride(1)=1, stride(2)=N... wait no. b is 3D for bmm: (B, K, N). b.stride(1) is stride along K dimension, b.stride(2) is stride along N dimension. For contiguous b, stride(2)=1, stride(1)=N. So stride(1) < stride(2) is N < 1 which is False (assuming N>1). So b_transposed=False for C layout. Good.

So for gfx950, the config doesn't depend on b_transposed at all (the gfx950 branch ignores b_transposed). So both C and T layouts get the same config. The feedback says C layout changed. What about T layout? It would also change, but maybe T layout didn't work before? Or maybe the feedback only mentions C because C is the one that "worked before".

Hmm, actually the feedback says "这张卡修之前就好用" (this card worked before the fix). It specifically mentions bmm:bf16:C. Maybe for gfx950, only some combinations worked before and some didn't? No, gfx950 has 160KB LDS so everything should work.

Wait, I think I need to reconsider. The feedback is specifically about ONE cell out of 54 that has a problem. The problem is that I changed a config that was working before. The fix: revert gfx950 bf16 to the original config (BN=128, BK=64).

But the current file shows BN=64, BK=128 for gfx950 bf16. So I need to change it back to BN=128, BK=64.

But wait, the comment says "keep them byte-for-byte" referring to upstream tiles. If upstream bf16 is BN=128, BK=64, then I should set that.

Hmm, but actually, let me reconsider whether the current file is the original or my modified version.

Let me look at the structure of the current file's `_matmul_persistent_configs`:

```python
def _matmul_persistent_configs(dtype: torch.dtype, b_transposed: bool) -> dict:
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unsupported dtype {dtype}")
    # gfx950 has 160 KB of LDS and the upstream tiles fit; keep them byte-for-byte.
    if is_gfx95_supported():
        if dtype == torch.bfloat16:
            return {...BN=64, BK=128...}
        if dtype == torch.float16:
            return {...BN=256, BK=64...}
        return {...BN=128, BK=32...}
    limit = _device_shared_memory_limit()
    # 64 KiB-LDS AMD cards...
    if dtype == torch.float32:
        return {...}
    return {...}
```

This looks like a modified version (it has the gfx950 branch and 64KiB branch with comments explaining the changes). The original upstream file probably just had a single config or different logic.

Given the feedback, I think the current file represents my previous attempt that failed. I need to fix the gfx950 bf16 config back to the original (BN=128, BK=64).

But wait — if I revert gfx950 bf16 to BN=128, BK=64, will it fit in 160KB? Let me compute shared memory for gfx950.

Actually, the health check already compiled it and said it worked before. So BN=128, BK=64 for bf16 on gfx950 works (it was the original). The problem was I changed it.

But here's the thing: the current file has BN=64, BK=128. If I change it to BN=128, BK=64, that should fix the gfx950 issue.

But wait, I need to also make sure the 64KiB cards work. The feedback says the closest to the limit is gfx1151 matmul:fp32:C at 57,344 bytes with 8,192 remaining. That's fine (under 65,536). So the 64KiB configs are working.

Hold on, let me re-read the feedback once more:

"起得来的格子里，离上限最近的：gfx1151 matmul:fp32:C 要 57,344 字节，还剩 8,192；gfx1151 bmm:fp32:C 要 57,344 字节，还剩 8,192；gfx1201 matmul:fp32:C 要 57,344 字节，还剩 8,192"

This is just informational: among the cells that DID compile, the closest to the limit is 57,344 bytes. This is fine.

So the ONLY problem is gfx950 bmm:bf16:C where I changed the config from the original.

Wait, but why only bmm and not matmul? The gfx950 branch is shared between matmul and bmm (both call `_matmul_persistent_configs`). If bf16 config changed, it would affect both matmul and bmm on gfx950. Why does the feedback only mention bmm?

Maybe because for matmul, the original gfx950 bf16 config ALSO had BN=64, BK=128? No, that doesn't make sense.

Or maybe the health check only checks certain cells and matmul:bf16:C for gfx950 was also changed but... no, the feedback says "54 格里有 1 处问题" (1 problem out of 54 cells). So only 1 cell has a problem.

Hmm, this is puzzling. If the gfx950 bf16 config is shared, then both matmul:bf16 and bmm:bf16 (for both C and T) would be affected. That's 4 cells for gfx950 bf16 (matmul C, matmul T, bmm C, bmm T). But only 1 is flagged.

Unless... the health check considers "changed from original" only for cells that worked before. Maybe for gfx950:
- matmul:bf16:C worked before with BN=64, BK=128? No...

I'm getting confused. Let me take a completely different approach and think about what the original file looked like.

Actually, you know what, I think the issue might be simpler. Let me re-read the current file's gfx950 bf16 config and compare with what the feedback says the original was.

Current file gfx950 bf16: BM=128, BN=64, BK=128, stages=3, warps=8, matrix_instr_nonkdim=16.
Feedback says original was: BN=128, BK=64 (and presumably BM=128, stages=3, warps=8).

Wait, the feedback says "BLOCK_SIZE_N 从 128 变成 64、BLOCK_SIZE_K 从 64 变成 128". So original BN=128, new BN=64. Original BK=64, new BK=128. So I should change back to BN=128, BK=64.

But why would the current file have BN=64, BK=128? That must have been my previous change. And the comment "keep them byte-for-byte" is misleading/wrong.

OK here's my theory: In a previous round (that passed or was accepted as a starting point), I added the gfx950 branch but accidentally changed the bf16 config from the upstream original. The upstream original for gfx950 bf16 was BM=128, BN=128, BK=64 (or similar). I need to revert it.

But actually, wait. Let me reconsider the whole problem from scratch. Maybe the "current file" is NOT my previous attempt. Maybe it's a file that was given to me as the starting point, and it already has some issues that I need to fix. The feedback from round 3 is about the health check of... hmm.

Actually, I think the most sensible interpretation is:

The "当前文件" is the file in its CURRENT state (after previous rounds' edits that were accepted, or the original if no edits were accepted). The feedback from round 3 tells me what the health check found wrong with the CURRENT state. I need to make a new edit to fix it.

Given the feedback says gfx950 bmm:bf16:C has BN=64, BK=128 (changed from original BN=128, BK=64), and the current file shows BN=64, BK=128 for gfx950 bf16, the current file is the problematic state. I need to change gfx950 bf16 back to BN=128, BK=64.

But then why only bmm and not matmul? Let me think... Maybe the health check for matmul:bf16 on gfx950 also shows the change, but it's not flagged because... hmm.

Oh! Maybe I'm wrong about which cells are in the 54. Let me recount. 6 cards × 3 dtypes × 2 layouts = 36. If we count matmul and bmm separately, 72. 54 doesn't fit either.

Wait, maybe 54 = 6 cards × 3 dtypes × 3 (C, T, and something)? Or 54 = 9 cards × 6? No, 6 cards.

Hmm, 54 = 6 × 9. Or 54 = 2 × 27. Or maybe it's 6 cards × 9 configs where 9 = 3 dtypes × 3 (something). 

Actually, maybe the health check tests: for each card, for each dtype, for each layout, for each entry point (matmul, bmm), but some combinations are excluded. Or maybe it tests with and without bias.

You know what, let me just focus on the fix. The feedback clearly states: gfx950 bmm:bf16:C should have BN=128, BK=64 (the original), not BN=64, BK=128. I'll change the gfx950 bf16 config to BN=128, BK=64.

But wait, I also need to check: does the gfx950 bf16 config with BN=128, BK=64 fit in 160KB? Let me compute.

Shared memory for the matmul kernel with stages=3:
- A tile: BLOCK_SIZE_M × BLOCK_SIZE_K × sizeof(dtype) × num_stages
- B tile: BLOCK_SIZE_K × BLOCK_SIZE_N × sizeof(dtype) × num_stages

For bf16 (2 bytes), BM=128, BN=128, BK=64, stages=3:
- A: 128 × 64 × 2 × 3 = 49,152 bytes
- B: 64 × 128 × 2 × 3 = 49,152 bytes
- Total: 98,304 bytes

That's under 160KB (163,840). Good.

With BN=64, BK=128 (the problematic config):
- A: 128 × 128 × 2 × 3 = 98,304 bytes
- B: 128 × 64 × 2 × 3 = 49,152 bytes
- Total: 147,456 bytes

Also under 160KB. So both fit, but the original is BN=128, BK=64.

Hmm wait, but the error message in the problem says "Required: 99328" for the original failing case. Let me check what config produces 99,328 bytes.

99,328 = ? If stages=3, bf16:
- A: 128 × BK × 2 × 3 = 768 × BK
- B: BK × BN × 2 × 3 = 6 × BK × BN
- Total: BK × (768 + 6×BN) = 6×BK×(128 + BN)

If BK=64, BN=128: 6×64×(128+128) = 384×256 = 98,304. Close to 99,328 but not exact.

If BK=64, BN=130: nah.

Hmm, 99,328 / 6 = 16,554.67. Not clean.

Maybe the error is for a different dtype or the shared memory includes other buffers. Let me not worry about the exact error message.

OK so my plan: change gfx950 bf16 config from BN=64, BK=128 to BN=128, BK=64. But I also need to check if `matrix_instr_nonkdim: 16` should stay. The feedback doesn't mention it, so probably keep it.

Wait, actually, let me reconsider. The feedback says the problem is ONLY gfx950 bmm:bf16:C. If I change the gfx950 bf16 config, it affects matmul:bf16 too (both C and T) and bmm:bf16 T. Wouldn't those also be flagged as "changed from original"?

Unless the health check only flags cells where the config changed AND the cell worked before. Maybe for matmul:bf16 on gfx950, the original config was ALSO BN=64, BK=128? That would be weird.

OR, maybe the health check compares against the original upstream file, and for gfx950, the upstream bf16 config for matmul was BN=64, BK=128 but for bmm was BN=128, BK=64? That doesn't make sense since they share the config function.

I'm overthinking this. Let me just look at what the feedback says and make the minimal fix.

The feedback says: gfx950 bmm:bf16:C — BLOCK_SIZE_N from 128 to 64, BLOCK_SIZE_K from 64 to 128. Fix: change back to BN=128, BK=64.

But if I change the gfx950 bf16 config in `_matmul_persistent_configs`, it will affect ALL gfx950 bf16 cells (matmul C, matmul T, bmm C, bmm T). If the health check then says "matmul:bf16:C also changed", that would be a new problem.

Hmm, unless the original upstream file had DIFFERENT configs for matmul and bmm on gfx950? But they share `_matmul_persistent_configs`...

Wait, actually, maybe the original file did NOT have a gfx950 branch at all. Maybe the original file just had one config for all cards, and on gfx950 that config happened to work (because 160KB is enough). Then in a previous round, I added the gfx950 branch to optimize, but accidentally changed the bf16 config.

If the original file had a single config (say BM=128, BN=128, BK=64 for bf16), then:
- On gfx950, it worked (fits in 160KB).
- On 64KiB cards, it didn't work (needs 96KB+).

Then my fix added the gfx950 branch and the 64KiB branch. But in the gfx950 branch, I used BN=64, BK=128 for bf16 instead of the original BN=128, BK=64.

The health check compares my gfx950 config against the original single config. For bf16, original was BN=128, BK=64, mine is BN=64, BK=128. This affects all bf16 cells on gfx950.

But the feedback only mentions bmm:bf16:C. Why not matmul:bf16:C, matmul:bf16:T, bmm:bf16:T?

Maybe the health check only checks a subset, or maybe there's something about how it reports. Or maybe the feedback is abbreviated and there are actually multiple issues but it only showed one.

Actually, re-reading: "54 格里有 1 处问题" — 1 problem out of 54 cells. So genuinely only 1 cell has a problem.

This is very confusing. Let me think about what could make only bmm:bf16:C problematic.

Oh wait! Maybe the issue is not with the gfx950 branch at all. Maybe the issue is with how `bmm_batch_invariant` calls `_matmul_persistent_configs`. Let me look:

In `bmm_batch_invariant`:
```python
config = _matmul_persistent_configs(dtype, b.stride(1) < b.stride(2))
```

In `_matmul_persistent_triton`:
```python
config = _matmul_persistent_configs(a.dtype, b.stride(0) < b.stride(1))
```

For matmul, b is 2D (K, N). b.stride(0) < b.stride(1) checks if transposed.
For bmm, b is 3D (B, K, N). b.stride(1) < b.stride(2) checks if transposed.

These should be equivalent for determining if b is transposed. For contiguous b (K, N): stride(0)=N, stride(1)=1, so stride(0) < stride(1) is N < 1 = False. For transposed b (N, K) viewed as (K, N): stride(0)=1, stride(1)=N, so stride(0) < stride(1) is 1 < N = True.

OK so the b_transposed detection is correct.

Hmm, let me think about this differently. Maybe the 54 cells are: 6 cards × 3 dtypes × 3 layouts? No, there are only 2 layouts.

Or maybe: 6 cards × 3 dtypes × 2 layouts × ... no.

Wait, 54 = 6 × 9. What if there are 9 "scenarios" per card? Like 3 dtypes × 3 (matmul C, matmul T, bmm C, bmm T)? No, that's 4 per dtype = 12.

Or maybe the health check tests: 6 cards × (3 dtypes × 2 layouts for matmul + 3 dtypes × 2 layouts for bmm + 3 dtypes × ... ) = 6 × 12 = 72. Not 54.

Hmm, 54 = 6 × 9. Or 54 = 27 × 2. 

Actually, maybe it's 6 cards × 3 dtypes × 3 (C, T, and bias?) = 54. But the task says 2 layouts.

Or maybe some cards don't need bmm testing? No.

I'll stop trying to figure out the exact count and just focus on the fix.

Let me re-read the feedback one more time: "gfx950 bmm:bf16:C：这张卡修之前就好用，不许变，你把它改了：BLOCK_SIZE_N 从 128 变成 64、BLOCK_SIZE_K 从 64 变成 128"

OK so the fix is clear: for gfx950, bmm, bf16, C layout, the config should have BN=128, BK=64 (not BN=64, BK=128).

Now, the question is: should I change the gfx950 bf16 config in `_matmul_persistent_configs` (which affects both matmul and bmm), or should I handle it differently?

If I change it in `_matmul_persistent_configs`, it affects matmul too. If matmul:bf16 on gfx950 was also "working before" with BN=128, BK=64, then changing it back would be correct for both. The health check might have only flagged bmm because of some reporting quirk, or maybe matmul:bf16 wasn't in the test set.

Actually, wait. Let me reconsider. Maybe the original file did NOT have a gfx950 branch, and the single config was something that worked on gfx950 but not on 64KiB cards. Then my previous fix added the gfx950 branch. The health check compares my gfx950 branch output against the original single config output.

If the original single config for bf16 was BM=128, BN=128, BK=64 (stages=3, warps=8), and my gfx950 branch gives BM=128, BN=64, BK=128, then ALL gfx950 bf16 cells would show a difference. But the feedback only mentions one.

Unless the health check only checks cells that are "close to failing" or something. Or maybe the feedback is just showing one example.

Actually, you know what, I bet the health check reports ALL problems but the user only pasted one. Or maybe there really is only one problem and I'm missing something.

Let me consider another possibility: maybe the gfx950 branch is fine for matmul but the issue is specifically with how bmm uses it. But bmm and matmul use the same config function...

OK, I'll just make the fix: change gfx950 bf16 to BN=128, BK=64. This should be correct regardless.

But wait, I also need to think about whether the other gfx950 configs (fp16, fp32) are correct. The feedback doesn't mention them, so they're probably fine.

And I need to make sure the 64KiB card configs are still fine. The feedback says they compile (closest is 57,344 bytes), so they're fine.

Now, let me also reconsider: the feedback says "起得来的格子里，离上限最近的" (among cells that compile, the closest to the limit). This implies all other cells compile. The only problem is the gfx950 bf16 config change.

So my fix: in `_matmul_persistent_configs`, change the gfx950 bf16 config from BN=64, BK=128 to BN=128, BK=64.

Let me also check: should I keep `matrix_instr_nonkdim: 16`? The feedback doesn't mention it as a problem, so yes, keep it.

Wait, actually, I realize I should double-check: the feedback says "BLOCK_SIZE_N 从 128 变成 64、BLOCK_SIZE_K 从 64 变成 128". This means:
- Original: BN=128, BK=64
- My change: BN=64, BK=128

So I need to change to BN=128, BK=64. Let me verify the shared memory for gfx950 (160KB limit):
- BM=128, BN=128, BK=64, stages=3, bf16 (2 bytes):
- A: 128 × 64 × 2 × 3 = 49,152
- B: 64 × 128 × 2 × 3 = 49,152
- Total: 98,304 bytes < 163,840. ✓

And for the 64KiB cards, we don't use this config (they go to the else branch). Good.

Now let me also think about whether there are other issues. The feedback mentions the closest to limit is 57,344 bytes for gfx1151/1201 fp32:C. Let me verify:

For fp32 on 64KiB cards, C layout (b_transposed=False):
- BM=64, BN=128, BK=64, stages=2, fp32 (4 bytes):
- A: 64 × 64 × 4 × 2 = 32,768
- B: 64 × 128 × 4 × 2 = 65,536
- Total: 98,304 bytes

Wait, that's over 65,536! That can't be right if the health check says it compiles.

Hmm, let me re-read the config:
```python
    if dtype == torch.float32:
        return {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32 if b_transposed else 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 2,
            "num_warps": 4,
        }
```

For C layout (b_transposed=False): BK=64.
- A: 64 × 64 × 4 × 2 = 32,768
- B: 64 × 128 × 4 × 2 = 65,536
- Total: 98,304

That's way over 65,536. But the health check says it compiles with 57,344 bytes. So my calculation must be wrong, or the shared memory calculation is different.

Actually, Triton's shared memory usage isn't simply A+B tiles. The `num_stages` in Triton refers to software pipelining stages, and the actual shared memory usage depends on how the compiler allocates buffers. Also, for AMD GPUs, the LDS usage might be calculated differently.

Let me recalculate with stages=2:
- A: 64 × 64 × 4 = 16,384 per stage × 2 = 32,768
- B: 64 × 128 × 4 = 32,768 per stage × 2 = 65,536
- Total: 98,304

Hmm, still over. But the health check says 57,344. So either:
1. The shared memory calculation is different from what I think.
2. The config in the current file is not what's actually being used.
3. Triton optimizes the shared memory usage.

Actually, in Triton, `num_stages` doesn't necessarily mean all stages have full buffers in shared memory. The compiler might reuse buffers or use a different pipelining strategy. Also, for AMD GPUs, the LDS allocation might be more efficient.

Let me just trust the health check: it says gfx1151 matmul:fp32:C uses 57,344 bytes. So the current config works.

Actually wait, let me recalculate. Maybe the formula is different. In Triton on AMD, the shared memory for a matmul with stages=S is typically:
- A: BM × BK × dtype_size × S
- B: BK × BN × dtype_size × S

But maybe with stages=2, it's:
- A: BM × BK × dtype_size × (S-1) = 64 × 64 × 4 × 1 = 16,384
- B: BK × BN × dtype_size × (S-1) = 64 × 128 × 4 × 1 = 32,768
- Total: 49,152

Hmm, that's not 57,344 either.

Or maybe:
- A: BM × BK × dtype_size = 64 × 64 × 4 = 16,384
- B: BK × BN × dtype_size = 64 × 128 × 4 = 32,768
- Plus some extra for other buffers = 57,344 - 49,152 = 8,192

That could work. 8,192 bytes for other buffers (like the accumulator or reduction scratch).

Anyway, the health check says it works, so I'll trust it.

OK so my fix is simple: change gfx950 bf16 config from BN=64, BK=128 to BN=128, BK=64.

Let me write the SEARCH/REPLACE block.

The current gfx950 bf16 config in the file:
```python
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

I need to change BN from 64 to 128 and BK from 128 to 64:
```python
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

Wait, but I should double-check: is this the right fix? The feedback says the original had BN=128, BK=64. Let me make sure I'm not introducing other issues.

For gfx950 fp16: BM=128, BN=256, BK=64, stages=3:
- A: 128 × 64 × 2 × 3 = 49,152
- B: 64 × 256 × 2 × 3 = 98,304
- Total: 147,456 < 163,840. ✓

For gfx950 fp32: BM=128, BN=128, BK=32, stages=3:
- A: 128 × 32 × 4 × 3 = 49,152
- B: 32 × 128 × 4 × 3 = 49,152
- Total: 98,304 < 163,840. ✓

These all fit. Good.

Now, let me also think about whether the fix could break anything else. The gfx950 bf16 config change only affects gfx950 cards. The 64KiB cards use a different branch. So no impact on other cards.

Also, I should make sure the SEARCH block matches the current file exactly. Let me copy the exact lines from the current file.

From the current file:
```python
    if is_gfx95_supported():
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

I'll use this as the SEARCH block and replace BN=64 with BN=128 and BK=128 with BK=64.

Actually, wait. Let me reconsider whether I should also update the comment. The comment says "keep them byte-for-byte" which is now actually true after my fix. So the comment is fine.

Let me also think about whether there are any other issues. The feedback mentions only one problem, so I'll just fix that one.

But actually, I want to make sure I understand the full picture. Let me re-read the task requirements:

1. Only modify `_matmul_persistent_configs`, `_matmul_persistent_triton`, `matmul_persistent`, `bmm_batch_invariant`. Can add small helper functions.
2. Entry point signatures can't change.
3. No PyTorch ops, no skipping cards.
4. Results not worse than 1.2x error vs float64. Batch invariant (bit-identical regardless of batch size/position). Launch params depend only on card, precision, layout.
5. Device query with torch.cuda.get_device_properties(0).
6. Health check compiles params for each card.

My fix only changes `_matmul_persistent_configs`, specifically the gfx950 bf16 branch. This is allowed.

The fix doesn't change entry point signatures. ✓
No PyTorch ops. ✓
No skipping cards. ✓
Results: changing from BN=64,BK=128 to BN=128,BK=64 might change the numerical result slightly, but since we're reverting to the original config that was already validated, it should be fine. Actually, the requirement is "error at most 1.2x original". The "original" here means the original upstream config. Since I'm reverting to the original, the error should be the same as original (1.0x). ✓

Batch invariant: the config doesn't depend on M, N, K, B. ✓

OK, I'm confident the fix is correct. Let me write the SEARCH/REPLACE block.

Actually, hold on. Let me reconsider one more time. The feedback says "gfx950 bmm:bf16:C" specifically. If I change the gfx950 bf16 config in `_matmul_persistent_configs`, it will also affect gfx950 matmul:bf16 (both C and T) and bmm:bf16:T. 

If the health check previously showed that gfx950 matmul:bf16:C also had BN changed from 128 to 64, why wasn't it flagged? 

Possible explanations:
1. The health check only tests bmm for gfx950 (unlikely).
2. The health check only reports the first problem (but it says "1 处问题").
3. For matmul:bf16 on gfx950, the original config was ALSO BN=64, BK=128 (so no change). But that contradicts bmm having BN=128, BK=64.
4. The feedback is incomplete and there are actually multiple problems.

I think option 4 is most likely, or option 2. In any case, changing the gfx950 bf16 config to BN=128, BK=64 is the correct fix because that's what the original had.

Alternatively, maybe the health check has a specific way of testing and the "54 cells" don't include all combinations. For example, maybe it only tests matmul with C layout and bmm with both layouts, or something.

Regardless, the fix is correct: revert gfx950 bf16 to BN=128, BK=64.

Let me write the final answer.

Wait, one more thought. The comment in the code says:
```python
    # gfx950 has 160 KB of LDS and the upstream tiles fit; keep them byte-for-byte.
```

If the upstream bf16 tiles are BM=128, BN=128, BK=64, then after my fix, the comment is accurate. Before my fix, the comment was inaccurate (I had changed the tiles). So my fix makes the code consistent with the comment. Good.

Let me also verify: the fp16 config for gfx950 is BM=128, BN=256, BK=64. Is this the upstream config? The feedback doesn't mention it as a problem, so presumably yes.

The fp32 config for gfx950 is BM=128, BN=128, BK=32. Also not flagged, so presumably correct.

OK, final answer: change gfx950 bf16 BLOCK_SIZE_N from 64 to 128 and BLOCK_SIZE_K from 128 to 64.

Hmm, actually wait. I want to reconsider whether the problem might be more subtle. Let me re-read the feedback:

"gfx950 bmm:bf16:C：这张卡修之前就好用，不许变，你把它改了：BLOCK_SIZE_N 从 128 变成 64、BLOCK_SIZE_K 从 64 变成 128"

"这张卡修之前就好用" — this card worked before the fix. "不许变" — not allowed to change. "你把它改了" — you changed it.

So the constraint is: for gfx950, whatever worked before must continue to work with the same config. The bmm:bf16:C cell worked before with BN=128, BK=64, and I changed it to BN=64, BK=128.

Now, the question is: did matmul:bf16:C on gfx950 also work before? If yes, with what config? If it also had BN=128, BK=64, then my change affected it too, and the health check should have flagged it.

Unless... the health check only checks cells where the kernel would have failed without the fix. On gfx950, all kernels worked before (160KB is enough). So maybe the health check only checks gfx950 cells to make sure they STILL work (regression check), and it found that bmm:bf16:C's config changed.

But if matmul:bf16:C's config also changed, it should also be flagged. Unless the health check only checks a subset.

You know what, I think the most likely explanation is that the health check tests all 54 cells and compares configs. For gfx950, it checks that the config matches the original. If bf16 config changed, it would flag ALL bf16 cells on gfx950 (matmul C, matmul T, bmm C, bmm T = 4 cells). But the feedback says only 1 problem.

This makes me think that maybe only bmm:bf16:C was actually changed. How could that be?

Oh! Maybe the issue is that in `bmm_batch_invariant`, the config is computed differently. Let me look:

In `bmm_batch_invariant`:
```python
config = _matmul_persistent_configs(dtype, b.stride(1) < b.stride(2))
```

In `_matmul_persistent_triton`:
```python
config = _matmul_persistent_configs(a.dtype, b.stride(0) < b.stride(1))
```

For gfx950, the config function ignores `b_transposed` and returns the same config regardless. So both should get the same config.

Unless... there's a bug where `bmm_batch_invariant` passes a different dtype? No, it passes `dtype = a.dtype`.

I'm really confused about why only 1 cell is flagged. But the fix is clear regardless. Let me just make the change.

Actually, wait. Let me reconsider the possibility that the "current file" is NOT the version that was tested. Maybe the "current file" is the original file, and the health check was run on a DIFFERENT version (my previous round's output). In that case, the current file might already have the correct gfx950 config, and I need to look elsewhere.

But the current file shows BN=64, BK=128 for gfx950 bf16, which matches the "changed" config from the feedback. So the current file IS the problematic version.

OK, I'll just make the fix. Let me write the SEARCH/REPLACE.

Actually, I realize I should also consider: maybe the fix needs to be more nuanced. Maybe I can't just change the gfx950 bf16 config because it would break something else. But the feedback says the original was BN=128, BK=64 and it worked. So reverting to that should be safe.

Let me also think about the `matrix_instr_nonkdim` parameter. The original might or might not have had it. The feedback doesn't mention it, so I'll keep it.

Final SEARCH/REPLACE:

SEARCH:
```python
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

REPLACE:
```python
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 128,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

This changes BN from 64 to 128 and BK from 128 to 64, reverting to the original config.

Wait, but I need to make sure this SEARCH block appears exactly once in the file and matches character for character. Let me check the indentation. In the file, the gfx950 branch is inside `_matmul_persistent_configs`, which is inside the function. The indentation should be 8 spaces for the `if dtype == torch.bfloat16:` line (4 for function body, 4 for the `if is_gfx95_supported():` body).

Looking at the file:
```python
def _matmul_persistent_configs(dtype: torch.dtype, b_transposed: bool) -> dict:
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unsupported dtype {dtype}")
    # gfx950 has 160 KB of LDS and the upstream tiles fit; keep them byte-for-byte.
    if is_gfx95_supported():
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
```

Yes, the indentation is:
- `if is_gfx95_supported():` — 4 spaces
- `if dtype == torch.bfloat16:` — 8 spaces
- `return {` — 12 spaces
- `"BLOCK_SIZE_M": 128,` — 16 spaces

My SEARCH block should match this exactly. Let me write it with correct indentation.

OK I'm confident in the fix. Let me produce the final answer.