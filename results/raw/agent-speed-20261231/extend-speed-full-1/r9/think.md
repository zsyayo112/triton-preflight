The issue last round was formatting — I need to output SEARCH/REPLACE blocks properly. The plan: make R a power of 2 by rounding up, add R_ACT masking. Let me re-derive.

Actually let me think about the current state. The current file is the version from round 7 (which failed health check with 2 issues out of 6). Round 6 got 2.38x with the non-GQA split version (fastest so far is round 3's 2.48x... wait round 3 was 2.48, round 6 was 2.38). Round 3 was fastest. But the task says "连 3 轮没过也退回最快的" — rounds 7, 8 failed. Round 8 was a format failure not a real failure? It says "停在格式。没找到改动块" — that probably doesn't count as a real attempt. Round 7 failed health check.

Current file = round 7 version (GQA split kernel + fallback). Round 7 failed at health check with 2 issues in 6 configs. Likely register spills due to BLOCK_R=128 with BLOCK_DV=128 accumulator etc.

Plan for this round: fix the GQA kernel's issues. The two likely problems:
1. R = BLOCK_M * G may not be power of 2 → tl.arange fails (G not power of 2... but for the test shapes G=4, fine; for other shapes with G=6,7 it fails to compile). Health check is "编一遍" — compiling 6 configs. The 6 configs likely include shapes with G not power of two, causing compile failure. Actually round 7's health check had "6 格里有 2 处问题" — two compile errors. Likely from BLOCK_R not being power of 2 (tl.arange requires power of 2) — e.g., G=3 or 6 with BLOCK_M not matching.

Also R could be < 16 (tl.dot needs M≥16) — round 5 fixed that with lower bound 16, and round 6 got 2.38. In round 7's config, BLOCK_M = min(64, ...) and if BLOCK_M*G > 128 then BLOCK_M = max(16, 128//G). If G=6: BLOCK_M = max(16, 21) = 21 → R=126, not power of 2 → tl.arange(0,126) fails. That's the compile error. Also G=3: 128//3=42, BLOCK_M=42, R=126 fails.

So fix: round R up to power of 2, mask extra rows.

But also need to make sure BLOCK_M * G ≥ 16 (dot M≥16). With R_ACT ≥ 16 enforced.

Also the health check counts shared memory / register spills. R=128, BLOCK_DV=128: acc is [128,128] fp32 = 64KB registers per block... with num_warps=8 that's 256 threads, 64 registers/thread just for acc. Plus q [128,128] bf16. Could spill. Hmm.

Let me design carefully:

- GQA path: BLOCK_R should be 128 (or 64) as a power of two. Choose BLOCK_M = R_ACT // G where R_ACT = next_pow2(BLOCK_M*G)? Simpler: pick R_ACT = 128 (or 64 for small), BLOCK_M = max(1, R_ACT // G)? But R_ACT must be ≥ G... Actually we need BLOCK_M tokens per tile and G heads, total R = BLOCK_M*G rows padded to R_ACT.

Simplest approach: choose BLOCK_M such that BLOCK_M*G ≤ 128 and round R_ACT = next_pow2(BLOCK_M*G) ≥ 16. E.g., G=4, BLOCK_M=32 → R=128. G=3, BLOCK_M=32 → R=96 → R_ACT=128, mask rows ≥96. G=6, BLOCK_M=16 → R=96 → R_ACT=128.

Kernel changes: add R_ACT constexpr, offs_r = arange(0, R_ACT), mask_r = offs_r < BLOCK_M*G... wait but rows are indexed m_idx = offs_r % BLOCK_M, g_idx = offs_r // BLOCK_M. For offs_r ≥ R_ACT... for offs_r in [R, R_ACT), m_idx could be < BLOCK_M but g_idx ≥ G → head = cur_kv_head*G + g_idx could exceed head_num → out-of-bounds load. Need mask_r = offs_r < (BLOCK_M * G). Also q load mask includes mask_r. Stores masked. Also m_idx for padded rows: tok = cur_block_m*BLOCK_M + m_idx, fine with mask.

Also P_ML/P_ML stores masked by mask_m — need mask_m & mask_r. Reduce kernel same.

Also head index for padded rows in reduce store: masked, but pointer arithmetic may still compute OOB addresses — masked loads/stores don't access, fine.

Now also fix the launch config: currently

```
G = head_num // kv_head_num
BLOCK_N = 64
BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
if BLOCK_M * G > 128:
    BLOCK_M = max(16, 128 // G)
    if BLOCK_M * G > 256:
        return None
```

For G=4: BLOCK_M=min(64,...)=64 for Lq≥64 → 64*4=256 >128 → BLOCK_M = max(16, 32)=32 → R=128. For Lq=16: BLOCK_M=16, R=64.

For G=1: BLOCK_M=64, R=64. For G=8: 128//8=16, R=128.

Compute R_ACT = triton.next_power_of_2(BLOCK_M*G), ensure ≥16.

Wait — but also there's the concern from round 7 health check: "6 格里有 2 处问题" with register spill or shared memory? The health check reports shared memory and register spills. If the issue was spills, masking R_ACT won't fix. But round 8's described plan (R rounded to power of 2) was aimed at compile failure — tl.arange non-power-of-2 is a compile error. 6 configs = 3 benchmark shapes + 3 others? Two of them fail. Likely shapes with G not giving power-of-2 R.

Let me also consider: for the benchmark G=4, R=128 with num_warps=8. acc [128,128] f32 = 16K floats = 65536 bytes... that's 64 regs/thread at 256 threads. Plus q tile [128,128] bf16. Probably okay-ish. Round 5 note said R≥16 needed; round 6 (non-GQA) worked with BLOCK_M=128, num_warps=8.

Alternative safer: cap R at 64? But that increases m_tiles and redundant KV reads. Round 7 intent was R=128.

Hmm, but I can't run the health check myself — the harness will. I just need to submit my best fix. Let me write the changes:

1. `_extend_split_gqa_kernel`: add `R_ACT: tl.constexpr`, use `BLOCK_R: tl.constexpr = R_ACT` for arange, mask with `mask_r = offs_r < BLOCK_M * G`.

Actually simpler: pass BLOCK_R already rounded to power of 2 from launcher, and pass R_ACT = BLOCK_M*G for masking. Let me define in kernel:

```
BLOCK_R: tl.constexpr = R_ACT_P2  # passed
```

Hmm, cleanest: keep BLOCK_R as the padded power-of-2 size (passed from launcher), add `R_ACT: tl.constexpr` = BLOCK_M*G (actual rows). In kernel:

```
offs_r = tl.arange(0, BLOCK_R)
m_idx = offs_r % BLOCK_M
g_idx = offs_r // BLOCK_M
tok = ...
head = cur_kv_head * G + g_idx
mask_r = offs_r < R_ACT
mask_m = mask_r & (tok < cur_seq_len_extend)
```

All uses of mask_m then cover padding. head for padded rows may be OOB but masked. But q load offset uses head — masked, fine.

num_warps: 8 if BLOCK_R >= 128 else 4 — unchanged.

2. `_extend_reduce_gqa_kernel`: same changes (BLOCK_R padded, R_ACT mask).

3. `_split_launch_config`: compute BLOCK_M, then R_ACT = BLOCK_M*G, BLOCK_R_P2 = next_power_of_2(R_ACT), enforce ≥16 by bumping BLOCK_M if needed: if R_ACT < 16: BLOCK_M = max(BLOCK_M, 16//G) — but BLOCK_M must be power of 2 for offs_m arange? BLOCK_M used in kernel as tl.arange(0, BLOCK_M)? In GQA kernel, offs_m isn't directly aranged; offs_r = arange(0, BLOCK_R). BLOCK_M used in arithmetic only (tok = cur_block_m*BLOCK_M + offs_r % BLOCK_M). But launcher grid num_m_tiles = cdiv(max_len_extend, BLOCK_M). BLOCK_M need not be power of 2? For tl.arange in reduce? Reduce uses offs_r only. Hmm BLOCK_M non-power-of-2 fine? But to be safe keep power-of-2 BLOCK_M and instead ensure R_ACT ≥16 by choosing BLOCK_M ≥ ceil(16/G). If G ≤ 16, BLOCK_M = max(BLOCK_M, next_pow2(ceil(16/G)))... simpler: if R_ACT < 16: BLOCK_M = max(BLOCK_M, (16 + G - 1)//G). That may make BLOCK_M non-power-of-2 (e.g., G=3 → 6). Is that okay? tok computations fine. tl.multiple_of not used on it. I think non-power-of-2 BLOCK_M is fine in the GQA kernels since only BLOCK_R and BLOCK_DV/BLOCK_N are aranged. But safer to keep power of 2: BLOCK_M = max(BLOCK_M, triton.next_power_of_2((16 + G - 1)//G)). For G≤16, next_pow2(ceil(16/G)) ≤ 16. Fine.

Also cap: after bump, R_ACT may exceed... e.g., G=16, BLOCK_M=16 → 256? Original code: if BLOCK_M*G > 128 → BLOCK_M = max(16, 128//G); for G=16, BLOCK_M=16 → R=256 >256? Check `if BLOCK_M*G > 256: return None`. 256 not >256, so R=256 allowed?? R_ACT=256, BLOCK_R=256 → acc [256,128] f32 = huge, spills. Probably should cap R at 128. Let me restrict: if R_ACT > 128 after bump, return None (fall back to original kernel). For G=16, 128//16=8 → BLOCK_M=max(16,8)=16 → R=256 → return None. Hmm that loses GQA for G=16, but correctness preserved via fallback. Actually could use BLOCK_M=8 → R=128. But BLOCK_M=8 with dot M... dot is over R=128, fine. But then causal masking with BLOCK_M=8: fine. Let me allow BLOCK_M = max(1, 128//G) when that keeps R ≥ 16? G=16 → BLOCK_M=8 → R=128. But BLOCK_M=8 and num_m_tiles doubles... acceptable.

Let me restructure `_split_launch_config`:

```
G = head_num // kv_head_num
BLOCK_N = 64
BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
if BLOCK_M * G > 128:
    BLOCK_M = max(1, 128 // G)
R_ACT = BLOCK_M * G
if R_ACT < 16:
    BLOCK_M = max(BLOCK_M, triton.next_power_of_2((16 + G - 1) // G))
    R_ACT = BLOCK_M * G
if R_ACT > 128:
    return None
BLOCK_R = triton.next_power_of_2(R_ACT)
```

Wait for G > 128? 128//G = 0 → max(1,0)=1 → R=G >128 → return None. Good.

Return also BLOCK_R. Update launcher to unpack 7 values and pass BLOCK_R/R_ACT.

Current launcher unpacks: `BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits, G = split_cfg`. Change to include BLOCK_R.

Also in launcher: `BLOCK_R = BLOCK_M * G` line — replace with passed BLOCK_R. p_acc size uses BLOCK_R (padded) — kernel writes acc_off with stride BLOCK_R*BLOCK_DV per split... kernel uses BLOCK_R constexpr for offsets; must match allocation. Since we pass padded BLOCK_R to kernel, allocate with padded too. p_ml size uses BLOCK_R too. Fine.

num_warps: `8 if BLOCK_R >= 128 else 4` — keep.

Also mask_r in kernel stores: `mask=mask_m` where mask_m already includes mask_r. Good.

Also in the causal branch, `mask_causual = tok[:, None] >= (start_n + offs_n[None, :])` — padded rows have garbage tok? tok = cur_block_m*BLOCK_M + offs_r % BLOCK_M; offs_r % BLOCK_M for padded rows gives some value < BLOCK_M, fine, and masked anyway.

One more: `mask_m` used in loads for q: `mask=mask_m[:, None] & mask_d[None, :]` — includes mask_r. Good.

Reduce kernel: offs_o uses head which may be OOB for padded rows — masked. Good.

Also `P_ML` stores in split kernel: `mask=mask_m` — includes mask_r. Good.

Now also think about register pressure: R=128, BLOCK_DV=128, num_warps=8 → 256 threads. acc 128*128 f32 /256 = 64 regs. q bf16 128*128/256 = 64 halfs = 32 regs. p f32 [128,64] transient. k [128,64]... Should fit in 256 regs/thread? AMD VGPR limit 256. Might be tight but round 6 used BLOCK_M=128 (non-GQA) with 8 warps and passed. This is analogous.

Health check "6 格里有 2 处问题" — I believe compile failures from non-pow2 arange. Our fix addresses that.

Now write the SEARCH/REPLACE blocks with exact current text.

Block 1: `_extend_split_gqa_kernel` signature + head. Current:

```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。

    历史 KV 只被 m_tiles x kv_head_num 个程序各读一遍，而不是每个查询头一遍。
    """
    BLOCK_R: tl.constexpr = BLOCK_M * G
```

But `BLOCK_M: tl.constexpr,\n    BLOCK_N: tl.constexpr,\n    G: tl.constexpr,\n    SPLITS1: tl.constexpr,` appears in both split kernel and reduce kernel? The split kernel has G and SPLITS1; reduce kernel has `G: tl.constexpr,\n    SPLITS1: tl.constexpr,` too. Need unique context. Use the docstring to disambiguate.

Replace:

```
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。

    历史 KV 只被 m_tiles x kv_head_num 个程序各读一遍，而不是每个查询头一遍。
    """
    BLOCK_R: tl.constexpr = BLOCK_M * G
```

with

```
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
    R_ACT: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。

    历史 KV 只被 m_tiles x kv_head_num 个程序各读一遍，而不是每个查询头一遍。
    """
```

Then in body, `offs_r = tl.arange(0, BLOCK_R)` — BLOCK_R now passed as constexpr param. Add to signature: `BLOCK_R: tl.constexpr,`. Let me put BLOCK_R in the signature instead of deriving. Signature currently:

```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
```

I'll replace with:

```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
    R_ACT: tl.constexpr,
):
```

But this exact 4-line sequence `BLOCK_M: tl.constexpr,\n    BLOCK_N: tl.constexpr,\n    G: tl.constexpr,\n    SPLITS1: tl.constexpr,\n):` appears in both kernels — need more context. For split kernel, include the docstring line. For reduce kernel, its signature ends differently? Reduce kernel signature:

```
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
```

It has no BLOCK_N. So split kernel's sequence includes BLOCK_N — unique. Good:

Split kernel SEARCH:
```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。
```
REPLACE:
```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
    R_ACT: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。
```

Then remove `BLOCK_R: tl.constexpr = BLOCK_M * G` line and update mask_m. Current body:

```
    offs_r = tl.arange(0, BLOCK_R)
    m_idx = offs_r % BLOCK_M
    g_idx = offs_r // BLOCK_M
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = tok < cur_seq_len_extend
```

This appears in both kernels identically? Split kernel: yes. Reduce kernel: same lines. Need unique context. Split kernel preceded by `if cur_block_m * BLOCK_M >= cur_seq_len_extend:\n        return\n\n    offs_r ...`. Reduce kernel also has that. Hmm. Let me look:

Split kernel:
```
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
```
Reduce kernel:
```
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
```
Identical. Need bigger context. Split kernel has before it:

```
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return
```

Reduce kernel before:
```
    cur_seq_len_extend = tl.load(qo_indptr + cur_seq + 1) - cur_seq_extend_start_idx
    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return
```

So include the kv_indptr lines for split kernel uniqueness.

Split kernel SEARCH:
```
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
    m_idx = offs_r % BLOCK_M
    g_idx = offs_r // BLOCK_M
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = tok < cur_seq_len_extend
```

REPLACE:
```
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
    m_idx = offs_r % BLOCK_M
    g_idx = offs_r // BLOCK_M
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = (offs_r < R_ACT) & (tok < cur_seq_len_extend)
```

Also need to delete the `BLOCK_R: tl.constexpr = BLOCK_M * G` line in split kernel body. It's right after the docstring:

```
    历史 KV 只被 m_tiles x kv_head_num 个程序各读一遍，而不是每个查询头一遍。
    """
    BLOCK_R: tl.constexpr = BLOCK_M * G
    cur_seq = tl.program_id(0)
```

Unique (docstring). REPLACE removes the BLOCK_R line.

Reduce kernel: signature:

```
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    BLOCK_R: tl.constexpr = BLOCK_M * G
    cur_seq = tl.program_id(0)
```

Wait, this pattern `Lv: tl.constexpr,\n    BLOCK_DV: tl.constexpr,\n    BLOCK_M: tl.constexpr,\n    G: tl.constexpr,` — the reduce kernel signature. The `_extend_reduce_kernel` (non-GQA) has `Lv, BLOCK_DV, BLOCK_M, SPLITS1` without G. So unique with G included. REPLACE:

```
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
    R_ACT: tl.constexpr,
):
    cur_seq = tl.program_id(0)
```

And reduce kernel mask:
```
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = tok < cur_seq_len_extend
    offs_dv = tl.arange(0, BLOCK_DV)
```
REPLACE: mask_m = (offs_r < R_ACT) & (tok < cur_seq_len_extend). This snippet with `offs_dv = tl.arange` following is unique to reduce kernel.

Now `_split_launch_config`. Current:

```
    G = head_num // kv_head_num
    BLOCK_N = 64
    BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
    if BLOCK_M * G > 128:
        BLOCK_M = max(16, 128 // G)
        if BLOCK_M * G > 256:
            return None
```

REPLACE:
```
    G = head_num // kv_head_num
    BLOCK_N = 64
    BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
    if BLOCK_M * G > 128:
        BLOCK_M = max(1, 128 // G)
    r_act = BLOCK_M * G
    if r_act < 16:
        BLOCK_M = max(BLOCK_M, triton.next_power_of_2((16 + G - 1) // G))
        r_act = BLOCK_M * G
    if r_act > 128:
        return None
```

And return line: `return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits, G` → add BLOCK_R:

```
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits, G, triton.next_power_of_2(r_act)
```

Wait — but there's subtlety: if BLOCK_M*G ≤ 128 originally (e.g., G=1, BLOCK_M=64 → 64), r_act=64, BLOCK_R=64. Fine. If G=2, BLOCK_M=64 → 128. G=3: BLOCK_M=64→192>128 → BLOCK_M=128//3=42 → r=126 → BLOCK_R=128. BLOCK_M=42 non-power-of-2 — is that OK in kernel? BLOCK_M used in: `cur_block_m * BLOCK_M >= cur_seq_len_extend` (scalar), `tok = cur_block_m*BLOCK_M + offs_r % BLOCK_M` — modulo by non-pow2 constant, fine. Grid num_m_tiles = cdiv. OK. But wait — in the causal branch, `mask_causual = tok[:, None] >= (start_n + offs_n[None,:])` fine.

Hmm, but also BLOCK_M=42 with BLOCK_R=128: rows per token = 128/42 ≈ 3.05, padded. Fine.

Actually wait, there's an issue: `offs_r % BLOCK_M` and `// BLOCK_M` mapping means row r corresponds to token m_idx = r % BLOCK_M, head g = r // BLOCK_M. For r in [0, R_ACT). Good.

Launcher changes. Current:

```
    if split_cfg is not None:
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits, G = split_cfg
        SPLITS1 = num_splits + 1
        BLOCK_R = BLOCK_M * G
        kv_head_num = head_num // kv_group_num
```

REPLACE:
```
    if split_cfg is not None:
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits, G, BLOCK_R = split_cfg
        SPLITS1 = num_splits + 1
        kv_head_num = head_num // kv_group_num
```

Kernel launch args: add BLOCK_R and R_ACT. Current call:

```
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            G=G,
            SPLITS1=SPLITS1,
            num_warps=8 if BLOCK_R >= 128 else 4,
```

REPLACE:
```
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_R=BLOCK_R,
            G=G,
            SPLITS1=SPLITS1,
            R_ACT=BLOCK_M * G,
            num_warps=8 if BLOCK_R >= 128 else 4,
```

Reduce kernel call:
```
            Lv=Lv,
            BLOCK_DV=BLOCK_DV,
            BLOCK_M=BLOCK_M,
            G=G,
            SPLITS1=SPLITS1,
            num_warps=4,
```
REPLACE adds BLOCK_R=BLOCK_R, R_ACT=BLOCK_M*G.

Is `BLOCK_M=BLOCK_M,\n            G=G,\n            SPLITS1=SPLITS1,` unique? The split kernel call has BLOCK_N between. Reduce call: `BLOCK_M=BLOCK_M,\n            G=G,\n            SPLITS1=SPLITS1,\n            num_warps=4,`. Unique. Good.

Also p_acc allocation uses BLOCK_R — now padded; kernel offsets use BLOCK_R constexpr — consistent.

One more check: in split kernel, `base = (cur_seq * num_m_tiles + cur_block_m) * kv_head_num + cur_kv_head` and p_ml/p_acc offsets use BLOCK_R — consistent with allocation `batch_size * num_m_tiles * kv_head_num * SPLITS1 * BLOCK_R * BLOCK_DV`. Good.

Also the unused `_extend_split_kernel`/`_extend_reduce_kernel` (non-GQA) remain — dead code, fine.

Now, does BLOCK_M need power of 2 anywhere else? In launcher, `num_m_tiles = triton.cdiv(max_len_extend, BLOCK_M)`. Fine.

Edge: max_len_extend small, e.g., 5 → BLOCK_M = min(64, 8)=8, G=4 → 32 ≥16 OK. Lq=1 → BLOCK_M=1, G=4 → r=4 <16 → BLOCK_M = max(1, next_pow2(4))=4 → r=16. OK. But wait BLOCK_M=4 > max_len_extend=5? cdiv(5,4)=2 tiles fine.

G=1, Lq=1: BLOCK_M=1, r=1<16 → BLOCK_M=next_pow2(16)=16 → r=16, BLOCK_R=16. dot M=16 OK.

G=16, Lq=128: BLOCK_M=64 → 1024>128 → BLOCK_M=8 → r=128. BLOCK_R=128. OK. But BLOCK_M=8: causal branch with BLOCK_M=8... fine.

G=32: BLOCK_M = 128//32=4 → r=128. OK. G=64: 128//64=2 → r=128. G=128: 1 → 128. G=256: 0 → max(1,0)=1 → r=256 >128 → return None → fallback. Good.

Also `if BLOCK_DMODEL > 256 or BLOCK_DV > 256: return None` earlier — kept.

Now also consider: previous round 7 health check failure might have been register spills rather than compile errors. "6 格里有 2 处问题" and health check tells shared memory and register spills. If spills, we might want to reduce R to 64 for safety? But round 6's fastest (2.38) used BLOCK_M=128 non-GQA with 8 warps and no spill apparently. The GQA R=128 analog should be similar. Round 3 (2.48) used BLOCK_M=64. Hmm.

Actually wait — what were round 7's 6 configs? Probably 3 benchmark shapes + 3 correctness-ish shapes. Two failed. Most plausible: non-power-of-2 BLOCK_R (G=3 or 6 shapes) → tl.arange compile error. Our fix handles.

But also possible: shared memory overflow. num_stages=1, shared mem usage: q tile + k/v tiles. R=128, D=128: q 128*128*2 = 32KB; k 128*64*2=16KB; v 16KB. Under 64KB. Fine.

Let me also double check the reduce kernel masked store: `offs_o` uses head[:, None]*stride_oh — for padded rows head could be ≥ head_num, address OOB but masked. Triton masked store won't access. OK.

Also `tl.store(P_ML + ml_off, ..., mask=mask_m)` — mask_m includes mask_r. Good.

Now write the answer with brief explanation (≤3 sentences) and the blocks.

Let me carefully copy exact current text for SEARCH blocks.

Block A (split kernel signature + remove derived BLOCK_R):

Current text:
```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。

    历史 KV 只被 m_tiles x kv_head_num 个程序各读一遍，而不是每个查询头一遍。
    """
    BLOCK_R: tl.constexpr = BLOCK_M * G
    cur_seq = tl.program_id(0)
```

REPLACE:
```
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_R: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
    R_ACT: tl.constexpr,
):
    """GQA 合并版拆分内核：一行 = (新 token, 共享同一 KV 头的查询头)。

    历史 KV 只被 m_tiles x kv_head_num 个程序各读一遍，而不是每个查询头一遍。
    """
    cur_seq = tl.program_id(0)
```

Block B (split kernel mask):
SEARCH:
```
    cur_seq_kv_start_idx = tl.load(kv_indptr + cur_seq)
    cur_seq_len_prefix = tl.load(kv_indptr + cur_seq + 1) - cur_seq_kv_start_idx

    if cur_block_m * BLOCK_M >= cur_seq_len_extend:
        return

    offs_r = tl.arange(0, BLOCK_R)
    m_idx = offs_r % BLOCK_M
    g_idx = offs_r // BLOCK_M
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = tok < cur_seq_len_extend
```
REPLACE same but last line `mask_m = (offs_r < R_ACT) & (tok < cur_seq_len_extend)`.

Block C (reduce kernel signature):
SEARCH:
```
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
):
    BLOCK_R: tl.constexpr = BLOCK_M * G
    cur_seq = tl.program_id(0)
```
REPLACE:
```
    Lv: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
    G: tl.constexpr,
    SPLITS1: tl.constexpr,
    R_ACT: tl.constexpr,
):
    cur_seq = tl.program_id(0)
```

Block D (reduce kernel mask):
SEARCH:
```
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = tok < cur_seq_len_extend
    offs_dv = tl.arange(0, BLOCK_DV)
```
REPLACE:
```
    tok = cur_block_m * BLOCK_M + m_idx
    head = cur_kv_head * G + g_idx
    mask_m = (offs_r < R_ACT) & (tok < cur_seq_len_extend)
    offs_dv = tl.arange(0, BLOCK_DV)
```

Block E (launch config):
SEARCH:
```
    G = head_num // kv_head_num
    BLOCK_N = 64
    BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
    if BLOCK_M * G > 128:
        BLOCK_M = max(16, 128 // G)
        if BLOCK_M * G > 256:
            return None
```
REPLACE:
```
    G = head_num // kv_head_num
    BLOCK_N = 64
    BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))
    if BLOCK_M * G > 128:
        BLOCK_M = max(1, 128 // G)
    r_act = BLOCK_M * G
    if r_act < 16:
        BLOCK_M = max(BLOCK_M, triton.next_power_of_2((16 + G - 1) // G))
        r_act = BLOCK_M * G
    if r_act > 128:
        return None
```

Block F (return):
SEARCH:
```
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits, G
```
REPLACE:
```
    return BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, splits, G, triton.next_power_of_2(r_act)
```

Block G (launcher unpack):
SEARCH:
```
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits, G = split_cfg
        SPLITS1 = num_splits + 1
        BLOCK_R = BLOCK_M * G
```
REPLACE:
```
        BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, num_splits, G, BLOCK_R = split_cfg
        SPLITS1 = num_splits + 1
```

Block H (split kernel launch):
SEARCH:
```
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            G=G,
            SPLITS1=SPLITS1,
            num_warps=8 if BLOCK_R >= 128 else 4,
```
REPLACE:
```
            BLOCK_M=BLOCK_M,
            BLOCK_N=BLOCK_N,
            BLOCK_R=BLOCK_R,
            G=G,
            SPLITS1=SPLITS1,
            R_ACT=BLOCK_M * G,
            num_warps=8 if BLOCK_R >= 128 else 4,
```

Block I (reduce kernel launch):
SEARCH:
```
            BLOCK_M=BLOCK_M,
            G=G,
            SPLITS1=SPLITS1,
            num_warps=4,
```
REPLACE:
```
            BLOCK_M=BLOCK_M,
            BLOCK_R=BLOCK_R,
            G=G,
            SPLITS1=SPLITS1,
            R_ACT=BLOCK_M * G,
            num_warps=4,
```

Wait — check uniqueness of Block H SEARCH: `BLOCK_M=BLOCK_M,\n            BLOCK_N=BLOCK_N,\n            G=G,` — only in split launch. Yes.

Block I: `BLOCK_M=BLOCK_M,\n            G=G,\n            SPLITS1=SPLITS1,\n            num_warps=4,` — reduce launch only (split has BLOCK_N line and num_warps=8...). Yes unique.

Also check Block E uniqueness — `_split_launch_config` body; the string `BLOCK_M = min(64, triton.next_power_of_2(max_len_extend))` appears once. Good.

One concern: in split kernel, BLOCK_R is now a constexpr param; `acc_off` uses `BLOCK_R * BLOCK_DV` etc. — all consistent.

Another concern: `num_warps=8 if BLOCK_R >= 128 else 4` — for R_ACT < 16 cases BLOCK_R could be 16 → 4 warps. Fine.

Also: does BLOCK_M=42 (non-pow2) break `tl.arange(0, BLOCK_R)`? No, BLOCK_R=128 pow2. `offs_r % BLOCK_M` with 42 — integer modulo, fine.

But wait: in reduce kernel, `BLOCK_M` param used similarly. Fine.

Potential issue: `tl.multiple_of(start_n, BLOCK_N)` unaffected.

I think this is solid. Also mention next round: health check + correctness.

Actually, one more consideration — register pressure with R=128 might have been the round-7 failure. Round 7 config: BLOCK_M = max(16, 128//G) → for G=4, BLOCK_M=32, R=128, num_warps=8. Same as mine. If it failed on spills, my version won't fix. But "6 格里有 2 处问题" — if spills, likely more than 2 configs would spill (all with R=128). The benchmark shapes (16/64/256 new tokens, G=4) all have R=128 → would be 3 failures. Two failures suggests G≠4 shapes with non-pow2 R. With G=4 benchmark shapes compiling fine. So compile-error theory holds: 2 configs with G not pow2 (e.g., G=6: BLOCK_M=max(16,21)=21 → R=126; G=3: 42→126). Both fail tl.arange. My fix addresses exactly.

Write final answer.