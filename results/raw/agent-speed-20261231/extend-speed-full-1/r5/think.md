The failure is PassManager::run failed for the GQA path when the causal branch (split_id == SPLITS1-1) uses a different loop bound type... Actually the previous fix already converted to int64. Now compile error. Let me think: in `_extend_split_g_kernel`, the causal branch uses `cur_block_m_end.to(tl.int64)` and `tl.multiple_of(start_n, BLOCK_N)`. Hmm.

Actually the issue: the if/else both produce `acc`, `deno`, `e_max` with type... they're defined before the branch. In the causal branch, `q = tl.load(Q_Extend + offs_q, ...)` loads bf16; in the split branch `q.to(k.dtype)`. Fine.

Potential PassManager failure cause: `offs_tok` int64 mixing? `offs_r // G` where offs_r is int32 → int32. `cur_block_m * BLOCK_M + offs_r // G` → int32. `(cur_seq_extend_start_idx + offs_tok)[:, None] * stride_qbs` — cur_seq_extend_start_idx is int32 loaded. Fine.

Hmm, maybe the issue is `chunk` computed with cur_seq_len_prefix int32 → fine.

Another suspect: the duplicated `base` assignment lines (dead store) — that's fine.

Actually a known Triton crash: `tl.num_programs(2)` used in arithmetic then overridden — no.

Let me consider: the error occurs for "新1" = 1 new token, prefix 4095/4097. With max_len_extend=1, BLOCK_M = min(next_pow2(1), R_TARGET//G) = min(1, ...) = 1. R = 1*4 = 4. BLOCK_M=1 with tl.dot on [R=4, D]x[D, N] — dot requires M>=16 on AMD? Triton dot requires all dims >= 16 typically. R=4 → tl.dot with M=4 → that could cause a compile error in PassManager! Yes, MMA requires M dimension >= 16. R = BLOCK_M*G where G=4, BLOCK_M=1 → R=4 < 16.

Fix: enforce R >= 16, i.e., BLOCK_M >= 16/G = 4. So BLOCK_M = max(4, ...) rounded to power of 2? R must be power-of-2-friendly for tl.arange. R = BLOCK_M*G, with BLOCK_M power of 2 and G power of 2 → R power of 2. Need R >= 16.

So: BLOCK_M = max(1, min(next_pow2(max_len_extend), R_TARGET//G)); then if R < 16: BLOCK_M = 16//G (which is >=4). That fixes small new-token counts.

But wait — round 3 passed with 2.48x on the non-G split kernel. Now we need GQA path. But there's another risk: with Lq=256... "新256" is a benchmark. Let's just fix and also guard correctness.

Also `BLOCK_N` dot dims: BLOCK_N=64, D=128, fine. V dot: [R, BLOCK_N] x [BLOCK_N, BLOCK_DV], N=BLOCK_DV=128 fine.

Also potential issue: when Lv/BLOCK_DV and R... fine.

Another possible PassManager issue: `mask_dv` etc. fine.

Let me also reduce redundancy: remove the duplicated base computation (dead code) — harmless but let's clean.

Additionally, for these failing cases the grid: num_m_tiles for max_len_extend=1 with BLOCK_M=4 → 1 tile. Fine.

Also need: when R < 16 and G large e.g. G=8 → BLOCK_M=2, R=16. OK.

Let me write the fix.

Also consider adding num_stages=2 for better pipelining? Risky with correctness; keep 1 for now but maybe... The instruction: one change per round-ish. Let's fix compile + keep. Actually we could also increase BLOCK_N to 128 for bandwidth? K load per block: [D, BLOCK_N]. With BLOCK_N=128, fewer iterations. But register pressure. Keep BLOCK_N=64 to be safe; but we could try num_stages=2 since prefetching K/V matters. Hmm, risk of smem overflow: K tile 64x128 bf16 = 16KB, V 16KB; stages=2 → 64KB > 65536 limit? exactly 65536, borderline. Keep 1.

So the single fix: R >= 16 guard.

Let me also double check `BLOCK_M = max(1, min(triton.next_power_of_2(max_len_extend), R_TARGET // G))`. If R_TARGET//G = 0? R_TARGET=128, G up to head_num/kv_head; if G>128 then R_TARGET//G=0 → BLOCK_M=0 → bad. Add max(1,...). Then R<16 check: if G>=16, BLOCK_M = max(1, 16//G)=1, R=G>=16 fine. Good.

Write:

```
    BLOCK_M = max(1, min(triton.next_power_of_2(max_len_extend), R_TARGET // G))
    if BLOCK_M * G < 16:
        BLOCK_M = max(1, 16 // G)
```
16//G when G>16 gives 0 → max(1,0)=1 → R=G>=16 good.

Also `if BLOCK_M * G > R_TARGET: return None` stays.

Also clean dead base lines. I'll do that in the same block for the g kernel.

Additionally, the split kernel (non-G) path also has this issue? BLOCK_M=64 there always, R=BLOCK_M=64 fine.

Let me produce the SEARCH/REPLACE.

Search text must be unique & verbatim:

```
    BLOCK_M = max(1, min(triton.next_power_of_2(max_len_extend), R_TARGET // G))
    if BLOCK_M * G > R_TARGET:
        return None
    R = BLOCK_M * G
```

That appears once (only in _split_launch_config_g). Good.

And remove dead code in kernel:

```
    e_max_safe = tl.maximum(e_max, -1e20)
    base = (cur_seq * num_m_tiles + cur_block_m) * tl.num_programs(2) // SPLITS1 + cur_kv_head
    kv_head_num = tl.num_programs(2) // SPLITS1
    base = (cur_seq * num_m_tiles + cur_block_m) * kv_head_num + cur_kv_head
```
This appears in _extend_split_g_kernel. Unique? The other kernel uses head_num. Yes unique.

I'll keep it minimal — actually leave it, minimize risk? It's dead code but harmless. I'll clean it anyway; it's safe.

Actually careful: `kv_head_num` there is a runtime value; fine either way. I'll leave it alone to reduce edits. No—just do the R fix plus one perf tweak? Let me add the R fix only, plus clean.

I'll do both edits.