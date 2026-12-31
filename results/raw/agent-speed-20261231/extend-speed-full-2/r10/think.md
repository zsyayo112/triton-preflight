The split kernels reference `Lq_` and `Lv_` which aren't parameters. Need to add Lq/Lv constexpr params. The split kernel requires Lq == Lv (guarded), so just use BLOCK_DMODEL and BLOCK_DV masks... Actually mask_d = offs_d < Lq; since we gate BLOCK_DMODEL == next_power_of_2(Lq) and Lq==Lv. Simplest: replace `mask_d = offs_d < Lq_` with `mask_d = offs_d < Lq` adding Lq/Lv constexpr params.

Let me produce minimal fix: add `Lq: tl.constexpr, Lv: tl.constexpr,` to both split kernels' signatures and pass them at launch. Then mask_d/mask_dv work.

Careful: the SEARCH block must be verbatim and unique. Let's do edits.

1. In `_fwd_split_kernel` signature: after BLOCK_DV: tl.constexpr, add Lq, Lv.

```
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    cur_kv_head = tl.program_id(0)
```
That's unique (the fwd_kernel has USE_COMPACT... after). Actually `_fwd_kernel` signature has BLOCK_DV: tl.constexpr, BLOCK_M..., so the block "BLOCK_N: tl.constexpr,\n    BLOCK_DMODEL: tl.constexpr,\n    BLOCK_DV: tl.constexpr,\n):\n    cur_kv_head = tl.program_id(0)" is unique.

2. mask_d = offs_d < Lq_ → Lq; mask_dv = offs_dv < Lv_ → Lv. In split kernel only occurrence of "Lq_" is in split kernel and merge kernel (`mask_dv = offs_dv < Lv_` appears in both). So need separate blocks.

Split kernel:
```
    offs_d = tl.arange(0, BLOCK_DMODEL)
    offs_dv = tl.arange(0, BLOCK_DV)
    mask_d = offs_d < Lq_
    mask_dv = offs_dv < Lv_
```
unique (merge has different surrounding).

Merge kernel:
```
    q_idx = cur_m_tile * ROW_Q + offs_r % ROW_Q
    mask_q = q_idx < seq_len_extend
    mask_dv = offs_dv < Lv_
```
unique.

3. Merge kernel signature add Lq? Actually merge only needs Lv. Add `BLOCK_DV: tl.constexpr,\n):` — merge signature ends with `BLOCK_DV: tl.constexpr,\n):`. Let's add LV: tl.constexpr.

Simpler: in merge use `mask_dv = offs_dv < BLOCK_DV` — but that would be wrong when Lv < BLOCK_DV. Since we gate Lq==Lv and BLOCK_DV=next_power_of_2(Lv), Lv could be non-power-of-2. Pass Lv as constexpr.

4. Launch calls: add LV=..., and Lq= for split kernel.

Let me write the edits.

Split kernel signature block edit:

SEARCH:
```
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    cur_kv_head = tl.program_id(0)
```
REPLACE:
```
    BLOCK_N: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    Lq: tl.constexpr,
    Lv: tl.constexpr,
):
    cur_kv_head = tl.program_id(0)
```
Wait — is this unique? In `_fwd_kernel`, signature: BLOCK_DMODEL, BLOCK_DV, BLOCK_M, BLOCK_N, USE_COMPACT... order differs: 
```
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
```
So the exact "BLOCK_N: tl.constexpr,\n    BLOCK_DMODEL" sequence only in split kernel. Good.

Launch call for split kernel:
```
            BLOCK_DMODEL=BLOCK_DMODEL,
            BLOCK_DV=BLOCK_DV,
            num_warps=split_warps,
```
add Lq=Lq, Lv=Lv.

Merge kernel signature:
```
    KV_GROUP: tl.constexpr,
    BLOCK_DV: tl.constexpr,
):
    cur_kv_head = tl.program_id(0)
```
This appears in merge only? Split kernel has `KV_GROUP: tl.constexpr,\n    BLOCK_N: tl.constexpr,`. So merge's is unique. Add Lv: tl.constexpr.

Merge mask fix and launch.

Also should I consider perf? Task says fix; keep minimal but maybe also address the health check note: rows=128 config uses 64KB LDS. The reported passing configs are fine. Let's also reduce risk: keep as is.

Actually one perf consideration: the split path with ROW_Q=16 for kv_group 4 → rows=64, num_splits computed. Fine, minimal fix now.

Let me write out all search/replace blocks.

Launch of merge:
```
        _merge_split_kernel[(kv_head_num, num_m_tiles, num_splits)](
            acc_buf,
            deno_buf,
            max_buf,
            o_extend,
            qo_indptr,
            o_extend.stride(0),
            o_extend.stride(1),
            ROW_Q=row_q,
            ROWS=rows,
            KV_GROUP=kv_group_num,
            BLOCK_DV=BLOCK_DV,
```
unique. Add Lv=Lv.

Done.