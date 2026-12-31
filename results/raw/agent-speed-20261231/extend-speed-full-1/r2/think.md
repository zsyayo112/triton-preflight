The issue: `start_n` in the two branches — one is int32 (from range with int32 lo/hi) and the other int64 (cur_block_m_end is int64 because offs are int64? Actually cur_seq_len_extend comes from loads which are int64? tl.load of int64 tensor gives int64). In the else branch, `range(0, cur_block_m_end, BLOCK_N)` where cur_block_m_end is int64 -> start_n int64. In then branch, lo/hi int32 (chunk computed from int32 constants). Fix: make both int32 or int64 consistently. Simplest: cast in the then branch: `lo = lo.to(tl.int64)` ... but then range int64 start_n. Actually mismatch is on variable start_n defined in both branches — Triton requires consistent type across if/else. Make both int64: hi computed from cur_seq_len_prefix which is int64 (load of kv_indptr int64), so `chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1` → int64, lo = split_id * chunk → int64. Then range(lo, hi, BLOCK_N) gives int64 start_n. Hmm but error says then block int32. So cur_seq_len_prefix is int32 (kv_indptr maybe int32 tensor). Then in else branch cur_block_m_end int64 because cur_block_m*... Actually cur_seq_len_extend is int32 too, then min of int32s is int32... error says else int64. Hmm, `tl.minimum(cur_seq_len_extend, (cur_block_m+1)*BLOCK_M)`: cur_block_m is program_id → int32. Hmm.

Whatever — safest: explicitly convert. Use `start_n = tl.multiple_of(start_n.to(tl.int64), BLOCK_N)`? multiple_of on int64 fine. But the mismatch is the loop variable itself, before body. Better: restructure to avoid shared variable: rename loop var in one branch (e.g., use `for start_n2 in ...`). The mismatch arises because both branches define `start_n`. Renaming avoids conflict.

But wait — variables defined in both branches must match only if used after? Triton's frontend collects assigned vars from if/else for the merge scope. Renaming is safe and simple.

Simplest fix: rename second loop variable to `start_n_c`. But then inside else branch references start_n — rename those too. Let's do minimal edits: in the else branch, change `for start_n in range(0, cur_block_m_end, BLOCK_N):` and body uses of start_n (3 uses: mask_n, offs_k, offs_v, and mask_causual). Actually easier: keep name but make loop bounds same int type by casting the bounds: then-branch `range(lo, hi, BLOCK_N)` → both int32; else `range(0, cur_block_m_end, BLOCK_N)` where cur_block_m_end cast to int32? but cur_block_m_end could be large int64 if seq lens int64. Use `.to(tl.int64)` on then-branch values: lo = lo.to(tl.int64), hi = hi.to(tl.int64). Then range yields int64 start_n in both — matches else. But else's is int64 per error, so casting then-branch to int64 fixes it. Risk: if actually then is int32 and else int32 in other compilations... casting lo/hi to int64 makes then int64; then else must be int64 too. To be robust, cast both branches' loop bounds to the same type explicitly: in else, `cur_block_m_end = tl.minimum(...)` then `for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N)`. Hmm but if the loop var type still differs... casting both to int64 guarantees both int64.

Wait but if the mismatch is because the ranges produce different types, and we force both int64, it's consistent. Do that.

Also the whole file's `_fwd_kernel` unaffected.

Also there's a subtlety: in the split kernel, mask_m etc. fine.

Let me write the edit.

Then branch:
```
        chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        lo = split_id * chunk
        hi = tl.minimum(lo + chunk, cur_seq_len_prefix)
```
→ add `.to(tl.int64)`.

Else branch: `cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)` → then loop `range(0, cur_block_m_end.to(tl.int64), BLOCK_N)`. Hmm, does tl int scalar support .to? yes for scalar tensors. cur_block_m_end is a scalar (0-d tensor?) Actually tl.program_id returns scalar; tl.minimum of scalars gives scalar tensor. .to works.

Safer: `for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N)`.

Hmm, but if cur_block_m_end is int32 and start_n in else was int64 per error... odd. Whatever, casting makes both explicit.

Actually potential issue: if range with int64 bound but int32 start... fine.

Let me produce edits.

Also, maybe reduce split count issue... but just fix compile now.

Edit 1: replace
```
        chunk = (cur_seq_len_prefix + SPLITS1 - 1) // SPLITS1
        chunk = ((chunk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
        lo = split_id * chunk
        hi = tl.minimum(lo + chunk, cur_seq_len_prefix)
```
with int64 versions.

Edit 2: `for start_n in range(0, cur_block_m_end, BLOCK_N):` → `for start_n in range(0, cur_block_m_end.to(tl.int64), BLOCK_N):`

That line appears once in split kernel (the other kernel uses cur_block_m_end too: `for start_n in range(0, cur_block_m_end, BLOCK_N):` — check _fwd_kernel: yes it has `for start_n in range(0, cur_block_m_end, BLOCK_N):` too. So must include unique context. Use surrounding lines:

```
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)

        offs_q = (
```
Hmm in split kernel after cur_block_m_end comes blank line then `offs_q`. In _fwd_kernel, after cur_block_m_end comes `for start_n in ...`. So search:

```
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
        for start_n in range(0, cur_block_m_end, BLOCK_N):
```
That's the _fwd_kernel occurrence — unique (split kernel has blank + offs_q between). Wait split kernel: 
```
        cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)

        offs_q = (
```
Yes. And _fwd_kernel:
```
    cur_block_m_end = tl.minimum(cur_seq_len_extend, (cur_block_m + 1) * BLOCK_M)
    for start_n in range(0, cur_block_m_end, BLOCK_N):
```
with 4-space indent (inside function, not inside if/else). The split kernel's is inside `else:` with 8-space indent. So indentation differs → unique anyway.

For split kernel edit use:
```
        for start_n in range(0, cur_block_m_end, BLOCK_N):
            start_n = tl.multiple_of(start_n, BLOCK_N)
```
unique? split kernel has this with 8-indent; _fwd_kernel has 4-indent version. Fine.

Do edits.