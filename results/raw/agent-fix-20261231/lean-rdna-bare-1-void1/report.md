# lean-rdna · 乙组，只有报错原文 · 第 1 次

Lean 解码内核在消费级 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/55295

- **结果：没修好：数值不对**
- 第一次交的：没修好：数值不对
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 2 轮，停下的原因：都过了
- token（接口返回的）：47,496；上限 200,000
- 思考写到上限、被强制收尾的：1 轮
- 用时：模型 931 秒，体检 0 秒，对错 4 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 0，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 都过了 | 数值都对。 | 21,199 | 82 | 366.4 / — / 4.2 |
| 2 | 交卷 | 模型说确定了 | 26,297 | 0 | 564.8 / — / — |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1201 | 3.9.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1201 | 3.9.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1201 | 3.9.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1100 | 3.6.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1100 | 3.6.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1100 | 3.6.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1151 | 3.9.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1151 | 3.9.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 启动代码报错 |  |  |  |  | 没有 |
| gfx1151 | 3.9.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 启动代码报错 |  |  |  |  | 没有 |
| gfx942 | 3.9.0 | fp16:28x4:int32 | 压线（还剩 0） | 启动代码报错 |  |  |  |  | 没有 |
| gfx942 | 3.9.0 | fp16:16x8:int32 | 压线（还剩 0） | 启动代码报错 |  |  |  |  | 没有 |
| gfx942 | 3.9.0 | bf16:16x8:int64 | 压线（还剩 0） | 启动代码报错 |  |  |  |  | 没有 |
| gfx950 | 3.9.0 | fp16:28x4:int32 | 起得来（还剩 28,736） | 启动代码报错 |  |  |  |  | 没有 |
| gfx950 | 3.9.0 | fp16:16x8:int32 | 起得来（还剩 28,736） | 启动代码报错 |  |  |  |  | 没有 |
| gfx950 | 3.9.0 | bf16:16x8:int64 | 起得来（还剩 28,736） | 启动代码报错 |  |  |  |  | 没有 |

## 数值

| 在哪跑 | 走哪张卡的分支 | 用例 | 对不对 | 说明 |
|---|---|---|---|---|
| AMD Radeon Graphics | gfx1201 | fp16:28x4:int32:64 | 错 | 跑的时候报错。SyntaxError: invalid syntax (candidate.py, line 29) |
| AMD Radeon Graphics | gfx1100 | fp16:28x4:int32:64 | 错 | 跑的时候报错。SyntaxError: invalid syntax (candidate.py, line 29) |
| AMD Radeon Graphics | gfx1151 | fp16:28x4:int32:64 | 错 | 跑的时候报错。SyntaxError: invalid syntax (candidate.py, line 29) |
| AMD Radeon Graphics | gfx942 | fp16:28x4:int32:64 | 错 | 跑的时候报错。SyntaxError: invalid syntax (candidate.py, line 29) |
| AMD Radeon Graphics | gfx950 | fp16:28x4:int32:64 | 错 | 跑的时候报错。SyntaxError: invalid syntax (candidate.py, line 29) |

## 最终改动

```diff
--- 修之前
+++ 候选
@@ -27,12 +27,12 @@
     tall_xcds = NUM_XCDS if tall_xcds == 0 else tall_xcds
     xcd = pid % NUM_XCDS
-    <密钥>_pid = pid // NUM_XCDS
+    <密钥>_pid = pid // NUM_XCDS
     if xcd < tall_xcds:
-        pid = xcd * pids_per_xcd + <密钥>_pid
+        pid = xcd * pids_per_xcd + <密钥>_pid
     else:
         pid = (
             tall_xcds * pids_per_xcd
             + (xcd - tall_xcds) * (pids_per_xcd - 1)
-            + <密钥>_pid
+            + <密钥>_pid
         )
     return pid, pids_per_xcd
@@ -181,6 +181,6 @@
         for b in range(1, batch_size):
             next_req_size = tl.load(batch_num_block_n + b)
-            <密钥>_head_iter = iter % tiles_per_khead
-            if (<密钥>_head_iter < next_req_size) and (<密钥>_head_iter >= req_size):
+            <密钥>_head_iter = iter % tiles_per_khead
+            if (<密钥>_head_iter < next_req_size) and (<密钥>_head_iter >= req_size):
                 tile_iter = tile_iter + req_size
                 tile_idx = tile_idx + b
@@ -188,6 +188,6 @@
             req_size = next_req_size
 
-        <密钥>_iter = iter - tile_iter
-        <密钥>_iter_end = tl.minimum(tile_iter_end, cta_end_tile_gid) - tile_iter
+        <密钥>_iter = iter - tile_iter
+        <密钥>_iter_end = tl.minimum(tile_iter_end, cta_end_tile_gid) - tile_iter
         host_block = iter == tile_iter
         finishing_block = cta_end_tile_gid >= tile_iter_end
@@ -243,13 +243,13 @@
         acc = tl.zeros([BLOCK_M, BLOCK_DV], dtype=tl.float32)
 
-        <密钥>_iter_ptr = <密钥>_iter * BLOCK_N
-        <密钥>_iter_end_ptr = <密钥>_iter_end * BLOCK_N
+        <密钥>_iter_ptr = <密钥>_iter * BLOCK_N
+        <密钥>_iter_end_ptr = <密钥>_iter_end * BLOCK_N
         # Effective token bound: the last tile of a sequence whose length is not a multiple
         # of BLOCK_N is only partially valid. Clamp to cur_batch_seq_len so the KV-index /
         # K / V loads never read past this batch's tokens -- for the final batch that would
         # otherwise run off the end of kv_indices and fault the GPU. For BLOCK_N-aligned
-        # sequences this equals <密钥>_iter_end_ptr, so the aligned path is unchanged.
-        tok_end = tl.minimum(<密钥>_iter_end_ptr, cur_batch_seq_len)
-        for start_n in range(<密钥>_iter_ptr, <密钥>_iter_end_ptr, BLOCK_N):
+        # sequences this equals <密钥>_iter_end_ptr, so the aligned path is unchanged.
+        tok_end = tl.minimum(<密钥>_iter_end_ptr, cur_batch_seq_len)
+        for start_n in range(<密钥>_iter_ptr, <密钥>_iter_end_ptr, BLOCK_N):
             offs_n = start_n + tl.arange(0, BLOCK_N)
 
@@ -406,5 +406,5 @@
             tl.store(O + offs_o, acc, mask=mask_h[:, None] & mask_dv[None, :])
 
-        iter = iter + (<密钥>_iter_end - <密钥>_iter)
+        iter = iter + (<密钥>_iter_end - <密钥>_iter)
 
 
@@ -641,4 +641,71 @@
 
 
+# Set once a Lean launch has failed for lack of shared memory (consumer RDNA cards cap
+# per-block LDS at 64 KiB while the Lean KV tiles need slightly more). Later decode steps
+# then go straight to the standard kernel instead of re-paying the compile-and-fail cost.
+_LEAN_SMEM_FALLBACK = {"active": False}
+
+
+def _is_lean_out_of_resources(exc) -> bool:
+    """True if ``exc`` is Triton's shared-memory OutOfResources launch failure."""
+    try:
+        from triton.runtime.errors import OutOfResources
+    except Exception:
+        return False
+    return isinstance(exc, OutOfResources)
+
+
+def _try_lean_decode_launch(
+    q,
+    k_buffer,
+    v_buffer,
+    o,
+    kv_indptr,
+    kv_indices,
+    total_programs,
+    sm_scale,
+    v_scale,
+    XCD_REMAP,
+    NUM_XCDS,
+    lean_Mp,
+    lean_Lp,
+    lean_Op,
+    lean_locks,
+    page_size,
+) -> bool:
+    """Launch the Lean kernel; ``False`` means it cannot run here and the caller must
+    fall through to the standard (SplitK) kernel.
+
+    Only an OutOfResources launch error is converted into a fallback (cached in
+    :data:`_LEAN_SMEM_FALLBACK`); any other exception is re-raised so real bugs stay
+    visible. MI300X/MI350X launches never raise here, so their path is untouched.
+    """
+    try:
+        _decode_lean_attention_fwd(
+            q,
+            k_buffer,
+            v_buffer,
+            o,
+            kv_indptr,
+            kv_indices,
+            total_programs,
+            sm_scale,
+            v_scale,
+            XCD_REMAP,
+            NUM_XCDS,
+            lean_Mp,
+            lean_Lp,
+            lean_Op,
+            lean_locks,
+            page_size=page_size,
+        )
+    except Exception as exc:
+        if _is_lean_out_of_resources(exc):
+            _LEAN_SMEM_FALLBACK["active"] = True
+            return False
+        raise
+    return True
+
+
 def decode_attention_fwd(
     q,
@@ -704,4 +771,5 @@
     if (
         _is_hip
+        and not _LEAN_SMEM_FALLBACK["active"]
         and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
         and _should_use_lean_decode(
@@ -713,5 +781,7 @@
             v_buffer.shape[-2], kv_group_num
         )
-        _decode_lean_attention_fwd(
+        # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
+        # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
+        if _try_lean_decode_launch(
             q,
             k_buffer,
@@ -721,6 +791,4 @@
             kv_indices,
             total_programs,
-            # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
-            # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
             sm_scale * k_scale,
             v_scale,
@@ -731,7 +799,9 @@
             lean_Op,
             lean_locks,
-            page_size=page_size,
-        )
-        return
+            page_size,
+        ):
+            return
+        # Lean could not launch here (shared memory); fall through to the standard
+        # kernel, which runs on every target card.
 
     if kv_group_num == 1:

```

## 上游是怎么修的（跑完才打开，模型没看过）

PR [#55295](https://github.com/sgl-project/sglang/pull/55295)（已合进主干，提交 d865d66d74e8）：只在 gfx94x、gfx95x 上用 Lean，别的卡退回标准内核。没去改 Lean 的块大小，因为它是照 MI300X、MI350X 调的。

```diff
--- 修之前
+++ 候选
@@ -2,6 +2,8 @@
 # 出处：SGLang v1.0.1（提交 48602b700b00；和 PR #55295 改之前的提交 4983b2a25a28 是同一份文件）
 #   python/sglang/kernels/ops/attention/decode_attention.py
+# 修法：PR #55295（提交 d865d66d74e8，已合进主干）的改动原样套上来；另外：
 # 改了什么：只抽出 Lean 解码内核、它的启动代码和总入口 decode_attention_fwd，逐字照抄；
 #   标准内核（SplitK）放在旁边的 splitk.py；按序列长度决定用不用 Lean 的主机侧门槛没搬。
+import functools
 from typing import Optional
 
@@ -415,4 +417,19 @@
 
 
+@functools.lru_cache(maxsize=1)
+def _lean_arch_ok() -> bool:
+    """Whether the current GPU architecture supports the Lean decode kernel.
+
+    Lean decode is tuned and validated for AMD CDNA3/CDNA4 (gfx94x/gfx95x) with
+    8-XCD topology and wave64 MFMA tiling. RDNA architectures (wave32/WMMA,
+    64 KiB LDS, no 8-XCD) and other GPUs are unsupported and fall back to the
+    standard SplitK kernel.
+    """
+    if not _is_hip:
+        return False
+    hip = current_arch().hip
+    return hip is not None and hip.gcn_arch.startswith(("gfx94", "gfx95"))
+
+
 def _lean_head_dim_ok(qk_head_dim: int, v_head_dim: int) -> bool:
     """Whether the Lean decode kernel's tiles fit in shared memory for this head dim.
@@ -701,7 +718,9 @@
     # the backend's host-side seqlen gate (lean_decode_seqlen_gate) before we get here.
     # Lean handles both page sizes: the kernel does page-aware address math.
-    # ROCm/AMD only: Lean is validated on MI300X/MI355X; CUDA/NVIDIA uses the standard kernel.
+    # ROCm/AMD CDNA3/CDNA4 only: Lean is tuned and validated on MI300X/MI355X (gfx94x/gfx95x);
+    # RDNA (wave32/WMMA, 64 KiB LDS, no 8-XCD) and other GPUs use the standard kernel.
     if (
-        _is_hip
+        enable_lean
+        and _lean_arch_ok()
         and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
         and _should_use_lean_decode(

```
