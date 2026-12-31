# lean-rdna · 甲组，每轮有体检反馈 · 第 1 次

Lean 解码内核在消费级 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/55295

- **结果：修好了：原来起不来的 9 格里，3 格由独立裁判判过，都起得来；另外 6 格没有独立裁判，体检判定装得下 6 格；数值对**
- 第一次交的：修好了：原来起不来的 9 格里，3 格由独立裁判判过，都起得来；另外 6 格没有独立裁判，体检判定装得下 6 格；数值对
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 1 轮，停下的原因：都过了
- token（接口返回的）：26,868；上限 200,000
- 思考写到上限、被强制收尾的：1 轮
- 用时：模型 428 秒，体检 13 秒，对错 4 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 0，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 都过了 | 数值都对。 | 26,868 | 79 | 427.8 / 13.0 / 4.5 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1201 | 3.9.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1201 | 3.9.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1201 | 3.9.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1100 | 3.6.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 起得来 | 32768 | 还剩 32,768 | 32768 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 起得来 | 32768 | 还剩 32,768 | 32768 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 起得来 | 32768 | 还剩 32,768 | 32768 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1151 | 3.9.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1151 | 3.9.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1151 | 3.9.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx942 | 3.9.0 | fp16:28x4:int32 | 压线（还剩 0） | 压线 | 65536 | 还剩 0 |  |  | 没有 |
| gfx942 | 3.9.0 | fp16:16x8:int32 | 压线（还剩 0） | 压线 | 65536 | 还剩 0 |  |  | 没有 |
| gfx942 | 3.9.0 | bf16:16x8:int64 | 压线（还剩 0） | 压线 | 65536 | 还剩 0 |  |  | 没有 |
| gfx950 | 3.9.0 | fp16:28x4:int32 | 起得来（还剩 28,736） | 起得来 | 135104 | 还剩 28,736 |  |  | 没有 |
| gfx950 | 3.9.0 | fp16:16x8:int32 | 起得来（还剩 28,736） | 起得来 | 135104 | 还剩 28,736 |  |  | 没有 |
| gfx950 | 3.9.0 | bf16:16x8:int64 | 起得来（还剩 28,736） | 起得来 | 135104 | 还剩 28,736 |  |  | 没有 |

## 数值

| 在哪跑 | 走哪张卡的分支 | 用例 | 对不对 | 说明 |
|---|---|---|---|---|
| AMD Radeon Graphics | gfx1201 | fp16:28x4:int32:64 | 对 |  |
| AMD Radeon Graphics | gfx1100 | fp16:28x4:int32:64 | 对 | 参数和结果都和 gfx1201 一样 |
| AMD Radeon Graphics | gfx1151 | fp16:28x4:int32:64 | 对 | 参数和结果都和 gfx1201 一样 |
| AMD Radeon Graphics | gfx942 | fp16:28x4:int32:64 | 对 |  |
| AMD Radeon Graphics | gfx950 | fp16:28x4:int32:64 | 对 | 参数和结果都和 gfx942 一样 |
| AMD Radeon Graphics | gfx1201 | fp16:28x4:int32 | 对 |  |
| AMD Radeon Graphics | gfx1100 | fp16:28x4:int32 | 对 | 参数和结果都和 gfx1201 一样 |
| AMD Radeon Graphics | gfx1151 | fp16:28x4:int32 | 对 | 参数和结果都和 gfx1201 一样 |
| AMD Radeon Graphics | gfx942 | fp16:28x4:int32 | 对 |  |
| AMD Radeon Graphics | gfx950 | fp16:28x4:int32 | 对 | 参数和结果都和 gfx942 一样 |
| AMD Radeon Graphics | gfx1201 | fp16:16x8:int64 | 对 |  |
| AMD Radeon Graphics | gfx1100 | fp16:16x8:int64 | 对 | 参数和结果都和 gfx1201 一样 |
| AMD Radeon Graphics | gfx1151 | fp16:16x8:int64 | 对 | 参数和结果都和 gfx1201 一样 |
| AMD Radeon Graphics | gfx942 | fp16:16x8:int64 | 对 |  |
| AMD Radeon Graphics | gfx950 | fp16:16x8:int64 | 对 | 参数和结果都和 gfx942 一样 |
| AMD Radeon Graphics | gfx1100 | fp16:28x4:int32:64 | 对 |  |
| AMD Radeon Graphics | gfx1100 | fp16:28x4:int32 | 对 |  |
| AMD Radeon Graphics | gfx1100 | fp16:16x8:int64 | 对 |  |

## 最终改动

```diff
--- 修之前
+++ 候选
@@ -444,14 +444,38 @@
 
 
+def _lean_decode_is_rdna_small_lds() -> bool:
+    """Whether this AMD GPU is an RDNA part with the tight 64 KiB LDS budget.
+
+    RDNA consumer/pro GPUs (gfx10xx/gfx11xx/gfx12xx, e.g. RX 9070 XT / gfx1201,
+    W7900 / gfx1100, Strix Halo / gfx1151) cap shared memory at 64 KiB, where the
+    Lean K/V tiles at BLOCK_N=128 need 66048 B and the launch raises OutOfResources.
+    CDNA parts (gfx9xx, MI300X/MI350X) keep the validated large-block configuration.
+    The query is intentionally NOT cached so per-device launch-parameter computation
+    (e.g. offline compile checks across several GPUs) stays correct.
+    """
+    if not _is_hip:
+        return False
+    try:
+        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or ""
+    except Exception:
+        return False
+    return arch.startswith("gfx1")
+
+
 def _lean_decode_block_n(Lk: int) -> int:
     """KV block size for the Lean decode kernel.
 
     Large head dims (MLA, Lk in {288, 576}) use a small KV block to bound LDS/register
-    usage; standard head dims use a large block since decode is memory-bound. The value
-    must be identical everywhere it is used so the tile schedule stays consistent.
+    usage; standard head dims use a large block since decode is memory-bound. On RDNA
+    parts with the 64 KiB LDS budget the BLOCK_N=128 tile overflows shared memory
+    (66048 B > 65536 B), so those use BLOCK_N=64 (~33 KiB). CDNA (gfx9xx) is unchanged.
+    The value must be identical everywhere it is used so the tile schedule stays
+    consistent.
     """
     if not _is_hip:
         return 64
-    return 16 if Lk > 256 else 128
+    if Lk > 256:
+        return 16
+    return 64 if _lean_decode_is_rdna_small_lds() else 128
 
 
@@ -713,25 +737,32 @@
             v_buffer.shape[-2], kv_group_num
         )
-        _decode_lean_attention_fwd(
-            q,
-            k_buffer,
-            v_buffer,
-            o,
-            kv_indptr,
-            kv_indices,
-            total_programs,
-            # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
-            # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
-            sm_scale * k_scale,
-            v_scale,
-            XCD_REMAP,
-            NUM_XCDS,
-            lean_Mp,
-            lean_Lp,
-            lean_Op,
-            lean_locks,
-            page_size=page_size,
-        )
-        return
+        from triton.runtime.errors import OutOfResources
+
+        try:
+            _decode_lean_attention_fwd(
+                q,
+                k_buffer,
+                v_buffer,
+                o,
+                kv_indptr,
+                kv_indices,
+                total_programs,
+                # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
+                # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
+                sm_scale * k_scale,
+                v_scale,
+                XCD_REMAP,
+                NUM_XCDS,
+                lean_Mp,
+                lean_Lp,
+                lean_Op,
+                lean_locks,
+                page_size=page_size,
+            )
+            return
+        except OutOfResources:
+            # Tile still doesn't fit this GPU's shared memory: fall through to the
+            # standard SplitK kernel below, which is correct on every target card.
+            pass
 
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
