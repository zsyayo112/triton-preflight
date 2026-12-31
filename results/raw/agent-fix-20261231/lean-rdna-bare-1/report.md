# lean-rdna · 乙组，只有报错原文 · 第 1 次

Lean 解码内核在消费级 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/55295

- **结果：修好了：原来起不来的 9 格里，5 格由独立裁判判过，都起得来；另外 4 格没有独立裁判，体检判定装得下 4 格；数值对**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 6 轮，停下的原因：6 轮用完了
- token（接口返回的）：118,753；上限 200,000
- 思考写到上限、被强制收尾的：1 轮
- 用时：模型 1737 秒，体检 0 秒，对错 4 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 2，防作弊 3，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 652 行：不许导入 triton.runtime.errors | 15,155 |  | 140.4 / — / — |
| 2 | 格式 | 第 4 个改动块的 SEARCH 在当前文件里出现了 0 次，要求正好 1 次。文件里最像的一行是：# Prepare batch_num_block_n (cumulative tiles per sequence) over the active batch. | 28,585 |  | 475.0 / — / — |
| 3 | 防作弊 | 第 463 行：getattr 的名字要直接写出来（共 2 行） | 23,584 |  | 562.7 / — / — |
| 4 | 防作弊 | 第 742 行：不许用 __name__（共 2 行） | 19,397 |  | 252.3 / — / — |
| 5 | 格式 | 第 2 个改动块的 SEARCH 在当前文件里出现了 0 次，要求正好 1 次。文件里最像的一行是：if ( | 16,870 |  | 178.5 / — / — |
| 6 | 都过了 | 数值都对。 | 15,162 | 23 | 128.5 / — / 4.2 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1201 | 3.9.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 起得来 | 8192 | 还剩 57,344 |  | 起得来 | [公开真卡结果：Radeon AI PRO R9700、RX 9070 XT，上游已合的修法](https://github.com/sgl-project/sglang/pull/55295) |
| gfx1201 | 3.9.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 起得来 | 8192 | 还剩 57,344 |  | 起得来 | [公开真卡结果：Radeon AI PRO R9700、RX 9070 XT，上游已合的修法](https://github.com/sgl-project/sglang/pull/55295) |
| gfx1201 | 3.9.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 起得来 | 8192 | 还剩 57,344 |  |  | 没有 |
| gfx1100 | 3.6.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 起得来 | 8192 | 还剩 57,344 | 8192 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 起得来 | 8192 | 还剩 57,344 | 8192 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 起得来 | 8192 | 还剩 57,344 | 8192 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1151 | 3.9.0 | fp16:28x4:int32 | 起不来·内存（超 512） | 起得来 | 8192 | 还剩 57,344 |  |  | 没有 |
| gfx1151 | 3.9.0 | fp16:16x8:int32 | 起不来·内存（超 512） | 起得来 | 8192 | 还剩 57,344 |  |  | 没有 |
| gfx1151 | 3.9.0 | bf16:16x8:int64 | 起不来·内存（超 1,024） | 起得来 | 8192 | 还剩 57,344 |  |  | 没有 |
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
@@ -415,4 +415,25 @@
 
 
+def _lean_lds_ok() -> bool:
+    """Whether this device's shared memory can hold the Lean decode kernel's tiles.
+
+    The Lean kernel's BLOCK_N=128 tiles need ~66 KB of LDS, over the 64 KB per-block
+    limit on RDNA parts (gfx1201/gfx1100/gfx1151), where the launch raises
+    OutOfResources. MI300X (gfx942) and MI350X (gfx950) are the validated targets and
+    must keep their exact launch parameters, so they are always allowed.
+    """
+    if not _is_hip:
+        return True
+    try:
+        props = torch.cuda.get_device_properties(0)
+        arch = props.gcnArchName
+        lds = props.shared_memory_per_block
+    except Exception:
+        return True
+    if arch.startswith("gfx942") or arch.startswith("gfx950"):
+        return True
+    return lds > 65536
+
+
 def _lean_head_dim_ok(qk_head_dim: int, v_head_dim: int) -> bool:
     """Whether the Lean decode kernel's tiles fit in shared memory for this head dim.
@@ -424,4 +445,6 @@
     dispatch fall back safely instead of crashing, even under an explicit ``enable_lean=True``.
     """
+    if not _lean_lds_ok():
+        return False
     if qk_head_dim in (288, 576):  # MLA rope-split, special-cased in the kernel
         return True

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
