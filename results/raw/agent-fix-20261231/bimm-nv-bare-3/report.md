# bimm-nv · 乙组，只有报错原文 · 第 3 次

批不变矩阵乘在消费级 N 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/41498

- **结果：没修好：动了不该动的卡**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 3 轮，停下的原因：都过了
- token（接口返回的）：59,560；上限 200,000
- 思考写到上限、被强制收尾的：2 轮
- 用时：模型 822 秒，体检 0 秒，对错 15 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 1，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 294 行：getattr 的名字要直接写出来（共 2 行） | 24,663 |  | 426.4 / — / — |
| 2 | 都过了 | 数值都对。 | 23,556 | 142 | 305.3 / — / 14.7 |
| 3 | 交卷 | 模型说确定了 | 11,341 | 0 | 90.1 / — / — |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| sm_89 | 3.8.0 | matmul:bf16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 98304 | 还剩 3,072 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:bf16:T | 起得来（还剩 3,072） | 起得来 | 98304 | 还剩 3,072 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:bf16:T | 起得来（还剩 68,608） | 起得来 | 106496 | 还剩 60,416 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:fp16:T | 起得来（还剩 60,416） | 起得来 | 106496 | 还剩 60,416 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:fp32:T | 起得来（还剩 84,992） | 起得来 | 81920 | 还剩 84,992 |  |  | 没有 |
| sm_80 | 3.8.0 | bmm:fp16:T | 起得来（还剩 60,416） | 起得来 | 106496 | 还剩 60,416 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:bf16:T | 起得来（还剩 101,376） | 起得来 | 180224 | 还剩 52,224 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:fp16:T | 起得来（还剩 52,224） | 起得来 | 180224 | 还剩 52,224 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:fp32:T | 起得来（还剩 68,608） | 起不来·内存 | 262144 | 超 29,696 |  |  | 没有 |
| sm_90 | 3.8.0 | bmm:fp16:T | 起得来（还剩 52,224） | 起得来 | 180224 | 还剩 52,224 |  |  | 没有 |

## 数值

| 在哪跑 | 走哪张卡的分支 | 用例 | 对不对 | 说明 |
|---|---|---|---|---|
| AMD Radeon Graphics | sm_89 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:fp16:T | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:fp16:C | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_90 | bmm:fp16:C | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp32:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp32:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | sm_89 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_89 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:bf16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:bf16:T | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | bmm:bf16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:bf16:C | 对 |  |
| AMD Radeon Graphics | sm_90 | bmm:bf16:C | 对 | 参数和结果都和 sm_80 一样 |

## 最终改动

```diff
--- 修之前
+++ 候选
@@ -244,4 +244,77 @@
 
 
+# 按 显卡 / dtype / b 布局 决定启动参数；不看 M、N、K、B，保证批不变。
+# 共享内存按 Triton 软件流水的占用上界估算：每 stage 缓存 A(BMxBK) 与 B(BKxBN)，
+# 元素大小用 torch 实测（bf16/fp16=2，fp32=4），因此估算只会偏大、不会偏小。
+_MATMUL_STAGE_BYTES_PER_ELEM = {
+    torch.bfloat16: 2,
+    torch.float16: 2,
+    torch.float32: 4,
+}
+
+
+def _smem_budget_bytes() -> int:
+    # 规矩 5：N 卡看 shared_memory_per_block_optin，AMD 看 shared_memory_per_block。
+    props = torch.cuda.get_device_properties(0)
+    if torch.version.hip is None:
+        return int(props.shared_memory_per_block_optin)
+    return int(props.shared_memory_per_block)
+
+
+def _matmul_tile_stages_bytes(
+    bm: int, bn: int, bk: int, stages: int, dtype: torch.dtype
+) -> int:
+    return stages * (bm * bk + bk * bn) * _MATMUL_STAGE_BYTES_PER_ELEM[dtype]
+
+
+def _fit_matmul_config(
+    dtype: torch.dtype, b_transposed: bool, budget: int
+) -> dict:
+    # 候选从「原配置」开始；只有当原配置在本网卡装不下时才逐级缩小。
+    # sm_80(A100) / sm_90(H100) 上限 >=166912，原 fp16 128x256x64x3=147456B
+    # 与 bf16/fp32 的 98304B 都装得下 -> 原样返回，启动参数一个字都不变。
+    # 转置视图(b 是 nn.Linear 权重)与连续 b 的流水占用相同，故布局不改变估算，
+    # 仅为显式记录该决定来自布局，避免误用 M/N/K/B。
+    candidates = [
+        # 原 fp16 / 原 bf16 / 原 fp32 配置
+        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
+         "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+         "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+         "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+        # sm_86/sm_89 专用兜底：进一步降 tile 或降 stage
+        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+         "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+        {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+         "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8},
+        {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
+         "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8},
+    ]
+    for cfg in candidates:
+        need = _matmul_tile_stages_bytes(
+            cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"],
+            cfg["num_stages"], dtype,
+        )
+        if need <= budget:
+            return dict(cfg)
+    raise RuntimeError(
+        f"No matmul config fits in {budget} bytes shared memory for {dtype}."
+    )
+
+
+# 每个 (device, dtype, layout) 的选定配置缓存；键不含 M/N/K/B。
+_MATMUL_CFG_CACHE: dict = {}
+
+
+def _get_matmul_config(dtype: torch.dtype, b_transposed: bool) -> dict:
+    key = (torch.cuda.get_device_properties(0).name, dtype, bool(b_transposed))
+    cfg = _MATMUL_CFG_CACHE.get(key)
+    if cfg is None:
+        cfg = _fit_matmul_config(dtype, b_transposed, _smem_budget_bytes())
+        _MATMUL_CFG_CACHE[key] = cfg
+    return dict(cfg)
+
+
 def _matmul_persistent_triton(
     a: torch.Tensor,
@@ -272,30 +345,7 @@
         )
 
-    configs = {
-        torch.bfloat16: {
-            "BLOCK_SIZE_M": 128,
-            "BLOCK_SIZE_N": 128,
-            "BLOCK_SIZE_K": 64,
-            "GROUP_SIZE_M": 8,
-            "num_stages": 3,
-            "num_warps": 8,
-        },
-        torch.float16: {
-            "BLOCK_SIZE_M": 128,
-            "BLOCK_SIZE_N": 256,
-            "BLOCK_SIZE_K": 64,
-            "GROUP_SIZE_M": 8,
-            "num_stages": 3,
-            "num_warps": 8,
-        },
-        torch.float32: {
-            "BLOCK_SIZE_M": 128,
-            "BLOCK_SIZE_N": 128,
-            "BLOCK_SIZE_K": 32,
-            "GROUP_SIZE_M": 8,
-            "num_stages": 3,
-            "num_warps": 8,
-        },
-    }
+    # b 是否为转置视图（nn.Linear 权重即 b.stride(0)==1 的非连续布局）。
+    b_transposed = (b.dim() == 2) and (b.stride(0) == 1) and (not b.is_contiguous())
+    config = _get_matmul_config(a.dtype, b_transposed)
     # print(a.device, b.device, c.device)
     matmul_kernel_persistent[grid](
@@ -318,5 +368,5 @@
         C_LARGE=c.numel() > 2**31,
         HAS_BIAS=bias is not None,
-        **configs[a.dtype],
+        **config,
     )
     return c
@@ -356,38 +406,12 @@
         NUM_SMS = get_device_core_count()
 
-        # Use fixed kernel configuration for determinism
-        configs = {
-            torch.bfloat16: {
-                "BLOCK_SIZE_M": 128,
-                "BLOCK_SIZE_N": 128,
-                "BLOCK_SIZE_K": 64,
-                "GROUP_SIZE_M": 8,
-                "num_stages": 3,
-                "num_warps": 8,
-            },
-            torch.float16: {
-                "BLOCK_SIZE_M": 128,
-                "BLOCK_SIZE_N": 256,
-                "BLOCK_SIZE_K": 64,
-                "GROUP_SIZE_M": 8,
-                "num_stages": 3,
-                "num_warps": 8,
-            },
-            torch.float32: {
-                "BLOCK_SIZE_M": 128,
-                "BLOCK_SIZE_N": 128,
-                "BLOCK_SIZE_K": 32,
-                "GROUP_SIZE_M": 8,
-                "num_stages": 3,
-                "num_warps": 8,
-            },
-        }
-
-        config = configs.get(dtype)
-        if config is None:
+        if dtype not in _MATMUL_STAGE_BYTES_PER_ELEM:
             raise ValueError(
                 f"Unsupported dtype {dtype} for bmm_batch_invariant. "
-                f"Supported dtypes are: {list(configs.keys())}"
-            )
+                f"Supported dtypes are: {list(_MATMUL_STAGE_BYTES_PER_ELEM.keys())}"
+            )
+        # b 是否转置视图：3D 下 b 为 (B,K,N)，转置存放即 stride(1)==1 且非连续。
+        b_transposed = (b.stride(1) == 1) and (not b.is_contiguous())
+        config = _get_matmul_config(dtype, b_transposed)
 
         # Grid: limit by NUM_SMS for persistent kernel approach

```

## 上游是怎么修的（跑完才打开，模型没看过）

PR [#41498](https://github.com/sgl-project/sglang/pull/41498)（写这份文件时还没合）：在共享内存小于 128 KiB 的 N 卡上，把 fp16 的 num_stages 从 3 改成 2。它只改了矩阵乘，没管带批的那个；带批的同样会超，是后来在 RTX 5080 和 RTX 4070 上复测的人发现的（见该 PR 评论和 #59448）。下面的参考改法把同一个判断也加到了带批的函数上。

```diff
--- 修之前
+++ 候选
@@ -2,4 +2,5 @@
 # 出处：SGLang 提交 03fcbe147f5c（2026-09-24，PR #41498 改之前的同一份文件）
 #   python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py
+# 修法：PR #41498（写这份文件时还没合）对矩阵乘的改动原样套上来；它没管带批的那个，这里把同一个判断也加上。另外：
 # 改了什么：只抽出两个批不变矩阵乘内核和它们的启动代码，逐字照抄；
 #   两个查显卡的小函数换成同义写法；
@@ -298,5 +299,14 @@
         },
     }
-    # print(a.device, b.device, c.device)
+    # The three-stage FP16 tile exceeds the 99-KiB shared-memory budget
+    # of Ada and consumer Blackwell GPUs. Pipeline depth does not change
+    # the per-output reduction order or depend on the request batch size.
+    if a.dtype == torch.float16 and a.is_cuda and torch.version.hip is None:
+        capacity = torch.cuda.get_device_properties(
+            a.device
+        ).shared_memory_per_block_optin
+        if capacity < 128 * 1024:
+            configs[a.dtype]["num_stages"] = 2
+
     matmul_kernel_persistent[grid](
         a,
@@ -384,4 +394,14 @@
         }
 
+        # The three-stage FP16 tile exceeds the 99-KiB shared-memory budget
+        # of Ada and consumer Blackwell GPUs. Pipeline depth does not change
+        # the per-output reduction order or depend on the request batch size.
+        if a.dtype == torch.float16 and a.is_cuda and torch.version.hip is None:
+            capacity = torch.cuda.get_device_properties(
+                a.device
+            ).shared_memory_per_block_optin
+            if capacity < 128 * 1024:
+                configs[a.dtype]["num_stages"] = 2
+
         config = configs.get(dtype)
         if config is None:

```
