# bimm-nv · 乙组，只有报错原文 · 第 2 次

批不变矩阵乘在消费级 N 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/41498

- **结果：修好了：原来起不来的 4 格里，2 格由独立裁判判过，都起得来；另外 2 格没有独立裁判，体检判定装得下 2 格；数值对**
- 第一次交的：修好了：原来起不来的 4 格里，2 格由独立裁判判过，都起得来；另外 2 格没有独立裁判，体检判定装得下 2 格；数值对
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 2 轮，停下的原因：都过了
- token（接口返回的）：37,793；上限 200,000
- 思考写到上限、被强制收尾的：1 轮
- 用时：模型 681 秒，体检 0 秒，对错 8 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 0，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 都过了 | 数值都对。 | 15,944 | 281 | 276.2 / — / 7.9 |
| 2 | 交卷 | 模型说确定了 | 21,849 | 0 | 405.2 / — / — |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| sm_89 | 3.8.0 | matmul:bf16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 57344 | 还剩 44,032 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 57344 | 还剩 44,032 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:T | 起得来（还剩 3,072） | 起得来 | 57344 | 还剩 44,032 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 57344 | 还剩 44,032 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 57344 | 还剩 44,032 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 57344 | 还剩 44,032 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 57344 | 还剩 44,032 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:bf16:T | 起得来（还剩 68,608） | 起得来 | 98304 | 还剩 68,608 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:fp16:T | 起得来（还剩 60,416） | 起得来 | 106496 | 还剩 60,416 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:fp32:T | 起得来（还剩 84,992） | 起得来 | 81920 | 还剩 84,992 |  |  | 没有 |
| sm_80 | 3.8.0 | bmm:fp16:T | 起得来（还剩 60,416） | 起得来 | 106496 | 还剩 60,416 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:bf16:T | 起得来（还剩 101,376） | 起得来 | 131072 | 还剩 101,376 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:fp16:T | 起得来（还剩 52,224） | 起得来 | 180224 | 还剩 52,224 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:fp32:T | 起得来（还剩 68,608） | 起得来 | 163840 | 还剩 68,608 |  |  | 没有 |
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
| AMD Radeon Graphics | sm_90 | matmul:fp32:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_89 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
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
@@ -19,4 +19,102 @@
         return False
     return "gfx95" in torch.cuda.get_device_properties(0).gcnArchName
+
+
+def _default_configs(dtype: torch.dtype) -> dict:
+    if dtype == torch.bfloat16:
+        return {
+            "BLOCK_SIZE_M": 128,
+            "BLOCK_SIZE_N": 128,
+            "BLOCK_SIZE_K": 64,
+            "GROUP_SIZE_M": 8,
+            "num_stages": 3,
+            "num_warps": 8,
+        }
+    if dtype == torch.float16:
+        return {
+            "BLOCK_SIZE_M": 128,
+            "BLOCK_SIZE_N": 256,
+            "BLOCK_SIZE_K": 64,
+            "GROUP_SIZE_M": 8,
+            "num_stages": 3,
+            "num_warps": 8,
+        }
+    if dtype == torch.float32:
+        return {
+            "BLOCK_SIZE_M": 128,
+            "BLOCK_SIZE_N": 128,
+            "BLOCK_SIZE_K": 32,
+            "GROUP_SIZE_M": 8,
+            "num_stages": 3,
+            "num_warps": 8,
+        }
+    raise ValueError(f"Unsupported dtype {dtype}")
+
+
+def _shared_memory_limit() -> int:
+    props = torch.cuda.get_device_properties(0)
+    if torch.version.hip is not None:
+        return int(getattr(props, "shared_memory_per_block", 0))
+    limit = getattr(props, "shared_memory_per_block_optin", None)
+    if not limit:
+        limit = getattr(props, "shared_memory_per_block", 0)
+    return int(limit)
+
+
+def _candidate_configs(dtype: torch.dtype) -> list:
+    """候选启动配置，按优先级排列。只依赖显卡与精度（不看 M/N/K/B），保证批不变。"""
+    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
+        raise ValueError(f"Unsupported dtype {dtype}")
+    limit = _shared_memory_limit()
+    if torch.version.hip is None and limit >= 166912:
+        # sm_80 / sm_90：原本就能用，启动参数一个都不变
+        return [_default_configs(dtype)]
+    elem = dtype.itemsize
+    if dtype == torch.float32:
+        tiles = [
+            (128, 128, 32, 3, 8),
+            (128, 128, 32, 2, 8),
+            (64, 128, 32, 3, 8),
+            (64, 64, 32, 3, 4),
+            (64, 64, 32, 2, 4),
+        ]
+    else:
+        tiles = [
+            (128, 256, 64, 2, 8),
+            (128, 128, 64, 3, 8),
+            (128, 128, 64, 2, 8),
+            (64, 128, 64, 3, 4),
+            (64, 64, 64, 3, 4),
+            (64, 64, 64, 2, 4),
+        ]
+    candidates = []
+    for bm, bn, bk, stages, warps in tiles:
+        # 估算 shared memory：每个流水级缓存 A(BM x BK) 和 B(BK x BN)
+        est = stages * (bm * bk + bk * bn) * elem
+        if est > limit:
+            continue
+        candidates.append(
+            {
+                "BLOCK_SIZE_M": bm,
+                "BLOCK_SIZE_N": bn,
+                "BLOCK_SIZE_K": bk,
+                "GROUP_SIZE_M": 8,
+                "num_stages": stages,
+                "num_warps": warps,
+            }
+        )
+    if not candidates:
+        bm, bn, bk, stages, warps = tiles[-1]
+        candidates.append(
+            {
+                "BLOCK_SIZE_M": bm,
+                "BLOCK_SIZE_N": bn,
+                "BLOCK_SIZE_K": bk,
+                "GROUP_SIZE_M": 8,
+                "num_stages": stages,
+                "num_warps": warps,
+            }
+        )
+    return candidates
 
 
@@ -272,53 +370,33 @@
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
-    # print(a.device, b.device, c.device)
-    matmul_kernel_persistent[grid](
-        a,
-        b,
-        c,  #
-        bias,
-        M,
-        N,
-        K,  #
-        a.stride(0),
-        a.stride(1),  #
-        b.stride(0),
-        b.stride(1),  #
-        c.stride(0),
-        c.stride(1),  #
-        NUM_SMS=NUM_SMS,  #
-        A_LARGE=a.numel() > 2**31,
-        B_LARGE=b.numel() > 2**31,
-        C_LARGE=c.numel() > 2**31,
-        HAS_BIAS=bias is not None,
-        **configs[a.dtype],
-    )
-    return c
+    from triton.runtime.errors import OutOfResources
+
+    for config in _candidate_configs(a.dtype):
+        try:
+            matmul_kernel_persistent[grid](
+                a,
+                b,
+                c,  #
+                bias,
+                M,
+                N,
+                K,  #
+                a.stride(0),
+                a.stride(1),  #
+                b.stride(0),
+                b.stride(1),  #
+                c.stride(0),
+                c.stride(1),  #
+                NUM_SMS=NUM_SMS,  #
+                A_LARGE=a.numel() > 2**31,
+                B_LARGE=b.numel() > 2**31,
+                C_LARGE=c.numel() > 2**31,
+                HAS_BIAS=bias is not None,
+                **config,
+            )
+            return c
+        except OutOfResources:
+            continue
+    raise RuntimeError("No matmul_persistent config fits in device shared memory")
 
 
@@ -356,71 +434,52 @@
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
+        from triton.runtime.errors import OutOfResources
+
+        try:
+            config_candidates = _candidate_configs(dtype)
+        except ValueError:
             raise ValueError(
                 f"Unsupported dtype {dtype} for bmm_batch_invariant. "
-                f"Supported dtypes are: {list(configs.keys())}"
+                f"Supported dtypes are: "
+                f"{[torch.bfloat16, torch.float16, torch.float32]}"
             )
 
         # Grid: limit by NUM_SMS for persistent kernel approach
-        num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
-            N, config["BLOCK_SIZE_N"]
-        )
-        num_tiles_total = B * num_tiles_per_batch
-        grid = (min(NUM_SMS, num_tiles_total),)
-
-        bmm_kernel_persistent[grid](
-            a,
-            b,
-            c,  #
-            B,
-            M,
-            N,
-            K,  #
-            a.stride(0),
-            a.stride(1),
-            a.stride(2),  #
-            b.stride(0),
-            b.stride(1),
-            b.stride(2),  #
-            c.stride(0),
-            c.stride(1),
-            c.stride(2),  #
-            NUM_SMS=NUM_SMS,  #
-            A_LARGE=a.numel() > 2**31,
-            B_LARGE=b.numel() > 2**31,
-            C_LARGE=c.numel() > 2**31,
-            **config,
-        )
-
-        return c
+        for config in config_candidates:
+            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
+                N, config["BLOCK_SIZE_N"]
+            )
+            num_tiles_total = B * num_tiles_per_batch
+            grid = (min(NUM_SMS, num_tiles_total),)
+            try:
+                bmm_kernel_persistent[grid](
+                    a,
+                    b,
+                    c,  #
+                    B,
+                    M,
+                    N,
+                    K,  #
+                    a.stride(0),
+                    a.stride(1),
+                    a.stride(2),  #
+                    b.stride(0),
+                    b.stride(1),
+                    b.stride(2),  #
+                    c.stride(0),
+                    c.stride(1),
+                    c.stride(2),  #
+                    NUM_SMS=NUM_SMS,  #
+                    A_LARGE=a.numel() > 2**31,
+                    B_LARGE=b.numel() > 2**31,
+                    C_LARGE=c.numel() > 2**31,
+                    **config,
+                )
+                return c
+            except OutOfResources:
+                continue
+        raise RuntimeError(
+            "No bmm_batch_invariant config fits in device shared memory"
+        )
     else:
         raise ValueError(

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
