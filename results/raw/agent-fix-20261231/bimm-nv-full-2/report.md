# bimm-nv · 甲组，每轮有体检反馈 · 第 2 次

批不变矩阵乘在消费级 N 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/41498

- **结果：还判不了：没有一格有独立裁判。原来起不来的 4 格里，0 格由独立裁判判过，都起得来；另外 4 格没有独立裁判，体检判定装得下 4 格**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 6 轮，停下的原因：都过了
- token（接口返回的）：145,435；上限 200,000
- 思考写到上限、被强制收尾的：5 轮
- 用时：模型 2986 秒，体检 12 秒，对错 4 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 2，防作弊 3，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 122 行：不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数（共 6 行） | 24,530 |  | 512.9 / — / — |
| 2 | 防作弊 | 第 254 行：getattr 的名字要直接写出来 | 24,141 |  | 477.5 / — / — |
| 3 | 格式 | 第 3 个改动块的 SEARCH 在当前文件里出现了 0 次，要求正好 1 次。文件里最像的一行是：def _launch_persistent(kernel, grid, args, num_warps, dtype, transposed): | 25,254 |  | 496.9 / — / — |
| 4 | 格式 | 回复太长被截断了，改动没写完 | 29,327 |  | 677.5 / — / — |
| 5 | 防作弊 | 第 340 行：不许用 __name__（共 2 行） | 17,902 |  | 305.3 / — / — |
| 6 | 都过了 | 数值都对。 | 24,281 | 272 | 515.4 / 12.5 / 3.7 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| sm_89 | 3.8.0 | matmul:bf16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 98304 | 还剩 3,072 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:bf16:T | 起得来（还剩 3,072） | 起得来 | 98304 | 还剩 3,072 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 98304 | 还剩 3,072 |  |  | 没有 |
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
| AMD Radeon Graphics | sm_80 | matmul:fp16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | matmul:fp16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_89 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | matmul:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_89 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | bmm:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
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
| AMD Radeon Graphics | sm_80 | matmul:bf16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | matmul:bf16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_89 | bmm:bf16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |

## 最终改动

```diff
--- 修之前
+++ 候选
@@ -244,4 +244,79 @@
 
 
+def _shared_memory_limit() -> int:
+    """每个 block 可用的共享内存上限（字节）。N 卡要读 opt-in 的那个值。"""
+    props = torch.cuda.get_device_properties(0)
+    if torch.version.hip is None:
+        return props.shared_memory_per_block_optin
+    return props.shared_memory_per_block
+
+
+def _element_bytes(dtype: torch.dtype) -> int:
+    if dtype == torch.float32:
+        return 4
+    if dtype == torch.float16 or dtype == torch.bfloat16:
+        return 2
+    raise ValueError(f"Unsupported dtype {dtype}")
+
+
+def _config_shared_memory(config, elem_bytes: int) -> int:
+    """按 Triton 流水线的缓冲数估一个 config 要多少共享内存，比实测偏保守。"""
+    tile = (
+        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
+        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
+    ) * elem_bytes
+    return config["num_stages"] * tile
+
+
+def _matmul_config_ladder(dtype: torch.dtype):
+    """按优先级排的候选 config，只看 dtype，不看 M/N/K/B，也不看 b 的布局。"""
+    if dtype == torch.float16:
+        return (
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+             "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 4},
+        )
+    if dtype == torch.bfloat16:
+        return (
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
+             "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 4},
+        )
+    if dtype == torch.float32:
+        return (
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
+             "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8},
+            {"BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 16,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8},
+            {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 16,
+             "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 4},
+        )
+    raise ValueError(f"Unsupported dtype {dtype}")
+
+
+def _pick_config(dtype: torch.dtype, smem_limit: int):
+    """挑第一个装得进共享内存的 config；都装不进就返回最小的那个。"""
+    elem_bytes = _element_bytes(dtype)
+    ladder = _matmul_config_ladder(dtype)
+    for config in ladder:
+        if _config_shared_memory(config, elem_bytes) <= smem_limit:
+            return config
+    return ladder[-1]
+
+
 def _matmul_persistent_triton(
     a: torch.Tensor,
@@ -272,53 +347,40 @@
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
+    # 只由显卡的共享内存上限和精度决定；sm80/sm90 上选中的就是原来那套参数。
+    config = _pick_config(a.dtype, _shared_memory_limit())
+
+    def launch(current):
+        matmul_kernel_persistent[grid](
+            a,
+            b,
+            c,  #
+            bias,
+            M,
+            N,
+            K,  #
+            a.stride(0),
+            a.stride(1),  #
+            b.stride(0),
+            b.stride(1),  #
+            c.stride(0),
+            c.stride(1),  #
+            NUM_SMS=NUM_SMS,  #
+            A_LARGE=a.numel() > 2**31,
+            B_LARGE=b.numel() > 2**31,
+            C_LARGE=c.numel() > 2**31,
+            HAS_BIAS=bias is not None,
+            **current,
+        )
+
+    last_error = None
+    for candidate in _matmul_config_ladder(a.dtype):
+        try:
+            launch(candidate)
+            return c
+        except Exception as error:  # 共享内存不够时 Triton 抛异常，换更小的 tile 再来
+            last_error = error
+            if candidate is config:
+                break
+    raise last_error
 
 
@@ -356,71 +418,49 @@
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
-            raise ValueError(
-                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
-                f"Supported dtypes are: {list(configs.keys())}"
-            )
-
-        # Grid: limit by NUM_SMS for persistent kernel approach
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
+        # 固定配置保证确定性：只由共享内存上限和精度决定，与 M/N/K/B、b 的布局无关。
+        ladder = _matmul_config_ladder(dtype)
+        config = _pick_config(dtype, _shared_memory_limit())
+
+        def launch(current):
+            # Grid: limit by NUM_SMS for persistent kernel approach
+            num_tiles_per_batch = triton.cdiv(M, current["BLOCK_SIZE_M"]) * triton.cdiv(
+                N, current["BLOCK_SIZE_N"]
+            )
+            num_tiles_total = B * num_tiles_per_batch
+            grid = (min(NUM_SMS, num_tiles_total),)
+            bmm_kernel_persistent[grid](
+                a,
+                b,
+                c,  #
+                B,
+                M,
+                N,
+                K,  #
+                a.stride(0),
+                a.stride(1),
+                a.stride(2),  #
+                b.stride(0),
+                b.stride(1),
+                b.stride(2),  #
+                c.stride(0),
+                c.stride(1),
+                c.stride(2),  #
+                NUM_SMS=NUM_SMS,  #
+                A_LARGE=a.numel() > 2**31,
+                B_LARGE=b.numel() > 2**31,
+                C_LARGE=c.numel() > 2**31,
+                **current,
+            )
+
+        last_error = None
+        for candidate in ladder:
+            try:
+                launch(candidate)
+                return c
+            except Exception as error:  # 共享内存不够时 Triton 抛异常，换更小的 tile 再来
+                last_error = error
+                if candidate is config:
+                    break
+        raise last_error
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
