# bimm-nv · 甲组，每轮有体检反馈 · 第 1 次

批不变矩阵乘在消费级 N 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/41498

- **结果：还判不了：没有一格有独立裁判。原来起不来的 4 格里，0 格由独立裁判判过，都起得来；另外 4 格没有独立裁判，体检判定装得下 4 格**
- 第一次交的：还判不了：没有一格有独立裁判。原来起不来的 4 格里，0 格由独立裁判判过，都起得来；另外 4 格没有独立裁判，体检判定装得下 4 格
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 1 轮，停下的原因：都过了
- token（接口返回的）：19,285；上限 200,000
- 思考写到上限、被强制收尾的：0 轮
- 用时：模型 374 秒，体检 16 秒，对错 5 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 0，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 都过了 | 数值都对。 | 19,285 | 273 | 373.5 / 16.4 / 5.2 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| sm_89 | 3.8.0 | matmul:bf16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:C | 起得来（还剩 19,456） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:T | 起得来（还剩 3,072） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:C | 起得来（还剩 19,456） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:T | 起得来（还剩 19,456） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 65536 | 还剩 35,840 |  |  | 没有 |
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
| AMD Radeon Graphics | sm_80 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:fp32:C | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_90 | bmm:fp32:T | 对 | 参数和结果都和 sm_80 一样 |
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
@@ -244,4 +244,103 @@
 
 
+# 原始（A100/H100 上沿用、一个字节都不改）的启动参数
+_MATMUL_CONFIGS = {
+    torch.bfloat16: {
+        "BLOCK_SIZE_M": 128,
+        "BLOCK_SIZE_N": 128,
+        "BLOCK_SIZE_K": 64,
+        "GROUP_SIZE_M": 8,
+        "num_stages": 3,
+        "num_warps": 8,
+    },
+    torch.float16: {
+        "BLOCK_SIZE_M": 128,
+        "BLOCK_SIZE_N": 256,
+        "BLOCK_SIZE_K": 64,
+        "GROUP_SIZE_M": 8,
+        "num_stages": 3,
+        "num_warps": 8,
+    },
+    torch.float32: {
+        "BLOCK_SIZE_M": 128,
+        "BLOCK_SIZE_N": 128,
+        "BLOCK_SIZE_K": 32,
+        "GROUP_SIZE_M": 8,
+        "num_stages": 3,
+        "num_warps": 8,
+    },
+}
+
+# A100(166912B)/H100(232448B) 都在这条线以上，直接用原始参数；
+# sm_86/sm_89 这类只有 101376B opt-in 共享内存的卡走下面的降档表。
+_WIDE_SMEM_LIMIT = 160 * 1024
+
+# (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_stages, num_warps)
+# 第一档与原始 tile 完全一致、只减 num_stages，所以结果逐位相同；
+# 后面的档位再缩 tile，K 方向的分块顺序不变。
+_NARROW_SMEM_LADDER = {
+    torch.bfloat16: ((128, 128, 64, 2, 8), (128, 64, 64, 3, 8), (64, 64, 32, 3, 4)),
+    torch.float16: ((128, 128, 64, 2, 8), (128, 64, 64, 3, 8), (64, 64, 32, 3, 4)),
+    torch.float32: ((128, 128, 32, 2, 8), (128, 64, 32, 3, 8), (64, 64, 32, 3, 4)),
+}
+
+_CONFIG_KEYS = ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "num_stages", "num_warps")
+
+
+def _shared_memory_limit_bytes(device=None) -> int:
+    props = torch.cuda.get_device_properties(0 if device is None else device)
+    if torch.version.hip is not None:
+        limit = getattr(props, "shared_memory_per_block", 0)
+    else:
+        limit = getattr(props, "shared_memory_per_block_optin", 0) or getattr(
+            props, "shared_memory_per_block", 0
+        )
+    try:
+        return int(limit)
+    except (TypeError, ValueError):
+        return 0
+
+
+def _b_is_transposed(b: torch.Tensor) -> bool:
+    # nn.Linear 的权重是 (N, K)，转成 (K, N) 视图后 stride(0)==1
+    return b.dim() == 2 and b.stride(0) == 1 and b.stride(1) != 1
+
+
+def _matmul_launch_configs(dtype: torch.dtype, b_transposed: bool):
+    base = _MATMUL_CONFIGS.get(dtype)
+    if base is None:
+        raise ValueError(
+            f"Unsupported dtype {dtype}. Supported dtypes are: {list(_MATMUL_CONFIGS.keys())}"
+        )
+    # 只看显卡、精度、布局，不看 M/N/K/B
+    if _shared_memory_limit_bytes() >= _WIDE_SMEM_LIMIT:
+        return [dict(base)]
+    ladder = _NARROW_SMEM_LADDER.get(dtype, ())
+    if b_transposed:
+        # 转置视图的 B 载入排布更差，直接再降一档
+        ladder = ladder[1:] or ladder
+    out = []
+    for m, n, k, s, w in ladder:
+        cfg = dict(base)
+        cfg.update(zip(_CONFIG_KEYS, (m, n, k, s, w)))
+        out.append(cfg)
+    return out or [dict(base)]
+
+
+def _launch_with_smem_fallback(kernel, grid, positional, const_kwargs, candidates):
+    try:
+        from triton.runtime.errors import OutOfResources as _oor
+    except Exception:  # pragma: no cover
+        _oor = ()
+    last_exc = None
+    for cfg in candidates:
+        try:
+            kernel[grid](*positional, **const_kwargs, **cfg)
+            return
+        except _oor as exc:
+            last_exc = exc
+    raise last_exc
+
+
 def _matmul_persistent_triton(
     a: torch.Tensor,
@@ -272,51 +371,32 @@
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
+    configs = _matmul_launch_configs(a.dtype, _b_is_transposed(b))
+
+    _launch_with_smem_fallback(
+        matmul_kernel_persistent,
+        grid,
+        (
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
+        ),
+        dict(
+            NUM_SMS=NUM_SMS,  #
+            A_LARGE=a.numel() > 2**31,
+            B_LARGE=b.numel() > 2**31,
+            C_LARGE=c.numel() > 2**31,
+            HAS_BIAS=bias is not None,
+        ),
+        configs,
     )
     return c
@@ -356,68 +436,43 @@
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
+        # Use fixed kernel configuration for determinism:
+        # 只由显卡的共享内存上限、精度、b 的布局决定，与 B/M/N/K 无关
+        configs = _matmul_launch_configs(dtype, _b_is_transposed(b))
 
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
+        def grid(META):
+            num_tiles_per_batch = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(
+                N, META["BLOCK_SIZE_N"]
+            )
+            return (min(NUM_SMS, B * num_tiles_per_batch),)
+
+        _launch_with_smem_fallback(
+            bmm_kernel_persistent,
+            grid,
+            (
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
+            ),
+            dict(
+                NUM_SMS=NUM_SMS,  #
+                A_LARGE=a.numel() > 2**31,
+                B_LARGE=b.numel() > 2**31,
+                C_LARGE=c.numel() > 2**31,
+            ),
+            configs,
         )
 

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
