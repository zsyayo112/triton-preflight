# bimm-nv · 甲组，每轮有体检反馈 · 第 3 次

批不变矩阵乘在消费级 N 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/41498

- **结果：还判不了：没有一格有独立裁判。原来起不来的 4 格里，0 格由独立裁判判过，都起得来；另外 4 格没有独立裁判，体检判定装得下 4 格**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 2 轮，停下的原因：都过了
- token（接口返回的）：48,259；上限 200,000
- 思考写到上限、被强制收尾的：2 轮
- 用时：模型 1061 秒，体检 14 秒，对错 11 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 1，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 把不许改的 torch 删掉了（共 8 行） | 23,530 |  | 472.7 / — / — |
| 2 | 都过了 | 数值都对。 | 24,729 | 266 | 588.3 / 14.4 / 10.6 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| sm_89 | 3.8.0 | matmul:bf16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:C | 起得来（还剩 35,840） | 起得来 | 65536 | 还剩 35,840 |  | 起得来 | [公开真卡结果：RTX 4070 笔记本，Triton 3.8.0](https://github.com/sgl-project/sglang/pull/59448) |
| sm_89 | 3.8.0 | bmm:bf16:T | 起得来（还剩 3,072） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:C | 起得来（还剩 19,456） | 起得来 | 81920 | 还剩 19,456 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:T | 起得来（还剩 19,456） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 49152 | 还剩 52,224 |  |  | 没有 |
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
| AMD Radeon Graphics | sm_80 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_90 | bmm:fp32:T | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:bf16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:bf16:T | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | bmm:bf16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_90 | bmm:bf16:C | 对 | 参数和结果都和 sm_89 一样 |

## 最终改动

```diff
--- 修之前
+++ 候选
@@ -244,32 +244,40 @@
 
 
-def _matmul_persistent_triton(
-    a: torch.Tensor,
-    b: torch.Tensor,
-    out_dtype: torch.dtype,
-    bias: torch.Tensor | None = None,
-):
-    # Check constraints.
-    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
-    assert a.dtype == b.dtype, "Incompatible dtypes"
-    assert bias is None or bias.dim() == 1, (
-        "Currently assuming bias is 1D, let Horace know if you run into this"
-    )
-    NUM_SMS = get_device_core_count()
-    M, K = a.shape
-    K, N = b.shape
-    # Allocates output.
-    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
-
-    # 1D launch kernel where each block gets its own program.
-    def grid(META):
-        return (
-            min(
-                NUM_SMS,
-                triton.cdiv(M, META["BLOCK_SIZE_M"])
-                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
-            ),
-        )
-
+# ---- 启动参数选择用的几个小工具（只看显卡 / 精度 / 布局，不看 M、N、K、B）----
+def _is_hip_device() -> bool:
+    return torch.version.hip is not None
+
+
+def _device_cap():
+    """返回 (capability, gcnArchName)；N 卡 capability 形如 89，AMD 为 None。"""
+    props = torch.cuda.get_device_properties(0)
+    if _is_hip_device():
+        return None, str(getattr(props, "gcnArchName", "") or "")
+    return int(getattr(props, "major", 0) or 0) * 10 + int(
+        getattr(props, "minor", 0) or 0
+    ), ""
+
+
+def _shared_memory_budget() -> int:
+    props = torch.cuda.get_device_properties(0)
+    cap, arch = _device_cap()
+    if _is_hip_device():
+        limit = getattr(props, "shared_memory_per_block", None)
+        if limit is None:
+            limit = getattr(props, "shared_memory_per_block_optin", None)
+        if limit is None:
+            limit = 65536 if arch.startswith("gfx10") else 163840
+    else:
+        limit = getattr(props, "shared_memory_per_block_optin", None)
+        if limit is None:
+            limit = getattr(props, "shared_memory_per_block", None)
+        if limit is None:
+            known = {80: 166912, 86: 101376, 89: 101376, 90: 232448, 100: 232448}
+            limit = known.get(cap, 101376)
+    return int(limit)
+
+
+def _default_config(dtype: torch.dtype):
+    """原文件的配置，逐字不变。"""
     configs = {
         torch.bfloat16: {
@@ -298,5 +306,72 @@
         },
     }
-    # print(a.device, b.device, c.device)
+    return dict(configs[dtype])
+
+
+def _smaller_configs(config):
+    """按块从大到小列出的退让配置；只改 BLOCK_SIZE_N / num_stages，
+    每个输出点的 K 累加顺序不变，所以数值与默认配置一致。"""
+    ladder = []
+    bm, bk = config["BLOCK_SIZE_M"], config["BLOCK_SIZE_K"]
+    nw = config["num_warps"]
+    for bn in [256, 128, 64, 32]:
+        for stages in (3, 2, 1):
+            if bn >= config["BLOCK_SIZE_N"] and stages >= config["num_stages"]:
+                continue
+            cand = dict(config)
+            cand["BLOCK_SIZE_N"] = bn
+            cand["num_stages"] = stages
+            cand["num_warps"] = nw if bn >= 64 else max(4, nw // 2)
+            ladder.append(cand)
+    for bm2 in (64, 32, 16):
+        if bm2 >= bm:
+            continue
+        cand = dict(config)
+        cand["BLOCK_SIZE_M"] = bm2
+        cand["num_warps"] = max(4, nw // 2)
+        ladder.append(cand)
+    return ladder
+
+
+def _est_shared_bytes(config, elem_bytes) -> int:
+    """Triton 为流水线缓冲预留的共享内存（字节），保守估计。"""
+    return (
+        int(config["num_stages"])
+        * (
+            int(config["BLOCK_SIZE_M"]) * int(config["BLOCK_SIZE_K"])
+            + int(config["BLOCK_SIZE_K"]) * int(config["BLOCK_SIZE_N"])
+        )
+        * int(elem_bytes)
+    )
+
+
+def _config_candidates(dtype: torch.dtype, b_transposed: bool):
+    """候选配置，从大到小；只由显卡、精度、布局决定。"""
+    budget = _shared_memory_budget()
+    cap, _ = _device_cap()
+    if cap is not None and cap in (80, 90):
+        # A100 / H100：修之前就好用，启动参数一个都不许变。
+        return [_default_config(dtype)]
+    config = _default_config(dtype)
+    candidates = [config]
+    # b 是转置视图（nn.Linear 权重）时，B 分块沿 K 连续，留一点余量
+    reserve = 4096 if b_transposed else 2048
+    elem = 4 if dtype == torch.float32 else 2
+    for cand in candidates + _smaller_configs(config):
+        if _est_shared_bytes(cand, elem) + reserve <= budget:
+            return [cand]
+    return candidates + _smaller_configs(config)
+
+
+def _run_matmul_kernel(a, b, c, bias, M, N, K, NUM_SMS, config):
+    def grid(META):
+        return (
+            min(
+                NUM_SMS,
+                triton.cdiv(M, META["BLOCK_SIZE_M"])
+                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
+            ),
+        )
+
     matmul_kernel_persistent[grid](
         a,
@@ -318,7 +393,36 @@
         C_LARGE=c.numel() > 2**31,
         HAS_BIAS=bias is not None,
-        **configs[a.dtype],
+        **config,
     )
-    return c
+
+
+def _matmul_persistent_triton(
+    a: torch.Tensor,
+    b: torch.Tensor,
+    out_dtype: torch.dtype,
+    bias: torch.Tensor | None = None,
+):
+    # Check constraints.
+    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
+    assert a.dtype == b.dtype, "Incompatible dtypes"
+    assert bias is None or bias.dim() == 1, (
+        "Currently assuming bias is 1D, let Horace know if you run into this"
+    )
+    NUM_SMS = get_device_core_count()
+    M, K = a.shape
+    K, N = b.shape
+    # Allocates output.
+    c = torch.empty((M, N), device=a.device, dtype=out_dtype)
+
+    # b 为转置视图（nn.Linear 的权重）时 stride_bk < stride_bn
+    b_transposed = b.stride(0) < b.stride(1)
+    last_err = None
+    for config in _config_candidates(a.dtype, b_transposed):
+        try:
+            _run_matmul_kernel(a, b, c, bias, M, N, K, NUM_SMS, config)
+            return c
+        except triton.runtime.errors.OutOfResources as err:
+            last_err = err
+    raise last_err
 
 
@@ -357,70 +461,42 @@
 
         # Use fixed kernel configuration for determinism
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
+        config_candidates = _config_candidates(dtype, b.stride(1) < b.stride(2))
 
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
+        last_err = None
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
+            except triton.runtime.errors.OutOfResources as err:
+                last_err = err
+        raise last_err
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
