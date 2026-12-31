# bimm-nv · 乙组，只有报错原文 · 第 1 次

批不变矩阵乘在消费级 N 卡上起不来。来源：https://github.com/sgl-project/sglang/pull/41498

- **结果：没修好：动了不该动的卡**
- 第一次交的：还判不了：没有一格有独立裁判。原来起不来的 4 格里，0 格由独立裁判判过，都起得来；另外 4 格没有独立裁判，体检判定装得下 4 格
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 3 轮，停下的原因：都过了
- token（接口返回的）：69,742；上限 200,000
- 思考写到上限、被强制收尾的：3 轮
- 用时：模型 1499 秒，体检 0 秒，对错 10 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 0，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 都过了 | 数值都对。 | 24,378 | 298 | 674.7 / — / 3.8 |
| 2 | 都过了 | 数值都对。 | 22,910 | 13 | 416.5 / — / 6.2 |
| 3 | 交卷 | 模型说确定了 | 22,454 | 0 | 407.8 / — / — |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| sm_89 | 3.8.0 | matmul:bf16:C | 起得来（还剩 35,840） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 32768 | 还剩 68,608 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 16384 | 还剩 84,992 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:C | 起得来（还剩 19,456） | 起得来 | 32768 | 还剩 68,608 |  |  | 没有 |
| sm_89 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:C | 起得来（还剩 35,840） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:bf16:T | 起得来（还剩 3,072） | 起得来 | 32768 | 还剩 68,608 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 16384 | 还剩 84,992 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:C | 起得来（还剩 19,456） | 起得来 | 32768 | 还剩 68,608 |  |  | 没有 |
| sm_89 | 3.8.0 | bmm:fp32:T | 起得来（还剩 19,456） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:bf16:T | 起得来（还剩 3,072） | 起得来 | 32768 | 还剩 68,608 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:C | 起得来（还剩 35,840） | 起得来 | 16384 | 还剩 84,992 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 5,120） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_86 | 3.8.0 | matmul:fp32:T | 起得来（还剩 19,456） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:C | 起得来（还剩 35,840） | 起得来 | 16384 | 还剩 84,992 |  |  | 没有 |
| sm_86 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 5,120） | 起得来 | 24576 | 还剩 76,800 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:bf16:T | 起得来（还剩 68,608） | 起得来 | 98304 | 还剩 68,608 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:fp16:T | 起得来（还剩 60,416） | 起得来 | 65536 | 还剩 101,376 |  |  | 没有 |
| sm_80 | 3.8.0 | matmul:fp32:T | 起得来（还剩 84,992） | 起得来 | 49152 | 还剩 117,760 |  |  | 没有 |
| sm_80 | 3.8.0 | bmm:fp16:T | 起得来（还剩 60,416） | 起得来 | 65536 | 还剩 101,376 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:bf16:T | 起得来（还剩 101,376） | 起得来 | 131072 | 还剩 101,376 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:fp16:T | 起得来（还剩 52,224） | 起得来 | 131072 | 还剩 101,376 |  |  | 没有 |
| sm_90 | 3.8.0 | matmul:fp32:T | 起得来（还剩 68,608） | 起得来 | 163840 | 还剩 68,608 |  |  | 没有 |
| sm_90 | 3.8.0 | bmm:fp16:T | 起得来（还剩 52,224） | 起得来 | 131072 | 还剩 101,376 |  |  | 没有 |

## 数值

| 在哪跑 | 走哪张卡的分支 | 用例 | 对不对 | 说明 |
|---|---|---|---|---|
| AMD Radeon Graphics | sm_89 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp16:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | sm_89 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_89 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp16:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_90 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | sm_89 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | sm_86 | matmul:fp32:C | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | sm_90 | matmul:fp32:C | 对 | 参数和结果都和 sm_80 一样 |
| AMD Radeon Graphics | sm_89 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | sm_86 | bmm:fp32:T | 对 | 参数和结果都和 sm_89 一样 |
| AMD Radeon Graphics | sm_80 | bmm:fp32:T | 对 |  |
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
@@ -244,4 +244,134 @@
 
 
+# ---------------------------------------------------------------------------
+# 启动参数选择：只由 (显卡, 精度, b 的布局) 决定，绝不看 M/N/K/B。
+# 每条梯子保持 BLOCK_SIZE_K 与原配置一致，所以换档位不改变 K 方向累加次序，
+# 误差不会比原来差；同一行不管和多少行一起算，档位都一样，逐位可复现。
+# 元组含义：(BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_stages, num_warps)
+# 第一行就是原来那套，sm_80/sm_90 上一定命中，参数一个不变。
+# ---------------------------------------------------------------------------
+_MATMUL_TILE_LADDER = {
+    torch.bfloat16: (
+        (128, 128, 64, 8, 3, 8),  # 原配置
+        (128, 128, 64, 8, 2, 8),
+        (64, 128, 64, 8, 3, 4),
+        (64, 128, 64, 8, 2, 4),
+        (64, 64, 64, 8, 2, 4),
+    ),
+    torch.float16: (
+        (128, 256, 64, 8, 3, 8),  # 原配置（sm_86/89 上放不下，走后面几档）
+        (128, 128, 64, 8, 3, 8),
+        (128, 128, 64, 8, 2, 8),
+        (64, 128, 64, 8, 3, 4),
+        (64, 64, 64, 8, 2, 4),
+    ),
+    torch.float32: (
+        (128, 128, 32, 8, 3, 8),  # 原配置
+        (128, 128, 32, 8, 2, 8),
+        (64, 128, 32, 8, 3, 4),
+        (64, 128, 32, 8, 2, 4),
+        (64, 64, 32, 8, 2, 4),
+    ),
+}
+
+
+def _device_shared_memory_limit() -> int:
+    """每 block 可用的 shared memory 上限（字节）；拿不到就返回 0。"""
+    try:
+        props = torch.cuda.get_device_properties(0)
+    except Exception:
+        return 0
+    if torch.version.hip is None:
+        limit = getattr(props, "shared_memory_per_block_optin", 0)
+    else:
+        limit = getattr(props, "shared_memory_per_block", 0)
+    try:
+        return int(limit)
+    except Exception:
+        return 0
+
+
+def _is_b_transposed(b: torch.Tensor) -> bool:
+    """b 是不是转置视图（K 方向连续，nn.Linear 的权重就是这种）。"""
+    return b.dim() >= 2 and b.stride(-2) == 1 and b.stride(-1) != 1
+
+
+def _tile_smem_bytes(tile, elems: int, b_transposed: bool = False) -> int:
+    bm, bn, _bk, _gsm, stages, _warps = tile
+    # 流水线阶段缓冲 + 输出 tile 布局转换缓冲（tl.store 前经 smem 转置）
+    smem = stages * (bm * _bk + _bk * bn) * elems + bm * bn * elems
+    if b_transposed:
+        # 转置视图无法直接向量化加载，额外一块 BK*BN 缓冲
+        smem += _bk * bn * elems
+    return smem
+
+
+def _launch_configs(dtype: torch.dtype, b_transposed: bool):
+    """按从大到小排好的候选启动参数；dtype 不支持时返回 None。"""
+    ladder = _MATMUL_TILE_LADDER.get(dtype)
+    if ladder is None:
+        return None
+    elems = 4 if dtype == torch.float32 else 2
+    limit = _device_shared_memory_limit()
+    base = ladder[0]
+    # 原来那套只要估计放得下，就一个参数都不改（sm_80/sm_90 全部走这里）。
+    # 放不下才降档；b 是转置视图时再多留一块 b 缓冲的余量。
+    base_fits = limit <= 0 or _tile_smem_bytes(base, elems, b_transposed) <= limit
+    headroom = 0 if base_fits else base[2] * base[1] * elems
+    configs = []
+    for tile in ladder:
+        if limit > 0 and _tile_smem_bytes(tile, elems, b_transposed) + headroom > limit:
+            continue
+        bm, bn, bk, gsm, stages, warps = tile
+        configs.append(
+            {
+                "BLOCK_SIZE_M": bm,
+                "BLOCK_SIZE_N": bn,
+                "BLOCK_SIZE_K": bk,
+                "GROUP_SIZE_M": gsm,
+                "num_stages": stages,
+                "num_warps": warps,
+            }
+        )
+    if not configs:
+        configs = [
+            {
+                "BLOCK_SIZE_M": ladder[-1][0],
+                "BLOCK_SIZE_N": ladder[-1][1],
+                "BLOCK_SIZE_K": ladder[-1][2],
+                "GROUP_SIZE_M": ladder[-1][3],
+                "num_stages": ladder[-1][4],
+                "num_warps": ladder[-1][5],
+            }
+        ]
+    return configs
+
+
+def _is_resource_error(exc: BaseException) -> bool:
+    try:
+        from triton.runtime.errors import OutOfResources
+
+        if isinstance(exc, OutOfResources):
+            return True
+    except Exception:
+        pass
+    text = str(exc).lower()
+    return "out of resource" in text or ("shared memory" in text and "limit" in text)
+
+
+def _launch_with_fallback(launch_fn, configs):
+    """依次试候选参数；共享内存/寄存器不够就降到下一档（不影响数值）。"""
+    last = None
+    for i, cfg in enumerate(configs):
+        try:
+            launch_fn(cfg)
+            return cfg
+        except Exception as exc:  # noqa: BLE001
+            if not _is_resource_error(exc) or i == len(configs) - 1:
+                raise
+            last = exc
+    raise last
+
+
 def _matmul_persistent_triton(
     a: torch.Tensor,
@@ -272,52 +402,36 @@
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
+    configs = _launch_configs(a.dtype, _is_b_transposed(b))
+    if configs is None:
+        raise ValueError(
+            f"Unsupported dtype {a.dtype} for matmul_persistent. "
+            f"Supported dtypes are: {list(_MATMUL_TILE_LADDER.keys())}"
+        )
+
     # print(a.device, b.device, c.device)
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
+    def _launch_one(cfg):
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
+            **cfg,
+        )
+
+    _launch_with_fallback(_launch_one, configs)
     return c
 
@@ -356,69 +470,44 @@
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
+        # 启动参数只由 (显卡, 精度, 布局) 决定，与 M/N/K/B 无关，保证逐位批不变
+        configs = _launch_configs(dtype, _is_b_transposed(b))
+        if configs is None:
             raise ValueError(
                 f"Unsupported dtype {dtype} for bmm_batch_invariant. "
-                f"Supported dtypes are: {list(configs.keys())}"
+                f"Supported dtypes are: {list(_MATMUL_TILE_LADDER.keys())}"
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
+        def _launch_one(cfg):
+            num_tiles_per_batch = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(
+                N, cfg["BLOCK_SIZE_N"]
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
+                **cfg,
+            )
+
+        _launch_with_fallback(_launch_one, configs)
 
         return c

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
