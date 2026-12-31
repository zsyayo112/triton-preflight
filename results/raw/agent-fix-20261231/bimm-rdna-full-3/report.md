# bimm-rdna · 甲组，每轮有体检反馈 · 第 3 次

批不变矩阵乘在 64 KiB 共享内存的 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/issues/48968

- **结果：没修好：没有一份候选过了可见检查，没交出来**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 6 轮，停下的原因：6 轮用完了
- token（接口返回的）：115,875；上限 200,000
- 思考写到上限、被强制收尾的：3 轮
- 用时：模型 2104 秒，体检 130 秒，对错 0 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 2，体检 4，对错 0，测速 0
- 显卡：体检没用显卡；对错没查；真卡测速跳过，没交出候选

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 290 行：不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数（共 4 行） | 24,750 |  | 468.9 / — / — |
| 2 | 防作弊 | 第 280 行：getattr 的名字要直接写出来（共 3 行） | 18,587 |  | 324.3 / — / — |
| 3 | 体检 | 体检没过。54 格里有 1 处问题：（共 3 行） | 23,317 | 131 | 512.6 / 54.4 / — |
| 4 | 体检 | 体检没过。54 格里有 2 处问题：（共 4 行） | 19,087 | 4 | 322.4 / 18.6 / — |
| 5 | 体检 | 体检没过。54 格里有 2 处问题：（共 4 行） | 22,751 | 20 | 441.2 / 38.1 / — |
| 6 | 体检 | 体检没过。54 格里有 2 处问题：（共 4 行） | 7,383 | 2 | 34.2 / 19.0 / — |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

没有交出候选。

## 数值

没查。

## 最终改动

```diff
没有
```

## 上游是怎么修的（跑完才打开，模型没看过）

PR [#59448](https://github.com/sgl-project/sglang/pull/59448)（写这份文件时还没合）：启动时遇到共享内存不够，就把 num_stages 降一档再试，把试出来的档数按「哪个内核、哪张卡、精度、b 是否连续存放」记住。带批的那个原来自己抄了一份配置表，改成共用一份。块大小没动，因为它会改变累加顺序。

```diff
--- 修之前
+++ 候选
@@ -2,10 +2,14 @@
 # 出处：SGLang v1.0.1（提交 48602b700b00）
 #   python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py
+# 修法：PR #59448（写这份文件时还没合），把它对这两个函数的改动原样套上来；另外：
 # 改了什么：只抽出两个批不变矩阵乘内核和它们的启动代码，逐字照抄；
 #   gfx95 上 K 大于 256 的 bf16 在上游走另一个分段核，没搬；
 #   matmul_persistent 去掉了 DeepGEMM 等只在别的条件下才走的分支；去掉内核上只管打日志的 launch_metadata。
+from typing import Any, Callable, Dict, Tuple
+
 import torch
 import triton
 import triton.language as tl
+from triton.runtime.errors import OutOfResources
 
 
@@ -247,5 +251,5 @@
 
 
-def _matmul_persistent_configs() -> dict:
+def _base_persistent_configs() -> dict:
     configs = {
         torch.bfloat16: {
@@ -274,4 +278,42 @@
         },
     }
+    return configs
+
+
+# Pipeline depth that fits in shared memory, per (kernel, device, dtype, B row-major).
+_resolved_num_stages: Dict[Tuple[Any, ...], int] = {}
+
+
+def _launch_fitting_shared_memory(
+    launch: Callable[[dict], Any],
+    config: dict,
+    key: Tuple[Any, ...],
+):
+    """Run ``launch(config)``, lowering num_stages until the kernel compiles.
+
+    The 3-stage defaults need more than the 64 KB of shared memory on RDNA and
+    gfx928, and the kernel then fails to launch at all. The depth that fits is
+    found by compiling, not computed: Triton's accounting is not a function of
+    the tile sizes, and it varies with B's layout as well as the dtype.
+
+    Lowering the depth does not break batch invariance. num_stages pipelines the
+    K loop without reordering the accumulation, and the output was bitwise equal
+    at every depth that compiles, measured on gfx1200, gfx1151 and sm_89.
+    """
+    num_stages = _resolved_num_stages.get(key, config["num_stages"])
+    while True:
+        try:
+            result = launch({**config, "num_stages": num_stages})
+        except OutOfResources:
+            if num_stages <= 1:
+                raise
+            num_stages -= 1
+            continue
+        _resolved_num_stages[key] = num_stages
+        return result
+
+
+def _matmul_persistent_configs() -> dict:
+    configs = _base_persistent_configs()
     if _is_gfx95:
         # Measured on MI350X: faster than the default on average over M = 1-4096
@@ -288,4 +330,9 @@
         }
     return configs
+
+
+def _bmm_persistent_configs() -> dict:
+    # The gfx95 override above was measured on the 2D matmul shapes only.
+    return _base_persistent_configs()
 
 
@@ -319,25 +366,28 @@
 
     configs = _matmul_persistent_configs()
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
+    _launch_fitting_shared_memory(
+        lambda config: matmul_kernel_persistent[grid](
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
+            **config,
+        ),
+        configs[a.dtype],
+        ("matmul", a.device, a.dtype, b.stride(-1) == 1),
     )
     return c
@@ -378,30 +428,5 @@
 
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
+        configs = _bmm_persistent_configs()
 
         config = configs.get(dtype)
@@ -419,26 +444,30 @@
         grid = (min(NUM_SMS, num_tiles_total),)
 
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
+        _launch_fitting_shared_memory(
+            lambda launch_config: bmm_kernel_persistent[grid](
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
+                **launch_config,
+            ),
+            config,
+            ("bmm", a.device, dtype, b.stride(-1) == 1),
         )
 

```
