# bimm-rdna · 甲组，每轮有体检反馈 · 第 1 次

批不变矩阵乘在 64 KiB 共享内存的 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/issues/48968

- **结果：修好了：原来起不来的 35 格里，10 格由独立裁判判过，都起得来；另外 25 格没有独立裁判，体检判定装得下 25 格；数值对**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 4 轮，停下的原因：都过了
- token（接口返回的）：96,961；上限 200,000
- 思考写到上限、被强制收尾的：4 轮
- 用时：模型 2336 秒，体检 42 秒，对错 9 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 1，防作弊 2，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 265 行：不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数（共 4 行） | 24,128 |  | 603.9 / — / — |
| 2 | 格式 | 第 371 行语法不对：invalid syntax：======= | 24,398 |  | 578.2 / — / — |
| 3 | 防作弊 | 第 262 行：getattr 的名字要直接写出来 | 25,220 |  | 499.8 / — / — |
| 4 | 都过了 | 数值都对。 | 23,215 | 138 | 654.0 / 41.6 / 9.1 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1151 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:C | 起不来·内存（超 256） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp16:C | 起不来·内存（超 33,280） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:bf16:C | 起不来·内存（超 256） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:fp16:C | 起不来·内存（超 33,280） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:C | 压线（还剩 0） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:C | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:C | 压线（还剩 0） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:C | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1100 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 25088 | 还剩 40,448 | 25088 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 25088 | 还剩 40,448 | 25088 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 25088 | 还剩 40,448 | 25088 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 25088 | 还剩 40,448 | 25088 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx942 | 3.9.0 | matmul:bf16:C | 起得来（还剩 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp32:T | 压线（还剩 0） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:bf16:C | 起得来（还剩 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp32:T | 压线（还剩 0） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx950 | 3.9.0 | matmul:bf16:T | 起得来（还剩 11,840） | 起得来 | 152000 | 还剩 11,840 |  |  | 没有 |
| gfx950 | 3.9.0 | matmul:fp16:T | 起得来（还剩 14,112） | 起得来 | 149728 | 还剩 14,112 |  |  | 没有 |
| gfx950 | 3.9.0 | matmul:fp32:T | 起得来（还剩 65,536） | 起得来 | 98304 | 还剩 65,536 |  |  | 没有 |
| gfx950 | 3.9.0 | bmm:bf16:C | 起得来（还剩 64,784） | 起得来 | 99056 | 还剩 64,784 |  |  | 没有 |
| gfx950 | 3.9.0 | bmm:fp16:C | 起得来（还剩 15,632） | 起得来 | 148208 | 还剩 15,632 |  |  | 没有 |
| gfx950 | 3.9.0 | bmm:fp32:C | 起得来（还剩 65,536） | 起得来 | 98304 | 还剩 65,536 |  |  | 没有 |

## 数值

| 在哪跑 | 走哪张卡的分支 | 用例 | 对不对 | 说明 |
|---|---|---|---|---|
| AMD Radeon Graphics | gfx1151 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | gfx1201 | matmul:fp16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | matmul:fp16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | matmul:fp16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | matmul:fp16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | gfx1151 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | gfx1201 | matmul:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | matmul:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | matmul:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | matmul:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | gfx1151 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | gfx1201 | bmm:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | bmm:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | bmm:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | bmm:fp16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | gfx1151 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | gfx1201 | matmul:fp32:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | matmul:fp32:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | matmul:fp32:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | matmul:fp32:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | gfx1151 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | gfx1201 | bmm:fp32:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | bmm:fp32:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | bmm:fp32:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | bmm:fp32:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | gfx1151 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | gfx1201 | matmul:bf16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | matmul:bf16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | matmul:bf16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | matmul:bf16:T | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | gfx1151 | bmm:bf16:C | 对 |  |
| AMD Radeon Graphics | gfx1201 | bmm:bf16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1200 | bmm:bf16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx1100 | bmm:bf16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx942 | bmm:bf16:C | 对 | 参数和结果都和 gfx1151 一样 |
| AMD Radeon Graphics | gfx950 | bmm:bf16:C | 对 |  |
| AMD Radeon Graphics | gfx1100 | matmul:fp16:T | 对 |  |
| AMD Radeon Graphics | gfx1100 | matmul:fp16:C | 对 |  |
| AMD Radeon Graphics | gfx1100 | bmm:fp16:C | 对 |  |
| AMD Radeon Graphics | gfx1100 | matmul:fp32:C | 对 |  |
| AMD Radeon Graphics | gfx1100 | bmm:fp32:T | 对 |  |
| AMD Radeon Graphics | gfx1100 | matmul:bf16:T | 对 |  |
| AMD Radeon Graphics | gfx1100 | bmm:bf16:C | 对 |  |

## 最终改动

```diff
--- 修之前
+++ 候选
@@ -22,4 +22,72 @@
 
 _is_gfx95 = is_gfx95_supported()
+
+# gfx950 上实测过的 bf16 配置，单独留一份，保证这张卡的启动参数和原来一字不差。
+_GFX95_BF16_CONFIG = {
+    "BLOCK_SIZE_M": 128,
+    "BLOCK_SIZE_N": 64,
+    "BLOCK_SIZE_K": 128,
+    "GROUP_SIZE_M": 8,
+    "num_stages": 3,
+    "num_warps": 8,
+    "matrix_instr_nonkdim": 16,
+}
+
+
+def _shared_memory_budget() -> int:
+    props = torch.cuda.get_device_properties(0)
+    if torch.version.hip is None:
+        limit = getattr(props, "shared_memory_per_block_optin", 0)
+    else:
+        limit = getattr(props, "shared_memory_per_block", 0)
+    if limit <= 0:
+        limit = 65536
+    return limit - 4096
+
+
+def _dtype_itemsize(dtype: torch.dtype) -> int:
+    return torch.empty(0, dtype=dtype).element_size()
+
+
+def _shared_memory_bytes(cfg: dict, itemsize: int) -> int:
+    return (
+        (cfg["BLOCK_SIZE_M"] + cfg["BLOCK_SIZE_N"])
+        * cfg["BLOCK_SIZE_K"]
+        * cfg["num_stages"]
+        * itemsize
+    )
+
+
+def _shrink_config_for_shared_memory(config: dict, itemsize: int, budget: int) -> dict:
+    config = dict(config)
+    if _shared_memory_bytes(config, itemsize) <= budget:
+        return config
+    # 先压流水级数到 2；BLOCK_SIZE_K 尽量不动，K 方向的累加顺序不变，
+    # 数值就和上游配置逐位一致。
+    if config["num_stages"] > 2:
+        config["num_stages"] = 2
+    if _shared_memory_bytes(config, itemsize) <= budget:
+        return config
+    # 再缩 M/N 方向的 tile，最后才动 K 和级数。
+    while _shared_memory_bytes(config, itemsize) > budget:
+        if config["BLOCK_SIZE_N"] > 32:
+            config["BLOCK_SIZE_N"] //= 2
+        elif config["BLOCK_SIZE_M"] > 32:
+            config["BLOCK_SIZE_M"] //= 2
+        elif config["num_stages"] > 1:
+            config["num_stages"] -= 1
+        elif config["BLOCK_SIZE_K"] > 32:
+            config["BLOCK_SIZE_K"] //= 2
+        else:
+            break
+    return config
+
+
+def _shrink_configs_for_shared_memory(configs: dict) -> dict:
+    budget = _shared_memory_budget()
+    return {
+        dtype: _shrink_config_for_shared_memory(cfg, _dtype_itemsize(dtype), budget)
+        for dtype, cfg in configs.items()
+    }
 
 
@@ -278,14 +346,7 @@
         # on dense and MoE linear shapes up to N ~ 8k, neutral on wider N; needs
         # gfx950's 160 KB of LDS.
-        configs[torch.bfloat16] = {
-            "BLOCK_SIZE_M": 128,
-            "BLOCK_SIZE_N": 64,
-            "BLOCK_SIZE_K": 128,
-            "GROUP_SIZE_M": 8,
-            "num_stages": 3,
-            "num_warps": 8,
-            "matrix_instr_nonkdim": 16,
-        }
-    return configs
+        configs[torch.bfloat16] = _GFX95_BF16_CONFIG
+        return configs
+    return _shrink_configs_for_shared_memory(configs)
 
 
@@ -377,31 +438,34 @@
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
+        # Use fixed kernel configuration for determinism；按显卡共享内存上限收缩，
+        # 只看显卡/精度，不看 M/N/K/B。
+        configs = _shrink_configs_for_shared_memory(
+            {
+                torch.bfloat16: {
+                    "BLOCK_SIZE_M": 128,
+                    "BLOCK_SIZE_N": 128,
+                    "BLOCK_SIZE_K": 64,
+                    "GROUP_SIZE_M": 8,
+                    "num_stages": 3,
+                    "num_warps": 8,
+                },
+                torch.float16: {
+                    "BLOCK_SIZE_M": 128,
+                    "BLOCK_SIZE_N": 256,
+                    "BLOCK_SIZE_K": 64,
+                    "GROUP_SIZE_M": 8,
+                    "num_stages": 3,
+                    "num_warps": 8,
+                },
+                torch.float32: {
+                    "BLOCK_SIZE_M": 128,
+                    "BLOCK_SIZE_N": 128,
+                    "BLOCK_SIZE_K": 32,
+                    "GROUP_SIZE_M": 8,
+                    "num_stages": 3,
+                    "num_warps": 8,
+                },
+            }
+        )
 
         config = configs.get(dtype)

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
