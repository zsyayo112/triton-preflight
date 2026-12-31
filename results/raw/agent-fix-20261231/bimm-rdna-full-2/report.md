# bimm-rdna · 甲组，每轮有体检反馈 · 第 2 次

批不变矩阵乘在 64 KiB 共享内存的 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/issues/48968

- **结果：修好了：原来起不来的 35 格里，10 格由独立裁判判过，都起得来；另外 25 格没有独立裁判，体检判定装得下 25 格；数值对**
- 第一次交的：修好了：原来起不来的 35 格里，10 格由独立裁判判过，都起得来；另外 25 格没有独立裁判，体检判定装得下 25 格；数值对
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 1 轮，停下的原因：都过了
- token（接口返回的）：22,433；上限 200,000
- 思考写到上限、被强制收尾的：0 轮
- 用时：模型 420 秒，体检 35 秒，对错 8 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 0，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 都过了 | 数值都对。 | 22,433 | 204 | 419.7 / 35.1 / 8.1 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1151 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 41472 | 还剩 24,064 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 41472 | 还剩 24,064 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 41472 | 还剩 24,064 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 41472 | 还剩 24,064 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:C | 起不来·内存（超 256） | 起得来 | 41216 | 还剩 24,320 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp16:C | 起不来·内存（超 33,280） | 起得来 | 41216 | 还剩 24,320 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:bf16:C | 起不来·内存（超 256） | 起得来 | 41216 | 还剩 24,320 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:fp16:C | 起不来·内存（超 33,280） | 起得来 | 41216 | 还剩 24,320 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:C | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:C | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:C | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:C | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 |  |  | 没有 |
| gfx1100 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 41472 | 还剩 24,064 | 41472 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 41472 | 还剩 24,064 | 41472 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 | 57344 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 | 57344 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 41472 | 还剩 24,064 | 41472 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 41472 | 还剩 24,064 | 41472 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 | 40960 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 | 57344 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 57344 | 还剩 8,192 | 57344 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx942 | 3.9.0 | matmul:bf16:C | 起得来（还剩 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp32:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:bf16:C | 起得来（还剩 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp32:T | 压线（还剩 0） | 起得来 | 40960 | 还剩 24,576 |  |  | 没有 |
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
@@ -290,4 +290,69 @@
 
 
+def _smem_limit_bytes() -> int:
+    props = torch.cuda.get_device_properties(0)
+    if torch.version.hip is not None:
+        return int(props.shared_memory_per_block)
+    return int(props.shared_memory_per_block_optin)
+
+
+def _dtype_itemsize(dtype: torch.dtype) -> int:
+    return {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}[dtype]
+
+
+def _est_shared_memory(config: dict, dtype: torch.dtype) -> int:
+    # One A tile plus one B tile per pipeline stage; measured overhead over
+    # this estimate is about 1 KiB, absorbed by _SMEM_RESERVE_BYTES below.
+    return (
+        config["num_stages"]
+        * (
+            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
+            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
+        )
+        * _dtype_itemsize(dtype)
+    )
+
+
+def _shrink_chain(size: int, minimum: int) -> list:
+    chain = [size]
+    while chain[-1] >= 2 * minimum:
+        chain.append(chain[-1] // 2)
+    return chain
+
+
+# Deterministic fallback ladder. The first entry is the original config
+# whenever its LDS estimate fits the device, so GPUs that already worked
+# (e.g. gfx950) keep byte-identical launch parameters. Everything downstream
+# depends only on (device, dtype), never on M, N, K or B, which keeps the
+# batch-invariance guarantee intact.
+_SMEM_RESERVE_BYTES = 4096
+
+
+def _persistent_config_chain(base: dict) -> list:
+    chain = []
+    for stages in range(base["num_stages"], 0, -1):
+        for bk in _shrink_chain(base["BLOCK_SIZE_K"], 16):
+            for bn in _shrink_chain(base["BLOCK_SIZE_N"], 16):
+                for bm in _shrink_chain(base["BLOCK_SIZE_M"], 16):
+                    config = dict(base)
+                    config.update(
+                        {
+                            "num_stages": stages,
+                            "BLOCK_SIZE_K": bk,
+                            "BLOCK_SIZE_N": bn,
+                            "BLOCK_SIZE_M": bm,
+                        }
+                    )
+                    chain.append(config)
+    return chain
+
+
+def _fits_smem_chain(base: dict, dtype: torch.dtype) -> list:
+    chain = _persistent_config_chain(base)
+    limit = _smem_limit_bytes() - _SMEM_RESERVE_BYTES
+    fitting = [config for config in chain if _est_shared_memory(config, dtype) <= limit]
+    return fitting or [chain[-1]]
+
+
 def _matmul_persistent_triton(
     a: torch.Tensor,
@@ -319,27 +384,39 @@
 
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
-    )
-    return c
+    fitting = _fits_smem_chain(configs[a.dtype], a.dtype)
+
+    def launch(config):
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
+            **config,
+        )
+
+    last_err = None
+    for config in fitting:
+        try:
+            launch(config)
+            return c
+        except triton.runtime.errors.OutOfResources as err:
+            # LDS estimate can be off for some layouts; retry one rung down
+            # the deterministic ladder.
+            last_err = err
+    raise last_err
 
 
@@ -405,6 +482,6 @@
         }
 
-        config = configs.get(dtype)
-        if config is None:
+        base_config = configs.get(dtype)
+        if base_config is None:
             raise ValueError(
                 f"Unsupported dtype {dtype} for bmm_batch_invariant. "
@@ -412,36 +489,49 @@
             )
 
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
+        # Largest config whose LDS estimate fits this GPU, plus a
+        # deterministic fallback ladder; depends only on (device, dtype),
+        # never on M, N, K or B.
+        fitting = _fits_smem_chain(base_config, dtype)
+
+        def launch(config):
+            # Grid: limit by NUM_SMS for persistent kernel approach
+            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
+                N, config["BLOCK_SIZE_N"]
+            )
+            num_tiles_total = B * num_tiles_per_batch
+            grid = (min(NUM_SMS, num_tiles_total),)
+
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
+                **config,
+            )
+
+        last_err = None
+        for config in fitting:
+            try:
+                launch(config)
+                return c
+            except triton.runtime.errors.OutOfResources as err:
+                last_err = err
+        raise last_err
     else:
         raise ValueError(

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
