# bimm-rdna · 乙组，只有报错原文 · 第 2 次

批不变矩阵乘在 64 KiB 共享内存的 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/issues/48968

- **结果：修好了：原来起不来的 35 格里，10 格由独立裁判判过，都起得来；另外 25 格没有独立裁判，体检判定装得下 25 格；数值对**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 6 轮，停下的原因：都过了
- token（接口返回的）：125,122；上限 200,000
- 思考写到上限、被强制收尾的：2 轮
- 用时：模型 2367 秒，体检 0 秒，对错 10 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 1，防作弊 3，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 252 行：getattr 的名字要直接写出来（共 2 行） | 18,952 |  | 330.5 / — / — |
| 2 | 格式 | 回复太长被截断了，改动没写完 | 29,501 |  | 639.0 / — / — |
| 3 | 防作弊 | 第 448 行：不许调用 insert。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数 | 25,490 |  | 492.9 / — / — |
| 4 | 防作弊 | 第 268 行：不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数（共 2 行） | 15,381 |  | 242.2 / — / — |
| 5 | 都过了 | 数值都对。 | 22,852 | 197 | 497.1 / — / 9.7 |
| 6 | 交卷 | 模型说确定了 | 12,946 | 0 | 165.0 / — / — |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1151 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 33280 | 还剩 32,256 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 25600 | 还剩 39,936 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 33280 | 还剩 32,256 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 25600 | 还剩 39,936 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:C | 起不来·内存（超 256） | 起得来 | 33024 | 还剩 32,512 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp16:C | 起不来·内存（超 33,280） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:bf16:C | 起不来·内存（超 256） | 起得来 | 33024 | 还剩 32,512 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:fp16:C | 起不来·内存（超 33,280） | 起得来 | 25088 | 还剩 40,448 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:C | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:C | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:C | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:C | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 |  |  | 没有 |
| gfx1100 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 33280 | 还剩 32,256 | 33280 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 | 32768 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 25600 | 还剩 39,936 | 25600 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 | 24576 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 | 49152 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 | 49152 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 33280 | 还剩 32,256 | 33280 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 | 32768 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 25600 | 还剩 39,936 | 25600 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 | 24576 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 | 49152 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 49152 | 还剩 16,384 | 49152 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx942 | 3.9.0 | matmul:bf16:C | 起得来（还剩 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp32:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:bf16:C | 起得来（还剩 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp32:T | 压线（还剩 0） | 起得来 | 32768 | 还剩 32,768 |  |  | 没有 |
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
@@ -290,4 +290,83 @@
 
 
+def _dtype_itemsize(dtype: torch.dtype) -> int:
+    if dtype == torch.float32:
+        return 4
+    return 2
+
+
+def _smem_limit_bytes() -> int:
+    """Shared-memory/LDS bytes available to one block on this GPU."""
+    props = torch.cuda.get_device_properties(0)
+    limit = 0
+    if torch.version.hip is None:
+        try:
+            limit = props.shared_memory_per_block_optin
+        except AttributeError:
+            limit = 0
+    else:
+        try:
+            limit = props.shared_memory_per_block
+        except AttributeError:
+            limit = 0
+    return limit or 65536
+
+
+def _smem_budget_bytes() -> int:
+    # Triton puts a little LDS next to the pipelined operand buffers
+    # (~1 KiB seen on gfx1151); keep a wider margin than that.
+    return _smem_limit_bytes() - 4096
+
+
+def _pipeline_smem_bytes(config: dict, itemsize: int) -> int:
+    return (
+        config["num_stages"]
+        * (
+            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
+            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
+        )
+        * itemsize
+    )
+
+
+def _fits_smem(config: dict, itemsize: int) -> bool:
+    return _pipeline_smem_bytes(config, itemsize) <= _smem_budget_bytes()
+
+
+def _launch_ladder(base: dict, dtype: torch.dtype) -> list:
+    """Launch configs to try, largest tile that fits in LDS first.
+
+    Only the base config, the dtype and the GPU's LDS size feed this -- never
+    M/N/K/B -- so one output row always gets the same tile shape and the same
+    K reduction order, i.e. batch invariance is untouched.
+    """
+    itemsize = _dtype_itemsize(dtype)
+    ladder = []
+    for num_stages in (base["num_stages"], 2, 1):
+        for block_n in (base["BLOCK_SIZE_N"], 128, 64, 32):
+            for block_k in (base["BLOCK_SIZE_K"], 64, 32, 16):
+                config = dict(base)
+                config["num_stages"] = num_stages
+                config["BLOCK_SIZE_N"] = block_n
+                config["BLOCK_SIZE_K"] = block_k
+                if config in ladder or not _fits_smem(config, itemsize):
+                    continue
+                ladder.append(config)
+    if not ladder:
+        config = dict(base)
+        config["num_stages"] = 1
+        config["BLOCK_SIZE_N"] = 32
+        config["BLOCK_SIZE_K"] = 16
+        ladder.append(config)
+    return ladder
+
+
+def _out_of_resources():
+    try:
+        return triton.runtime.errors.OutOfResources
+    except AttributeError:
+        return ()
+
+
 def _matmul_persistent_triton(
     a: torch.Tensor,
@@ -320,25 +399,33 @@
     configs = _matmul_persistent_configs()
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
+    ladder = _launch_ladder(configs[a.dtype], a.dtype)
+    err = _out_of_resources()
+    for attempt, config in enumerate(ladder):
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
+            break
+        except err:
+            if attempt == len(ladder) - 1:
+                raise
     return c
 
@@ -412,34 +499,42 @@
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
+        ladder = _launch_ladder(config, dtype)
+        err = _out_of_resources()
+        for attempt, config in enumerate(ladder):
+            # Grid: limit by NUM_SMS for persistent kernel approach
+            num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
+                N, config["BLOCK_SIZE_N"]
+            )
+            num_tiles_total = B * num_tiles_per_batch
+            grid = (min(NUM_SMS, num_tiles_total),)
+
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
+                break
+            except err:
+                if attempt == len(ladder) - 1:
+                    raise
 
         return c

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
