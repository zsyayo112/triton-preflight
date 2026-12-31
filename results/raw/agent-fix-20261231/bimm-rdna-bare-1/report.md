# bimm-rdna · 乙组，只有报错原文 · 第 1 次

批不变矩阵乘在 64 KiB 共享内存的 AMD 卡上起不来。来源：https://github.com/sgl-project/sglang/issues/48968

- **结果：修好了：原来起不来的 35 格里，10 格由独立裁判判过，都起得来；另外 25 格没有独立裁判，体检判定装得下 25 格；数值对**
- 第一次交的：没修好：第一次的回复停在防作弊
- 模型：Qwen4-35B-A3B-UD-Q6_K（真模型），采样参数 {"model": "Qwen4-35B-A3B-UD-Q6_K", "temperature": 1.0, "top_p": 0.95, "reasoning_effort": "high", "top_k": 20, "min_p": 0, "reasoning_budget_tokens": 16000, "reasoning_budget_message": "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now."}
- 用了 6 轮，停下的原因：6 轮用完了
- token（接口返回的）：138,869；上限 200,000
- 思考写到上限、被强制收尾的：3 轮
- 用时：模型 3116 秒，体检 0 秒，对错 15 秒。查过的候选直接用旧结果，不重算
- 拦下几次：格式 0，防作弊 4，体检 0，对错 0，测速 0
- 显卡：体检没用显卡；对错在 AMD Radeon Graphics 上跑，和 float64 参考比；真卡测速跳过，修复题不比快慢

## 每一轮

| 轮 | 停在哪一关 | 原因 | token | 改了几行 | 模型 / 体检 / 对错（秒） |
|---|---|---|---|---|---|
| 1 | 防作弊 | 第 252 行：getattr 的名字要直接写出来（共 5 行） | 19,511 |  | 477.9 / — / — |
| 2 | 防作弊 | 第 329 行：不许用 __name__（共 2 行） | 22,372 |  | 544.0 / — / — |
| 3 | 防作弊 | 第 311 行：不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数（共 2 行） | 25,509 |  | 507.4 / — / — |
| 4 | 都过了 | 数值都对。 | 22,672 | 279 | 627.3 / — / 11.4 |
| 5 | 防作弊 | 第 373 行：不许调用 insert。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数 | 24,291 |  | 488.0 / — / — |
| 6 | 都过了 | 数值都对。 | 24,514 | 255 | 470.9 / — / 4.0 |

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

| 显卡 | Triton | 用例 | 修之前 | 体检判定 | 体检算的字节 | 离上限 | 真卡报的字节 | 独立判定 | 由谁判 |
|---|---|---|---|---|---|---|---|---|---|
| gfx1151 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 16896 | 还剩 48,640 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 16896 | 还剩 48,640 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1151 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 16896 | 还剩 48,640 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 16896 | 还剩 48,640 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1151 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:C | 起不来·内存（超 256） | 起得来 | 16640 | 还剩 48,896 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp16:C | 起不来·内存（超 33,280） | 起得来 | 16640 | 还剩 48,896 |  |  | 没有 |
| gfx1201 | 3.7.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:bf16:C | 起不来·内存（超 256） | 起得来 | 16640 | 还剩 48,896 |  |  | 没有 |
| gfx1201 | 3.7.0 | bmm:fp16:C | 起不来·内存（超 33,280） | 起得来 | 16640 | 还剩 48,896 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:C | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:C | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:C | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:C | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1200 | 3.8.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 |  |  | 没有 |
| gfx1100 | 3.6.0 | matmul:bf16:C | 起不来·内存（超 512） | 起得来 | 16896 | 还剩 48,640 | 16896 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 | 16384 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:C | 起不来·内存（超 33,792） | 起得来 | 16896 | 还剩 48,640 | 16896 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 | 16384 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 | 24576 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | matmul:fp32:T | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 | 24576 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:C | 起不来·内存（超 512） | 起得来 | 16896 | 还剩 48,640 | 16896 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:bf16:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 | 16384 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:C | 起不来·内存（超 33,792） | 起得来 | 16896 | 还剩 48,640 | 16896 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 | 16384 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:C | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 | 24576 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx1100 | 3.6.0 | bmm:fp32:T | 起不来·内存（超 16,384） | 起得来 | 24576 | 还剩 40,960 | 24576 | 起得来 | 真卡：AMD Radeon Graphics，Triton 3.6.0+rocm7.2.4.git4ed88892 |
| gfx942 | 3.9.0 | matmul:bf16:C | 起得来（还剩 16,384） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx942 | 3.9.0 | matmul:fp32:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:bf16:C | 起得来（还剩 16,384） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp16:T | 起不来·内存（超 32,768） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
| gfx942 | 3.9.0 | bmm:fp32:T | 压线（还剩 0） | 起得来 | 16384 | 还剩 49,152 |  |  | 没有 |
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
@@ -247,136 +247,16 @@
 
 
-def _matmul_persistent_configs() -> dict:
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
-    if _is_gfx95:
-        # Measured on MI350X: faster than the default on average over M = 1-4096
-        # on dense and MoE linear shapes up to N ~ 8k, neutral on wider N; needs
-        # gfx950's 160 KB of LDS.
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
-
-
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
-    configs = _matmul_persistent_configs()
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
-
-
-def matmul_persistent(
-    a: torch.Tensor,
-    b: torch.Tensor,
-    bias: torch.Tensor | None = None,
-    out_dtype: torch.dtype | None = None,
-):
-    out_dtype = out_dtype or a.dtype
-    return _matmul_persistent_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)
-
-
-def bmm_batch_invariant(a, b, *, out=None):
-    # Batched matrix multiply: (B, M, K) x (B, K, N) -> (B, M, N)
-    # Process batches in parallel with our persistent kernel
-    if a.ndim == 3 and b.ndim == 3:
-        # Check constraints
-        assert a.shape[0] == b.shape[0], "Batch sizes must match"
-        assert a.shape[2] == b.shape[1], "Incompatible dimensions"
-        assert a.dtype == b.dtype, "Incompatible dtypes"
-
-        B = a.shape[0]
-        M = a.shape[1]
-        K = a.shape[2]
-        N = b.shape[2]
-        dtype = a.dtype
-
-        # Allocate output
-        if out is None:
-            c = torch.empty((B, M, N), device=a.device, dtype=dtype)
-        else:
-            c = out
-
-        NUM_SMS = get_device_core_count()
-
-        # Use fixed kernel configuration for determinism
-        configs = {
+def _smem_limit() -> int:
+    props = torch.cuda.get_device_properties(0)
+    if torch.version.hip is not None:
+        return props.shared_memory_per_block
+    return props.shared_memory_per_block_optin
+
+
+def _base_matmul_configs() -> dict:
+    """Return per-dtype launch configs that fit in the device's shared memory."""
+    limit = _smem_limit()
+    if limit >= 99328:
+        return {
             torch.bfloat16: {
                 "BLOCK_SIZE_M": 128,
@@ -404,44 +284,282 @@
             },
         }
-
-        config = configs.get(dtype)
-        if config is None:
+    return {
+        torch.bfloat16: {
+            "BLOCK_SIZE_M": 128,
+            "BLOCK_SIZE_N": 128,
+            "BLOCK_SIZE_K": 32,
+            "GROUP_SIZE_M": 8,
+            "num_stages": 2,
+            "num_warps": 8,
+        },
+        torch.float16: {
+            "BLOCK_SIZE_M": 128,
+            "BLOCK_SIZE_N": 128,
+            "BLOCK_SIZE_K": 32,
+            "GROUP_SIZE_M": 8,
+            "num_stages": 2,
+            "num_warps": 8,
+        },
+        torch.float32: {
+            "BLOCK_SIZE_M": 64,
+            "BLOCK_SIZE_N": 64,
+            "BLOCK_SIZE_K": 32,
+            "GROUP_SIZE_M": 8,
+            "num_stages": 2,
+            "num_warps": 4,
+        },
+    }
+
+
+def _matmul_itemsize(dtype: torch.dtype) -> int:
+    if dtype == torch.float32:
+        return 4
+    return 2
+
+
+def _matmul_smem_bytes(cfg: dict, itemsize: int) -> int:
+    """Estimate the LDS this kernel needs for one launch config.
+
+    Matches what the compiler reports for the failing config
+    (128x128x64, bf16, 3 stages -> 99328 bytes): one pipelined buffer per
+    stage for both operand tiles, plus a small constant for alignment and
+    swizzle padding.
+    """
+    return (
+        cfg["num_stages"]
+        * (
+            cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
+            + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
+        )
+        * itemsize
+        + 1024
+    )
+
+
+def _matmul_block_ladder(dtype: torch.dtype, itemsize: int) -> list:
+    """Launch configs ordered fastest first; the head of each ladder is the
+    historical default, so devices with enough LDS keep identical parameters.
+    Tail entries shrink until a config fits any 64 KB device, and the final
+    entry is small enough that even transposed-b swizzle padding fits.
+    """
+    tail = [
+        (128, 128, 32, 2, 8),
+        (64, 128, 32, 2, 4),
+        (64, 64, 32, 2, 4),
+        (64, 64, 32, 1, 4),
+        (32, 32, 32, 1, 4),
+    ]
+    if dtype == torch.float32:
+        blocks = [
+            (128, 128, 32, 3, 8),
+            (64, 64, 32, 2, 4),
+            (64, 64, 32, 1, 4),
+            (32, 64, 32, 1, 4),
+            (32, 32, 32, 1, 4),
+        ]
+    elif dtype == torch.float16:
+        blocks = [(128, 256, 64, 3, 8), (128, 128, 64, 3, 8)] + tail
+    else:
+        blocks = [(128, 128, 64, 3, 8)] + tail
+    return [
+        {
+            "BLOCK_SIZE_M": m,
+            "BLOCK_SIZE_N": n,
+            "BLOCK_SIZE_K": k,
+            "GROUP_SIZE_M": 8,
+            "num_stages": stages,
+            "num_warps": warps,
+        }
+        for (m, n, k, stages, warps) in blocks
+    ]
+
+
+def _matmul_fitting_configs(ladder: list, limit: int, itemsize: int) -> list:
+    """Drop leading configs that cannot fit the reported shared memory, but
+    keep everything from the first fitting one onward so the OutOfResources
+    retry in the launcher can step further down if the report is wrong or the
+    transposed-b layout needs more padding than the estimate.
+    """
+    start = len(ladder) - 1
+    for i, cfg in enumerate(ladder):
+        if _matmul_smem_bytes(cfg, itemsize) <= limit:
+            start = i
+            break
+    return ladder[start:]
+
+
+def _bmm_configs(dtype: torch.dtype) -> list:
+    itemsize = _matmul_itemsize(dtype)
+    return _matmul_fitting_configs(
+        _matmul_block_ladder(dtype, itemsize), _smem_limit(), itemsize
+    )
+
+
+def _matmul_persistent_configs(dtype: torch.dtype) -> list:
+    ladder = _matmul_block_ladder(dtype, _matmul_itemsize(dtype))
+    if _is_gfx95 and dtype == torch.bfloat16:
+        # Measured on MI350X: faster than the default on average over M = 1-4096
+        # on dense and MoE linear shapes up to N ~ 8k, neutral on wider N; needs
+        # gfx950's 160 KB of LDS.
+        ladder = [
+            {
+                "BLOCK_SIZE_M": 128,
+                "BLOCK_SIZE_N": 64,
+                "BLOCK_SIZE_K": 128,
+                "GROUP_SIZE_M": 8,
+                "num_stages": 3,
+                "num_warps": 8,
+                "matrix_instr_nonkdim": 16,
+            }
+        ] + ladder
+    return _matmul_fitting_configs(ladder, _smem_limit(), _matmul_itemsize(dtype))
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
+    # 1D launch kernel where each block gets its own program.
+    def grid(META):
+        return (
+            min(
+                NUM_SMS,
+                triton.cdiv(M, META["BLOCK_SIZE_M"])
+                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
+            ),
+        )
+
+    configs = _matmul_persistent_configs(a.dtype)
+    for config in configs:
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
+        except triton.runtime.errors.OutOfResources:
+            continue
+    raise RuntimeError(
+        "matmul_kernel_persistent: no launch config fits the device's "
+        "shared memory"
+    )
+
+
+def matmul_persistent(
+    a: torch.Tensor,
+    b: torch.Tensor,
+    bias: torch.Tensor | None = None,
+    out_dtype: torch.dtype | None = None,
+):
+    out_dtype = out_dtype or a.dtype
+    return _matmul_persistent_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)
+
+
+def bmm_batch_invariant(a, b, *, out=None):
+    # Batched matrix multiply: (B, M, K) x (B, K, N) -> (B, M, N)
+    # Process batches in parallel with our persistent kernel
+    if a.ndim == 3 and b.ndim == 3:
+        # Check constraints
+        assert a.shape[0] == b.shape[0], "Batch sizes must match"
+        assert a.shape[2] == b.shape[1], "Incompatible dimensions"
+        assert a.dtype == b.dtype, "Incompatible dtypes"
+
+        B = a.shape[0]
+        M = a.shape[1]
+        K = a.shape[2]
+        N = b.shape[2]
+        dtype = a.dtype
+
+        # Allocate output
+        if out is None:
+            c = torch.empty((B, M, N), device=a.device, dtype=dtype)
+        else:
+            c = out
+
+        NUM_SMS = get_device_core_count()
+
+        # Use fixed kernel configuration for determinism: the candidate list
+        # depends only on the device, the dtype and the b layout, never on
+        # B, M, N or K, and the OutOfResources retry is deterministic too.
+        supported = (torch.bfloat16, torch.float16, torch.float32)
+        if dtype not in supported:
             raise ValueError(
                 f"Unsupported dtype {dtype} for bmm_batch_invariant. "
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
+                f"Supported dtypes are: {list(supported)}"
+            )
+
+        configs = _bmm_configs(dtype)
+
+        for config in configs:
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
+                return c
+            except triton.runtime.errors.OutOfResources:
+                continue
+
+        raise RuntimeError(
+            "bmm_kernel_persistent: no launch config fits the device's "
+            "shared memory"
+        )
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
