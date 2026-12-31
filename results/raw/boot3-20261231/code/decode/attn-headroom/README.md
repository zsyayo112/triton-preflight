# 注意力算子提速摸底

回答一个问题：在这张卡上，SGLang 自带的两个 Triton 注意力算子（预填充 extend、解码 decode）还能不能明显提速。

## 怎么跑

要求：Python 3.10 以上，装好 torch，torch 能看到显卡。NVIDIA（sm_80 以上）和 AMD（ROCm）都行，脚本自己认。缺 triton 或 numpy 时会按 torch 要求的版本用 pip 装到包内的 `deps/`，不动系统环境；其余全程不联网，不需要从外面连进来。

按小时计费的机器，上去就这一条，跑到底：

```bash
tar xzf attn-headroom.tar.gz && cd attn-headroom && (nohup bash run.sh --hour >/dev/null 2>&1 &) ; sleep 3; tail -F run.log
```

`tail` 可以随时按 Ctrl+C 关掉，断线也不影响后台。三个档位：

- `bash run.sh`：全扫。
- `bash run.sh --hour`：限时档，参数网格缩小，总时长不超过 50 分钟。`LIMIT_MIN=40` 可以改上限。
- `bash run.sh --smoke`：冒烟，只看能不能跑通，速度数字作废。

**断了怎么续**：再跑同一条 `bash run.sh --hour`。每测完一项就落盘，已经测过的不会重测；某一项把进程弄崩了会自动跳过它接着做。换了机器，把 `results/` 拷进新解开的目录再跑同一条命令，也能接上。

**结果**在 `results/<显卡名>/`：先看 `result.md`，全部细数和原始记录在 `result.json`。这两个文件每一段（约 1 分钟）更新一次，机器说收就收的话，隔几分钟往外拷一次就行。

AMD 的卡：温度和频率用 `amd-smi`，没有就用 `rocm-smi`，再没有就照跑，在结果里写明读不到。不会去找 `nvidia-smi`。频率锁不了也没关系，新旧参数是穿插着成对测的。

## 每一步做什么

1. **机器体检**：型号、驱动、版本；实测显存带宽、fp16 和 bf16 矩阵乘算力、普通乘加算力；看默认算子有没有用上矩阵指令。正在降频，或卡比 sm_80 老，就停在这里，不拿没代表性的数充数。
2. **长历史短追问**：前缀 4096–32768、新 token 4–1024、批大小 1，两种头数。只测默认算子，单独出表。形状和张量都是合成的，不进任何平均。
3. **预编译**：把全部参数组先编好，编不出来的记下原因。
4. **粗筛**：3 个形状，全部参数组，少量样本；同时核对数值。
5. **精测**：前几名在全部 8 个开发集形状上成对测。
6. **测试**：选出的 1 组在 8 个测试集形状上只测一次，这是最终数字。
7. **汇总**。

怎么算数、怎么作废，都先写在 `PROTOCOL.md` 里。

## 测的是什么

- 内核：`vendor/sglang_1_0_1/` 里是从 sglang 1.0.1 安装包原样拷来的四个文件，一个字没改，许可证 Apache-2.0，校验值在 `SHA256SUMS`。它们依赖的几样小东西（架构判断、环境开关、核心数）由 `kernels.py` 按同版本的行为补上，所以不用装 sglang。
- 「默认」指服务里真实会走的路径：切分数按本机核心数算；AMD 上解码批大小到 16 会换成 lean 内核，脚本照做。
- 精度：跟着服务走。AMD 和 sm_80 以上用 bf16，更老的卡用 fp16。
- 形状：`shapes/shapes.json`，在 SGLang 服务里回放真实 agent 请求时，从算子入口录下的。
- 数值核对：`shapes/real.pt`，同一个模型里录下的真实张量；参考实现是 float64 的 PyTorch。

## 数据来源

- [LMCache Agentic Traces](https://huggingface.co/datasets/sammshen/lmcache-agentic-traces)，CC-BY-4.0，版本 `6e043b9e`，用了 `train-0.parquet`（SHA-256 `7d8fde27…0d7447`）和 `train-1.parquet`（`594c9344…2aedc8f`）。
- [AgentX Weka 轨迹](https://huggingface.co/datasets/semianalysisai/cc-traces-weka-062126)，Apache-2.0，版本 `23f152f6`，文件 SHA-256 `e39cd2ff…8147eeef`。只用不超过 4096 token 的短请求；这份数据没有正文，长度和前缀共享关系是真的，内容是占位 token。
- 模型 [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)，Apache-2.0，版本 `c1899de2`。

包里不含任何请求正文，只有形状和少量中间张量。

## 许可证

本工具 Apache-2.0，全文见 `LICENSE`。`vendor/sglang_1_0_1/` 版权归 SGLang Team，同为 Apache-2.0，许可证随文件附上。数据和模型的许可证见上一节。

## 参考

- SGLang PR [#59817](https://github.com/sgl-project/sglang/pull/59817)（给 RDNA 4 调块大小）、[#26208](https://github.com/sgl-project/sglang/pull/26208)（GEAK 优化 MLA 内核）
- Triton 官方文档 [triton.language.dot](https://triton-lang.org/main/python-api/generated/triton.language.dot.html)
