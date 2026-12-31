# 注意力算子提速摸底

在一张显卡上回答三个问题，各是一个档位：

1. SGLang 自带的两个 Triton 注意力算子（预填充 extend、解码 decode），只调参数还能快多少。`--hour` 或全扫。
2. 几个别人写的预填充内核，和自带的放一起比，谁快、快多少、算得对不对。`--arms`。
3. 换掉内核以后，真实 SGLang 服务的首字快多少。`--ttft`。

## 怎么跑

要求：Python 3.10 以上，装好 torch，torch 能看到显卡。NVIDIA（sm_80 以上）和 AMD（ROCm）都行，脚本自己认。缺 triton 或 numpy 时会按 torch 要求的版本用 pip 装到包内的 `deps/`，不动系统环境；其余全程不联网，不需要从外面连进来。

按小时计费的机器，上去就这一条，跑到底：

```bash
tar xzf attn-headroom*.tar.gz --no-same-owner && cd attn-headroom && (nohup bash run.sh --hour >/dev/null 2>&1 &) ; sleep 3; tail -F run.log
```

`tail` 可以随时按 Ctrl+C 关掉，断线也不影响后台。云上用 SSH 登录时，容器自带的环境变量往往不在，会找不到 torch；`run.sh` 会自己从 1 号进程补上（带令牌、密钥字样的不取），再不行就试 `/opt/venv` 等常见位置。

档位：

- `bash run.sh`：默认核全扫参数。
- `bash run.sh --hour`：默认核限时扫，参数网格缩小，不超过 50 分钟。`LIMIT_MIN=40` 可以改上限，下面两档也一样。
- `bash run.sh --arms`：多个内核轮着比，16 格，不超过 50 分钟。怎么放内核看 `arms/README.md`。
- `bash run.sh --ttft`：整机首字，默认三格（历史 32768 新 64、历史 32768 新 256、历史 8192 新 64），全测不超过 45 分钟；想分几次，一次给一格 `CELLS=32768:64`，`--out` 给同一个目录。图捕获是关着的。同一个 SGLang 服务里切换着测：SGLang 原样、调好块的默认核、按 `plugin/dispatch.py` 分派的新核（表已定稿，三份文件的 SHA-256 在 `PROTOCOL.md` 改动记录 40）；「连着来」和「歇几秒再来」两种场景分开报。要装了 sglang（0.5.19 或 1.0.1），机器上有模型；用哪个模型可以用 `MODEL=/路径` 指定，没有模型时 `DOWNLOAD=Qwen/Qwen3-8B` 现场下。想换着比别的：`--arm sgl_splitkv`，或者 `--arm "名字@64:sgl_splitkv;*:vllm_segmented"`（新 token 64 个以内用前一个，其余用后一个），可以给几次。
- `bash run.sh --arms --ttft`：上面两样都做。
- `bash run.sh --smoke`：冒烟，只看能不能跑通，速度数字作废。和别的档一起给，就是那一档的彩排。

限时扫完还想把参数扫全，用 `bash run.sh --out results/full`：限时档已经选好参数、用掉了测试集，不能在同一个目录里接着加数据。

**断了怎么续**：再跑同一条命令。每测完一项就落盘，已经测过的不会重测；某一项把进程弄崩了会自动跳过它接着做。换了机器，把 `results/` 拷进新解开的目录再跑同一条命令，也能接上。

**结果**在 `results/<显卡名>/`、`results/<显卡名>-arms/`、`results/<显卡名>-ttft/`：先看里面的 `result.md`、`arms.md`、`ttft.md`，全部细数和原始记录在同名的 `.json`。每一段（约 1 分钟）更新一次，机器说收就收的话，隔几分钟往外拷一次就行。几次开机的 `--arms` 结果放一起看：`python arms_report.py --out 目录1 --merge 目录2 目录3`。

空闲显存按这张卡自己算：AMD 上用总量减去 `/sys` 里它的已用，不用驱动报的，因为驱动会把同一台主机上别人那张卡的占用也算进来，能报成 0。放不下该放的份数就停下报错（退出码 5），不悄悄减。`--ttft` 的服务里也换成这个数，换之前、换之后各报多少写在 `ttft.md` 开头。

AMD 的卡：频率、温度、功耗和降频原因直接读驱动在 `/sys` 里给的数，读不到就用 `amd-smi`、`rocm-smi`，再没有就照跑，在结果里写明读不到。只认卡正忙的时候读到的数，空载的不算。频率锁不了也没关系，新旧参数是穿插着成对测的。

## 每一步做什么

`--arms`：体检 → 把各臂先编好 → 默认核自己比自己，量噪声 → 裁判查对错 → 各臂轮着测一遍 → 顺序全倒过来再测一遍 → 有时间就加测前缀 131072。

`--ttft`：起一个 SGLang 服务，用它自己的插件钩子包住注意力函数，同一个进程里拨开关换内核。每种历史长度依次做：把历史种进缓存（四份，内容一样）→ 连着来，同一道题各条臂各答一遍，先后随机 → 间隔对照，看请求挨太近会不会把首字弄散 → 拆账，看显卡净要干多久、注意力占多少 → 歇几秒再来，等显存频率掉下来才发。每个请求都记下 CPU 发命令用了多久、显卡干活用了多久。输出 token 逐个和原样比。加 `--aiter` 再另起一次 aiter 后端，看起不起得来，只试一次。服务只监听 127.0.0.1，测完就关。

`--hour` 和全扫：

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
- `--arms` 的裁判：新内核的均方根误差不超过默认核的 1.2 倍、最大误差最多多 1 个 ULP，默认核自己也要先过。裁判自己也要考：`python arms_run.py selftest`，10 种故意写错的内核要全部拦下。
- `arms/` 里每个内核的出处、改了什么，写在各自文件开头，报告里也会列出来。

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
