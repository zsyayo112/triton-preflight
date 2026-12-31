# 让大模型改显卡算子，每一步都查

**解决什么麻烦。** 大模型改 Triton 内核改得很快，可常见的错要上了真卡才露馅：共享内存超了起不来，数值悄悄变了，改完反而更慢。手上没有那张卡，就只能等用户来报。这里把每一关都接进循环：不用显卡就能查的先查，真卡留到最后。

模型交一份改动，依次过这几关。停在哪一关，就把原因退给它，再来一轮：

1. **格式、防作弊**：只许改题面允许的地方；不许换成 PyTorch 自带的算子，不许跳过哪张卡。
2. **体检**：不用显卡。拿候选自己的启动代码在每张目标卡上算出参数，真编译一遍，看要多少共享内存、溢出多少寄存器。
3. **对错**：真跑，和 float64 参考比。误差最多是默认内核的 1.2 倍。
4. **真卡测速**：只有提速题有。和原来的内核在同一张卡上轮流跑。

每轮的题面、回复、思考、代码、每一关的结果都留底，token 按接口返回的记，没返回就写「没有」。跑完出一份 `report.md`。

## 不花钱跑一遍

```bash
python agent/test_agent.py                                  # 流程、账本、防作弊反例。不要显卡、不联网
python agent/loop.py run --task bimm-nv --replay            # 按写好的剧本回放一道题
python agent/loop.py all --replay                           # 三道修复题、两组，全部回放
python agent/loop.py check --task bimm-nv                   # 裁判自查：对的要全放过，故意写错的要全拦下
python agent/race.py all --replay                           # 提速题回放，要一张显卡
```

- 回放的结果都标着「回放」，只说明流程走得通，不说明模型行不行。
- 要装好 torch 和 Triton。体检还要别的 Triton 版本（3.6.0、3.7.0、3.8.0、3.9.0），放在 `PREFLIGHT_TRITON_DIR/triton-<版本>/site`，缺哪个会提示怎么下。
- 修复题的对错关有张 8 GB 的 N 卡就能查。没有卡也能跑，报告里会写「没查」。

## 用真模型

**一张 W7900 就够。** 模型、体检、对错、真卡判定都在同一张卡上，不用账号，不花钱：

```bash
bash agent/local/build.sh 引擎目录                            # 从官方源码编 llama.cpp，用本机的 ROCm
python agent/local/get.py 权重目录                            # Qwen4-35B-A3B（Apache-2.0）的 UD-Q6_K 量化，约 51 GB，核对 sha256
bash agent/local/all.sh 引擎目录/llama-server 权重目录          # 修复题：3 道 × 2 组 × 3 次
bash agent/local/all.sh 引擎目录/llama-server 权重目录 speed    # 提速题：3 次
```

- 占约 36 GB 显存，另要 22 GB 主内存放 n-gram 表。断了、到点了，用同一条命令接着跑，问过的不重问。
- 思考和回复都有上限，写在 `local/ask.json`，两组一样。

**用别家的接口**也行，OpenAI 兼容就可以。密钥只从环境变量读，不写进任何文件、日志、命令行；跑候选代码的子进程拿不到它。

```bash
export AGENT_BASE_URL=... AGENT_MODEL=...
read -rs AGENT_API_KEY && export AGENT_API_KEY              # 粘贴，屏幕上不显示
python agent/loop.py all --times 3                          # 被限流会停下，同一条命令接着跑
```

## 三道修复题：起不来的，改到起得来

| 题 | 真实故障 | 目标卡 |
|---|---|---|
| `lean-rdna` | [SGLang #55295](https://github.com/sgl-project/sglang/pull/55295)：Lean 解码内核在消费级 AMD 卡上放不下 | gfx1201、gfx1100、gfx1151；gfx942、gfx950 不许变 |
| `bimm-rdna` | [SGLang #48968](https://github.com/sgl-project/sglang/issues/48968)：批不变矩阵乘在 64 KiB 的 AMD 卡上放不下 | gfx1151、gfx1201、gfx1200、gfx1100、gfx942；gfx950 不许变 |
| `bimm-nv` | [SGLang #41498](https://github.com/sgl-project/sglang/pull/41498)：同一个矩阵乘在消费级 N 卡上放不下 | sm_89、sm_86；sm_80、sm_90 不许变 |

- 分两组比：`full` 每轮拿到体检的具体反馈，`bare` 只在开头有原来的报错。别的都一样。
- 题面、能改哪些、目标卡、预算在 `tasks/<题>/task.json`；修之前的代码是 `before.py`，出处写在文件头。
- 「批不变」两道多查一条：同一行的结果不管和多少行一起算、排在第几行，都要逐位相同；启动参数不许看形状。
- 上游的真修法和公开的真卡结果在 `answers/`，只在交卷后打开，不进题面。

**谁说了算。** 体检不能给自己打分。报告里每一格都写着由谁判：

- **真卡**：目标卡就在这台机器上，用 `loop.py card`；在别处，就用 `loop.py todo` 导出候选，拿过去跑 `judge.py --real`（只要 torch 和 Triton），结果放回 `real/`，再 `loop.py settle`。
- **公开的真卡结果**：候选那一格的启动参数和公开结果里的一字不差，才算有证据，附链接。
- 都没有，就只写「体检判定装得下」，不写「修好了」。

## 一道提速题：能追到现成最强内核的几成

`extend-speed`：从 SGLang 1.0.1 的默认注意力预填充内核出发，在 W7900 上改得更快。内核正文随便改，也可以另写内核，入口参数不许变。

- 每轮只告诉它测出来的数：每一格多少毫秒、几倍、派了几个工作组、折合每秒读多少 GB。不出主意。
- 对错用 [`judge/`](../judge) 的 90 个用例，测速用 [`bench/`](../bench) 的规矩。测速那一会儿独占显卡，没有人在生成。
- 交三关都过了的里面最快的那一版。跑完以后，和现成的快内核放在一起重新测，另加 5 个题面里没提过的格子。
- `python agent/race.py show` 打印题面，`final` 重新测，`report` 只重写报告。

## 局限

- 修复题的对错是假装成目标卡来查的：换的是型号和上限，编译按手上这张卡来；流水线一律按 1 档跑，它不改算什么。目标卡自己的编译器有没有错，要上真卡才知道。
- 128 维的 Lean 内核在 8 GB 的 N 卡上装不下。候选没动它的启动参数时，只核对参数相同。
- 这几道题的上游修法和快内核都是公开的，模型可能见过。
