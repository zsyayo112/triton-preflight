# triton-preflight：Triton 内核启动可行性的编译期预检

**triton-preflight 只用普通电脑的 CPU，判断 [SGLang](https://github.com/sgl-project/sglang) 的 Triton 内核能否在指定的 AMD 或 NVIDIA 芯片上启动。判断为启动失败时，它给出共享内存超出的字节数和对应的源码行。** 它不需要目标显卡，也不预测速度。

评测记录、复算脚本和完整的技术说明在下一次提交中补齐。

### 示例

2026 年 8 月合并的一个解码内核，在 RX 9070 XT、W7900 和 Strix Halo 上多占用 1,024 字节共享内存。按上游的两份报告（[#46912](https://github.com/sgl-project/sglang/pull/46912)、[#47254](https://github.com/sgl-project/sglang/pull/47254)），在这些显卡上选用 Triton 注意力后端、其余设置保持默认，服务无法启动；[将近四个月后](https://github.com/sgl-project/sglang/pull/55295)，上游才在这些显卡上停用了它。事后在一台没有 AMD 显卡的笔记本上用预检复现，耗时 16 秒：

```console
$ python -m preflight run --gpu gfx1151 --triton 3.6.0 --tests case:lean:int64

算子    _lean_attention_decode_kernel
显卡    gfx1151（Strix Halo）    Triton 3.6.0    SGLang 1.0.1
结论    起不来·内存    要 66,560 字节，上限 65,536，超 1,024
谁占的  decode_attention.py:1885、1843 换排法用的临时空间 1,024（128 个 int64 下标）
        垫在下面的是缓冲 k 32,768 和缓冲 v 32,768
```

为便于阅读，这里把输出的表格改成了竖排，数字未改动。程序输出沿用旧称，「起不来」即启动失败，「压线」即刚好用满或所剩很少。

## 适用范围

预检回答一个问题：给定 SGLang 版本、芯片、Triton 构建和输入形状，一次内核启动会成功、因共享内存不足被拒绝，还是编译报错。它同时给出向量寄存器溢出的数量和矩阵指令的条数，供判断性能风险时参考。

以下问题不在它的范围内：

- **速度。** 能启动的内核也可能很慢，需要在真实显卡上测量。
- **数值正确性。** 需要一张显卡另行检查。
- **整个服务。** 它只看单个内核，不检查整机显存和多卡通信。
- **没有提供的输入形状。** 结论只对实际截取到的启动成立。

支持的芯片如下。核心数中只有 gfx1100、gfx1151 和 sm_75 来自真实显卡读数，其余按规格表填写；SGLang 有几处按核心数选择内核，因此每条记录都注明核心数的来源。

- AMD：gfx1100（W7900）、gfx1151（Strix Halo）、gfx1200（RX 9060 XT）、gfx1201（RX 9070 XT、R9700）、gfx942（MI300X）、gfx950（MI350X）
- NVIDIA：sm_75、sm_80、sm_86、sm_89、sm_90、sm_120、sm_121

## 快速开始

需要 Linux 和 Python 3.12，不需要显卡。在一台笔记本上实测一次，从空环境到得到第一个结果用时 5 分 20 秒，占用 2 GB 硬盘。

```bash
# 0. 获取代码
git clone https://github.com/zsyayo112/triton-preflight && cd triton-preflight
python3.12 -m venv .venv && . .venv/bin/activate

# 1. 在目标机器上查看 Triton 的完整版本号，包括加号后面的部分。
#    不要用 triton.__version__：AMD 发布的部分构建只显示 3.7.0，无法与公开版区分
pip list | grep -i triton

# 2. 在自己的电脑上安装 CPU 版 PyTorch、SGLang 和几个小依赖，另放一份与目标机器相同的 Triton
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install --no-deps sglang==1.0.1
pip install -r requirements.txt
export PREFLIGHT_TRITON_DIR=$PWD/tritons
pip install --no-deps --target $PREFLIGHT_TRITON_DIR/triton-3.6.0/site triton==3.6.0

# 3. 运行预检，这一条就是上面的示例
python -m preflight run --gpu gfx1151 --triton 3.6.0 --tests case:lean:int64
```

其他用法：

```bash
# 检查你的测试文件会启动的全部内核，一次可以指定多种芯片
python -m preflight run --gpu gfx1100,gfx1201 --triton 3.6.0 --tests 测试文件.py
# 只检查一个修改过的内核，启动参数取自上一步的记录
python -m preflight kernel --file 改过的内核.py --case 上一步的记录.jsonl --gpus gfx1151 --triton 3.6.0
# 重新计算 13 个公开的真实显卡数字，需要先放好 3.5.1、3.6.0、3.7.0、3.8.0 和 3.9.0 五份 Triton。
# 其中检查输入搬运内核的三项还需要完整安装 SGLang；没有安装时会写明缺少哪个包，退出码为 2
python -m preflight selftest
```

退出码 0 表示全部能启动，1 表示存在启动失败，2 表示存在无法判断的启动。无法判断的启动不会算作能启动。

以上安装方式可以检查注意力、解码和矩阵乘内核。检查混合专家（MoE）内核，或者运行 SGLang 自带的全部测试，需要安装完整的 SGLang（`pip install sglang==1.0.1`，约 10 GB）。

## 接入代码审查

仓库根目录的 [`action.yml`](action.yml) 是一个 GitHub Action：每次提交 PR 时自动执行预检，把结果表贴在 PR 下面。共享内存超限时，它标出占用来源所在的代码行，再更换启动选项重新编译，列出能启动的改法。检查在 GitHub 提供的 CPU 机器上完成，不需要显卡。

```yaml
name: 显卡兼容性检查
on: pull_request
permissions: {contents: read, pull-requests: write}
jobs:
  gpu-check:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: zsyayo112/triton-preflight@main
        with:
          tests: 会启动内核的测试文件.py
          gpus: gfx950,gfx942,gfx1201,gfx1100,gfx1151
          triton: 3.6.0
          sglang: .            # 源码就在本仓库时写目录，否则写版本号，例如 1.0.1
```

列出的改法只确认了能否启动，速度和数值需要在真实显卡上另行检查。来自复刻仓库的 PR 没有写评论的权限，结果表会留在运行摘要里。完整示例见 [`examples/gpu-check/`](examples/gpu-check/)。

## 方法

一次预检分为四步，全程只编译，不执行内核。图 1 以示例中的解码内核为例，给出各步的作用和两种芯片上的结论。

<img src="figures/preflight-flow.png" width="520" alt="预检的四步流程：替换芯片信息、执行真实的启动路径、离线编译、读取编译产物；示例内核在 MI300X 上能启动，在 Strix Halo 上启动失败">

**图 1　预检的流程：不需要目标显卡，就能得到能否启动和共享内存用量。**

1. **影子设备。** 在 SGLang 载入之前，把系统报告的显卡信息替换为目标芯片的参数，使 SGLang 按目标芯片选择内核和块大小。
2. **截取启动参数。** 输入张量具有真实的形状和类型，但不含数据。SGLang 执行自己的启动代码，预检在内核即将提交时截下全部参数。
3. **编译。** 用与目标机器相同的 Triton 构建编译该内核。
4. **读取编译结果。** 取编译器给出的共享内存用量，与芯片上限比较；再读共享内存的分配表，把占用对应到源码行。

## 许可与说明

代码采用 Apache-2.0 许可证。移植的代码在文件头注明出处、提交号和改动。
