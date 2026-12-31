"""SGLang 插件：由一个内存映射文件里的开关决定线性层走哪种算法，只用于测量。通过 SGLang 自带的插件钩子（sglang.srt.plugins）接入，不修改 SGLang 的源码。

开关文件是 64 个 int64：
  [0] 当前的算法：0 默认路径（F.linear，权重没有填充）；1 只改设置（LINEAR_BEST，一般是「垫行」，即行填充）；2 新内核（带行填充的权重，启动参数查表）
  [8] [9] [10] 三种算法各调用了多少次  [11] 不满足条件、退回默认路径多少次  [12] 带行填充的权重有几份
每个线性层保留两份权重：原来的和带行填充的。显存多占一倍，只为了在同一个进程里比较；实际使用时只需要保留带行填充的一份。

环境变量：LINEAR_SWITCH 开关文件，没有时插件不起作用；LINEAR_BEST 是「垫行」「Lt」「垫行+Lt」之一，Lt 表示指定 hipBLASLt；LINEAR_KERNELS 是 rowmajor.py 所在的目录；LINEAR_TABLE 是启动参数表；LINEAR_NOTE 是记录文件；
          KBENCH_CARD 是这张卡在 /sys 里的目录，给出时替换 torch.cuda.mem_get_info，见 own_memory

版本：测量用的是 SGLang 0.5.19.dev338（提交 51b27f7）。1.0.1 的 _compute_lm_head 多一个 out 参数，这里兼容两版；1.0.1 只对照过源码，没有实际运行过。
和封存的原件（results/raw/ 里当时运行的那份）相比，代码的差别只在 head()：多接收一个 **kw，原样传给 SGLang 自己的函数；模型配置要求输出头输出 fp32 时（1.0.1 新增），使用默认路径。其余只改了说明文字"""
import json
import os
import sys

S = K = TL = None
BEST, now = os.environ.get("LINEAR_BEST", "垫行"), [None]
UNQUANT = "sglang.srt.layers.quantization.unquant.UnquantizedLinearMethod."


def install():
    global S, K, TL
    path = os.environ.get("LINEAR_SWITCH")
    if path and os.path.exists(path):
        import numpy as np
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        sys.path.append(os.environ["LINEAR_KERNELS"])
        import rowmajor
        import torch_linear

        S, K, TL = np.memmap(path, dtype=np.int64, mode="r+", shape=(64,)), rowmajor, torch_linear
        for name, f in ((UNQUANT + "apply", apply), (UNQUANT + "process_weights_after_loading", loaded), ("sglang.srt.layers.logits_processor.LogitsProcessor._compute_lm_head", head)):
            HookRegistry.register(name, f, HookType.AROUND)
        say(installed=True, table=len(K.TABLE), pid=os.getpid())
    own_memory()


def say(**row):
    if os.environ.get("LINEAR_NOTE"):
        with open(os.environ["LINEAR_NOTE"], "a") as f: f.write(json.dumps(row, ensure_ascii=False) + "\n")


def plain(w):
    import torch
    return type(w) in (torch.Tensor, torch.nn.Parameter) and w.dim() == 2 and w.dtype in (torch.bfloat16, torch.float16) and w.is_cuda


def loaded(orig, self, layer, *a, **kw):
    out = orig(self, layer, *a, **kw)
    if plain(layer.weight): layer.padded = TL.pad(layer.weight.data); S[12] += 1
    return out


def blas(name):
    """切换 BLAS 后端。它是进程级的开关，因此每种算法运行前都先设成自己需要的值。"""
    import torch
    if now[0] != name: torch.backends.cuda.preferred_blas_library(name); now[0] = name


def go(mode, x, plain_w, padded_w):
    S[8 + mode] += 1
    if mode == 2: blas("default"); return K.linear(x, padded_w)
    blas("cublaslt" if "Lt" in BEST else "default")
    return TL.linear(x, padded_w if "垫行" in BEST else plain_w)


def apply(orig, self, layer, x, bias=None):
    mode, w = int(S[0]), getattr(layer, "padded", None)
    if not mode: blas("default")
    if not mode or w is None or bias is not None or x.dim() != 2 or x.dtype != w.dtype:
        S[11 if mode else 8] += 1
        return orig(self, layer, x, bias)
    return go(mode, x, layer.weight, w)


def head(orig, self, hidden, lm_head, embedding_bias=None, **kw):
    """输出头。只处理最普通的一支：没有 LoRA，不要求 fp32。kw 是 1.0.1 多出来的 out（可以把结果写进现成的缓冲区），这里总是返回新的张量，不使用它。"""
    mode, w = int(S[0]), getattr(lm_head, "weight", None)
    if not mode: blas("default")
    if not mode or w is None or not plain(w) or hidden.dim() != 2 or hidden.dtype != w.dtype or getattr(self, "use_fp32_lm_head", False) or getattr(self, "use_fp32_lm_head_output", False) or getattr(self, "rl_on_policy_target", None) is not None or hasattr(lm_head, "set_lora"):
        S[11 if mode else 8] += 1
        return orig(self, hidden, lm_head, embedding_bias, **kw)
    if getattr(lm_head, "padded", None) is None: lm_head.padded = TL.pad(w.data); S[12] += 1
    return go(mode, hidden, w, lm_head.padded)


def own_memory():
    """空闲显存改为按这张卡单独计算：总量减去 /sys 里它的已用量。
    云主机的驱动会把同一台物理机上其他显卡的占用也算进来，空闲量可能报成 0，SGLang 据此无法分配缓存。没有其他占用时，两种算法的结果几乎相同。"""
    import torch

    path, ask = os.environ.get("KBENCH_CARD", "") + "/mem_info_vram_used", torch.cuda.mem_get_info
    if not os.access(path, os.R_OK): return say(memory="没有给出这张卡的 /sys 目录，使用驱动报告的空闲量")

    def mem_get_info(device=None):
        told, total = ask(device)
        if torch.cuda._utils._get_device_index(device, optional=True): return told, total
        with open(path) as f: return max(0, total - int(f.read())), total
    torch.cuda.mem_get_info = torch.cuda.memory.mem_get_info = mem_get_info
