"""SGLang 插件：由一小块共享内存里的开关决定线性层怎么算。不改 SGLang 的源码，用它自己的插件钩子（sglang.srt.plugins）。

开关文件是 64 个 int64：
  [0] 走哪种：0 原样（F.linear，权重没垫）；1 不写新核里最好的那种（LINEAR_BEST，一般是「垫行」）；2 新核（权重是垫过的，启动参数查表）
  [8] [9] [10] 三种各走了多少次  [11] 不合条件、退回原样多少次  [12] 垫过的权重有几份
每个线性层留两份权重：原来的和垫过的。显存多占一倍，只为了在同一个进程里比；真用的时候只留垫过的那份就行。

环境变量：LINEAR_SWITCH 开关文件，没有就什么都不做；LINEAR_BEST 是「垫行」「Lt」「垫行+Lt」里的一个，Lt 是换 hipBLASLt；LINEAR_KERNELS 是 kernels/ 目录；LINEAR_TABLE 是启动参数表；LINEAR_NOTE 记一笔的文件；
          KBENCH_CARD 这张卡在 /sys 里的目录，给了就把 torch.cuda.mem_get_info 换掉，见 own_memory"""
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
    """换 BLAS 后端。是进程里的全局开关，所以每种算法进来都先拨到自己要的那档。"""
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


def head(orig, self, hidden, lm_head, embedding_bias=None):
    """输出头。只管最普通的那一支：没有 LoRA、没有 fp32、不是词表绑定以外的花样。"""
    mode, w = int(S[0]), getattr(lm_head, "weight", None)
    if not mode: blas("default")
    if not mode or w is None or not plain(w) or hidden.dim() != 2 or hidden.dtype != w.dtype or getattr(self, "use_fp32_lm_head", False) or getattr(self, "rl_on_policy_target", None) is not None or hasattr(lm_head, "set_lora"):
        S[11 if mode else 8] += 1
        return orig(self, hidden, lm_head, embedding_bias)
    if getattr(lm_head, "padded", None) is None: lm_head.padded = TL.pad(w.data); S[12] += 1
    return go(mode, hidden, w, lm_head.padded)


def own_memory():
    """空闲显存改成按这张卡自己算：总量减去 /sys 里它的已用。
    驱动会把同一台主机上别人那张卡的占用也算进来，空闲能报成 0；SGLang 照它定缓存放多少，就起不来。没有别人时两个数几乎一样。"""
    import torch

    path, ask = os.environ.get("KBENCH_CARD", "") + "/mem_info_vram_used", torch.cuda.mem_get_info
    if not os.access(path, os.R_OK): return say(memory="没给这张卡的 /sys 目录，用驱动报的")

    def mem_get_info(device=None):
        told, total = ask(device)
        if torch.cuda._utils._get_device_index(device, optional=True): return told, total
        with open(path) as f: return max(0, total - int(f.read())), total
    torch.cuda.mem_get_info = torch.cuda.memory.mem_get_info = mem_get_info
