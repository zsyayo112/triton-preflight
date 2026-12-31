"""加载要测的 SGLang 算子。用的是 vendor/sglang_1_0_1/ 里从 sglang 1.0.1 安装包原样拷来的四个文件（Apache-2.0，一个字没改）。

那四个文件会从 sglang 里导入几样小东西（架构判断、环境开关、核心数）。本文件按 1.0.1 的行为补上最小垫片，所以目标机器不用装 sglang。
开关的默认值抄自 sglang 1.0.1 的 srt/environ.py。
"""
import hashlib
import importlib
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor", "sglang_1_0_1")
PKG = "sglang.kernels.ops.attention"
MODS = ("score_mod", "decode_attention", "extend_attention", "metadata")
HIP = torch.version.hip is not None
ENVS = {"SGLANG_FORCE_LEAN_GRID_CU_MULT": 1.0, "SGLANG_TRITON_COMPACT_EXTEND_ATTENTION": True, "SGLANG_TRITON_FP8_PREFILL_ATTN": True,
        "SGLANG_ROCM_MUSE_DFLASH_SPLITKV": True, "SGLANG_MLA_DECODE_TUNE": False, "SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS": False}
# 服务启动时的默认切分上限：sglang 1.0.1 里 CUDA 是 8，AMD 会改成 16（srt/arg_groups/platform_hook.py）
MAX_SPLITS = 16 if HIP else 8


class Arch:
    """current_arch() 里会被用到的几项。"""

    def __init__(self):
        self.props = torch.cuda.get_device_properties(0)
        self.num_sms = self.props.multi_processor_count
        self.cap = None if HIP else tuple(torch.cuda.get_device_capability(0))

    def is_sm(self, major, minor=None):
        return self.cap is not None and self.cap[0] == major and minor in (None, self.cap[1])

    def is_sm_at_least(self, major, minor=0):
        return self.cap is not None and self.cap >= (major, minor)


def _mod(name, path=None, **attrs):
    m = types.ModuleType(name)
    if path is not None:
        m.__path__ = [path]
    m.__dict__.update(attrs)
    sys.modules[name] = m


def load():
    """返回 (extend 模块, decode 模块, metadata 模块, 来源说明字典)。"""
    gfx = lambda: torch.cuda.get_device_properties(0).gcnArchName if HIP else ""
    arch = []

    def current_arch():
        if not arch:
            arch.append(Arch())
        return arch[0]

    def no_dflash(*a, **k):
        raise NotImplementedError("DFlash 草稿块不在本次范围内")

    class Envs:
        def __getattr__(self, name):
            return types.SimpleNamespace(get=lambda: ENVS[name])

    for k in [k for k in sys.modules if k == "sglang" or k.startswith("sglang.")]:
        del sys.modules[k]
    for name in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.srt"):
        _mod(name, path="")
    _mod(PKG, path=VENDOR)
    _mod("sglang.kernels.arch", current_arch=current_arch)
    _mod(PKG + ".dflash_block_splitkv", dflash_block_splitkv=no_dflash)
    _mod("sglang.srt.environ", envs=Envs())
    _mod("sglang.srt.utils", is_hip=lambda: HIP, is_gfx95_supported=lambda: "gfx95" in gfx(), is_gfx1250_supported=lambda: "gfx1250" in gfx(),
         get_device_core_count=lambda i=0: torch.cuda.get_device_properties(i).multi_processor_count)
    m = {x: importlib.import_module(f"{PKG}.{x}") for x in MODS}
    sha = {x: hashlib.sha256(open(m[x].__file__, "rb").read()).hexdigest() for x in MODS}
    ref = {l.split()[1][:-3]: l.split()[0] for l in open(os.path.join(VENDOR, "SHA256SUMS"))}
    return m["extend_attention"], m["decode_attention"], m["metadata"], {"origin": "sglang 1.0.1（vendor 副本）", "sha256": sha, "unmodified": all(sha[x] == ref[x] for x in MODS)}
