#!/usr/bin/env python3
"""看算子编译出来用没用上矩阵指令（NVIDIA 张量核 mma、AMD 的 mfma / wmma），以及普通乘加有多少条。

做法：按库里原来的启动函数走一遍，在 Triton 准备编译的那一刻截下请求，不启动；再用同一份请求只换目标架构去编译。
数的是静态条数（写在代码里的条数），不是运行时执行次数，也不等于耗时。

  python asm_count.py                                  看本机
  python asm_count.py --archs 75,86 --dir ptx --out ptx_compare.json      同一份请求编成几种 NVIDIA 架构，存下 PTX
"""
import argparse
import collections
import json
import os
import re
import subprocess
import tempfile
import time

import torch
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.compiler import compile as triton_compile
from triton.runtime.jit import JITFunction

HIP = torch.version.hip is not None
MATRIX = r"\bmma\.sync|wgmma\.mma_async|tcgen05\.mma|\bv_mfma_\w+|\bv_wmma_\w+"
FMA = r"\bfma\.r[nzmp]\S*\.f(32|16)|\bv_(fma|fmac|mad|mac|pk_fma|pk_mad|dual_fmac)_\w+|\bv_dot2\w*"
# 解析选项时按本机架构填进去的项。带着它们换目标，会把新目标悄悄改回本机架构（踩过这个坑）
LOCAL_ONLY = ("arch", "supported_fp8_dtypes", "max_num_imprecise_acc_default", "extern_libs", "ptx_version")


@triton.jit
def control_dot(A, B, C, M: tl.constexpr):
    """对照：最小的半精度矩阵乘。有矩阵核的架构必须出现矩阵指令，否则说明换架构的方法有问题。"""
    i, j = tl.arange(0, M)[:, None], tl.arange(0, M)[None, :]
    c = tl.dot(tl.load(A + i * M + j), tl.load(B + i * M + j))
    tl.store(C + i * M + j, c)


def capture():
    """返回 {内核名: 编译请求}。形状用 Qwen3-0.6B 的头数和维度。"""
    from cases import DEV, DTYPE, Ops

    ops, got, real = Ops(), [], JITFunction._do_compile

    def grab(self, key, signature, device, constexprs, options, attrs, *r, **k):
        got.append((self, signature, constexprs, {x: y for x, y in options.__dict__.items() if x not in LOCAL_ONLY}, attrs))

    def of(fn):
        got.clear()
        fn()
        return list(got)

    half, H, HK, D = DTYPE, 16, 8, 128
    z = lambda *s, t=half: torch.zeros(*s, dtype=t, device=DEV)
    q, k, v, kb, vb = z(64, H, D), z(64, HK, D), z(64, HK, D), z(256, HK, D), z(256, HK, D)
    i64 = lambda *x: torch.tensor(x, device=DEV)
    idx, one = torch.arange(128, device=DEV), torch.ones(1, device=DEV, dtype=torch.int32)
    JITFunction._do_compile = grab
    try:
        d = of(lambda: ops.dec.decode_attention_fwd(q[:1], kb, vb, z(1, H, D), i64(0, 128), idx, z(1, H, 8, D, t=torch.float32), z(1, H, 8, t=torch.float32), one, 8, D**-0.5, 1.0, 1.0))
        return {"control_dot": of(lambda: control_dot[(1,)](z(64, 64), z(64, 64), z(64, 64, t=torch.float32), M=64))[0],
                "extend": of(lambda: ops.ext.extend_attention_fwd(q, k, v, z(64, H, D), kb, vb, i64(0, 64), i64(0, 128), idx, None, True, None, 64, 1.0, 1.0, D**-0.5))[0],
                "decode_stage1": d[0], "decode_stage2": d[1]}
    finally:
        JITFunction._do_compile = real


def build(req, arch=None):
    fn, sig, consts, opts, attrs = req
    if arch is None:
        from triton.runtime.driver import driver

        target = driver.active.get_current_target()
    else:
        target = GPUTarget("hip", arch, 32 if arch.startswith("gfx1") else 64) if isinstance(arch, str) else GPUTarget("cuda", arch, 32)
    r = triton_compile(ASTSource(fn, sig, consts, attrs), target=target, options=dict(opts))
    text = r.asm.get("amdgcn") or r.asm.get("ptx")
    return r, text if isinstance(text, str) else text.decode()


def count(text, comment="//"):
    body = "\n".join(l for l in text.splitlines() if not l.strip().startswith((comment, ";")))
    return {"matrix": len(re.findall(MATRIX, body)), "fma": len(re.findall(FMA, body))}


def native():
    out = {}
    try:
        reqs = capture()
    except Exception as e:  # noqa: BLE001  Triton 版本不同，截不到就算了，不影响后面
        return {"全部": {"error": f"{type(e).__name__}: {e}"[:160]}}
    for k in ("control_dot", "extend", "decode_stage1"):
        try:
            out[k] = count(build(reqs[k])[1])
        except Exception as e:  # noqa: BLE001
            out[k] = {"error": f"{type(e).__name__}: {e}"[:160]}
    return out


def machine_code(cubin):
    """用 triton 自带的 cuobjdump 再看一眼最终机器码。"""
    tool = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
    if not os.path.exists(tool):
        return None
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "k.cubin")
        open(p, "wb").write(cubin)
        s = subprocess.run([tool, "-sass", p], capture_output=True, text=True, timeout=120).stdout
    ops = collections.Counter(re.findall(r"^\s+/\*[0-9a-f]+\*/\s+(?:@!?\w+\s+)?([A-Z0-9_]+)", s, re.M))
    n = lambda f: sum(v for k, v in ops.items() if f(k))
    return {"总条数": sum(ops.values()), "MMA": n(lambda k: "MMA" in k), "FFMA": n(lambda k: k.startswith("FFMA")), "溢出写 STL": ops.get("STL", 0), "溢出读 LDL": ops.get("LDL", 0)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archs", default="", help="逗号隔开：75,86 或 gfx1100,gfx942；不给就看本机")
    ap.add_argument("--dir", default="", help="把汇编存到这个目录")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if not a.archs:
        return print(json.dumps(native(), ensure_ascii=False, indent=1))
    rows, reqs = [], capture()
    for x in a.archs.split(","):
        arch = int(x) if x.isdigit() else x
        for k, req in reqs.items():
            t = time.time()
            r, text = build(req, arch)
            row = {"kernel": k, "arch": x, "target": (re.search(r"\.target\s+([^\s,]+)", text) or re.search(r"amdgcn-amd-amdhsa--(\w+)", text)).group(1), "count": count(text),
                   "params": {n: req[2].get((i,)) for i, n in enumerate(req[0].arg_names) if n in ("BLOCK_M", "BLOCK_N", "BLOCK_H")}, "num_warps": req[3]["num_warps"], "num_stages": req[3]["num_stages"],
                   "machine_code": machine_code(r.asm["cubin"]) if "cubin" in r.asm else None, "compile_s": round(time.time() - t, 2)}
            rows.append(row)
            print(row, flush=True)
            if a.dir:
                os.makedirs(a.dir, exist_ok=True)
                open(os.path.join(a.dir, f"{k}_{x}.{'s' if 'gfx' in x else 'ptx'}"), "w").write(text)
    has = lambda x: not x.isdigit() or int(x) >= 80
    bad = [r["arch"] for r in rows if r["kernel"] == "control_dot" and has(r["arch"]) != (r["count"]["matrix"] > 0)]
    print("对照检查：" + ("通过" if not bad else f"不通过，{bad}"))
    if a.out:
        json.dump({"note": "静态条数；只编译不计时。同一份编译请求只换目标架构", "control_ok": not bad, "triton": triton.__version__, "rows": rows}, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
