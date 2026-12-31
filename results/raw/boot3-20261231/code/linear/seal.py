#!/usr/bin/env python3
"""一条命令：拿第 2 次开机的结果目录，自动取选参表、核对指纹、打包出第 3 次开机要传的包。只拷，不改，不挑。

  python seal.py 第2次开机的结果目录（里面有 table.json） [--to 输出目录]

取三样，都是第 2 次开机选出来的：启动参数表 table.json、整机中间那一档 best.txt、ROCBLAS_USE_HIPBLASLT 设不设（env.sh）；
再带上编好的 wvsplitk.so 和原始记录，汇总时并排用。有一条不对就停下，不出包：
  程序和 PROGRAM.sha256 一样
  那边的计时、裁判用的内核文件和这里的一个字节不差（按记录里的指纹重算）
  选出来的参数全过了裁判（90 个边角用例、9 个大形状）
  T = 1、8、64 的参数都选出来了"""
import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
sha = lambda b: hashlib.sha256(b if isinstance(b, bytes) else b.encode()).hexdigest()
load = lambda p: open(p, "rb").read()
stop = lambda why: sys.exit(f"没封，也没打包：{why}")
SHAPES = [(6144, 4096), (4096, 4096), (24576, 4096), (4096, 12288), (151936, 4096)]


def tree(d, skip=()):
    """d 下面的文件和各自的 sha256，一行一个，格式和 sha256sum 一样。"""
    out = []
    for at, ds, fs in os.walk(d):
        ds[:] = [x for x in ds if x not in ("__pycache__", "cache")]
        out += [os.path.relpath(os.path.join(at, f), d) for f in fs]
    return "".join(f"{sha(load(os.path.join(d, f)))}  {f}\n" for f in sorted(out) if f not in skip)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="?")
    ap.add_argument("--to", default=os.path.join(HERE, "..", "..", "dist", "linear-confirm"))
    ap.add_argument("--no-wv", action="store_true", help="那边有 wvSplitK 的数、但找不到编好的 wvsplitk.so 时，也照样出包（第 3 次就没有这个对手）")
    ap.add_argument("--program", action="store_true", help="改过程序以后重出 PROGRAM.sha256，只在定稿前用")
    ap.add_argument("--smoke", action="store_true", help="本机冒烟：小形状、几个用例也放行")
    a = ap.parse_args()
    prog = os.path.join(HERE, "PROGRAM.sha256")
    if a.program:
        open(prog, "w").write(tree(HERE, {"PROGRAM.sha256"}))
        return print(f"程序 {len(open(prog).readlines())} 个文件，指纹 {sha(load(prog))}")
    if not a.src: ap.error("要给第 2 次开机的结果目录")
    if load(prog).decode() != tree(HERE, {"PROGRAM.sha256"}): stop("程序和 PROGRAM.sha256 不一样")
    src, out = (lambda *f: os.path.join(a.src, *f)), os.path.abspath(a.to)
    if os.path.exists(out): stop(f"{out} 已经有了。要重出先把它挪开")
    for f in ("table.json", "best.txt", "env.sh", "final.jsonl", "judge.jsonl"):
        if not os.path.exists(src(f)): stop(f"结果目录里没有 {f}，第 2 次开机这几步还没做完")

    rows = lambda f: [json.loads(l) for l in open(src(f), encoding="utf-8") if l.endswith("}\n")]
    kernels = [sha(load(f))[:12] for f in sorted(glob.glob(os.path.join(HERE, "kernels", "*.py")))]
    who = lambda r: sha(json.dumps([1, r["part"], r["dtype"], a.smoke, r["env"], r["gpu"], r["boot"]] + kernels))[:12]  # 和 bench.py 的 Work 一样算
    final = [r for r in rows("final.jsonl") if r["us"]]
    if not final or any(who(r) != r["who"] for r in final): stop("第 2 次开机计时用的内核文件和这里的不一样")
    table, best = json.loads(load(src("table.json"))), load(src("best.txt")).decode().strip()
    tab = sha(load(src("table.json")))[:12]
    miss = [k for k in (f"{n},{k},{t}" for t in (1, 8, 64) for n, k in SHAPES) if k not in table]
    if miss and not a.smoke: stop(f"这几格没选出参数：{'；'.join(miss)}")
    js = [r for r in rows("judge.jsonl") if r.get("table") == tab and "case" in r]
    if {r["src"] for r in js} != {sha(load(os.path.join(HERE, "kernels", "rowmajor.py")))[:12]}: stop("选出来的参数没有过裁判的记录，或者裁判查的不是这份内核文件")
    cases = {r["case"]: r["ok"] for r in js}
    if not all(cases.values()) or len(cases) < (1 if a.smoke else 99): stop(f"选出来的参数没全过裁判：{len(cases)} 个用例，{sum(not v for v in cases.values())} 个不对")
    if best not in ("垫行", "Lt", "垫行+Lt"): stop(f"整机中间那一档是「{best}」，插件不认")
    env = "".join(re.findall(r"^export ROCBLAS_USE_HIPBLASLT=([01])$", load(src("env.sh")).decode(), re.M)[:1])
    so = next((p for p in (src("wv", "wvsplitk.so"), src("wvsplitk.so")) if os.path.exists(p)), None)
    wv = any(l.startswith("wvSplitK") for r in final for _, l in r["tags"])
    if wv and not so and not a.no_wv: stop("那边有 wvSplitK 的数，但没找到 wv/wvsplitk.so。先把它拉回来，或者加 --no-wv 不带这个对手")

    shutil.copytree(HERE, out, ignore=shutil.ignore_patterns("__pycache__", "cache"))
    seal, old = os.path.join(out, "sealed"), os.path.join(out, "sealed", "boot2")
    os.makedirs(old)
    shutil.copy(src("table.json"), seal)
    open(os.path.join(seal, "best.txt"), "w", encoding="utf-8").write(best + "\n")
    open(os.path.join(seal, "env.txt"), "w").write(env)
    if so: shutil.copy(so, os.path.join(seal, "wvsplitk.so"))
    for f in ("switch.jsonl", "sweep.jsonl", "final.jsonl", "judge.jsonl", "summary.md", "serve/serve.jsonl"):
        if os.path.exists(src(f)): shutil.copy(src(f), old)
    open(os.path.join(seal, "SEAL.sha256"), "w").write(tree(seal, {"SEAL.sha256"}))
    open(os.path.join(out, "FROZEN.sha256"), "w").write(tree(out, {"FROZEN.sha256"}))
    pack = out + ".tar.gz"
    with tarfile.open(pack, "w:gz") as z: z.add(out, arcname=os.path.basename(out), filter=lambda x: (setattr(x, "uname", ""), setattr(x, "gname", ""), setattr(x, "uid", 0), setattr(x, "gid", 0), x)[-1])
    print(f"""封好了，三样都是第 2 次开机选的：启动参数 {len(table)} 行（{tab}，裁判 {len(cases)} 个用例全过），整机中间那一档「{best}」，ROCBLAS_USE_HIPBLASLT={env or '不设'}
对手 wvSplitK：{'带上了' if so else '第 2 次就没编出来，没有'}；第 2 次的整机记录：{'有' if os.path.exists(src('serve', 'serve.jsonl')) else '没有，第 3 次测完也只有一次，不下整机的结论'}
显卡 {final[0]['gpu']}，开机记号 {final[-1]['boot']}
程序 {sha(load(prog))}
定稿 {sha(load(os.path.join(out, 'FROZEN.sha256')))}（FROZEN.sha256 的指纹，传上去核这个）
目录 {out}
压缩包 {pack}  {sha(load(pack))}""")


if __name__ == "__main__": main()
