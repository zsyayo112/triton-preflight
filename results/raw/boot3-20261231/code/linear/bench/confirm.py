#!/usr/bin/env python3
"""只确认：把第 2 次开机封存的启动参数原样再测一遍，不扫参，不重新挑。只测 T = 1、8、64，就是停手线看的三档。

  python bench/confirm.py confirm --out 目录   Qwen3-8B 的五种形状
  python bench/confirm.py other --out 目录     留出组：别的模型的形状，挑参数时没看过。启动参数按 rowmajor.pick() 的规矩取
  python bench/confirm.py report --out 目录    几次开机并排，按停手线下结论，写出 summary.md
  加 --budget 秒数：到点停下，退出码 75。加 --smoke：小形状，只看走不走得通

测法全在 bench.py，和第 2 次开机用的是同一份，一个字没改。每一格里有哪几个臂：
  对手  不写新核的全部设置、wvSplitK 48 组和 96 组，每个形状当场取最快的。挑选的便宜让对手占
        停手线对的是「不写新核的最好一档」，不含 wvSplitK；连它一起挑的叫「现成最强」，另列
  新核  只有封存的那一组，没有第二名。先在这个形状、这个 T 和旁边的奇数 T 上查过对错，才计时"""
import argparse
import glob
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEAL = os.environ.get("SEAL") or os.path.join(ROOT, "sealed")
os.environ["LINEAR_TABLE"] = os.path.join(SEAL, "table.json")  # 只认封存的那张表
sys.path[:0] = [os.path.join(ROOT, x) for x in ("bench", "kernels", "judge")]
import bench as B  # noqa: E402
import judge as J  # noqa: E402
import rowmajor as K  # noqa: E402

HELD = {"l8.gate_up": (28672, 4096), "l8.down": (4096, 14336), "l8.lm_head": (128256, 4096), "q4.o": (2560, 4096), "q4.gate_up": (19456, 2560), "q4.down": (2560, 9728),
        "q14.qkv": (7168, 5120), "q14.o": (5120, 5120), "q14.gate_up": (34816, 5120), "q14.down": (5120, 17408)}  # (N, K)，PROTOCOL 15:04 那节第 3 条
HELD_SETS = {"Llama-3.1-8B": ["l8.gate_up", "l8.down"], "Qwen3-4B": ["q4.o", "q4.gate_up", "q4.down"], "Qwen3-14B": ["q14.qkv", "q14.o", "q14.gate_up", "q14.down"], "Llama-3.1-8B 的 lm_head": ["l8.lm_head"]}
USEFUL, ENOUGH, WHOLE = 1.15, 1 / 0.9, 1.10  # 三条停手线
B.SHAPES.update(HELD)
med = statistics.median


def wvsplitk(w):
    """对手。先单开一个进程查对错；这次开机查过了就不再查。"""
    so, ok = os.path.join(os.environ.get("WV_DIR") or SEAL, "wvsplitk.so"), os.path.join(w.a.out, ".wv-" + B.BOOT)
    if os.path.exists(so) and not os.path.exists(ok):
        p = subprocess.run([sys.executable, os.path.join(ROOT, "kernels", "wvsplitk.py")], capture_output=True, text=True, timeout=300)
        print("\n".join((p.stdout + p.stderr).strip().split("\n")[-15:]), flush=True)
        if p.returncode == 0: open(ok, "w").close()
    if not (os.path.exists(so) and os.path.exists(ok)): return print("wvSplitK 没编出来或算不对，没能同卡比", flush=True)
    import wvsplitk
    return wvsplitk


def cells(w, todo):
    """todo 是 [(T, [几个形状])]，一格一格测；测过的跳过。"""
    done = {(r["t"], r["set"]) for r in w.rows if r["us"]}
    todo = [(t, s) for t, s in todo if (t, "+".join(s)) not in done]
    if not todo: return 0
    w.start(list(dict.fromkeys(x for _, s in todo for x in s)))
    arms, wv = B.usable(w), wvsplitk(w)
    for t, s in todo:
        if w.late(): return B.MORE
        cfg = {x: K.pick(*B.SHAPES[x], t) for x in s}
        wrong = [x for x in s if cfg[x] and not all(J.Case(*B.SHAPES[x], q, 1, w.ty).check(lambda a, b: K.run(a, b, cfg[x]))[0] for q in {t, max(1, t - 1)})]
        if wrong: print(f"T={t}：{wrong} 算不对，不计时", flush=True)

        def every(x):
            c = cfg[x]
            mine = [] if x in wrong else [("新核 " + B.short(c), 1, lambda a, b: K.run(a, b, c))] if c else [("新核 没有合适的参数，退回 F.linear", 1, K.linear)]
            return arms(x) + mine + ([(f"wvSplitK {g} 组", 1, lambda a, b, g=g: wv.run(a, b, g)) for g in (48, 96)] if wv and t <= wv.MAX_T else [])
        w.cell(t, s, every, cfg=cfg, wrong=wrong)
    return 0


def confirm(w):
    todo = [(t, s, all((*B.SHAPES[x], t) in K.TABLE for x in s)) for t, s in B.sets(B.KEY)]
    miss = [f"T={t} {'+'.join(s)}" for t, s, have in todo if not have]
    if miss: print("封存的表里没有、没法确认的：" + "、".join(miss), flush=True)
    return cells(w, [(t, s) for t, s, have in todo if have])


def other(w): return cells(w, [(t, s) for t in B.KEY for s in HELD_SETS.values()])


# ---------------------------------------------------------------- 汇总
def boots(out):
    """[(叫什么, 结果目录)]，按先后。以前的封在 sealed/boot2、sealed/boot3，这一次的在 --out。"""
    name = lambda s: re.sub(r"^boot(\d+)$", r"第 \1 次", s)
    return [(name(os.path.basename(d)), d) for d in sorted(glob.glob(SEAL + "/boot*"))] + [(name(os.environ.get("RUN") or "这一次"), out)]


def rows(d, *parts):
    """{(形状, T): 记录}。只用最后那次开机的；同一格重测过，后面的盖前面的。"""
    rs = [r for p in parts for r in B.read(os.path.join(d, p + ".jsonl")) if r["us"]]
    last = max(rs, key=lambda r: r["time"], default={}).get("boot")
    return {(r["set"], r["t"]): r for r in rs if r["boot"] == last}


def total(r, keep):
    """每组里几个形状各取 keep 里最快的那个臂，加起来：(每组一个数, 用的是哪几个臂)。有一个形状没有就返回 None。"""
    ix = [B.best(r, s, lambda l, s=s: keep(s, l))[0] for s in r["set"].split("+")]
    return None if None in ix else ([sum(g[i] for i in ix) for g in r["us"]], [r["tags"][i][1] for i in ix])


def mine(r):
    """新核那几个臂。第 2 次开机每个形状测了两组，只认封存的那一组。"""
    c = lambda s: K.TABLE.get((*B.SHAPES[s], r["t"])) if r["part"] != "other" else None
    return total(r, lambda s, l: l == "新核 " + B.short(c(s)) if c(s) else l.startswith("新核"))


rival = lambda r: total(r, lambda s, l: B.old(l))
top = lambda r: total(r, lambda s, l: B.old(l) or l.startswith("wvSplitK"))


def ratio(x, y):
    """每组自己先除。返回 (中位数, 95% 区间的两头)，区间是重抽 2000 遍得的。"""
    q, rng = [a / b for a, b in zip(x, y)], random.Random(0)
    z = sorted(med(rng.choices(q, k=len(q))) for _ in range(2000))
    return med(q), z[50], z[1949]


say = lambda z: f"{z[0]:.3f} 倍（{z[1]:.3f}–{z[2]:.3f}）"


def line(name, r):
    names = r["set"].split("+")
    low = sum(math.prod(B.SHAPES[s]) for s in names) * 2 / r["gbps"] / 1e3
    a, b, c, v = total(r, lambda s, l: l == "原样"), rival(r), mine(r), total(r, lambda s, l: l.startswith("wvSplitK"))
    one = lambda what, x: f"{what} {med(x[0]):.0f}（{med(x[0]) / low:.2f}）"
    out = [f"- {name}{'' if r['counts'] else '【不算数：自比偏 2% 以上，或有效组不够】'}：读一遍 {low:.0f}", one("原样", a), one("不写新核最好", b) + "，用的是 " + "、".join(f"{x} {y}" for x, y in zip(names, b[1]))]
    if c: out += [one("新核", c), "对原样 " + say(ratio(a[0], c[0])), "**对不写新核最好的 " + say(ratio(b[0], c[0])) + "**"]
    else: out.append("新核没计时：" + "、".join(r.get("wrong") or ["没有这一组"]))
    if v: out += [one("wvSplitK", v), one("现成最强", top(r))] + (["新核对它 " + say(ratio(top(r)[0], c[0]))] if c else [])
    return "；".join(out)


def verdict(per):
    """per 是每次开机的 {T: 倍数}，只算数的格子。"""
    full = [q for q in per if all(t in q for t in B.KEY)]
    if len(full) < 2: return f"T = {'、'.join(map(str, B.KEY))} 都有效的开机只有 {len(full)} 次，要两次，先不下结论"
    if all(q[t] >= USEFUL for q in full for t in B.KEY): return f"{len(full)} 次开机、每一档都到 {USEFUL} 倍以上：换内核有用"
    if all(q[t] <= ENOUGH for q in full for t in B.KEY): return f"{len(full)} 次开机、每一档，不写新核的最好一档都到了新核的 0.9 倍以上：改设置就够，不推新核"
    return "没有每次都过线：分档写数，不下「换内核有用」的结论"


def served(d):
    """一次开机的整机记录：{(解码或首字, 几路): {臂: [每轮一个数]}}，首字存成每毫秒几个，越大越好。取最后一趟测全了的。"""
    rs = B.read(os.path.join(d, "serve", "serve.jsonl")) or B.read(os.path.join(d, "serve.jsonl"))
    for run in sorted({r["run"] for r in rs}, reverse=True):
        by, xs = {}, [r for r in rs if r["run"] == run]
        hit = max([r["cached"] or 0 for r in xs if r["what"] == "首字"], default=0)
        for r in xs:
            if r["what"] == "解码": by.setdefault(("解码", r["n"]), {}).setdefault(r["arm"], []).append(r["tok_s"])
            elif r["cached"] == hit: by.setdefault(("首字", r["n"]), {}).setdefault(r["arm"], []).append(1 / r["ms"])
        if any(len(v) == 4 for v in by.values()): return {k: v for k, v in by.items() if len(v) == 4}
    return {}


def judged(d, tab):
    """封存的那张表在这次开机过没过裁判：(几个用例, 几个不对, 故意写错的几个, 拦下几个)。"""
    js = [r for r in B.read(os.path.join(d, "judge.jsonl")) if r.get("table") == tab]
    js = [r for r in js if r["src"] == js[-1]["src"]]
    xs, bad = {r["case"]: r["ok"] for r in js if "case" in r}, {r["wrong"]: r["caught"] for r in js if "wrong" in r}
    return len(xs), sum(not v for v in xs.values()), len(bad), sum(bad.values())


def report(w):
    out, bs, L = w.a.out, boots(w.a.out), []
    tab, layer = J.sha(open(os.path.join(SEAL, "table.json"), "rb").read()), "+".join(B.LAYER)
    best, env = (open(os.path.join(SEAL, f)).read().strip() for f in ("best.txt", "env.txt"))
    got = [(n, rows(d, "final", "confirm")) for n, d in bs]
    ts = B.KEY
    versus = lambda foe: [{t: ratio(foe(rs[layer, t])[0], mine(rs[layer, t])[0]) for t in ts if (layer, t) in rs and rs[layer, t]["counts"] and mine(rs[layer, t])} for _, rs in got]
    q, z = versus(rival), versus(top)
    ok = [judged(d, tab) for _, d in bs]
    fine = all(n >= (5 if w.a.smoke else 99) and not bad for n, bad, *_ in ok)
    L += ["# 行数很少时的线性层：几次开机并排", "", f"参数没有重挑，三样都用第 2 次开机封存的：启动参数表 {tab}；整机中间那一档「{best}」；ROCBLAS_USE_HIPBLASLT={env or '没设'}。单位微秒，括号里是「读一遍权重」的几倍；倍数每组先除再取中位数，后面是 95% 区间。", ""]

    L += ["## 按停手线", "", "- 单核：" + verdict([{t: z[0] for t, z in x.items()} for x in q]) + ("" if fine else "。【封存的参数没有每次都过裁判，这句先不算】")]
    sv = [(n, served(d)) for n, d in bs]
    kinds = [k for k in (("解码", 1), ("解码", 8), ("首字", 1)) if any(k in s for _, s in sv)]
    gain = lambda s, k, x="新核", y="只改设置": ratio(s[k][x], s[k][y])
    for k in kinds[:]:
        if k[0] == "首字": continue
        zs = [gain(s, k)[0] for _, s in sv if k in s]
        L.append(f"- 整机解码 {k[1]} 路，新核对只改设置：" + "、".join(f"{z:.3f}" for z in zs) + " 倍。" + ("两次都到 1.10 倍，可以写" if len(zs) >= 2 and min(zs) >= WHOLE else "只有一次，先不写" if len(zs) < 2 else "没有每次都到 1.10 倍，不写"))
    if not kinds: L.append("- 整机：还没测")
    L += ["- 对外只写最低的那次，见下表最后一列", ""]

    for xs, title in ((q, "新核是不写新核最好一档的几倍"), (z, "新核是现成最强（连 wvSplitK 一起挑）的几倍")):
        L += [f"## 每层合计，{title}", "", "| T | " + " | ".join(n for n, _ in got) + " | 最低 |", "|---" * (len(got) + 2) + "|"]
        for t in ts: L.append(f"| {t} | " + " | ".join(f"{x[t][0]:.3f}（{x[t][1]:.3f}–{x[t][2]:.3f}）" if t in x else "没有算数的" for x in xs) + " | " + (f"{min(x[t][0] for x in xs if t in x):.3f}" if any(t in x for x in xs) else "—") + " |")
        L.append("")
    L += ["第 2 次是挑参数的那次，数会偏好看，以后面的为准。wvSplitK 只有 T ≤ 8；没编出来的那次，两张表一样。", "", "## 对错", ""]
    L += [f"- {n}：封存的参数 {a} 个用例，{b} 个不对" + (f"；故意写错的 {c} 个版本拦下 {e} 个" if c else "") if a else f"- {n}：没有封存那张表的记录" for (n, _), (a, b, c, e) in zip(bs, ok)] + [""]

    for s, title in ((layer, "一层四个合计"), ("lm_head", "lm_head")):
        for t in ts: L += [f"## T={t} {title}", ""] + ([line(n, rs[s, t]) for n, rs in got if (s, t) in rs] or ["- 还没测"]) + [""]

    held = [(n, rows(d, "other")) for n, d in bs]
    if any(rs for _, rs in held):
        L += ["## 留出组：挑参数时没看过的形状", "", "新核对不写新核最好的，几个形状加起来算。", ""]
        for n, rs in held:
            z = {(m, t): ratio(rival(rs["+".join(s), t])[0], mine(rs["+".join(s), t])[0]) for m, s in HELD_SETS.items() for t in ts if ("+".join(s), t) in rs and rs["+".join(s), t]["counts"] and mine(rs["+".join(s), t])}
            if not rs: continue
            for m in HELD_SETS: L.append(f"- {n}，{m}：" + ("；".join(f"T={t} {say(x)}" for (a, t), x in z.items() if a == m) or "没有算数的"))
            slow = [f"{m} T={t}" for (m, t), x in z.items() if x[0] < 1]
            L += [f"- {n}，新核反而慢的：{len(slow)}/{len(z)} 格" + ("（" + "、".join(slow) + "）" if slow else ""), ""]
        for m, s in HELD_SETS.items(): L += [line(f"{m} T={t}，{n}", rs["+".join(s), t]) for t in ts for n, rs in held if ("+".join(s), t) in rs]
        L.append("")

    if kinds: L += ["## 整机（同一个服务里轮流测，图捕获关着）", ""]
    for k in kinds:
        for n, s in sv:
            if k not in s: L.append(f"- {k[0]} {k[1]} 路，{n}：" + ("没安排测，只有一次的数不对外写" if k[0] == "首字" else "没测全")); continue
            show = (lambda x: f"{med(x):.1f}") if k[0] == "解码" else lambda x: f"{1 / med(x):.1f}"
            L.append(f"- {k[0]}{f' {k[1]} 路' if k[0] == '解码' else '，历史 32768 新 64'}，{n}：" + "；".join(f"{x} {show(s[k][x])}" for x in ("原样", "原样（再测）", "只改设置", "新核")) + (" 字每秒" if k[0] == "解码" else " 毫秒") + f"。只改设置对原样 {say(gain(s, k, '只改设置', '原样'))}；新核对原样 {say(gain(s, k, '新核', '原样'))}；新核对只改设置 {say(gain(s, k))}；原样自比 {gain(s, k, '原样（再测）', '原样')[0]:.3f}")
    L.append("")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["confirm", "other", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.files = [os.path.join(SEAL, "table.json"), os.path.abspath(__file__)]  # 参数表、这个脚本换了，就算另一次测量
    os.makedirs(a.out, exist_ok=True)
    if a.smoke:
        B.small()
        B.SHAPES.update({k: (n // 4 // 128 * 128, d // 4 // 512 * 512 or 512) for k, (n, d) in HELD.items()})
    return globals()[a.part](B.Work(a))


if __name__ == "__main__":
    sys.exit(main())
