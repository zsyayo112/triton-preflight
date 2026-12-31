#!/usr/bin/env python3
"""优化任务更换开机后的复测：从封存的原始记录计算，填进两份 README 标好的位置。只需要 Python，不需要显卡，不使用本仓库的其他代码。

  python results/agent/retest.py 第 2 次开机的封存目录 [第 3 次的]   给几次列几次；再运行一遍应当输出「没有变化」
  不给目录：只核对第 1 次开机的数字，不写任何文件
  加 --end                                                       不再复测，去掉仍然空着的列

规则在 PROTOCOL.md（08:01 一条第 13 点，09:44 一条第 5 点，13:07 一条第 6 点）：每次开机都列出，不取平均，不挑选，差别大的形状逐一点名。
加速比在每一轮内计算，再取中位数；几种形状合并时取几何平均。填写之前先用第 1 次开机的记录计算一遍，与正文有任何一个数字不一致就停止。
记录中的旧称：练习格 = 给定形状，留出格 = 留出形状，调好块的默认内核 = 调参后的默认内核，现成最强 = 现有最快内核，对错 = 数值检查。"""
import glob, json, math, os, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__)); TOP = os.path.dirname(os.path.dirname(HERE))
FIRST = os.path.join(TOP, "results", "raw", "agent-speed-20261231", "extend-speed-final", "time.json")
SEEN = {"32x8x128:32768:16": "历史 32,768，新 token 16", "32x8x128:32768:64": "历史 32,768，新 token 64", "32x8x128:32768:256": "历史 32,768，新 token 256"}
HID = {"32x8x128:8192:64": "留出：历史 8,192，新 token 64", "32x8x128:131072:64": "留出：历史 131,072，新 token 64", "32x8x128:32768:1024": "留出：历史 32,768，新 token 1,024",
       "24x4x256:32768:64": "留出：24/4/256，历史 32,768，新 token 64", "32x8x128:8192:64:4": "留出：4 个请求，历史 8,192，新 token 64"}
DRILL = os.path.join(TOP, "results", "raw", "boot1-retest-drill-20261231", "time.jsonl")  # 复测程序的试运行，和统一测量是同一次开机，只用它记下的显卡编号
CELLS, RUNS = {**SEEN, **HID}, (1, 2, 3)
FAR = 0.05  # 与第 1 次开机相差 5% 以上就点名。这个界限在看到复测数据之前定下
mean = lambda v: math.prod(v) ** (1 / len(v))
row = lambda *x: "| " + " | ".join(x) + " |"


def lines(path):
    for l in open(path, encoding="utf-8"):
        try: yield json.loads(l)
        except ValueError: pass  # 被杀掉的进程会留下半行


def cell(r, names):
    """一格的成绩。t 是每一组里每个内核的毫秒；names 是每一列是谁，头两列是原来的内核和它自己再测一遍"""
    x = {n: statistics.median(g[0] / g[i] for g in r["t"]) for i, n in enumerate(names)}
    mine = [n for n in names if re.fullmatch(r"(agent_|extend-speed-full-)\d", n)]; known = [n for n in names[2:] if n not in mine]
    size, ms = r.get("heat") or (2**31, 0)  # 热身读的那块显存不到 2 GB，或者读一遍超过 4 毫秒，这一格不算数
    return dict(ok=r["counts"] and size >= 2**31 and ms <= 4, ms=statistics.median(g[0] for g in r["t"]), x={int(n[-1]): x[n] for n in mine},
                block=max(x[n] for n in known if n.startswith("默认核")), best=max(x[n] for n in known))


def boots(dirs):
    """复测的几次开机，按时间排。目录里别的测速不看"""
    got = {}
    for f in sorted({f for d in dirs for f in glob.glob(os.path.join(d, "**", "time.jsonl"), recursive=True)}):
        for r in lines(f):
            if "t" not in r or r.get("dtype") != "bfloat16" or not any(n.startswith("agent_") for n in r["numeric"]): continue
            if r["boot"] == first["boot"]: sys.exit(f"停：{f} 和第一次是同一次开机，不算复测")
            b = got.setdefault(r["boot"], dict(boot=r["boot"], who=r["who"], dir=os.path.dirname(f), card=r["card"], when=[], cells={}))
            if (b["who"], b["dir"]) != (r["who"], os.path.dirname(f)): sys.exit(f"停：开机 {r['boot']} 有两份不一样的记录，先看清楚再填")
            (H, KH, D), p, t, n = r["cell"]; b["cells"][f"{H}x{KH}x{D}:{p}:{t}" + f":{n}" * (n > 1)] = cell(r, r["names"]); b["when"].append(r["time"])
    for b in got.values():
        ok = {(j["arm"], j["case"]): j["ok"] is True for j in lines(os.path.join(b["dir"], "judge.jsonl")) if j["how"] is None and j["dtype"] == "bfloat16"}
        b["judge"] = [[v for (arm, _), v in ok.items() if arm == f"agent_{i}"] for i in RUNS]
    if dirs and not got: sys.exit("停：这几个目录里没有提速题的复测记录")
    return sorted(got.values(), key=lambda b: min(b["when"]))


def three(b, i, cells):
    """几种形状合并后的三个数：相对默认内核的加速比、相对调参后默认内核的加速比、相当于现有最快内核的几成。缺少任何一种形状都不计算"""
    c = [b["cells"].get(k) for k in cells]
    if not all(x and x["ok"] and i in x["x"] for x in c): return None
    a = mean([x["x"][i] for x in c]); return a, a / mean([x["block"] for x in c]), a / mean([x["best"] for x in c])


def agree(text):
    """正文里第一次开机的数，和重算的一个个对。返回对了几个"""
    text = re.sub(r"<!-- 复测 -->.*?<!-- /复测 -->", "", text, flags=re.S).replace("**", ""); want = {}
    for i in RUNS: (a, b, c), (d, _, e) = three(first, i, SEEN), three(first, i, HID); want[f"第 {i} 次运行"] = [f"{a:.2f}", f"{b:.2f}", f"{c:.0%}", f"{d:.2f}", f"{e:.0%}"]
    for k, c in first["cells"].items(): want[CELLS[k]] = [f"{c['ms']:.3f}", *(f"{x:.2f}" for x in (*(c["x"][i] for i in RUNS), c["block"], c["best"]))]
    rows = [[re.sub(r" \[.*?\]", "", c).strip() for c in l.strip("| ").split("|")] for l in text.splitlines() if l.startswith("| ")]  # 方括号里的区间由 results/recompute.py 核对
    for name, w in want.items():
        got = next(r[1:1 + len(w)] for r in rows if r[0] == name)
        if got != w: sys.exit(f"停：「{name}」正文写的是 {got}，从原始记录算出来是 {w}")
    return sum(map(len, want.values()))


def total(all_, blank):
    """合并后的表：6 行，一次开机一列"""
    say = lambda t: f"{t[0]:.2f}，{t[1]:.2f}，{t[2]:.0%}" if t else "数据不全"
    yield "同样三份代码，重新创建云主机后再次测量。每次开机单独列出，不取平均。每一格依次是：相对默认内核的加速比，相对调参后默认内核的加速比，相当于现有最快内核的百分比。\n"
    yield row("", *NAMES[:len(all_) + blank]) + "\n|" + "---|" * (1 + len(all_) + blank)
    for what, cells in (("给定形状", SEEN), ("留出形状", HID)):
        for i in RUNS: yield row(f"{what}，第 {i} 次运行", *(say(three(b, i, cells)) for b in all_), *["待填"] * blank)


def each(all_):
    """逐种形状的表。与第 1 次开机差别大的加粗，并在下面点名"""
    far, void, most = {}, [], 0

    def show(f, k):
        out, was = [], f(first["cells"][k])
        for b in all_:
            c = b["cells"].get(k); v = f(c) if c and c["ok"] else None
            out.append("—" if v is None else f"**{v:.2f}**" if abs(v / was - 1) > FAR else f"{v:.2f}")
        return " / ".join(out)
    yield f"\n各种形状的加速比如下，斜杠前后依次是{'、'.join(NAMES[:len(all_)])}，与第 1 次开机相差 {FAR:.0%} 以上的加粗。\n"
    yield row("形状", *(f"第 {i} 次运行" for i in RUNS), "调参后的默认内核", "现有最快内核") + "\n|" + "---|" * 6
    for k, name in CELLS.items(): yield row(name, *(show(lambda c: c["x"].get(i), k) for i in RUNS), show(lambda c: c["block"], k), show(lambda c: c["best"], k))
    for n, b in zip(NAMES[1:], all_[1:]):
        for k, name in CELLS.items():
            c = b["cells"].get(k)
            if not (c and c["ok"]): void.append(f"{n}，{name}（{'测量不稳定，或者显存没有达到最高频率' if c else '没有测量'}）"); continue
            for i in RUNS:
                if i not in c["x"]: void.append(f"{n}，{name}，第 {i} 次运行（数值检查没有通过，不计时）"); continue
                d = abs(c["x"][i] / first["cells"][k]["x"][i] - 1); most = max(most, d)
                if d > FAR: far.setdefault(f"{n}，{name}", []).append(str(i))
    yield f"\n- **与第 1 次开机相比，** 三份代码的加速比最多相差 {most:.1%}" + (f"，相差 {FAR:.0%} 以上的是：" + "；".join(f"{at}，第 {'、'.join(i)} 次运行" for at, i in far.items()) if far else f"，没有一种形状达到 {FAR:.0%}") + "。"
    if void: yield f"- **没有结果的形状：** {'；'.join(void)}。"
    for n, b in zip(NAMES[1:], all_[1:]):
        yield (f"- {n}：北京时间 {min(b['when'])[:16]} 到 {max(b['when'])[11:16]}，三份代码的数值检查（bf16）为 {'、'.join(f'{sum(v)}/{len(v)}' for v in b['judge'])}{'，这一项在计时之后补做，经过见 `PROTOCOL.md` 2026-12-31 23:45 一节' if os.path.exists(os.path.join(os.path.dirname(b['dir']), 'more.log')) else ''}。开机编号 `{b['boot']}`，显卡编号 `{b['card']}`，"
               f"记录在 [`{os.path.relpath(b['dir'], TOP)}/`]({os.path.relpath(b['dir'], HERE)}/)；目录中的 `summary.md` 使用旧的中位数取法，最后一位可能略有差别。")
    card = next((r["card"] for r in lines(DRILL) if r.get("boot") == first["boot"]), None); same = {}
    for i, c in enumerate([card, *(b["card"] for b in all_[1:])], 1): same.setdefault(c, []).append(str(i))
    yield (f"- 第 1 次开机的编号是 `{first['boot']}`，统一测量时没有记录显卡编号；同一次开机中的一次试运行记录为 `{card}`（[`results/raw/boot1-retest-drill-20261231/`](../raw/boot1-retest-drill-20261231/)）。按编号判断，"
           + (f"{len(all_)} 次开机使用了 {len(same)} 张不同的显卡" if len(same) == len(all_) else "，".join(f"第 {'、'.join(v)} 次开机使用同一张显卡" if len(v) > 1 else f"第 {v[0]} 次开机使用另一张" for v in sorted(same.values(), key=len, reverse=True))) + "。")


NAMES = [f"第 {i} 次开机" for i in range(1, 10)]
d = json.load(open(FIRST, encoding="utf-8")); first = dict(boot=d["boot"], cells={c["case"]: cell(c, list(c["ms"])) for c in d["cells"]})
print("第 1 次开机，从原始记录重新计算：正文中的", agree(open(os.path.join(HERE, "README.md"), encoding="utf-8").read()), "个数字全部一致")
if not [a for a in sys.argv[1:] if a != "--end"]: sys.exit("没有给复测目录，两份 README 没有改动。用法见本文件开头。")
all_ = [first, *boots([a for a in sys.argv[1:] if a != "--end"])]; blank = 0 if "--end" in sys.argv else max(0, 3 - len(all_)); more = all_[1:]
one = "更换开机的复测待填。" if not more else f"重新创建云主机后又测量了 {len(more)} 次，给定形状的加速比" + ("依次为 " if len(more) > 1 else "为 ") + "；".join("、".join(f"{t[0]:.2f}" if (t := three(b, i, SEEN)) else "数据不全" for i in RUNS) for b in more) + "。"
long = "\n".join([*total(all_, blank), *(each(all_) if more else [""]), "- 复测使用第 5 版性能测量脚本，第 1 次开机使用第 4 版并补充了一行修正，测量方法相同。本节由 [`retest.py`](retest.py) 从每一轮的原始耗时计算并填写。"])
for f in (os.path.join(HERE, "README.md"), os.path.join(TOP, "agent", "README.md")):
    old = new = open(f, encoding="utf-8").read()
    for k, v in (("复测一句", one), ("复测", f"\n{long}\n")): new = re.sub(rf"(<!-- {k} -->).*?(<!-- /{k} -->)", lambda m: m[1] + v + m[2], new, flags=re.S)
    if new != old: open(f, "w", encoding="utf-8").write(new)
    print(os.path.relpath(f, TOP), "已填写" if new != old else "没有变化")
print(one, long, sep="\n\n")
