#!/usr/bin/env python3
"""把多臂对比的原始记录汇总成 arms.json 和 arms.md。只读，不重新测；没跑完也能出，会写明缺什么。判定规则见 PROTOCOL.md。

  python arms_report.py --out results/某张卡-arms [--base 臂名]
  python arms_report.py --out 目录1 --merge 目录2 目录3        几次开机放一起看方向一不一致，写进 目录1/merged.md
"""
import argparse
import json
import math
import os

import common as C
from arms_run import AGAIN, CELLS, cell_id, ratios
from bench import FOLLOW

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--base", default="", help="另外再给出「对这个臂快几倍」")
ap.add_argument("--merge", nargs="*", default=[])
ap.add_argument("--quiet", action="store_true")
a = ap.parse_args()
P = lambda *x: os.path.join(a.out, *x)
DEF, NEED = "默认核", 1.1
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))
is_new = lambda n: not n.startswith(DEF)
health = json.load(open(P("health.json"))) if os.path.exists(P("health.json")) else None
rows = {s: C.rows(P(f"arms_{s}.jsonl")) for s in ("sessions", "compile", "judge", "noise", "rotate", "crash")}
ses = rows["sessions"][-1] if rows["sessions"] else {}
smoke = any(s["smoke"] for s in rows["sessions"])
arms = {n: x for s in rows["sessions"] for n, x in s["arms"].items()}

# ---- 对错：裁判那一步和每一格自己的张量都算
fails, checks = {}, {}
for r in rows["judge"] + [{"arm": n, "case": "格子 " + r["cell"], **x} for r in rows["rotate"] if r.get("numeric") for n, x in r["numeric"].items()]:
    if r["ok"] is None:
        continue
    c = checks.setdefault(r["arm"], {"cases": set(), "worst_rmse_x": 0, "worst_max_over_ulp": -99})
    c["cases"].add(r["case"])
    if r.get("rmse_x") is not None:
        c["worst_rmse_x"], c["worst_max_over_ulp"] = max(c["worst_rmse_x"], r["rmse_x"]), max(c["worst_max_over_ulp"], r["max_over_ulp"])
    if not r["ok"] and r["case"] not in {x["case"] for x in fails.get(r["arm"], [])}:  # 同一格测了几遍，只算一次
        fails.setdefault(r["arm"], []).append({"case": r["case"], "why": r.get("why")})
for n, c in checks.items():
    c.update(cases=len(c["cases"]), failed=len(fails.get(n, [])))
sound = lambda n: n not in fails

# ---- 每一格
med, cells, skew = (lambda xs: C.pct(xs, 50)), {}, []
for r in rows["noise"] + rows["rotate"]:
    if r["status"] != "ok":
        continue
    c = cells.setdefault(r["cell"], {"model": r["model"], "prefix": r["prefix"], "new": r["new"], "default_ms": [], "aa": [], "arms": {}, "discarded": 0, "groups": 0, "shaky": False, "programs": {}, "state": {}, "drift": [], "work": r["work"]})
    i = r["arms"].index(DEF)
    c["default_ms"].append(med([sum(g["t"][i]) / 2 for g in r["groups"]]))
    x, shaky = ratios(r, DEF, AGAIN)
    if off := abs(med(x) - 1) > 0.02:
        skew.append(f"{r['cell']} 第 {r['pass']} 遍（{med(x):.3f}）")
    shaky = shaky or off  # 默认核对默认核偏离 1.00 超过 2%：这一轮不算
    c["aa"].append({"pass": r["pass"], "ratio": med(x), "ci95": C.boot_ci(x)})
    c["groups"], c["discarded"], c["shaky"] = c["groups"] + len(r["groups"]), c["discarded"] + sum(bool(g["why"]) for g in r["groups"]), c["shaky"] or shaky
    c["programs"].update(r.get("programs") or {})
    c["drift"] += [g["t"][i][0] / g["t"][i][1] for g in r["groups"] if not g["why"]]
    for n, s in zip(r["arms"], r.get("arm_state") or []):
        c["state"].setdefault(n, []).append(s)
    for n in r["arms"]:
        if n not in (DEF, AGAIN):
            x, _ = ratios(r, DEF, n)
            c["arms"].setdefault(n, {"passes": {}, "ms": []})["passes"][r["pass"]] = {"ratio": med(x), "ci95": C.boot_ci(x), "groups": x, "batch": r["batch"]}
            j = r["arms"].index(n)
            c["arms"][n]["ms"].append(med([sum(g["t"][j]) / 2 for g in r["groups"]]))


def versus(c, arm, base):
    """arm 对 base 快几倍，每遍一个数。同一批里测的直接比，不同批的经默认核换算。"""
    out = {}
    for r in rows["rotate"]:
        if r["cell"] == c["id"] and r["status"] == "ok" and arm in r["arms"] and base in r["arms"]:
            x, _ = ratios(r, base, arm)
            out[r["pass"]] = {"ratio": med(x), "ci95": C.boot_ci(x)}
    if not out and arm in c["arms"] and base in c["arms"]:
        for p in set(c["arms"][arm]["passes"]) & set(c["arms"][base]["passes"]):
            u, v = c["arms"][arm]["passes"][p], c["arms"][base]["passes"][p]
            out[p] = {"ratio": u["ratio"] / v["ratio"], "ci95": [u["ci95"][0] / v["ci95"][1], u["ci95"][1] / v["ci95"][0]], "across_batches": True}
    return out


def credit(vs, c):
    """认不认账：每一遍的区间下限都高过噪声带上沿，中位数都不低于 1.1。"""
    if not vs:
        return None
    good = all(x["ci95"][0] > c["noise_top"] and x["ratio"] >= NEED for x in vs.values())
    return "不稳" if c["shaky"] else "没差别" if not good else "认账" if len(vs) > 1 else "只有一遍"


for cid, c in cells.items():
    c["id"], c["default_ms"] = cid, med(c["default_ms"])
    c["noise_top"] = max(max(x["ci95"][1], 1 / x["ci95"][0]) for x in c["aa"])
    c["state"], c["drift"] = {n: C.mix(v) for n, v in c["state"].items()}, med(c["drift"]) if c["drift"] else None  # drift：一组里头一个默认核样本 ÷ 最后一个，离 1 远说明热身没热透
    each = lambda n: geo([x["ratio"] for x in c["arms"][n]["passes"].values()])
    blocks = {DEF: 1.0, **{n: each(n) for n in c["arms"] if not is_new(n) and sound(n)}}
    c["best_block"] = max(blocks, key=blocks.get)
    c["best_block_x"] = blocks[c["best_block"]]
    for n, x in c["arms"].items():
        x["x"], x["sound"] = each(n), sound(n)
        x["vs_default"] = {p: {k: v for k, v in y.items() if k != "groups"} for p, y in x["passes"].items()}
        x["credit_vs_default"] = credit(x["vs_default"], c)
        bases = {"vs_best_block": c["best_block"], **({"vs_base": a.base} if a.base and a.base != n else {})}
        for k, b in bases.items():
            v = x["vs_default"] if b == DEF else versus(c, n, b)
            x[k] = {"base": b, "passes": v, "x": geo([y["ratio"] for y in v.values()]) if v else None, "credit": credit(v, c)}
    for x in c["arms"].values():
        del x["passes"]
    new = {n: x["x"] for n, x in c["arms"].items() if is_new(n) and x["sound"]}
    c["best_new"] = max(new, key=new.get) if new else None

# ---- 停手线
lines = []
say = lambda s, ok=None: lines.append({"text": s, "ok": ok})


def line(x, state, need, yes, no):
    """一条线过没过：倍数够，而且认账。返回 (文字, 过没过)。"""
    ok = x >= need and state == "认账"
    return (yes if ok else no if x < need else f"倍数够了，但还没认账（{state}），先不写。"), ok


key64, key256 = cells.get(cell_id("h32k8d128", 32768, 64)), cells.get(cell_id("h32k8d128", 32768, 256))
if smoke:
    say("冒烟跑通，不下结论，速度数字都作废。")
elif not key64:
    say("还没测到 32/8/128、前缀 32768、新 token 64 这一格，停手线判不了。")
else:
    ms = key64["default_ms"]
    say(f"默认核，32/8/128、前缀 32768、新 token 64：{ms:.2f} 毫秒一层。" + ("前提成立（≥2.5）。" if ms >= 2.5 else "碰到停手线（≤1.5），提速这条线停。" if ms <= 1.5 else "在 1.5 和 2.5 之间，继续，但倍数要降调。"), ms > 1.5)
    n = key64["best_new"]
    if n:
        x = key64["arms"][n]
        y = x["vs_best_block"]
        t, ok = line(x["x"], x["credit_vs_default"], 2, "够写「提速」。", "不到 2 倍，不写「提速」。")
        say(f"同一格，最快的新核 {n}：对默认核 {x['x']:.2f} 倍（{x['credit_vs_default']}），{t}", ok)
        if y["x"]:
            t, ok = line(y["x"], y["credit"], 1.3, "过线（≥1.3）。", "不到 1.3 倍，只交参数表。")
            say(f"对扫参最好的默认（{y['base'].replace(DEF, '').strip() or '就是默认核'}）{y['x']:.2f} 倍（{y['credit']}），{t}", ok)
    else:
        say("这一格没有对错全过的新核。")
if not smoke and key256 and key256["best_new"]:
    n = key256["best_new"]
    y = key256["arms"][n]["vs_best_block"]
    if y["x"]:
        t, ok = line(y["x"], y["credit"], 1.2, "过线（≥1.2）。", "不到 1.2 倍，长一点的追问只写「改参数就够」。")
        say(f"新 token 256 那一格，最快的新核 {n} 对扫参最好的默认（{y['base'].replace(DEF, '').strip() or '就是默认核'}）{y['x']:.2f} 倍（{y['credit']}），{t}", ok)

notes = []
if smoke:
    notes.append("这是冒烟运行：只说明流程能跑、对错能查，所有速度数字都不能用。")
if ses.get("telemetry") == "none":
    notes.append("这台机器读不到频率和温度（" + C.why_blind(ses, health) + "）。每组前后都插了温度计小算子，差 5% 以上的组已作废。")
notes += C.clock_note([s for r in rows["noise"] + rows["rotate"] if r.get("status") == "ok" for s in r.get("arm_state") or [r]])
want = [cell_id(m, p, n) for m, p, ns in CELLS for n in ns]
if not smoke and (miss := [x for x in want if x not in cells]):
    notes.append(f"16 格里还有 {len(miss)} 格没测：" + "、".join(miss))
if not smoke and (cold := [(k, c["drift"]) for k, c in cells.items() if c["drift"] and abs(c["drift"] - 1) > 0.03]):
    notes.append("一组里头一个默认核样本和最后一个差 3% 以上的格子（热身没热透，对默认核的倍数会偏）：" + "、".join(f"{k} {(x - 1) * 100:+.0f}%" for k, x in cold))
once = [c["id"] for c in cells.values() if len({x["pass"] for x in c["aa"]} - {0}) < 2 and c["prefix"] <= 32768]
if not smoke and once and rows["rotate"]:
    notes.append(f"只测了一遍、没倒过来复测的有 {len(once)} 格，这些格子不算认账。")
if skew and not smoke:
    notes.append("默认核对默认核偏离 1.00 超过 2% 的（这些格子不算数）：" + "、".join(skew))
if any(c["shaky"] for c in cells.values()):
    notes.append("作废的组比有效的多、只供参考的格子：" + "、".join(k for k, c in cells.items() if c["shaky"]))
if rows["crash"]:
    notes.append("把进程弄崩过的：" + "、".join(f"{r['arm']}（{r['cell']}）" for r in rows["crash"]))
if (bad := [r for r in rows["compile"] if not r["ok"]]):
    notes.append("预编译失败：" + "；".join(f"{r['key']} {r['why'][:80]}" for r in bad[:6]))
if smoke is False and rows["sessions"]:
    notes.append("只有这一次开机的结果。换机器、换显卡体质的差别不在区间里，至少重新开机 3 次、方向一致才能写进结论。")
out = {"device": ses.get("device"), "dtype": ses.get("dtype"), "smoke": smoke, "notes": notes, "stop_lines": lines, "cells": cells, "judge": checks, "judge_failures": fails, "arms": arms, "health": health, "kernels": ses.get("kernels"), "raw": rows}
C.save(P("arms.json"), json.dumps(out, ensure_ascii=False))

d, L = ses.get("device") or {}, []
L.append(f"# 几个注意力内核放一起比：{d.get('name')}\n")
L += [f"- {n}" for n in notes] + [""]
L += ["## 结论\n"] + [f"- {x['text']}" for x in lines] + [""]
newest = [n for n in arms if is_new(n)]
tested = [n for n in newest if any(n in c["arms"] for c in cells.values())]
for n in tested if not smoke else []:
    cs = [c for c in cells.values() if n in c["arms"]]
    ok = [c for c in cs if c["arms"][n]["credit_vs_default"] == "认账"]
    slow = [c for c in cs if c["arms"][n]["x"] < 1]
    L.append(f"- {n}：{len(cs)} 格里 {len(ok)} 格比默认核快、认账，{len(slow)} 格变慢" + ("" if sound(n) else f"。**对错没全过（{len(fails[n])} 处），不能用**") + "。")
if tested and not smoke:
    L.append("")
if cells and not smoke:
    L += ["## 每格最快的新核\n", "只在对错全过的里面挑。倍数前一个是对默认核，后一个是对扫参最好的默认。\n"]
    for c in sorted(cells.values(), key=lambda c: (c["model"], -c["prefix"], c["new"])):
        n = c["best_new"]
        x = c["arms"][n] if n else None
        y = x and x["vs_best_block"]
        L.append(f"- 头维 {FOLLOW[c['model']][2]}、前缀 {c['prefix']}、新 token {c['new']}：默认 {c['default_ms']:.2f} ms；" + (f"{n} {x['x']:.2f}×（{x['credit_vs_default']}）、{y['x']:.2f}×（{y['credit']}）" if n and y["x"] else "没有"))
    L.append("")
if cells:
    L += ["## 逐格\n", "每格写「对默认核的倍数 / 对扫参最好的默认的倍数」。加粗的是认账的；「错」是对错没过；「~」是作废太多、不稳。都是两遍的几何平均。\n"]
    for m in dict.fromkeys(c["model"] for c in cells.values()):
        cs = sorted((c for c in cells.values() if c["model"] == m), key=lambda c: (c["prefix"], c["new"]))
        L += [f"**{FOLLOW[m][3]}**\n", "| 前缀 | 新 token | 默认核 ms | 噪声 | 扫参最好 | " + " | ".join(newest) + " |", "|" + "---|" * (5 + len(newest))]
        for c in cs:
            def cell(n):
                x = c["arms"].get(n)
                if not x:
                    return "—"
                y = x["vs_best_block"]["x"]
                t = f"{x['x']:.2f} / {y:.2f}" if y else f"{x['x']:.2f}"
                return ("**" + t + "**" if x["credit_vs_default"] == "认账" and x["sound"] else t) + ("" if x["sound"] else " 错") + ("~" if c["shaky"] else "")

            b = c["best_block"]
            L.append(f"| {c['prefix']} | {c['new']} | {c['default_ms']:.3f} | ±{(c['noise_top'] - 1) * 100:.1f}% | " + (f"{b.replace(DEF, '').strip()} {c['best_block_x']:.2f}×" if b != DEF else "就是默认") + " | " + " | ".join(cell(n) for n in newest) + " |")
        L.append("")
    if a.base:
        L += [f"**对 {a.base} 快几倍**\n"] + [f"- {c['id']}：" + "，".join(f"{n} {x['vs_base']['x']:.2f}×（{x['vs_base']['credit']}）" for n, x in c["arms"].items() if x.get("vs_base", {}).get("x")) for c in cells.values()] + [""]
if checks:
    L += ["## 对错\n", "均方根误差要 ≤ 比较对象的 1.2 倍，最大误差最多多 1 个 ULP。默认核和同精度的朴素实现比，其余的和默认核比。\n"]
    for n, x in checks.items():
        f = fails.get(n, [])
        L.append(f"- {n}：{x['cases']} 个用例" + ("全过" if not f else f"，**{len(f)} 个不过**") + (f"；最差的均方根误差 {x['worst_rmse_x']:.2f} 倍，最大误差差 {x['worst_max_over_ulp']:+.2f} ULP" if x["worst_rmse_x"] else "") + ("；例如 " + f[0]["case"] + "：" + str(f[0]["why"]) if f else ""))
    L.append("")
if cells:
    c = key64 or next(iter(cells.values()))
    L += [f"## 各臂启动了什么（{c['id']}）\n"]
    st = lambda n: "，".join(f"{u} {c['state'][n][k]:.0f} {w}" for k, u, w in (("sm_mhz", "核心", "MHz"), ("mem_mhz", "显存", "MHz"), ("power_w", "功耗", "W")) if c["state"].get(n, {}).get(k) is not None)
    if st(DEF):
        L.append(f"- 默认核跑的时候：{st(DEF)}")
    for n, g in c["programs"].items():
        L.append(f"- {n}" + (f"（跑的时候{st(n)}）" if st(n) else "") + "：" + "；".join(f"{x['kernel']} 网格 {'×'.join(map(str, x['grid']))}（{math.prod(x['grid'])} 组）" + "".join(f" {k}={v}" for k, v in x.items() if k in ("BLOCK_M", "BLOCK_N", "BM", "BN", "S", "SPLITS", "num_warps", "num_stages")) for x in g))
    L.append("")
src = [(n, x) for n, x in arms.items() if x.get("source") or x.get("label")]
if src:
    L += ["## 出处\n"] + [f"- {n}：{x.get('label') or ''}。{x.get('source') or ''}" for n, x in src] + [""]
if d:
    lim = (health or {}).get("limits", {})
    g = lambda k: f"{lim[k]['median']:.1f}" if lim.get(k, {}).get("median") else "没测到"
    L += ["## 机器\n", f"- {d['name']}，{d['arch']}，{d['cores']} 个核心单元，{d['memory_gb']} GB；驱动 {d['driver']}；{'ROCm' if d['platform'] == 'hip' else 'CUDA'} {d['runtime']}；torch {d['packages']['torch']}，triton {d['packages']['triton']}；精度 {ses.get('dtype')}"]
    if lim:
        L.append(f"- 实测：显存读 {g('vram_read_gb_s')} GB/s；矩阵乘 fp16 {g('matmul_fp16_tflops')}、bf16 {g('matmul_bf16_tflops')} TFLOPS；普通乘加 fp32 {g('fma_fp32_tflops')} TFLOPS")
    dis, tot = sum(c["discarded"] for c in cells.values()), sum(c["groups"] for c in cells.values())
    L.append(f"- 一共测了 {tot} 组，作废 {dis} 组。")
C.save(P("arms.md"), "\n".join(L) + "\n")

if a.merge:
    alls = [out] + [json.load(open(os.path.join(x, "arms.json"))) for x in a.merge]
    M = [f"# {len(alls)} 次开机放一起看\n"] + [f"- 第 {i + 1} 次：{x['device']['name']}，triton {x['device']['packages']['triton']}" for i, x in enumerate(alls)] + ["", "对默认核的倍数。方向一致、每次都认账的才算数。\n"]
    for cid in dict.fromkeys(k for x in alls for k in x["cells"]):
        for n in dict.fromkeys(n for x in alls for n in x["cells"].get(cid, {}).get("arms", {})):
            v = [x["cells"].get(cid, {}).get("arms", {}).get(n) for x in alls]
            v = [y for y in v if y]
            same = all(y["x"] >= NEED for y in v) or all(y["x"] < 1 for y in v)
            M.append(f"- {cid} {n}：" + "、".join(f"{y['x']:.2f}" for y in v) + ("，方向一致" if same and len(v) >= 3 else "，次数不够" if len(v) < 3 else "，方向不一致") + ("，每次都认账" if all(y["credit_vs_default"] == "认账" and y["sound"] for y in v) else ""))
    C.save(P("merged.md"), "\n".join(M) + "\n")
if not a.quiet:
    print("\n".join(L))
