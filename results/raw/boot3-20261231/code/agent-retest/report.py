"""把 time.jsonl 写成表。只看最近一次开机的；一格一格列，练习格另算几何平均。用法: report.py 结果目录"""
import json, math, os, re, sys
out = sys.argv[1]; rows = [json.loads(l) for l in open(os.path.join(out, "time.jsonl"), encoding="utf-8")]; rows = [r for r in rows if "t" in r]
if not rows: sys.exit("还没有测完的格")
rows = list({json.dumps(r["cell"]): r for r in rows if r["who"] == rows[-1]["who"]}.values()); mid = lambda xs: sorted(xs)[len(xs) // 2]
PRACTICE = [[[32, 8, 128], 32768, t, 1] for t in (16, 64, 256)]; order = [json.dumps(c) for c in PRACTICE]
rows.sort(key=lambda r: order.index(json.dumps(r["cell"])) if json.dumps(r["cell"]) in order else 9)
judged = [json.loads(l) for l in open(os.path.join(out, "judge.jsonl"), encoding="utf-8")]
mine = sorted({r["arm"] for r in judged if r["arm"].startswith("agent_")}); line = lambda xs: "| " + " | ".join(map(str, xs)) + " |"
x = lambda r, n: mid([g[0] / g[r["names"].index(n)] for g in r["t"]]) if n in r["names"] else None
who = {n: re.search(r'LABEL, CONFIGS, fwd = "([^"]+)"', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels", "arms", n + ".py"), encoding="utf-8").read())[1] for n in mine}
print(f"# 提速题换一次开机复测\n\n{rows[-1]['gpu']}，开机 {rows[-1]['boot']}，卡 {rows[-1]['card']}，测速脚本第 {rows[-1]['script']} 版，{rows[0]['time']} 到 {rows[-1]['time']}。倍数 = 默认内核的耗时 ÷ 它的耗时，百分数是追到这一格现成最强内核的几成。\n")
print(line(["格子", "默认（毫秒）", *who.values(), "默认换到最好的块", "我们的块表", "现成最强"])); print("|" + "---|" * (len(mine) + 5)); got = {n: [] for n in mine}; top = []
for r in rows:
    (H, KH, D), p, t, b = r["cell"]; known = {n: x(r, n) for n in r["names"][2:] if n not in mine and r["numeric"][n]["ok"]}; best = max(known, key=known.get); block = max((n for n in known if n.startswith("默认核")), key=known.get, default="")
    in3 = json.dumps(r["cell"]) in order; top += [known[best]] * in3
    for n in mine: got[n] += [x(r, n)] * in3
    print(line([f"{H}/{KH}/{D}，历史 {p}，新 {t}" + f"，{b} 个请求" * (b > 1) + "（留出）" * (not in3) + "" * r["counts"] + "【不稳，不算数】" * (not r["counts"]), f"{mid([g[0] for g in r['t']]):.3f}", *(f"{x(r, n):.2f} 倍，{x(r, n) / known[best]:.0%}" if x(r, n) else "对错没过，不计时" if n not in r["numeric"] else "对错没过：" + r["numeric"][n]["why"][:40] for n in mine),
                f"{known[block]:.2f} 倍（{block[4:]}）" if block else "", f"{known.get('own_blocks', 0):.2f} 倍", f"{known[best]:.2f} 倍（{best}）"]))
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)); print()
for n in mine:
    js = [r for r in judged if r["arm"] == n and r["how"] is None]
    print(f"- {who[n]}：{len(js)} 个用例过 {sum(r['ok'] is True for r in js)} 个。" + (f"3 个练习格几何平均 {geo(got[n]):.2f} 倍，是现成最强的 {geo([a / b for a, b in zip(got[n], top)]):.0%}。" if len(got[n]) == 3 and all(got[n]) else "练习格没测全。"))
