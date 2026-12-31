#!/usr/bin/env python3
"""把计时记录汇成表：每一格快几倍，算「快」还是「打平」。判法先写死在 PROTOCOL.md，这里照着算。

  python bench/summary.py 第二次开机/time.jsonl 第三次开机/time.jsonl     几次开机的记录一起给

对手不吃亏，都是现场挑最快的：
  默认最好档  SGLang 默认核，原样和换过块参数、去掉提示的几组里最快的
  现成最强    SGLang 自带切段核、vLLM 切段核（静态表、加段、自动调优的全部候选）、FlagGems 里最快的
  vLLM 两列   内核是同一份，只比块表：一列对它的静态表，一列对它自动调优的全部候选里最快的
倍数是每组自己除完再取中位数，方括号里是中位数的 95% 区间（按次序统计量算，16 组就是排第 4 到第 13 的两个数）。
一次开机里，中位数到 1.1、区间下沿又高过这一格默认核自己比自己的最大值，才是「快」；反过来是「慢」；其余「打平」。
合起来看：几次开机都是「快」才写「快」，有一次「慢」就写「慢」，倍数写最低的那次。只开机一次不算成绩。
hk-dsl 只当对照：误差没全过线，缓存布局也不同。"""
import json
import math
import sys

DEFAULT = lambda n: n == "默认核" or n.startswith("默认核 ")
READY = lambda n: n.split()[0] in ("sgl_splitkv", "vllm_segmented", "flaggems_packed")
KEYS = ("对默认原样", "对默认最好档", "对现成最强", "对 vLLM 静态表", "对 vLLM 自动调优")
mid = lambda xs: sorted(xs)[round((len(xs) - 1) / 2)]  # 和 time_arms.py 里取中位数的办法一样
say = lambda x: str(x) if isinstance(x, int) else "+".join(map(str, x))


def span(xs):
    """中位数的 95% 区间：真中位数落在这两个次序统计量外面的概率不超过 5%。"""
    n, k = len(xs), 0
    while 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n <= 0.05: k += 1
    return sorted(xs)[max(k - 1, 0)], sorted(xs)[min(n - k, n - 1)]


def read(r):
    """一格一次开机的记录变成一行要用的数。"""
    at = {n: i for i, n in enumerate(r["names"])}
    best = lambda ok: min(((mid([g[i] for g in r["t"]]), n) for n, i in at.items() if ok(n)), default=None)
    us, plain, dft, ready, hk = (best(ok) for ok in (lambda n: n == "auto", lambda n: n == "默认核", DEFAULT, READY, lambda n: n == "hk_dsl"))
    if not us: return None  # 分派那条没过数值这一关，这格没有成绩
    aa = [g[0] / g[1] for g in r["t"]]

    def versus(n):
        x = [g[at[n]] / g[at["auto"]] for g in r["t"]]
        m, (lo, hi) = mid(x), span(x)
        return m, lo, hi, "快" if m >= 1.1 and lo > max(aa) else "慢" if m <= 1 / 1.1 and hi < min(aa) else "打平"
    tuned = best(lambda n: n.startswith("vllm_segmented TRY="))
    return {"us": us, "plain": plain, "dft": dft, "ready": ready, "hk": hk, **{k: versus(n) for k, n in zip(KEYS, ("默认核", dft[1], ready[1], "vllm_segmented", tuned and tuned[1])) if n in at}}


def main():
    rows = [r for p in sys.argv[1:] for l in open(p, encoding="utf-8") if '"t"' in l for r in [json.loads(l)] if r.get("counts")]
    rows = list({(json.dumps(r["cell"]), r["boot"]): r for r in rows}.values())  # 同一次开机里一格只留最后一条
    cells, line = {}, lambda xs: print("| " + " | ".join(xs) + " |")
    for r in rows: cells.setdefault(json.dumps(r["cell"]), []).append(r)
    name = lambda x: f"{x[0]:.3f}" + ("" if x[1] in ("默认核", "auto", "hk_dsl") else f"（{x[1].replace('默认核 ', '')}）") if x else ""
    print("每层毫秒。一次开机一行。\n")
    line(["组", "查询头/KV 头/头维", "历史", "新 token", "请求", "开机", "自比", "默认原样", "默认最好档", "现成最强", "我们选的", "对默认最好档", "对现成最强", "hk-dsl（对照）"])
    print("|" + "---|" * 14)
    every = []
    for rs in cells.values():
        got = []
        for r in rs:
            (m, p, t, b), x = r["cell"], read(r)
            head = [r.get("set", ""), "/".join(map(str, m)), say(p), say(t), str(b)]
            if not x: line(head + [r["boot"], str(r["aa"]), "我们选的没过数值这一关"] + [""] * 6); continue
            got.append(x)
            line(head + [r["boot"], str(r["aa"]), name(x["plain"]), name(x["dft"]), name(x["ready"]), name(x["us"])] + ["{:.2f} [{:.2f}, {:.2f}] {}".format(*x[k]) for k in KEYS[1:3]] + [name(x["hk"])])
        if got: every.append((head, len(got), {k: (min(x[k][0] for x in got), "慢" if any(x[k][3] == "慢" for x in got) else "快" if all(x[k][3] == "快" for x in got) else "打平") for k in KEYS if all(k in x for x in got)}))
    print(f"\n合起来看，倍数是几次开机里最低的那次{'' if all(n > 1 for _, n, _ in every) else '（有的格只开机一次，不算成绩）'}：\n")
    line(["组", "查询头/KV 头/头维", "历史", "新 token", "请求", *KEYS])
    print("|" + "---|" * 10)
    for head, _, v in every: line(head + ["{:.2f} {}".format(*v[k]) if k in v else "" for k in KEYS])
    for s in "AB":
        v = [v for head, _, v in every if head[0] == s]
        if v: print(f"\n{s} 组 {len(v)} 格：" + "；".join(f"{k}，几何平均 {math.exp(sum(math.log(x[k][0]) for x in v) / len(v)):.2f} 倍，最差 {min(x[k][0] for x in v):.2f} 倍，" + "、".join(f"{w} {sum(x[k][1] == w for x in v)} 格" for w in ("快", "打平", "慢")) for k in KEYS if all(k in x for x in v)))


if __name__ == "__main__":
    main()
