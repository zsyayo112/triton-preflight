#!/usr/bin/env python3
"""两项改动放进同一个 SGLang 服务：分段注意力（ttft_switch 插件）和小批次线性层（linear_switch 插件）一起装，两个开关各拨各的。
量一次完整的请求：历史已经在缓存里，新来 64 个 token，答 --steps 个。看首 token 多久、之后每个 token 多久、总共多久。
总时间的比例和答多长有关，所以前两个数一定要一起给，读的人能按自己的长度算。

  python both.py --attn attn-headroom目录 --linear linear-confirm目录 --table 封存的table.json --model 模型目录 --out 结果目录

六条臂，同一轮里各来一次，次序随机：
  原样            两处都用 SGLang 自己的
  原样（再测）    同上，自己和自己比当噪声
  只改设置        默认注意力内核换块（64 个新 token 以内用 32×64、4 个波），线性层只垫行。不写新内核能拿到的都给它
  只换注意力      分派表选的分段内核，线性层原样
  只换线性层      注意力原样，线性层用新内核
  两项都换
每条臂的新 token 里，头一个各不相同，别的 63 个相同：这样缓存正好命中到历史结尾，前一条臂的回答不会被下一条拿来用。所以六条臂的题不是一字不差，这里不比回答。
不算数的：缓存没命中到历史结尾、换上的内核有一次退回默认、原样自比的总时间偏 2% 以上。图捕获关着，和另外两项测试一样。
退出码 0 是测完了，1 是服务没起来或中途倒了，2 是有一轮不算数"""
import argparse
import importlib.util
import json
import os
import random
import signal
import statistics as st
import sys
import threading
import time

import numpy as np

ARMS = [("原样", 0, 0), ("原样（再测）", 0, 0), ("只改设置", 1, 1), ("只换注意力", 2, 0), ("只换线性层", 0, 2), ("两项都换", 2, 2)]
KERNELS = [[[64, {"BLOCK_M": 32, "BLOCK_N": 64, "num_warps": 4}], [None, None]], [[None, {"dispatch": 1}]]]  # 注意力开关拨到 1、2 时各用什么


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def board(name, size, out):
    """一块共享的开关。放内存盘，服务进程和这里看的是同一份。"""
    p = os.path.join("/dev/shm" if os.access("/dev/shm", os.W_OK) else out, f"{name}_{os.getpid()}.bin")
    np.zeros(size, dtype=np.int64).tofile(p)
    return p, np.memmap(p, dtype=np.int64, mode="r+", shape=(size,))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("attn", "linear", "table", "model", "out"): ap.add_argument("--" + x, required=True)
    ap.add_argument("--best", default="垫行")
    ap.add_argument("--cells", default="32768:64,8192:64", help="历史:新 token，逗号隔开")
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--port", type=int, default=30037)
    ap.add_argument("--boot", type=int, default=300, help="起服务最多等几秒")
    ap.add_argument("--minutes", type=float, default=9, help="服务起来以后最多测几分钟")
    ap.add_argument("--server-args", default=os.environ.get("SERVER_ARGS", ""))
    ap.add_argument("--layers", type=int, default=36)
    a = ap.parse_args()
    a.attn, a.linear, a.table, a.out = map(os.path.abspath, (a.attn, a.linear, a.table, a.out))
    cells = [tuple(map(int, c.split(":"))) for c in a.cells.split(",")]
    a.history = max(h for h, _ in cells)  # 起服务的那份代码按它定缓存多大
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    SV, TS = load("linear_serve", a.linear + "/serve/serve.py"), load("ttft_switch_fields", a.attn + "/plugin/ttft_switch.py")
    lp, L = board("both_linear", 64, a.out)
    ap_, A = board("both_attn", TS.SIZE, a.out)
    run, log = int(time.time()), os.path.join(a.out, "both.jsonl")
    A[3] = run
    old = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
    env = {
        "PYTHONPATH": os.pathsep.join([a.attn + "/plugin", a.linear + "/serve/plugin", *old]), "KBENCH_CARD": SV.card(),
        "TTFT_SWITCH": ap_, "TTFT_ARMS": json.dumps(KERNELS), "TTFT_ARMS_DIR": a.attn + "/arms", "TTFT_PROBE": os.path.join(a.out, "attn_probe.jsonl"),
        "LINEAR_SWITCH": lp, "LINEAR_KERNELS": a.linear + "/kernels", "LINEAR_TABLE": a.table, "LINEAR_BEST": a.best, "LINEAR_NOTE": os.path.join(a.out, "linear_note.jsonl"),
    }
    ids, rng = SV.words(a.model, a.history + 40000), random.Random(run)
    hist, rest = ids[: a.history], ids[a.history:]
    if len(rest) < 4096: print(f"题面只有 {len(ids)} 个 token，不够"); return 1
    heads = {h: {hist[h]} if h < len(hist) else {rest[0]} for h, _ in cells}  # 接在每种历史后面用过的头一个 token
    s, rows, n = SV.Server(a, env), [], 0

    def fresh(h):
        while (t := rng.randrange(1000, 50000)) in heads[h]: pass
        heads[h].add(t)
        return t

    def send(arm, h, tail, steps):
        """拨好两个开关，发一个请求。返回时间，和这一趟两边各走了哪条路几次。"""
        nonlocal n
        name, am, lm = arm
        time.sleep(0.1)  # SGLang 答完会多算一步，等它算完
        n += 1
        A[0], A[1], A[2], L[0] = am, 0, n, lm
        a0, l0 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]
        t, at, out, cached = s.ask(hist[:h] + [fresh(h)] + tail, steps)
        time.sleep(0.02)
        a1, l1 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]
        A[0] = L[0] = 0
        first, last = at[0], at[-1]
        steps, took = last[1] - first[1], last[0] - first[0]  # 首 token 之后又出了几个、用了多久
        return {
            "arm": name, "ttft_ms": round((first[0] - t) * 1e3, 3), "total_ms": round((last[0] - t) * 1e3, 3), "steps": steps, "step_ms": round(took / steps * 1e3, 3) if steps else None, "n_out": last[1], "cached": cached,
            "attn": dict(zip(("一共", "换上了", "不支持", "报错", "表里写着原样"), (y - x for x, y in zip(a0, a1)))), "linear": dict(zip(("原样", "只改设置", "新内核", "退回"), (y - x for x, y in zip(l0, l1)))),
        }

    def fine(r, h, am, lm):
        """这一条算不算数。空的就是算。"""
        w = []
        if r["cached"] != h: w.append(f"缓存命中 {r['cached']}，不是 {h}")
        if am and r["attn"]["换上了"] < a.layers or r["attn"]["不支持"] or r["attn"]["报错"]: w.append(f"注意力没全换上 {r['attn']}")
        k = ("原样", "只改设置", "新内核")[lm]
        if r["linear"]["退回"] or any(v for x, v in r["linear"].items() if x not in (k, "退回")) or not r["linear"][k]: w.append(f"线性层没走对 {r['linear']}")
        return w

    code = 0
    try:
        if not s.wait(a.boot): print("服务没起来，最后几行：\n" + "\n".join(s.lines()[-25:]), flush=True); return 1
        print(f"服务起来了，用了 {time.time() - s.t0:.0f} 秒；垫过的权重 {int(L[12])} 份", flush=True)
        end = time.time() + a.minutes * 60
        cut = lambda t: (lambda i: rest[i: i + t - 1])(rng.randrange(len(rest) - t))
        t0 = time.time(); send(ARMS[0], a.history, cut(64), 1); print(f"历史种进缓存，用了 {time.time() - t0:.0f} 秒", flush=True)
        for h, t in cells:
            for arm in ARMS:
                for _ in range(2): r = send(arm, h, cut(t), 4)  # 每条先走两遍，内核载进来
                if w := fine(r, h, *arm[1:]): print(f"预热 历史 {h} {arm[0]}：{'；'.join(w)}", flush=True)
        for k, (h, t) in ((k, c) for k in range(a.rounds) for c in cells):  # 两格轮着来：时间不够时，两格的轮数最多差一轮
            if time.time() > end: print(f"时间到，停在第 {k + 1} 轮、历史 {h} 那格", flush=True); break
            tail, got = cut(t), []
            for pos, arm in enumerate(rng.sample(ARMS, len(ARMS))):
                r = send(arm, h, tail, a.steps)
                got.append({"run": run, "history": h, "new": t, "round": k, "pos": pos, **r, "bad": fine(r, h, *arm[1:])})
            with open(log, "a", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got)
            rows += got
    except Exception as e:  # 答到一半断开时，封存的 ask() 会抛 KeyError 之类，不只是 Dead；都接住，测完的几轮照样汇总
        print(f"服务出事了：{type(e).__name__}: {e}\n" + "\n".join(s.lines()[-15:]), flush=True); code = 1
    finally:
        s.stop()
        for p in (lp, ap_): os.remove(p)
    return table(rows, a) or code


def table(rows, a):
    """汇总。每轮自己除完，再取各轮中位数。"""
    out, code = ["## 两项改动放在同一个服务里（一次开机，图捕获关着）", ""], 0
    for h, t in dict.fromkeys((r["history"], r["new"]) for r in rows):
        g = {}
        for r in rows:
            if (r["history"], r["new"]) == (h, t): g.setdefault(r["round"], {})[r["arm"]] = r
        full = [x for x in g.values() if len(x) == len(ARMS)]
        good = [x for x in full if not any(r["bad"] for r in x.values())]
        if len(good) < len(full): code = 2; out.append(f"- 有 {len(full) - len(good)} 轮不算数：" + "；".join(sorted({w for x in full for r in x.values() for w in r["bad"]})))
        if not good: out.append(f"- 历史 {h} 新 {t}：没有能用的一轮"); continue
        med = lambda arm, key: st.median(x[arm][key] for x in good)
        rel = lambda x, y, key: st.median(q[x][key] / q[y][key] for q in good)
        self_ = rel("原样（再测）", "原样", "total_ms")
        out.append(f"### 历史 {h}，新 {t}，答 {a.steps} 个，{len(good)} 轮；原样自比（总时间）{self_:.3f}" + ("，**偏 2% 以上，不算数**" if abs(self_ - 1) > 0.02 else ""))
        if abs(self_ - 1) > 0.02: code = 2
        for name, *_ in ARMS:
            out.append(f"- {name}：首 token {med(name, 'ttft_ms'):.1f} 毫秒，之后每个 token {med(name, 'step_ms'):.2f} 毫秒，答完 {a.steps} 个总共 {med(name, 'total_ms'):.0f} 毫秒" + ("" if name.startswith("原样") else f"；总时间是原样的 {rel(name, '原样', 'total_ms'):.3f}，是只改设置的 {rel(name, '只改设置', 'total_ms'):.3f}"))
        out.append("")
    text = "\n".join(out)
    open(os.path.join(a.out, "both.md"), "w", encoding="utf-8").write(text + "\n")
    print(text, flush=True)
    return code


if __name__ == "__main__": sys.exit(main())
