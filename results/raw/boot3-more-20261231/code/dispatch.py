#!/usr/bin/env python3
"""查一个现象：历史 8,192、新来 64 个 token 时，注意力和线性层两项都换，首 token 比「两项各自省下的时间相加」要慢；历史 32,768 时正好相加。

服务、两个插件、内核、参数表都和 both.py 用的是同一份，这里只多读几个数。注意力插件给每次预填充的前向记着：
  cpu_ms  CPU 把这次前向的命令全发完用了多久（前后各读一次 perf_counter，中间不等显卡）
  gpu_ms  显卡从这次前向的头一个命令走到最后一个用了多久（一对 torch.cuda.Event），空等命令的时间也在里面
每个请求走两种量法：平时那种；「拆账」：先给显卡垫约 150 毫秒的活，CPU 就能赶在前面把命令发完，这样 gpu_ms 是显卡净干活的时间，记成 split=1。拆账那几行的首 token 时间含垫的活，不能用。

  python dispatch.py --both both.py --attn attn-headroom目录 --linear linear目录 --table 封存的table.json --model 模型目录 --out 结果目录

判断（先写好再测）：历史 8,192、两项都换时，平时的 cpu_ms 不低于 gpu_ms 的 90%，而且拆账的 gpu_ms 不高于平时 gpu_ms 的 90%，才写「CPU 下发命令成为瓶颈」；差一条就只写有这个现象，原因没有查明。
退出码 0 是测完了，1 是服务没起来或中途倒了，2 是有一行不算数"""
import argparse, importlib.util, json, os, random, signal, statistics as st, sys, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for x in ("both", "attn", "linear", "table", "model", "out"): ap.add_argument("--" + x, required=True)
ap.add_argument("--best", default="垫行"); ap.add_argument("--cells", default="8192:64,32768:64"); ap.add_argument("--rounds", type=int, default=6); ap.add_argument("--port", type=int, default=30037)
ap.add_argument("--boot", type=int, default=300); ap.add_argument("--minutes", type=float, default=5); ap.add_argument("--layers", type=int, default=36); ap.add_argument("--server-args", default="")
a = ap.parse_args(); a.both, a.attn, a.linear, a.table, a.out = map(os.path.abspath, (a.both, a.attn, a.linear, a.table, a.out))
cells = [tuple(map(int, c.split(":"))) for c in a.cells.split(",")]; a.history = max(h for h, _ in cells); os.makedirs(a.out, exist_ok=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
spec = importlib.util.spec_from_file_location("both", a.both); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
ARMS = [x for x in B.ARMS if x[0] in ("原样", "只换注意力", "只换线性层", "两项都换")]; assert len(ARMS) == 4
SV, TS = B.load("linear_serve", a.linear + "/serve/serve.py"), B.load("ttft_switch_fields", a.attn + "/plugin/ttft_switch.py")
lp, L = B.board("dispatch_linear", 64, a.out); ap_, A = B.board("dispatch_attn", TS.SIZE, a.out); run, log = int(time.time()), os.path.join(a.out, "dispatch.jsonl"); A[3] = run
env = {
    "PYTHONPATH": os.pathsep.join([a.attn + "/plugin", a.linear + "/serve/plugin", *(x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x)]), "KBENCH_CARD": SV.card(),
    "TTFT_SWITCH": ap_, "TTFT_ARMS": json.dumps(B.KERNELS), "TTFT_ARMS_DIR": a.attn + "/arms", "TTFT_PROBE": os.path.join(a.out, "attn_probe.jsonl"),
    "LINEAR_SWITCH": lp, "LINEAR_KERNELS": a.linear + "/kernels", "LINEAR_TABLE": a.table, "LINEAR_BEST": a.best, "LINEAR_NOTE": os.path.join(a.out, "linear_note.jsonl"),
}
ids, rng = SV.words(a.model, a.history + 40000), random.Random(run); hist, rest = ids[: a.history], ids[a.history:]
heads = {h: {hist[h]} if h < len(hist) else {rest[0]} for h, _ in cells}; s, rows, n, code = SV.Server(a, env), [], 0, 0


def fresh(h):
    while (t := rng.randrange(1000, 50000)) in heads[h]: pass
    heads[h].add(t); return t


def send(arm, h, tail, split, steps=4):
    """拨好开关，发一个请求，读插件给这次预填充记下的数。多答 3 个：后面几步解码会把前面显卡的计时读出来"""
    global n
    name, am, lm = arm; time.sleep(0.15); n += 1; A[0], A[1], A[2], L[0] = am, split, n, lm
    a0, l0 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]; t, at, out, cached = s.ask(hist[:h] + [fresh(h)] + tail, steps); time.sleep(0.05)
    a1, l1 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]; A[0] = A[1] = L[0] = 0
    i = TS.HEAD + n % TS.ROWS * TS.WIDE; r = dict(zip(TS.FIELDS, (int(x) for x in A[i: i + TS.WIDE]))); ok = r["id"] == n
    d, m = dict(zip(("一共", "换上了", "不支持", "报错", "表里写着原样"), (y - x for x, y in zip(a0, a1)))), dict(zip(("原样", "只改设置", "新内核", "退回"), (y - x for x, y in zip(l0, l1))))
    k, bad = ("原样", "只改设置", "新内核")[lm], []
    if cached != h: bad.append(f"缓存命中 {cached}，不是 {h}")
    if am and d["换上了"] < a.layers or not am and d["换上了"] or d["不支持"] or d["报错"]: bad.append(f"注意力没走对 {d}")
    if not m[k] or any(v for x, v in m.items() if x != k): bad.append(f"线性层没走对 {m}")
    if not ok or r["calls"] != 1: bad.append(f"插件没有记全 {r}")
    return {"arm": name, "split": split, "ttft_ms": None if split else round((at[0][0] - t) * 1e3, 3), **{q + "_ms": round(r[q] / 1e3, 3) if ok else None for q in ("cpu", "gpu", "attn", "queued")}, "in_ms": round(r["at"] / 1e3 - t * 1e3, 3) if ok else None, "busy": r["busy"], "ahead": r["ahead"], "calls": r["calls"], "cached": cached, "attn": d, "linear": m, "bad": bad}


try:
    if not s.wait(a.boot): print("服务没起来，最后几行：\n" + "\n".join(s.lines()[-25:]), flush=True); sys.exit(1)
    print(f"服务起来了，用了 {time.time() - s.t0:.0f} 秒；垫过的权重 {int(L[12])} 份", flush=True); end = time.time() + a.minutes * 60
    cut = lambda t: (lambda i: rest[i: i + t - 1])(rng.randrange(len(rest) - t)); send(ARMS[0], a.history, cut(64), 0, 1)
    for h, t in cells:
        for arm in ARMS:
            for split in (0, 0, 1, 0): send(arm, h, cut(t), split)  # 预热：内核载进来，垫活的那段也先建好
    for k in range(a.rounds):
        for h, t in cells:
            if time.time() > end: print(f"时间到，停在第 {k + 1} 轮", flush=True); break
            tail, got = cut(t), []
            for pos, (arm, split) in enumerate(rng.sample([(x, y) for x in ARMS for y in (0, 1)], 8)): got.append({"run": run, "history": h, "new": t, "round": k, "pos": pos, **send(arm, h, tail, split)})
            with open(log, "a", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got)
            rows += got
except Exception as e:
    print(f"服务出事了：{type(e).__name__}: {e}\n" + "\n".join(s.lines()[-15:]), flush=True); code = 1
finally:
    s.stop(); [os.remove(p) for p in (lp, ap_)]

out, med = ["## 首 token 里，CPU 发命令和显卡干活各用多久（一次开机，图捕获关着，毫秒）", ""], st.median
if bad := sorted({w for r in rows for w in r["bad"]}): code = code or 2; out += ["- 不算数的：" + "；".join(bad)[:1500]]
for h, t in cells:
    g = {(q, x): [r for r in rows if r["history"] == h and r["arm"] == q and r["split"] == x and not r["bad"]] for q, *_ in ARMS for x in (0, 1)}
    if not all(g.values()): out.append(f"- 历史 {h}：有一格没有能用的数"); continue
    out += [f"### 历史 {h:,}，新 {t}", "", "| 走法 | 轮数 | 首 token | CPU 发完命令 | 显卡走完 | 显卡净干活（拆账） | CPU 发完 ÷ 显卡走完 | 净干活 ÷ 显卡走完 |", "|---|---|---|---|---|---|---|---|"]; T = {}
    for q, *_ in ARMS:
        x, y = g[q, 0], g[q, 1]; T[q] = med(r["ttft_ms"] for r in x); c, u, v = med(r["cpu_ms"] for r in x), med(r["gpu_ms"] for r in x), med(r["gpu_ms"] for r in y)
        out.append(f"| {q} | {len(x)}/{len(y)} | {T[q]:.1f} | {c:.1f} | {u:.1f} | {v:.1f} | {c / u:.2f} | {v / u:.2f} |")
        if q == "两项都换" and h == 8192: verdict = c >= 0.9 * u and v <= 0.9 * u
    out += ["", f"两项各自省下的时间相加，推算首 token {T['只换注意力'] + T['只换线性层'] - T['原样']:.1f}，实测 {T['两项都换']:.1f}。", ""]
    if h == 8192: out += ["按先写好的判断：" + ("两条都满足，写「CPU 下发命令成为瓶颈」。" if verdict else "没有同时满足，只写有这个现象，原因没有查明。"), ""]
text = "\n".join(out); open(os.path.join(a.out, "dispatch.md"), "w", encoding="utf-8").write(text + "\n"); print(text, flush=True); sys.exit(code)
