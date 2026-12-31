#!/usr/bin/env python3
"""几个会话的请求同时到达时，两项改动各带来多少。both.py 只量过一次一个请求，这里补上 4 个和 8 个。

服务、两个插件、内核、参数表都和 both.py 用的是同一份。每个会话有自己的一段历史（互不相同，都已经在缓存里），新来 64 个 token，答 --steps 个；N 个会话的请求在同一时刻发出。

  python conc.py --both both.py --attn attn-headroom目录 --linear linear目录 --table 封存的table.json --model 模型目录 --out 结果目录

四种走法，同一轮、同一个并发数里各来一次，次序随机：原样、原样（再测）、只改设置、两项都换。同一轮里四种走法用同一批新 token，只有头一个不同，好让缓存正好命中到历史结尾。
每一批记：每个请求的首 token 和之后每个 token 的耗时；从发出到这一批全部答完用了多久，总吞吐 = 这一批答出的 token 数 ÷ 它；这一批分了几次预填充。
不算数的：有请求没命中到历史结尾、内核没走对、原样自比的总时间偏 2% 以上。图捕获关着。
退出码 0 是测完了，1 是服务没起来或中途倒了，2 是有一格不算数"""
import argparse, http.client, importlib.util, json, os, random, signal, statistics as st, sys, threading, time

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for x in ("both", "attn", "linear", "table", "model", "out"): ap.add_argument("--" + x, required=True)
ap.add_argument("--best", default="垫行"); ap.add_argument("--n", default="1,4,8", help="同时几个请求"); ap.add_argument("--prefix", type=int, default=8192); ap.add_argument("--new", type=int, default=64); ap.add_argument("--steps", type=int, default=96)
ap.add_argument("--rounds", type=int, default=6); ap.add_argument("--port", type=int, default=30037); ap.add_argument("--boot", type=int, default=300); ap.add_argument("--minutes", type=float, default=10); ap.add_argument("--layers", type=int, default=36); ap.add_argument("--server-args", default="")
a = ap.parse_args(); a.both, a.attn, a.linear, a.table, a.out = map(os.path.abspath, (a.both, a.attn, a.linear, a.table, a.out)); NS = [int(x) for x in a.n.split(",")]; H = a.prefix; os.makedirs(a.out, exist_ok=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
spec = importlib.util.spec_from_file_location("both", a.both); B = importlib.util.module_from_spec(spec); spec.loader.exec_module(B)
ARMS = [x for x in B.ARMS if x[0] in ("原样", "原样（再测）", "只改设置", "两项都换")]; assert len(ARMS) == 4
SV, TS = B.load("linear_serve", a.linear + "/serve/serve.py"), B.load("ttft_switch_fields", a.attn + "/plugin/ttft_switch.py")
lp, L = B.board("conc_linear", 64, a.out); ap_, A = B.board("conc_attn", TS.SIZE, a.out); run, log = int(time.time()), os.path.join(a.out, "conc.jsonl"); A[3] = run
env = {
    "PYTHONPATH": os.pathsep.join([a.attn + "/plugin", a.linear + "/serve/plugin", *(x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x)]), "KBENCH_CARD": SV.card(),
    "TTFT_SWITCH": ap_, "TTFT_ARMS": json.dumps(B.KERNELS), "TTFT_ARMS_DIR": a.attn + "/arms", "TTFT_PROBE": os.path.join(a.out, "attn_probe.jsonl"),
    "LINEAR_SWITCH": lp, "LINEAR_KERNELS": a.linear + "/kernels", "LINEAR_TABLE": a.table, "LINEAR_BEST": a.best, "LINEAR_NOTE": os.path.join(a.out, "linear_note.jsonl"),
}
top = max(NS); ids, rng = SV.words(a.model, top * H + 40000), random.Random(run); hist, rest = [ids[i * H: (i + 1) * H] for i in range(top)], ids[top * H:]
a.history = top * H + 16384  # 起服务的那份代码按它定缓存放多少：全部历史，再留出几轮回答的位置，历史才不会被挤出去
used = [set() for _ in range(top)]; s, rows, n, code = SV.Server(a, env), [], 0, 0


def fresh(i):
    while (t := rng.randrange(1000, 50000)) in used[i]: pass
    used[i].add(t); return t


def together(asks, n_out):
    """连接先建好、请求体先编好，等齐了一起发。返回每个请求的 (发出的时刻, [(时刻, 一共出了几个)], 命中的缓存数)"""
    body = [json.dumps({"input_ids": x, "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True}, "stream": True}).encode() for x in asks]
    gate, got, bad = threading.Barrier(len(asks)), [None] * len(asks), []

    def one(i):
        c, at, d = http.client.HTTPConnection("127.0.0.1", s.port, timeout=300), [], {}
        try:
            c.connect(); gate.wait(30); t = time.perf_counter(); c.request("POST", "/generate", body[i], {"Content-Type": "application/json"}); r = c.getresponse()
            if r.status != 200: raise SV.Dead(f"返回 {r.status}：{r.read()[:300]!r}")
            while line := r.readline():
                if line.startswith(b"data:") and b"[DONE]" not in line: now, d = time.perf_counter(), json.loads(line[5:]); at.append((now, d["meta_info"]["completion_tokens"]))
            got[i] = (t, at, d["meta_info"].get("cached_tokens"))
        except Exception as e: bad.append(e); gate.abort()
        finally: c.close()
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(asks))]; [t.start() for t in ts]; [t.join() for t in ts]
    if bad: raise bad[0]
    return got


def send(arm, k, tails, steps):
    """拨好两个开关，k 个会话一起发。返回这一批的时间，和两边各走了哪条路几次"""
    global n
    name, am, lm = arm; time.sleep(0.1); n += 1; A[0], A[1], A[2], L[0] = am, 0, n, lm
    a0, l0 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]; got = together([hist[i] + [fresh(i)] + tails[i] for i in range(k)], steps); time.sleep(0.05)
    a1, l1 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]; A[0] = L[0] = 0
    d, m = dict(zip(("一共", "换上了", "不支持", "报错", "表里写着原样"), (y - x for x, y in zip(a0, a1)))), dict(zip(("原样", "只改设置", "新内核", "退回"), (y - x for x, y in zip(l0, l1))))
    want, bad = ("原样", "只改设置", "新内核")[lm], []; t0, t1 = min(t for t, *_ in got), max(at[-1][0] for _, at, _ in got)
    if miss := [c for *_, c in got if c != H]: bad.append(f"缓存命中 {miss}，不是 {H}")
    if am and d["换上了"] < a.layers or not am and d["换上了"] or d["不支持"] or d["报错"]: bad.append(f"注意力没走对 {d}")
    if not m[want] or any(v for x, v in m.items() if x != want): bad.append(f"线性层没走对 {m}")
    first, each = [round((at[0][0] - t) * 1e3, 3) for t, at, _ in got], [round((at[-1][0] - at[0][0]) / max(1, at[-1][1] - at[0][1]) * 1e3, 3) for _, at, _ in got]; out = sum(at[-1][1] for _, at, _ in got)
    return {"arm": name, "ttft_ms": first, "step_ms": each, "wall_ms": round((t1 - t0) * 1e3, 3), "spread_ms": round((max(t for t, *_ in got) - t0) * 1e3, 3), "n_out": out, "tok_s": round(out / (t1 - t0), 3), "prefills": d["一共"] / a.layers, "attn": d, "linear": m, "bad": bad}


try:
    if not s.wait(a.boot): print("服务没起来，最后几行：\n" + "\n".join(s.lines()[-25:]), flush=True); sys.exit(1)
    print(f"服务起来了，用了 {time.time() - s.t0:.0f} 秒；垫过的权重 {int(L[12])} 份", flush=True); end = time.time() + a.minutes * 60
    cut = lambda: (lambda i: rest[i: i + a.new - 1])(rng.randrange(len(rest) - a.new)); t0 = time.time()
    for i in range(top): used[i] |= {hist[i][0]}; s.ask(hist[i] + [fresh(i)] + cut(), 1)
    print(f"{top} 段历史种进缓存，用了 {time.time() - t0:.0f} 秒", flush=True)
    for k in NS:
        for arm in ARMS:
            for _ in range(2): r = send(arm, k, [cut() for _ in range(k)], 6)  # 预热：每种走法、每个并发数先走两遍，内核载进来
            if r["bad"]: print(f"预热 {k} 个 {arm[0]}：{'；'.join(r['bad'])}", flush=True)
    for q in range(a.rounds):
        for k in rng.sample(NS, len(NS)):
            if time.time() > end: print(f"时间到，停在第 {q + 1} 轮、{k} 个", flush=True); break
            tails, got = [cut() for _ in range(k)], []
            for pos, arm in enumerate(rng.sample(ARMS, len(ARMS))): got.append({"run": run, "n": k, "history": H, "new": a.new, "round": q, "pos": pos, **send(arm, k, tails, a.steps)})
            with open(log, "a", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got)
            rows += got
except Exception as e:
    print(f"服务出事了：{type(e).__name__}: {e}\n" + "\n".join(s.lines()[-15:]), flush=True); code = 1
finally:
    s.stop(); [os.remove(p) for p in (lp, ap_)]

med, out = st.median, [f"## 几个请求同时到达（一次开机，图捕获关着；历史 {H:,}，新 {a.new}，每个请求答 {a.steps} 个）", ""]
for k in NS:
    g = {}
    for r in rows:
        if r["n"] == k: g.setdefault(r["round"], {})[r["arm"]] = r
    full = [x for x in g.values() if len(x) == len(ARMS)]; good = [x for x in full if not any(r["bad"] for r in x.values())]
    if len(good) < len(full): code = code or 2; out.append(f"- {k} 个：有 {len(full) - len(good)} 轮不算数：" + "；".join(sorted({w for x in full for r in x.values() for w in r["bad"]}))[:800])
    if not good: out.append(f"- {k} 个：没有能用的一轮"); code = code or 2; continue
    rel = lambda x, y, key="wall_ms": [q[x][key] / q[y][key] for q in good]; me = med(rel("原样（再测）", "原样"))
    if abs(me - 1) > 0.02: code = code or 2
    out += [f"### 同时 {k} 个，{len(good)} 轮；原样自比（总时间）{me:.3f}" + ("，**偏 2% 以上，不算数**" if abs(me - 1) > 0.02 else ""), "", "| 走法 | 首 token 中位（毫秒） | 首 token 最慢 | 之后每个 token | 全部答完 | 总吞吐（token/秒） | 总时间 ÷ 原样 | 总时间 ÷ 只改设置 | 预填充几次 |", "|---|---|---|---|---|---|---|---|---|"]
    for name, *_ in ARMS:
        v, w = rel(name, "原样"), rel(name, "只改设置"); c = lambda f: med(f(x[name]) for x in good)
        out.append(f"| {name} | {c(lambda r: med(r['ttft_ms'])):.1f} | {c(lambda r: max(r['ttft_ms'])):.1f} | {c(lambda r: med(r['step_ms'])):.2f} | {c(lambda r: r['wall_ms']):.0f} | {c(lambda r: r['tok_s']):.1f} | {med(v):.3f} [{min(v):.3f}, {max(v):.3f}] | {med(w):.3f} [{min(w):.3f}, {max(w):.3f}] | {c(lambda r: r['prefills']):g} |")
    out.append("")
text = "\n".join(out); open(os.path.join(a.out, "conc.md"), "w", encoding="utf-8").write(text + "\n"); print(text, flush=True); sys.exit(code)
