#!/usr/bin/env python3
"""探索，不参与任何停手线：开着解码图捕获，线性层的三种走法各起一次服务，量 1 路和 8 路解码每秒出几个 token。

图捕获会把当时走的内核固定下来，同一个服务里不能换，所以每种走法单独起服务。次序：原样 → 新核 → 只改设置 → 原样（再测）。
起服务、题面、换算法的插件都用 linear 包里定了稿的那几份，一个字没改；这里只去掉「--disable-decode-cuda-graph」。
镜像的说明提示这张卡上开图捕获可能卡死：任何一步超时就记下来、杀掉服务，接着试下一种。
用法: graph_try.py --linear <linear 包目录> --model <模型目录> --out <目录> [--rounds 4] [--boot 200] [--minutes 11]"""
import argparse, http.client, json, os, random, signal, sys, threading, time
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--linear", required=True); ap.add_argument("--model", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--rounds", type=int, default=4); ap.add_argument("--steps", type=int, default=96); ap.add_argument("--boot", type=int, default=200)
ap.add_argument("--minutes", type=float, default=11); ap.add_argument("--history", type=int, default=32768); ap.add_argument("--port", type=int, default=30037)
ap.add_argument("--server-args", default=os.environ.get("SERVER_ARGS", ""))
a = ap.parse_args(); a.linear = os.path.abspath(a.linear); os.makedirs(a.out, exist_ok=True)
sys.dont_write_bytecode = True; sys.path.insert(0, os.path.join(a.linear, "serve"))
import serve as V
V.FLAGS = [x for x in V.FLAGS if x != "--disable-decode-cuda-graph"]; assert "--disable-prefill-cuda-graph" in V.FLAGS and len(V.FLAGS) == 5, V.FLAGS
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
best = open(os.path.join(a.linear, "sealed", "best.txt"), encoding="utf-8").read().strip()
end, run, log = time.time() + a.minutes * 60, int(time.time()), os.path.join(a.out, "graph.jsonl")
put = lambda **r: (print(json.dumps({k: v for k, v in r.items() if k != "out"}, ensure_ascii=False), flush=True), open(log, "a", encoding="utf-8").write(json.dumps({"run": run, **r}, ensure_ascii=False) + "\n"))
ids = V.words(a.model, 40000); rng = random.Random(20261231)
def cut(n): i = rng.randrange(len(ids) - n); return [rng.randrange(1000, 50000)] + ids[i:i + n - 1]
ASKS = {(r, n): [cut(128) for _ in range(n)] for r in range(a.rounds) for n in (1, 8)}; WARM = {n: [cut(128) for _ in range(n)] for n in (1, 8)}  # 四次服务答同样的题


def ask(s, q, n_out, wait):
    """和 serve.py 的 ask 一样，只是等得短：wait 秒收不到东西就当卡住了"""
    body = json.dumps({"input_ids": q, "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True}, "stream": True}).encode()
    c, at, d = http.client.HTTPConnection("127.0.0.1", s.port, timeout=wait), [], {}
    try:
        c.connect(); c.request("POST", "/generate", body, {"Content-Type": "application/json"}); r = c.getresponse()
        if r.status != 200: raise V.Dead(f"返回 {r.status}")
        while line := r.readline():
            if line.startswith(b"data:") and b"[DONE]" not in line: d = json.loads(line[5:]); at.append((time.perf_counter(), d["meta_info"]["completion_tokens"]))
        if not at or at[-1][1] != n_out: raise V.Dead(f"断在半路，只收到 {at[-1][1] if at else 0} 个 token")
        return at, d["output_ids"]
    except (OSError, ValueError, KeyError, http.client.HTTPException) as e: raise V.Dead(f"{type(e).__name__}: {e}") from e
    finally: c.close()


def many(s, qs, n_out, wait=45):
    got, bad = [None] * len(qs), []
    def one(i):
        try: got[i] = ask(s, qs[i], n_out, wait)
        except V.Dead as e: bad.append(e)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(len(qs))]; [t.start() for t in ts]; [t.join() for t in ts]
    if bad: raise bad[0]
    return got


def speed(got):
    """都出了头一个 token 以后、头一个答完之前，一共每秒出几个。和 serve.py 的算法一样"""
    a0, a1 = max(at[0][0] for at, _ in got), min(at[-1][0] for at, _ in got)
    return 0 if a0 >= a1 else sum(max(c for t, c in at if t <= a1) - max(c for t, c in at if t <= a0) for at, _ in got) / (a1 - a0)


for arm, mode in (("原样", 0), ("新核", 2), ("只改设置", 1), ("原样（再测）", 0)):
    if end - time.time() < 100: put(arm=arm, what="没测", why="到点了"); continue
    sw_path = os.path.join("/dev/shm" if os.access("/dev/shm", os.W_OK) else a.out, f"graph_switch_{os.getpid()}.bin"); np.zeros(64, dtype=np.int64).tofile(sw_path)
    sw = np.memmap(sw_path, dtype=np.int64, mode="r+", shape=(64,)); sw[0] = mode; sw.flush()   # 起服务以前就拨好，图捕获时走的就是这一种
    env = {"PYTHONPATH": os.pathsep.join([a.linear + "/serve/plugin"] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]), "LINEAR_SWITCH": sw_path, "LINEAR_KERNELS": a.linear + "/kernels", "LINEAR_NOTE": os.path.join(a.out, "plugin.jsonl"), "LINEAR_BEST": best, "KBENCH_CARD": V.card(), "LINEAR_TABLE": a.linear + "/sealed/table.json"}
    s, t0 = V.Server(a, env), time.time()
    try:
        if not s.wait(min(a.boot, end - time.time())): put(arm=arm, what="服务没起来", sec=round(time.time() - t0), tail=s.lines()[-6:]); continue
        boot, went = round(time.time() - t0), [int(x) for x in sw[8:12]]; many(s, WARM[1], 8, 60); many(s, WARM[8], 8, 60)
        put(arm=arm, what="起来了", sec=boot, went_boot=went, padded=int(sw[12]))
        for r in range(a.rounds):
            for n in (1, 8):
                if end - time.time() < 25: break
                got = many(s, ASKS[r, n], a.steps); put(arm=arm, what="解码", n=n, round=r, tok_s=round(speed(got), 3), out=[o[:32] for _, o in got])
        put(arm=arm, what="走了几次", went=[int(x) for x in sw[8:12]])
    except Exception as e: put(arm=arm, what="卡住或出错", why=f"{type(e).__name__}: {e}"[:300], tail=s.lines()[-6:])  # 一种走法出什么错都记下来，接着试下一种
    finally:
        txt = s.lines(); on, off = sum("cuda graph: True" in l for l in txt), sum("Decode batch" in l and "cuda graph: False" in l for l in txt)
        put(arm=arm, what="日志", graph_on=on, decode_graph_off=off, capture=[l[:240] for l in txt if "apture" in l and "raph" in l][:4]); s.stop(); os.remove(sw_path)

rs = [r for r in map(json.loads, open(log, encoding="utf-8")) if r["run"] == run]; med = lambda v: float(np.median(v)); L = ["## 探索：开着解码图捕获，每种走法单独起服务", ""]
for n in (1, 8):
    by = {}
    for r in rs:
        if r["what"] == "解码" and r["n"] == n and r["tok_s"]: by.setdefault(r["arm"], []).append(r["tok_s"])
    L.append(f"- 解码 {n} 路，每秒 token 数：" + "；".join(f"{k} {med(v):.1f}（{len(v)} 轮，{min(v):.1f}–{max(v):.1f}）" for k, v in by.items()) + "。" + "，".join(f"{k}是原样的 {med(v) / med(by['原样']):.3f} 倍" for k, v in by.items() if k != "原样" and "原样" in by))
for r in rs:
    if r["what"] not in ("解码", "起来了", "走了几次"): L.append(f"- {r['arm']}：{json.dumps({k: v for k, v in r.items() if k not in ('run', 'arm')}, ensure_ascii=False)[:500]}")
open(os.path.join(a.out, "graph.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L), flush=True)
