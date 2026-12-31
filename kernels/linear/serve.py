#!/usr/bin/env python3
"""整机解码：在同一个 SGLang 服务里，线性层在默认路径、只改设置（--best）和新内核之间切换，轮流测量。

  python serve.py --model 模型目录 --out 目录 --decode-only
  解码    1 路和 8 路并发，每个请求的输入是 128 个 token，各生成 --steps 个；从所有请求都输出第一个 token 之后，到最早一个请求结束之前，统计每秒输出多少 token
  首 token  历史 32,768 个 token 命中缓存，新输入 64 个，生成 1 个（--decode-only 时跳过）
每一轮有四个候选，次序随机：默认路径、默认路径（再测）、只改设置、新内核；记录里依次叫「原样」「原样（再测）」「只改设置」「新核」。加速比在每轮内相除，再取中位数。
同一轮的四个候选回答同一组输入，同时比较输出 token 是否相同。
镜像的说明提示，在这张卡上开启图捕获可能卡死，因此这里关闭。
退出码 0 表示测完，1 表示服务没有启动或中途退出"""
import argparse
import glob
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("原样", 0), ("原样（再测）", 0), ("只改设置", 1), ("新核", 2)]
FLAGS = ["--attention-backend", "triton", "--disable-prefill-cuda-graph", "--disable-decode-cuda-graph", "--max-running-requests", "8"]
med = lambda xs: float(np.median(xs))


class Dead(Exception): pass


def card():
    """这张卡在 /sys 里的目录。用单独的进程查询，本进程不占用显卡。"""
    code = "import torch,glob; p=torch.cuda.get_device_properties(0); print('CARD', *(glob.glob(f'/sys/bus/pci/devices/{getattr(p, \"pci_domain_id\", 0):04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0/') if torch.version.hip else ['']))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True).stdout
    return next((l[5:].strip().rstrip("/") for l in out.splitlines() if l.startswith("CARD ")), "")


class Server:
    def __init__(self, a, env):
        self.keep, self.log = os.path.join(a.out, "server.log"), os.path.join(tempfile.gettempdir(), f"linear_{os.getpid()}.log")
        with socket.socket() as s:
            try: s.bind(("127.0.0.1", a.port)); self.port = a.port
            except OSError: s.bind(("127.0.0.1", 0)); self.port = s.getsockname()[1]
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", a.model, "--host", "127.0.0.1", "--port", str(self.port), "--max-total-tokens", str(a.history + 12000), "--mem-fraction-static", "0.9", *FLAGS, *a.server_args.split()]
        self.cmd = " ".join(cmd[1:]).replace(a.model, os.path.basename(a.model.rstrip("/")))
        print("起服务：" + self.cmd, flush=True)
        self.t0, self.p = time.time(), subprocess.Popen(cmd, stdout=open(self.log, "wb"), stderr=subprocess.STDOUT, env={**os.environ, **env}, start_new_session=True)

    def wait(self, limit):
        while time.time() - self.t0 < limit and self.p.poll() is None:
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            try:
                c.request("GET", "/health_generate")
                if c.getresponse().status == 200: return True
            except OSError: pass
            finally: c.close()
            time.sleep(2)
        return False

    def ask(self, ids, n_out):
        """发一个请求。返回发出的时刻、每次收到字的 (时刻, 一共出了几个)、输出 token、命中的缓存数。"""
        body = json.dumps({"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True}, "stream": True}).encode()
        c, at, d = http.client.HTTPConnection("127.0.0.1", self.port, timeout=300), [], {}
        try:
            c.connect()
            t = time.perf_counter()
            c.request("POST", "/generate", body, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200: raise Dead(f"返回 {r.status}：{r.read()[:300]!r}")
            while line := r.readline():
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    now, d = time.perf_counter(), json.loads(line[5:])
                    at.append((now, d["meta_info"]["completion_tokens"]))
        except (OSError, ValueError, KeyError, http.client.HTTPException) as e: raise Dead(f"{type(e).__name__}: {e}") from e
        finally: c.close()
        return t, at, d["output_ids"], d["meta_info"].get("cached_tokens")

    def lines(self): return [re.sub(r"\x1b\[[0-9;]*m", "", l.rstrip())[:300] for l in open(self.log, encoding="utf-8", errors="replace")]

    def stop(self):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try: os.killpg(self.p.pid, sig)
            except ProcessLookupError: break
            for _ in range(20):
                if self.p.poll() is not None: break
                time.sleep(0.5)
        with open(self.log, "rb") as f, open(self.keep, "ab") as g: shutil.copyfileobj(f, g)
        os.remove(self.log)


def words(model, need):
    """用 Python 标准库的源码作输入，切成 token；不同的请求取不同的位置。"""
    from tokenizers import Tokenizer
    t, ids = Tokenizer.from_file(os.path.join(model, "tokenizer.json")), []
    for f in sorted(glob.glob(os.path.dirname(os.__file__) + "/*.py")):
        ids += t.encode(open(f, encoding="utf-8", errors="ignore").read(), add_special_tokens=False).ids
        if len(ids) > need: return ids
    return ids


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default="")
    ap.add_argument("--best", default="垫行", help="「只改设置」用哪种：垫行、Lt（换 hipBLASLt）、垫行+Lt")
    ap.add_argument("--decode-only", action="store_true", help="只测解码，不测首字")
    ap.add_argument("--port", type=int, default=30027)
    ap.add_argument("--history", type=int, default=32768)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--minutes", type=float, default=6, help="服务起来以后最多测几分钟")
    ap.add_argument("--server-args", default=os.environ.get("SERVER_ARGS", ""))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # 被掐掉时也要把服务关掉
    sw_path = os.path.join("/dev/shm" if os.access("/dev/shm", os.W_OK) else a.out, f"linear_switch_{os.getpid()}.bin")
    np.zeros(64, dtype=np.int64).tofile(sw_path)
    sw, note, log = np.memmap(sw_path, dtype=np.int64, mode="r+", shape=(64,)), os.path.join(a.out, "plugin.jsonl"), os.path.join(a.out, "serve.jsonl")
    env = {"PYTHONPATH": os.pathsep.join([HERE + "/plugin"] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]), "LINEAR_SWITCH": sw_path, "LINEAR_KERNELS": HERE, "LINEAR_NOTE": note, "LINEAR_BEST": a.best, "KBENCH_CARD": card(), **({"LINEAR_TABLE": os.path.abspath(a.table)} if a.table else {})}
    ids, rng, run = words(a.model, a.history + 40000), random.Random(int(time.time())), int(time.time())
    hist, rest = ids[:a.history], ids[a.history:]
    put = lambda **r: open(log, "a", encoding="utf-8").write(json.dumps({"run": run, **r}, ensure_ascii=False) + "\n")
    s = Server(a, env)
    try:
        if not s.wait(a.boot): print("服务没起来，最后几行：\n" + "\n".join(s.lines()[-25:]), flush=True); return 1
        print(f"服务起来了，用了 {time.time() - s.t0:.0f} 秒；垫过的权重 {int(sw[12])} 份", flush=True)
        end = time.time() + a.minutes * 60

        def cut(n):  # 一段没出过的题
            i = rng.randrange(len(rest) - n)
            return [rng.randrange(1000, 50000)] + rest[i:i + n - 1]

        def many(mode, asks, n_out):
            """同时发出几个请求。返回每个请求的结果，以及各种算法被调用的次数。"""
            sw[0] = mode
            was, got, bad = [int(x) for x in sw[8:12]], [None] * len(asks), []

            def one(i):
                try: got[i] = s.ask(asks[i], n_out)
                except Dead as e: bad.append(e)
            ts = [threading.Thread(target=one, args=(i,)) for i in range(len(asks))]
            [t.start() for t in ts]; [t.join() for t in ts]
            sw[0] = 0
            if bad: raise bad[0]
            return got, [int(y) - x for x, y in zip(was, sw[8:12])]

        def speed(got):
            """所有请求都输出第一个 token 之后、最早一个结束之前，合计每秒输出多少 token。请求没有重叠时返回 0，整轮不计。"""
            a0, a1 = max(at[0][0] for _, at, *_ in got), min(at[-1][0] for _, at, *_ in got)
            if a0 >= a1: return 0
            n = sum(max(c for t, c in at if t <= a1) - max(c for t, c in at if t <= a0) for _, at, *_ in got)
            return n / (a1 - a0)

        for _, m in ARMS[1:]: many(m, [cut(128)], 8); many(m, [cut(128) for _ in range(8)], 8); many(m, [cut(64)], 1)  # 每种先走一遍，内核载进来
        if not sw[9] or not sw[10]: print(f"开关没接上：各走了 {[int(x) for x in sw[8:12]]} 次", flush=True); return 1
        if not a.decode_only: many(0, [hist + cut(64)], 1)
        for r in range(a.rounds):
            for what, n in [("解码", 1), ("解码", 8)] + [("首字", 1)] * (0 if a.decode_only else 2):
                if time.time() > end: break
                asks, order, recs = [cut(128) for _ in range(n)], random.sample(ARMS, len(ARMS)), []
                for arm, m in order:
                    if what == "解码":
                        got, went = many(m, asks, a.steps)
                        recs.append(dict(what=what, n=n, round=r, arm=arm, tok_s=round(speed(got), 3), went=went, out=[g[2][:32] for g in got]))
                    else:
                        got, went = many(m, [hist + cut(64)], 1)
                        recs.append(dict(what=what, n=n, round=r, arm=arm, ms=round((got[0][1][0][0] - got[0][0]) * 1e3, 3), cached=got[0][3], went=went))
                if all(x.get("tok_s", 1) for x in recs): [put(**x) for x in recs]  # 四条臂都有才记，一轮一轮才对得上
                else: print(f"第 {r} 轮 {what} {n} 路：有请求没凑到一起出字，整轮不算", flush=True)
        return 0
    except Dead as e: print(f"服务出事了：{e}\n" + "\n".join(s.lines()[-15:]), flush=True); return 1
    finally:
        s.stop()
        os.remove(sw_path)
        if os.path.exists(log): table(log, run, a)  # 中途倒了、被掐了，也把测到的写出来


def table(log, run, a):
    rs, L = [r for r in (json.loads(l) for l in open(log, encoding="utf-8")) if r["run"] == run], [f"## 整机（同一个服务，图捕获关着；只改设置用的是「{a.best}」，ROCBLAS_USE_HIPBLASLT={os.environ.get('ROCBLAS_USE_HIPBLASLT', '没设')}）", ""]
    base = {}
    for what, n, key, unit, better in [("解码", 1, "tok_s", "字每秒", 1), ("解码", 8, "tok_s", "字每秒", 1)] + ([] if a.decode_only else [("首字", 1, "ms", "毫秒", -1)]):
        by = {}
        for r in rs:
            if (r["what"], r["n"]) == (what, n) and (what == "解码" or r["cached"] == a.history): by.setdefault(r["arm"], []).append(r[key])
        if any(x not in by for x, _ in ARMS): L.append(f"- {what} {n} 路：没测全"); continue
        k = min(map(len, by.values()))
        ratio = lambda x, y: med([(p / q) ** better for p, q in zip(by[x][:k], by[y][:k])])
        L.append(f"- {what}{f' {n} 路' if what == '解码' else f'，历史 {a.history} 新 64'}：" + "；".join(f"{x} {med(by[x]):.1f}" for x, _ in ARMS) + f" {unit}。只改设置对原样 {ratio('只改设置', '原样'):.3f} 倍，新核对原样 {ratio('新核', '原样'):.3f} 倍，新核对只改设置 {ratio('新核', '只改设置'):.3f} 倍；原样自比 {ratio('原样（再测）', '原样'):.3f}；{k} 轮")
    same = {}
    for r in rs:
        if r["what"] == "解码": base.setdefault((r["n"], r["round"]), {})[r["arm"]] = r["out"]
    for arm, _ in ARMS[1:]:
        xs = [x == y for g in base.values() if arm in g and "原样" in g for x, y in zip(g[arm], g["原样"])]
        if xs: same[arm] = f"{sum(xs)}/{len(xs)}"
    went = {arm: [sum(r["went"][i] for r in rs if r["arm"] == arm) for i in range(4)] for arm, _ in ARMS}
    L += [f"- 前 32 个输出 token 和原样一模一样的请求：{same}（「原样（再测）」一项是默认路径重复运行时的自然差异）", f"- 各走了几次（原样、只改设置、新核、退回原样）：{went}", ""]
    open(os.path.join(a.out, "serve.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)


if __name__ == "__main__": sys.exit(main())
