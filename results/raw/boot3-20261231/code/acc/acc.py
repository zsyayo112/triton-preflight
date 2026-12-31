#!/usr/bin/env python3
"""换了内核以后，模型答题答对几道有没有变。同一个 SGLang 服务里装好两个插件，同样的 --n 道 GSM8K 题答三遍：原样 → 两项都换 → 原样（再测）。

  python acc.py --attn attn-headroom目录 --linear linear-confirm目录 --model 模型目录 --out 结果目录

  题    GSM8K 测试集里用固定种子抽的 --n 道。提示是训练集开头若干道带答案的例题，凑到不少于 --history 个 token，所有题共用，先放进缓存；
        接着是这道题。这样每道题都是「历史很长、新来的很短」，正好走换上的注意力内核；8 道同时答，解码一次 1 到 8 行，正好走换上的线性层
  答    温度 0，最多 --max-new 个 token，碰到下一个「Question:」停
  判    取「####」后面的数，没有就取最后一个数，和标准答案相等算对。两遍之间配对着比：一遍对一遍错的，两个方向各几道，做精确二项检验
  记    每道题答了什么、对不对、缓存命中多少；两个插件各走了哪条路几次；每遍一共多久
每遍开始之前先用训练集里另外 16 道题热身，不计分：内核头一次用到要现编译，不热身的话，编译的时间会算进这一遍，后面几遍就要少答几道。热身的 8 道同时答、长短错开，解码从 8 行降到 1 行，各种行数都编到。
热身完清空缓存，再把共用的例题放回去，免得后一遍直接用前一遍的题；这一遍的头一道题没有命中全部例题，整遍不算数。时间不够时后两遍少答几道，只比三遍都答过的题。
例题来自训练集，题来自测试集，两边不重。8 道同时答，每一步拼成几行随到达的先后变，所以原样答两遍，文字也会有不同；两项都换和原样的差别，要和这个底数放在一起看。
退出码 0 是三遍都答完了，1 是服务没起来或中途倒了"""
import argparse
import http.client
import importlib.util
import json
import math
import os
import random
import re
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = [("原样", 0, 0), ("两项都换", 1, 2), ("原样（再测）", 0, 0)]  # 名字，注意力开关，线性层开关


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def board(name, size, out):
    p = os.path.join("/dev/shm" if os.access("/dev/shm", os.W_OK) else out, f"{name}_{os.getpid()}.bin"); np.zeros(size, dtype=np.int64).tofile(p)
    return p, np.memmap(p, dtype=np.int64, mode="r+", shape=(size,))


def number(s):
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", s); xs = [m.group(1)] if m else re.findall(r"-?\d[\d,]*\.?\d*", s)
    try: return float(xs[-1].replace(",", "").rstrip("."))
    except (IndexError, ValueError): return None


def post(port, path, body, wait=600):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=wait)
    try: c.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json"}); r = c.getresponse(); return r.status, r.read()
    finally: c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("attn", "linear", "model", "out"): ap.add_argument("--" + x, required=True)
    ap.add_argument("--n", type=int, default=200); ap.add_argument("--history", type=int, default=8192); ap.add_argument("--max-new", type=int, default=320); ap.add_argument("--ways", type=int, default=8)
    ap.add_argument("--port", type=int, default=30037); ap.add_argument("--boot", type=int, default=300); ap.add_argument("--minutes", type=float, default=10, help="服务起来以后最多用几分钟")
    ap.add_argument("--server-args", default=os.environ.get("SERVER_ARGS", ""))
    a = ap.parse_args(); a.attn, a.linear, a.out = map(os.path.abspath, (a.attn, a.linear, a.out)); os.makedirs(a.out, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143)); sys.dont_write_bytecode = True
    V, F = load("linear_serve", a.linear + "/serve/serve.py"), load("ttft_switch_fields", a.attn + "/plugin/ttft_switch.py")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(a.model, "tokenizer.json")); enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    read = lambda f: [json.loads(l) for l in open(os.path.join(HERE, f), encoding="utf-8")]; clean = lambda s: re.sub(r"<<.*?>>", "", s)
    hist, shots = [], 0
    for r in read("gsm8k-train-120.jsonl"):
        if len(hist) >= a.history: break
        hist += enc(f"Question: {r['question']}\nAnswer: {clean(r['answer'])}\n\n"); shots += 1
    warm = [enc(f"Question: {r['question']}\nAnswer:") for r in read("gsm8k-train-120.jsonl")[shots: shots + 2 * a.ways]]  # 例题没有用到的
    tests = read("gsm8k-test.jsonl"); pick = sorted(random.Random(20261231).sample(range(len(tests)), a.n)); a.history = len(hist)
    lp, L = board("acc_linear", 64, a.out); ap_, A = board("acc_attn", F.SIZE, a.out); run, log = int(time.time()), os.path.join(a.out, "acc.jsonl"); A[3] = run
    old = [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]
    env = {"PYTHONPATH": os.pathsep.join([a.attn + "/plugin", a.linear + "/serve/plugin", *old]), "KBENCH_CARD": V.card(),
           "TTFT_SWITCH": ap_, "TTFT_ARMS": json.dumps([[[None, {"dispatch": 1}]]]), "TTFT_ARMS_DIR": a.attn + "/arms", "TTFT_PROBE": os.path.join(a.out, "attn_probe.jsonl"),
           "LINEAR_SWITCH": lp, "LINEAR_KERNELS": a.linear + "/kernels", "LINEAR_TABLE": a.linear + "/sealed/table.json", "LINEAR_BEST": open(a.linear + "/sealed/best.txt", encoding="utf-8").read().strip(), "LINEAR_NOTE": os.path.join(a.out, "linear_note.jsonl")}
    s, rows, spent, code = V.Server(a, env), [], {}, 0

    def one(i):
        q = tests[i]; ids = hist + enc(f"Question: {q['question']}\nAnswer:")
        st, b = post(s.port, "/generate", {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": a.max_new, "stop": ["Question:"]}})
        if st != 200: raise V.Dead(f"返回 {st}：{b[:300]!r}")
        d = json.loads(b); m = d["meta_info"]; got, gold = number(d["text"]), number(q["answer"])
        return {"i": i, "ok": got is not None and abs(got - gold) < 1e-6, "got": got, "gold": gold, "prompt": m["prompt_tokens"], "cached": m["cached_tokens"], "n_out": m["completion_tokens"], "why": (m.get("finish_reason") or {}).get("type"), "mark": "####" in d["text"], "text": d["text"]}

    def seed():
        st, b = post(s.port, "/generate", {"input_ids": hist + [198], "sampling_params": {"temperature": 0, "max_new_tokens": 1}}); assert st == 200, (st, b[:200]); time.sleep(.5)  # 把共用的例题放进缓存，这时两个开关都是原样

    def hot(k):
        st, b = post(s.port, "/generate", {"input_ids": hist + warm[k], "sampling_params": {"temperature": 0, "max_new_tokens": 8 * (k % a.ways + 1), "ignore_eos": True}})
        if st != 200: raise V.Dead(f"热身时返回 {st}：{b[:300]!r}")

    try:
        if not s.wait(a.boot): print("服务没起来，最后几行：\n" + "\n".join(s.lines()[-25:]), flush=True); return 1
        end = time.time() + a.minutes * 60; print(f"服务起来了，用了 {time.time() - s.t0:.0f} 秒；例题 {shots} 道，{len(hist)} 个 token；{len(pick)} 道题", flush=True)
        for k, (name, am, lm) in enumerate(ARMS):
            seed(); A[0], L[0] = am, lm; t0 = time.perf_counter()
            for j in range(0, len(warm), a.ways):
                with ThreadPoolExecutor(a.ways) as ex: list(ex.map(hot, range(j, min(j + a.ways, len(warm)))))
            print(f"{name}：热身 {len(warm)} 道，{time.perf_counter() - t0:.0f} 秒", flush=True); todo = pick
            if spent: per = max(t / n for n, t in spent.values()); left = (end - time.time()) / (len(ARMS) - k); todo = pick[:max(0, min(len(pick), int(left / per * .95)))]
            A[0] = L[0] = 0; time.sleep(.5); st, b = post(s.port, "/flush_cache", {}); assert st == 200, (st, b[:200])
            seed(); a0, l0 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]; A[0], L[0] = am, lm; t0 = time.perf_counter()
            with ThreadPoolExecutor(a.ways) as ex: got = list(ex.map(one, todo))
            assert not got or got[0]["cached"] >= len(hist), f"{name}：头一道题只命中 {got[0]['cached']} 个，例题有 {len(hist)} 个，这一遍不算数"
            took = time.perf_counter() - t0; time.sleep(.3); a1, l1 = [int(x) for x in A[8:13]], [int(x) for x in L[8:12]]; A[0] = L[0] = 0; spent[name] = (max(1, len(todo)), took)
            went = {"注意力": dict(zip(("一共", "换上了", "不支持", "报错", "表里写着原样"), (y - x for x, y in zip(a0, a1)))), "线性层": dict(zip(("原样", "只改设置", "新内核", "退回"), (y - x for x, y in zip(l0, l1))))}
            rows += [{"run": run, "arm": name, **r} for r in got]
            with open(log, "a", encoding="utf-8") as f: f.writelines(json.dumps({"run": run, "arm": name, **r}, ensure_ascii=False) + "\n" for r in got); f.write(json.dumps({"run": run, "arm": name, "what": "这一遍", "n": len(got), "sec": round(took, 2), "went": went}, ensure_ascii=False) + "\n")
            print(f"{name}：{sum(r['ok'] for r in got)}/{len(got)} 道对，{took:.0f} 秒，{went}", flush=True)
    except (V.Dead, AssertionError, OSError, http.client.HTTPException, ValueError, KeyError) as e: print(f"服务出事了：{type(e).__name__}: {e}\n" + "\n".join(s.lines()[-15:]), flush=True); code = 1
    finally:
        s.stop()
        for p in (lp, ap_): os.remove(p)
    by = {n: {r["i"]: r for r in rows if r["arm"] == n} for n, *_ in ARMS}; both = sorted(set.intersection(*(set(v) for v in by.values())))
    out = [f"## 换了内核以后答对几道（一次开机，图捕获关着）", "", f"{os.path.basename(a.model.rstrip('/'))}，GSM8K 测试集里抽的 {len(pick)} 道，三遍都答过的 {len(both)} 道；共用的例题 {shots} 道、{len(hist)} 个 token；{a.ways} 道同时答", ""]
    for n, v in by.items():
        if v and both: out.append(f"- {n}：答对 {sum(v[i]['ok'] for i in both)}/{len(both)}；平均答 {np.mean([v[i]['n_out'] for i in both]):.0f} 个 token，没答完 {sum(v[i]['why'] == 'length' for i in both)} 道，没写 #### 的 {sum(not v[i]['mark'] for i in both)} 道；缓存命中少于例题的 {sum(v[i]['cached'] < len(hist) for i in both)} 道；这一遍 {spent[n][1]:.0f} 秒")
    for x, y in (("原样", "原样（再测）"), ("原样", "两项都换"), ("原样（再测）", "两项都换")):  # 头一行是底数
        p, q = by[x], by[y]
        if not both: continue
        b, c = sum(p[i]["ok"] and not q[i]["ok"] for i in both), sum(q[i]["ok"] and not p[i]["ok"] for i in both)
        out.append(f"- {x} 对、{y} 错的 {b} 道，反过来 {c} 道，精确二项检验 p = {min(1, 2 * sum(math.comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c)):.3f}；答案文字一模一样的 {sum(p[i]['text'] == q[i]['text'] for i in both)} 道" + ("（底数）" if y.startswith("原样") else ""))
    text = "\n".join(out); open(os.path.join(a.out, "acc.md"), "w", encoding="utf-8").write(text + "\n"); print(text, flush=True)
    return code or (0 if len(both) == len(pick) else 1)


if __name__ == "__main__": sys.exit(main())
