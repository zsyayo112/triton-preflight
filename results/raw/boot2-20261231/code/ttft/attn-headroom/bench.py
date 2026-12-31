#!/usr/bin/env python3
"""扫参、成对计时、数值核对。都能断点续跑：

  compile  只编译不启动，编译超时或失败的参数组先筛掉（吃 CPU，不计时）
  follow   单列的一组：长历史、短追问，只测默认算子（合成形状，不进任何平均）
  screen   开发集 3 个形状，全部参数组，少量样本；同时用真实张量核对数值
  prep     把进精测的几组参数在全部形状上会用到的变体先编好
  tune     粗筛前几名，开发集全部形状，正式成对测
  test     选出的 1 组，测试集，只测一次

每组参数都和「原样调用库函数」成对比：A 默认、B 新参数，按 A B B A 排；计时用设备事件，先让显卡空转、把命令排满队列再放行。
--budget 秒：到点就收尾退出，退出码 75 表示还没做完，再跑一次会接着做。
--until 时刻：到这个时刻这一步就不再做新的，带着已有结果往下走（限时档用）。
"""
import argparse
import itertools
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time

import common as C

MORE = 75
HEAT = 20.0  # 每组开头连续读显存多少毫秒，把显存频率保持在最高档
PARAMS = {"extend": ("BLOCK_M", "BLOCK_N", "num_warps", "num_stages"), "decode": ("BLOCK_N", "BLOCK_H", "num_warps", "num_stages", "cap")}
SHORT = {"BLOCK_M": "M", "BLOCK_N": "N", "BLOCK_H": "H", "num_warps": "w", "num_stages": "s", "cap": "c"}
name = lambda op, cfg: "默认对默认" if cfg is None else "_".join(f"{SHORT[x]}{cfg[x]}" for x in PARAMS[op])
op_of = lambda fam: fam.split("_")[0]
of = lambda shapes, op, split=None: [s for s in shapes if s["op"] == op and split in (None, s["split"])]
geo = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs))


# 长历史短追问：批大小 1，前缀长、新 token 少。形状是按任务要求定的，不是录的；张量是随机数
FOLLOW = {"h32k8d128": (32, 8, 128, "Qwen3-8B 的头数：32 个查询头、8 个 KV 头、头维 128"), "h24k4d256": (24, 4, 256, "头维 256：24 个查询头、4 个 KV 头")}
FOLLOW_PREFIX, FOLLOW_NEW = (4096, 8192, 16384, 32768), (4, 16, 64, 256, 1024)


def follow_shapes(a, model):
    """{前缀: [各新 token 数的形状]}。"""
    H, KH, D, _ = FOLLOW[model]
    std = next(s["std"] for s in json.load(open(a.shapes))["shapes"] if s["op"] == "extend")
    return {p: [{"id": f"follow-{model}-p{p}-n{n}", "op": "extend", "split": "follow", "heads": H, "kv_heads": KH, "dim": D, "q_lens": [n], "prefix_lens": [p], "idx_runs": [[0, p]], "sm_scale": None, "std": std,
                 "int_types": {"qo": "int64", "kv": "int32", "idx": "int64"}} for n in (FOLLOW_NEW[::2] if a.tier == "tiny" else FOLLOW_NEW)] for p in (FOLLOW_PREFIX[:1] if a.tier == "tiny" else FOLLOW_PREFIX)}


def load_shapes(a):
    s = json.load(open(a.shapes))["shapes"]
    if a.tier == "tiny":  # 冒烟只用每组最小的两个形状
        s = [x for op in ("extend", "decode") for sp in ("dev", "test") for x in sorted(of(s, op, sp), key=lambda r: r["work"])[:2]]
    return s


# 参数网格。core 是最可能赢的一块，先编先测；full 是全扫；tiny 只为冒烟
GRID = {"core": {"extend": ((32, 64, 128, 256), (32, 64, 128), (4, 8, 16), (1, 2)), "decode": ((16, 32, 64, 128), None, (2, 4, 8), (1, 2), (8, 16, 32)), "decode_H": ((32, 64), None, (2, 4, 8), (1, 2), None)},
        "full": {"extend": ((16, 32, 64, 128, 256), (16, 32, 64, 128), (2, 4, 8, 16), (1, 2, 3)), "decode": ((16, 32, 64, 128), None, (1, 2, 4, 8), (1, 2, 3), (1, 2, 4, 8, 16, 32)), "decode_H": ((16, 32, 64, 128), None, (1, 2, 4, 8), (1, 2, 3), None)},
        "tiny": {"extend": ((32, 64), (32, 64), (4, 8), (1,)), "decode": ((16, 32), None, (4,), (1, 2), (4, 8)), "decode_H": ((32,), None, (2, 4), (2,), None)}}


def grid(fam, d, shape, tier):
    """参数网格，按先后排好：先 core 后其余，各自离默认近的在前。限时档也用同一个顺序，做到哪算哪。
    返回 [(是不是 core 之外的, 参数)]。decode_H 单列：每块只装本组真有的查询头数。"""
    op, group, H = op_of(fam), shape["heads"] // shape["kv_heads"], 1
    while H < group:
        H *= 2
    if fam == "decode_H" and (group == 1 or H >= d["BLOCK_H"]):
        return []
    fixed = {**d, "BLOCK_H": H} if fam == "decode_H" else d  # 网格里写 None 的参数不扫
    cells = lambda g: [dict(zip(PARAMS[op], v)) for v in itertools.product(*(vs or (fixed[k],) for k, vs in zip(PARAMS[op], GRID[g][fam])))]
    core = cells("tiny" if tier == "tiny" else "core") + ([dict(d)] if fam != "decode_H" else [])
    far = lambda c: (sum(abs(math.log2(c[x] / d[x])) for x in c), name(op, c))
    uniq = lambda g: sorted({name(op, c): c for c in g}.values(), key=far)
    core = uniq(core)
    return [(0, c) for c in core] + ([] if tier == "tiny" else [(1, c) for c in uniq(cells("full")) if c not in core])


def screen_shapes(shapes, op, n=3):
    """粗筛用的形状：开发集按工作量排好，取靠前（15% 处）、偏后（60% 处）、最大三处。"""
    d = sorted(of(shapes, op, "dev"), key=lambda s: s["work"])
    if len(d) <= n:
        return d
    return [d[i] for i in sorted({round((len(d) - 1) * f) for f in ((0.15, 0.6, 1.0) if n >= 3 else (0.3,))})]


def real_cases(path, op, split):
    """录下的真实张量，数值核对专用。"""
    import torch

    if not os.path.exists(path):
        return []
    return [s for s in torch.load(path, map_location="cpu", weights_only=True) if s["op"] == op and s["split"] == split]


def ckey(fam, cfg):
    if cfg is None:
        return fam
    return op_of(fam) + "|" + json.dumps({x: y for x, y in cfg.items() if x != "cap"}, sort_keys=True)  # 切分上限不影响第一阶段内核


# ---------------------------------------------------------------- 预编译
def compile_only():
    """从这里起，启动 Triton 内核只编译进磁盘缓存，不真的启动。更老的 Triton 没有这个入口，返回 False，照旧真的启动。"""
    from triton.runtime.jit import JITFunction

    real = getattr(JITFunction, "_do_compile", None)
    if real is None:
        return False

    def only(self, key, *r, **k):
        real(self, key, *r, **k)
        for v in self.device_caches.values():
            v[0].pop(key, None)  # 不留在内存缓存里，否则下次同样的内核会直接启动
        return None

    JITFunction._do_compile = only
    return True


def worker(a):
    """子进程：一行一个任务，只编译进磁盘缓存，不启动。"""
    from cases import Case, Ops

    dry = compile_only()
    ops, shapes, cs = Ops(), load_shapes(a), {}
    say = lambda d: print(json.dumps(d), flush=True)
    say({"ready": True})
    for line in sys.stdin:
        j, t = json.loads(line), time.time()
        op = op_of(j["fam"])
        k = (op, bool(j.get("all")))  # all：这个算子的全部形状都编到（批大小是不是 1、网格压不压紧，会编出不同的变体）
        try:
            if k not in cs:
                ss = follow_shapes(a, op)[FOLLOW_PREFIX[0]] if op in FOLLOW else of(shapes, op) if k[1] else screen_shapes(shapes, op, 1 if a.tier == "tiny" else 3) + real_cases(a.real, op, "dev")
                cs[k] = [Case(s, copies=1, dry=dry).attach(ops) for s in ss]
            for c in cs[k]:
                ops.run(c, 0, j["cfg"])
                say({"tick": 1})  # 时限按单份算：每编完一个变体报一声，重新计时
            r = {"ok": True}
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "why": f"{type(e).__name__}: {e}"[:300]}
        say({**r, "s": round(time.time() - t, 2)})


class Remote:
    def __init__(self, argv):
        self.err = tempfile.TemporaryFile(mode="w+", errors="replace")
        self.p = subprocess.Popen([sys.executable, *argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self.pump, daemon=True).start()
        if self.read(240) is None:
            self.kill()
            raise RuntimeError("编译子进程起不来：" + self.last_words())

    def last_words(self):
        self.err.seek(0)
        return " ".join(self.err.read()[-400:].split())

    def pump(self):  # 单独一个线程收：几行一起到的时候，边等边读会漏掉后面的行
        for line in self.p.stdout:
            if line.startswith("{"):
                self.q.put(json.loads(line))
        self.q.put(None)

    def read(self, limit):
        """一行结果；到时限或进程没了都返回 None，靠 timeout 区分。"""
        self.timeout = False
        try:
            return self.q.get(timeout=limit)
        except queue.Empty:
            self.timeout = True
            return None

    def ask(self, job, limit):
        self.p.stdin.write(json.dumps(job) + "\n")
        self.p.stdin.flush()
        while True:
            r = self.read(limit)
            if r is None or "tick" not in r:
                return r

    def kill(self):
        self.p.kill()
        self.p.wait()


late = lambda a: bool(a.until) and time.time() > a.until


def do_compile(a, shapes, fams, defaults):
    path = os.path.join(a.out, "compile.jsonl")
    done, jobs = {r["key"] for r in C.rows(path)}, queue.Queue()
    # 先编单列的那组和默认参数，再把各家的参数组轮着排：时间不够时丢掉的是 core 之外、离默认最远的
    todo = [((-2, 0), {"key": m, "fam": m, "cfg": None}) for m in FOLLOW] + [((-1, 0), {"key": "默认|" + op, "fam": op, "cfg": None, "all": True}) for op in defaults]
    if a.stage == "prep":  # 精测和测试要用的几组，把全部形状会遇到的变体都编好，省得占着显卡一个个编
        todo = [((0, i), {"key": "精测|" + ckey(fam, cfg), "fam": fam, "cfg": cfg, "all": True}) for i, (_, _, fam, cfg, _) in enumerate(plan(a, "tune", shapes, fams, defaults)) if cfg]
    for fam, op in fams if a.stage == "compile" else []:
        g = grid(fam, defaults[op], of(shapes, op)[0], a.tier)
        todo += [((rest, i / len(g)), {"key": ckey(fam, cfg), "fam": fam, "cfg": cfg}) for i, (rest, cfg) in enumerate(g)]
    for _, j in sorted(todo, key=lambda x: x[0]):
        if j["key"] not in done:
            done.add(j["key"])
            jobs.put(j)
    return pool(a, jobs, path, [os.path.abspath(__file__), "worker", "--shapes", a.shapes, "--real", a.real, "--tier", a.tier],
                "（最不可能赢的）不编，也不测" if a.stage == "compile" else "不提前编")


def pool(a, jobs, path, argv, dropped):
    """几个子进程分着编 jobs 里的任务，编完一个落盘一个。返回退出码。"""
    n, t0, lock, cnt, errs = jobs.qsize(), time.time(), threading.Lock(), [0], []

    def loop(first):
        w, dead = None, 0
        while time.time() - t0 < a.budget and not late(a):
            if C.mem_mb() < a.min_mem_mb and not first:  # 内存紧就只留一个编译进程，不会全停
                if w:
                    w.kill()
                    w = None
                time.sleep(3)
                continue
            try:
                j = jobs.get_nowait()
            except queue.Empty:
                break
            try:
                w = w or Remote(argv)
                r = w.ask(j, a.compile_timeout)
            except (RuntimeError, OSError) as e:  # 编译进程起不来或自己没了，不是这组参数的错：放回去。第 0 个多试几次，别的退出，少开几个
                jobs.put(j)
                errs.append(str(e)[:300])
                if w:
                    w.kill()
                w, dead = None, dead + 1
                if not first or dead > 2:
                    return
                time.sleep(2)
                continue
            if r is None:
                why = f"单份超过 {a.compile_timeout:.0f} 秒没编完" if w.timeout else "编译进程崩溃：" + w.last_words()
                w.kill()
                w, r = None, {"ok": False, "why": why, "s": a.compile_timeout}
            with lock:
                cnt[0] += 1
                C.append(path, {**j, **r})
        if w:
            w.kill()

    k = min(a.jobs, n)
    ths = [threading.Thread(target=loop, args=(i == 0,)) for i in range(k)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    left, s = jobs.qsize(), time.time() - t0
    if errs:
        print(f"[{a.stage}] 编译进程出过 {len(errs)} 次问题，最后一次：{errs[-1]}", flush=True)
    if n:
        rs = C.rows(path)
        print(f"[{a.stage}] {k} 个进程，本段 {s:.0f} 秒编了 {cnt[0]} 组，累计 {len(rs)}（失败 {sum(not r['ok'] for r in rs)}），还剩 {left}" + (f"，约 {left / cnt[0] * s / 60:.0f} 分钟" if left and cnt[0] else ""), flush=True)
    if left and late(a):
        print(f"[{a.stage}] 到这一步的时限了，剩下 {left} 组{dropped}", flush=True)
        return 0
    if left and errs and not cnt[0]:
        return 1
    return MORE if left else 0


# ---------------------------------------------------------------- 计时和核对
class Bench:
    def __init__(self, a, ops, gpu):
        import torch

        from cases import Case, Gate, Heat, errors

        self.a, self.torch, self.Case, self.errors = a, torch, Case, errors
        self.ops, self.gate, self.heat, self.gpu, self.real = ops, Gate(), Heat(), gpu, {}
        self.base = json.loads(a.base) if a.base else None  # 跟谁比：None 是默认核，也可以是一组参数或 {"arm": 名字, …}

    def event(self):
        return self.torch.cuda.Event(enable_timing=True)

    def tail(self, c, cfg=None):
        """最后一段后面再垫约 2 毫秒同样的活，不计时：读最后一次状态时卡还得在忙。"""
        for _ in range(c.tail):
            self.ops.run(c, c.rot, cfg)
            c.rot += 1

    def prepare(self, c):
        c.attach(self.ops)
        c.out0 = c.output(self.ops)
        c.same = bool((c.output(self.ops) == c.out0).all())
        c.reference()
        return c

    def open(self, shape, stage):
        self.c = None
        self.torch.cuda.empty_cache()
        c = self.c = self.prepare(self.Case(shape))
        c.rot, c.gate_ms = 0, 5.0
        e0, e1 = self.event(), self.event()
        self.gate(1.0)
        e0.record()
        for j in range(3):
            self.ops.run(c, j)
        e1.record()
        e1.synchronize()
        t = e0.elapsed_time(e1) / 3
        c.launches, c.tail = max(1, min(28, round(self.a.sample_ms / t))), max(1, min(28, round(2 / t)))
        d = self.errors(c.out0, c.out0, c.reference())
        C.append(os.path.join(self.a.out, "cases.jsonl"), {"stage": stage, "shape": shape["id"], "tensors": c.tensors, "default": "lean 内核" if c.lean else name(c.op, self.ops.default_cfg(c)), "default_deterministic": c.same, "rough_default_ms": t,
                                                           "launches_per_sample": c.launches, "kv_copies": c.copies, "work": c.work(), "default_err": {k: d.get(k) for k in ("max_err_ref", "mean_err_ref", "ref_max", "ulp_at_max")}})
        print(f"[{stage}] {shape['id']}（{c.bs} 个请求）默认约 {t:.3f} ms{'，走 lean 内核' if c.lean else ''}，每样本启动 {c.launches} 次，KV 副本 {c.copies}", flush=True)

    def soak(self, c, ms=300):
        """换一格先连续读显存约 0.3 秒把显存频率顶上去，再拿默认核跑几次。"""
        self.heat(ms)
        for j in range(8):
            self.ops.run(c, j)
        e = self.event()
        e.record()
        e.synchronize()

    def follow_open(self, shapes):
        """同一份前缀、不同新 token 数的几个形状，共用 KV。"""
        self.c = self.fc = None
        self.torch.cuda.empty_cache()
        cs = self.fc = []
        for s in shapes:
            cs.append(self.prepare(self.Case(s, share=cs[0] if cs else None)))
        for c in cs:
            e0, e1 = self.event(), self.event()
            self.gate(1.0)
            e0.record()
            for j in range(3):
                self.ops.run(c, j)
            e1.record()
            e1.synchronize()
            t = e0.elapsed_time(e1) / 3
            c.launches, c.tail = max(1, min(28, round(self.a.sample_ms / t))), max(1, min(28, round(2 / t)))
        cs[0].rot, cs[0].gate_ms = 0, 5.0
        return cs

    def follow_round(self, cs):
        """每个形状两个样本：正着来一遍，倒着再来一遍。返回 [[毫秒, 毫秒], …]、作废原因、每个形状快跑完时的状态。"""
        g, h = self.gpu, cs[0]
        g.cool()
        order = list(range(len(cs))) + list(range(len(cs)))[::-1]
        th0, ev0, ev1, ev = g.thermal_us(), self.event(), self.event(), [self.event() for _ in range(len(order) + 2)]
        ev0.record()
        self.gate(h.gate_ms)
        t = time.perf_counter()
        ev1.record()
        self.heat(HEAT)
        ev[0].record()
        for i, x in enumerate(order):
            for _ in range(cs[x].launches):
                self.ops.run(cs[x], h.rot)
                h.rot += 1
            ev[i + 1].record()
        self.tail(h)
        ev[-1].record()
        cpu = (time.perf_counter() - t) * 1e3
        ev[0].synchronize()
        since = time.time()
        ss = [C.at_end(g, ev[i + 1], ev[i + 2], since) for i in range(len(order))]
        ev[-1].synchronize()
        out, st = [[] for _ in cs], [[] for _ in cs]
        for i, x in enumerate(order):
            out[x].append(ev[i].elapsed_time(ev[i + 1]) / cs[x].launches)
            st[x].append(ss[i])
        why = C.bad_group(ss[0], ss[-1], th0, g.thermal_us(), g.mem_floor()) + self.queued(h, ev0.elapsed_time(ev1), ev1.elapsed_time(ev[0]), cpu, min(map(min, out)), sum(c.launches for c in cs) * 2 + h.tail)
        return out, why, [C.mix(x) for x in st]

    def numeric(self, fam, cfg, split):
        """用录下的真实张量核对。同一组参数、同一批张量只做一次。"""
        path, op = os.path.join(self.a.out, "numeric.jsonl"), op_of(fam)
        if not hasattr(self, "num"):
            self.num = {(r["fam"], r["name"], r["split"]): r for r in C.rows(path)}
        key = (fam, name(op, cfg), split)
        if key not in self.num:
            if (op, split) not in self.real:
                self.real[op, split] = [self.prepare(self.Case(s, copies=1)) for s in real_cases(self.a.real, op, split)]
            res = {c.id: self.errors(c.output(self.ops, cfg), c.out0, c.reference()) for c in self.real[op, split]}
            self.num[key] = {"fam": fam, "name": key[1], "split": split, "strict": all(x["strict"] for x in res.values()), "loose": all(x["loose"] for x in res.values()), "cases": res}
            C.append(path, self.num[key])
        return self.num[key]

    def group(self, cfg):
        """一组 A B B A（A 是基准，默认就是默认核）：返回四段平均耗时（毫秒）、作废原因、当时的状态。"""
        c, g, k = self.c, self.gpu, self.c.launches
        g.cool()
        th0, ev0, ev1, ev = g.thermal_us(), self.event(), self.event(), [self.event() for _ in range(6)]
        ev0.record()
        self.gate(c.gate_ms)
        t = time.perf_counter()
        ev1.record()
        self.heat(HEAT)
        ev[0].record()
        for i, x in enumerate((self.base, cfg, cfg, self.base)):
            for _ in range(k):
                self.ops.run(c, c.rot, x)
                c.rot += 1
            ev[i + 1].record()
        self.tail(c, self.base)
        ev[5].record()
        cpu = (time.perf_counter() - t) * 1e3
        ev[0].synchronize()
        since = time.time()
        ss = [C.at_end(g, ev[i + 1], ev[i + 2], since) for i in range(4)]
        ev[5].synchronize()
        ts = [ev[i].elapsed_time(ev[i + 1]) / k for i in range(4)]
        why = C.bad_group(ss[0], ss[3], th0, g.thermal_us()) + self.queued(c, ev0.elapsed_time(ev1), ev1.elapsed_time(ev[0]), cpu, min(ts), 4 * k + c.tail)
        return ts, why, C.mix(ss)

    def queued(self, c, spun, hot, cpu, fastest, launches):
        """空转加热身结束前命令有没有排完。没排完、单次启动又比下命令还快，量到的就混进了 CPU 时间，作废。顺便按实际情况调下一次的空转。"""
        self.gate.fix(c.gate_ms, spun)
        bad = cpu > spun + hot and fastest < 2 * cpu / launches
        c.gate_ms = min(60.0, max(0.5, 1.5 * cpu - hot))
        return ["命令没排满队列"] if bad else []

    def measure(self, cfg, groups, warm):
        for _ in range(warm):
            self.group(cfg)
        good, bad, st = [], [], []
        while len(good) < groups and len(bad) < max(8, groups):
            t, why, s = self.group(cfg)
            bad += [why] if why else []
            if why and not self.a.smoke:
                time.sleep(0.5)
                continue
            good.append(t)
            st.append(s)
        if len(good) < max(2, groups // 2):
            return {"status": "discarded", "why": "作废的组太多", "discarded": len(bad), "discard_reasons": sorted({x for w in bad for x in w})}
        r = [(t[0] + t[3]) / (t[1] + t[2]) for t in good]
        av, bv = [x for t in good for x in (t[0], t[3])], [x for t in good for x in (t[1], t[2])]
        return {"status": "ok", "ratio": C.pct(r, 50), "ci95": C.boot_ci(r), "groups": len(good), "samples_each": len(av), "ratio_groups": [round(x, 5) for x in r], "default_ms": C.summ(av), "new_ms": C.summ(bv),
                **state(st), "discarded": 0 if self.a.smoke else len(bad), "timing_valid": not self.a.smoke}

    def one(self, stage, fam, cfg, groups, warm, split):
        c = self.c
        row = {"stage": stage, "fam": fam, "shape": c.id, "cfg": cfg, "name": name(c.op, cfg), "aa": cfg is None, "tensors": c.tensors, **({"base": self.base} if self.base else {})}
        try:
            big = self.errors(c.output(self.ops, cfg), c.out0, c.reference())
            real = self.numeric(fam, cfg, split)
            has = bool(real["cases"])
            # 有真实张量时以它为准，大形状（随机张量）只要求不超过宽松档；没有真实张量才拿大形状判
            row["numeric"] = {**big, "strict": real["strict"] and big["loose"] if has else big["strict"], "loose": real["loose"] and big["loose"]}
            row.update(self.measure(cfg, groups, warm))
        except Exception as e:  # noqa: BLE001  寄存器、共享内存不够会在这里报
            if any(x in str(e) for x in ("illegal", "device-side", "hardware exception")):
                raise  # 显卡上下文已经坏了，后面的数都不可信，直接停
            row.update(status="failed", why=f"{type(e).__name__}: {e}"[:300])
        C.append(os.path.join(self.a.out, f"{stage}.jsonl"), row)
        if stage != "screen" or self.a.tier == "tiny":
            n = row.get("numeric", {})
            print(f"  {fam:9s}{row['name']:24s}" + (f"快 {row['ratio']:.3f}× [{row['ci95'][0]:.3f}, {row['ci95'][1]:.3f}]  {row['default_ms']['median']:.3f}→{row['new_ms']['median']:.3f} ms" if row["status"] == "ok" else row["status"] + " " + row.get("why", "")[:100])
                  + ("  数值" + ("严格过" if n["strict"] else "宽松过" if n["loose"] else "不过") if n else ""), flush=True)




def state(st):
    """这一项测的时候卡是什么状态：各组忙时读数的中位数，加上驱动报过的限制频率的原因。"""
    m = C.mix(st) if st else dict(C.EMPTY)
    return {**{k: m[k] for k in ("sm_mhz", "mem_mhz", "temp_c", "power_w", "power_limit_w")}, "throttle_seen": m["throttle"] or []}




def ranked(rows, fam):
    """按几何平均从快到慢排。只留测全了的：到时限提前停下时，以测得最多的那几组为准。"""
    by = {}
    for r in rows:
        if r["fam"] == fam and not r.get("aa") and r["status"] != "no_default":
            by.setdefault(r["name"], []).append(r)
    need = max(map(len, by.values()), default=0)
    out = [(geo([r["ratio"] for r in rs]), all(r["numeric"]["strict"] for r in rs), all(r["numeric"]["loose"] for r in rs), rs[0]["cfg"])
           for rs in by.values() if len(rs) == need and all(r["status"] == "ok" for r in rs)]
    return sorted(out, key=lambda x: -x[0])


def plan(a, stage, shapes, fams, defaults):
    """这一步要测哪些：[(批号, 形状, 参数族, 参数, 编译失败原因)]，按测的顺序排好。"""
    todo, ns = [], 1 if a.tier == "tiny" else 3
    if stage == "screen":
        # 40 组参数一批，一批测完全部形状再测下一批：中途到时限，前面几批仍然是完整的
        built, late_n = {r["key"]: r for r in C.rows(os.path.join(a.out, "compile.jsonl"))}, 0
        for fam, op in fams:
            for i, (_, cfg) in enumerate(grid(fam, defaults[op], of(shapes, op)[0], a.tier)):
                r = built.get(ckey(fam, cfg))
                late_n += r is None
                todo += [(i // 40, s, fam, cfg, None if r["ok"] else r.get("why", "")) for s in screen_shapes(shapes, op, ns)] if r else []
        if late_n:
            print(f"[screen] {late_n} 组没赶上预编译，不测", flush=True)
        return sorted(todo, key=lambda x: (x[0], x[1]["op"] != "extend", x[1]["id"]))
    prev = C.rows(os.path.join(a.out, "screen.jsonl" if stage == "tune" else "tune.jsonl"))
    for fam, op in fams:
        rk = ranked(prev, fam)
        strict, loose = [x[3] for x in rk if x[1]], [x[3] for x in rk if x[2]]
        n, m = (a.top, 2 if a.tier == "full" else 1) if stage == "tune" else (1, 1)
        extra = [c for c in loose if c not in strict[:n]][:m]
        if a.stage == stage:
            C.append(os.path.join(a.out, "choices.jsonl"), {"stage": stage, "fam": fam, "strict": strict[:n], "loose_extra": extra, "ranked": len(rk)})
        for s in of(shapes, op, "dev" if stage == "tune" else "test"):
            todo += [(0, s, fam, cfg, None) for cfg in ([None] if fam != "decode_H" else []) + strict[:n] + extra]
    return sorted(todo, key=lambda x: (int(x[1]["id"].rsplit("-", 1)[1]), x[1]["op"] != "extend"))  # 两个算子的形状交替测，到时限停下时两边都有


# 后一步开始了，前一步就不再加新数据，免得续跑时改了已经选好的参数
FREEZE = {"compile": "tune", "screen": "tune", "tune": "test"}


def do_time(a, stage, shapes, fams, b, defaults):
    t0, path = time.time(), os.path.join(a.out, f"{stage}.jsonl")
    done = {(r["fam"], r["shape"], r["name"]) for r in C.rows(path)}
    todo = [x for x in plan(a, stage, shapes, fams, defaults) if (x[2], x[1]["id"], name(op_of(x[2]), x[3])) not in done]
    groups, warm, cur = {"screen": 3}.get(stage, a.groups), {"screen": 1}.get(stage, 2), None
    if a.tier == "tiny":
        groups = 2
    mark, dead = C.Mark(a.out), {}
    for i, (_, s, fam, cfg, bad) in enumerate(todo):
        if late(a):
            print(f"[{stage}] 到这一步的时限了，剩下 {len(todo) - i} 项不测", flush=True)
            return 0
        if i and time.time() - t0 > a.budget:
            print(f"[{stage}] 本段测了 {i} 项，还剩 {len(todo) - i}，约 {(len(todo) - i) / i * (time.time() - t0) / 60:.0f} 分钟", flush=True)
            return MORE
        nm = name(op_of(fam), cfg)
        me, shape_key, row = [stage, s["id"], fam, nm], [stage, s["id"]], {"stage": stage, "fam": fam, "shape": s["id"], "cfg": cfg, "name": nm, "aa": cfg is None}
        if bad is not None:
            C.append(path, {**row, "status": "compile_failed", "why": bad})
            continue
        if mark.crashes(me) or mark.crashes(shape_key) > 1:  # 单组参数崩一次就跳过；准备形状时崩，再给一次机会
            C.append(path, {**row, "status": "crashed", "why": "测这一项时进程崩溃或卡死"})
            print(f"  {fam} {s['id']} {nm} 上次测到这里进程崩了，跳过", flush=True)
            continue
        if cur != s["id"] and s["id"] not in dead:
            mark.start(shape_key)
            try:
                b.open(s, stage)
            except Exception as e:  # noqa: BLE001  默认核自己在这张卡上起不来（例如工作组内共享内存超上限）：没有基准，这个形状整个不比，也不算参数组的错
                if type(e).__name__ != "OutOfResources":
                    raise
                dead[s["id"]] = str(e)[:300]
                print(f"[{stage}] {s['id']}（{len(s.get('seq_lens') or s['prefix_lens'])} 个请求）默认核起不来，这个形状不比：{dead[s['id']]}", flush=True)
                mark.done()
            cur = s["id"]
        if s["id"] in dead:
            C.append(path, {**row, "status": "no_default", "why": dead[s["id"]]})
            continue
        mark.start(me)
        b.one(stage, fam, cfg, groups, warm, "test" if stage == "test" else "dev")
        mark.done()
    print(f"[{stage}] 做完，共 {len(C.rows(path))} 项", flush=True)
    return 0


def do_follow(a, b):
    """长历史短追问：同一份前缀上，把各个新 token 数穿插着测（从少到多，再从多到少），频率慢慢漂也不影响互相比较。只测默认算子。"""
    t0, path = time.time(), os.path.join(a.out, "follow.jsonl")
    done = {r["id"] for r in C.rows(path)}
    todo, mark = [(m, p, ss) for m in FOLLOW for p, ss in follow_shapes(a, m).items() if any(s["id"] not in done for s in ss)], C.Mark(a.out)
    for i, (m, p, ss) in enumerate(todo):
        if late(a) or (i and time.time() - t0 > a.budget):
            print(f"[follow] 还剩 {len(todo) - i} 种前缀长度" + ("，到时限了，不测" if late(a) else ""), flush=True)
            return 0 if late(a) else MORE
        me = ["follow", m, p]
        if mark.crashes(me) > 1:
            for s in ss:
                C.append(path, {"id": s["id"], "model": m, "prefix": p, "new": s["q_lens"][0], "status": "crashed"})
            print(f"[follow] {m} 前缀 {p} 崩了两次，跳过", flush=True)
            continue
        mark.start(me)
        cs, ss = b.follow_open(ss), None
        rounds = 2 if a.tier == "tiny" else a.groups
        b.soak(cs[0])
        for _ in range(2):
            b.follow_round(cs)
        good, st, bad = [], [], []
        while len(good) < rounds and len(bad) < rounds:
            t, why, snap = b.follow_round(cs)
            bad += [why] if why else []
            if why and not a.smoke:
                time.sleep(0.5)
                continue
            good.append(t)
            st.append(snap)
        line = []
        for j, c in enumerate(cs):
            la = b.ops.launch_args(c)
            row = {"id": c.id, "model": m, "prefix": p, "new": c.s["q_lens"][0], "tensors": c.tensors, "kv_copies": c.copies, "launches_per_sample": c.launches, "programs": math.prod(la["grid"]), "default": b.ops.default_cfg(c),
                   "work": c.work(), "numeric": b.errors(c.out0, c.out0, c.reference()), **state([x[j] for x in st]), "discarded": 0 if a.smoke else len(bad), "timing_valid": bool(good) and not a.smoke}
            if good:
                xs = [x for g in good for x in g[j]]
                row.update(ms=C.summ(xs), ci95=C.boot_ci(xs, n=1000))
                line.append(f"{row['new']} 个 {row['ms']['median']:.3f}")
            C.append(path, row)
        mark.done()
        print(f"[follow] {m} 前缀 {p}，新 token 数和默认耗时（ms）：" + ("，".join(line) or "一直在降频，没有可用数据"), flush=True)
    print(f"[follow] 做完，共 {len(C.rows(path))} 个形状", flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["compile", "follow", "screen", "prep", "tune", "test", "worker"])
    ap.add_argument("--shapes", default=os.path.join(C.HERE, "shapes", "shapes.json"))
    ap.add_argument("--real", default=os.path.join(C.HERE, "shapes", "real.pt"), help="录下的真实张量，数值核对用")
    ap.add_argument("--out", default="results/bench")
    ap.add_argument("--budget", type=float, default=60)
    ap.add_argument("--until", type=float, default=0, help="Unix 时间，到点这一步就收尾；0 为不限")
    ap.add_argument("--ops", default="extend,decode,decode_H", help="给空串就只编长历史短追问那两个")
    ap.add_argument("--jobs", type=int, default=0, help="同时开几个编译进程，0 为自动")
    ap.add_argument("--compile-timeout", type=float, default=90)
    ap.add_argument("--min-mem-mb", type=int, default=2500, help="可用内存低于这个数，就只留一个编译进程")
    ap.add_argument("--groups", type=int, default=16, help="正式测的组数，每组每边 2 个样本")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--base", default="", help='精测和测试拿谁当基准，JSON，例如 {"BLOCK_M":32,"BLOCK_N":32,"num_warps":4,"num_stages":1}；不给就是默认核')
    ap.add_argument("--sample-ms", type=float, default=4.0)
    ap.add_argument("--smoke", action="store_true", help="降频也照跑，结果标为计时无效；只验证能跑")
    ap.add_argument("--tier", choices=["full", "hour", "tiny"], default="full", help="full 全扫；hour 限时，顺序一样，做到哪算哪；tiny 冒烟")
    a = ap.parse_args()
    if a.stage == "worker":
        return worker(a)
    if a.tier == "tiny":
        a.top, a.sample_ms = 2, 1.0
    if a.tier == "hour":
        a.top = min(a.top, 4)
    a.jobs = a.jobs or max(1, min(C.cpus() - 1, C.mem_mb() // 2500, 16))
    os.makedirs(a.out, exist_ok=True)
    shapes = load_shapes(a)
    fams = [(f, op_of(f)) for f in a.ops.split(",") if of(shapes, op_of(f))]
    dev = C.device()
    if a.stage not in ("compile", "prep") and not a.smoke and not C.matrix_unit_ok(dev):
        raise SystemExit("这张卡比 sm_80 老，Triton 用不上张量核，正式计时没有代表性。只能加 --smoke 冒烟")
    import cases
    from cases import Case, Ops

    cases.SMOKE = a.smoke
    ops, gpu = Ops(), C.Gpu()
    defaults = {op: ops.default_cfg(Case(min(of(shapes, op), key=lambda s: s["work"]), copies=1)) for op in {o for _, o in fams}}
    C.append(os.path.join(a.out, "sessions.jsonl"), {"stage": a.stage, "device": dev, "vram": dict(zip(("free", "total", "driver_free"), C.vram())), "gpu": gpu.snap(), "telemetry": gpu.src, "telemetry_errors": gpu.err, "kernels": ops.origin, "defaults": defaults,
                                                     "smoke": a.smoke, "tier": a.tier, "jobs": a.jobs, "dtype": str(cases.DTYPE).split(".")[-1], "fp_fusion_env": os.environ.get("TRITON_DEFAULT_FP_FUSION"), "groups": a.groups, "sample_ms": a.sample_ms, "hot_c": gpu.HOT, "cool_c": gpu.COOL, "time": time.strftime("%F %T")})
    if a.stage in FREEZE and C.rows(os.path.join(a.out, FREEZE[a.stage] + ".jsonl")) and fams:
        print(f"[{a.stage}] 后一步已经开始，这一步不再加", flush=True)
        return 0
    if a.stage in ("compile", "prep"):
        return do_compile(a, shapes, fams, defaults)
    b = Bench(a, ops, gpu)
    r = do_follow(a, b) if a.stage == "follow" else do_time(a, a.stage, shapes, fams, b, defaults)
    if gpu.waits:
        print("等降温", gpu.waits, flush=True)
    return r


if __name__ == "__main__":
    sys.exit(main())
