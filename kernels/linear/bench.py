#!/usr/bin/env python3
"""性能测量：行数很少的线性层 y[T, N] = x[T, K] · w[N, K]ᵀ。每测完一种配置就写入结果；中断后重新运行同一条命令即可继续。

  python bench.py switch --out 目录           不写新内核的几种设置：默认路径、行填充、指定 BLAS 后端、按 N 分块
  python bench.py env --out 目录              环境变量 ROCBLAS_USE_HIPBLASLT 是否有用，输出是否需要 export
  python bench.py sweep --out 目录            扫描新内核的启动参数：先做数值检查，再分三轮淘汰
  python bench.py final --out 目录            扫描得到的前两组参数，与不写新内核的全部设置、wvSplitK 在同一个进程里轮流测量；写出 table.json
  python bench.py files a.py b.py --out 目录  测量若干文件里的 linear(x, w)，与不写新内核的全部设置比较
  python bench.py report --out 目录           汇总成 summary.md
  其他选项：--budget 秒数，到时间就停止，退出码 75；--smoke，小形状，只检查能否运行

记录里的名称：「原样」是默认路径 F.linear，「垫行」是行填充，「Lt」是指定 hipBLASLt，「切 N」是分块，「新核」是 rowmajor.py。

测量方法（先登记，后运行）
  预热  连续读取一块 2 GB 的显存，显存频率升到最高才开始；两段测量之间也读一遍，避免频率下降
  一轮  先读 100 毫秒，让 CPU 把后面的命令全部排进队列；各候选按随机次序各测一段，再按相反次序各测一段，两段取平均
  一段  同一个候选连续运行数次，丢弃第一次。单次只有几十到几百微秒，逐次打时间戳会使每次变长几微秒，因此只在第一次之后和最后各打一个，再取平均
  缓存  权重轮换使用，每种形状共 1 GB 以上，每次读到的都不在 96 MB 的片上缓存里。x 不轮换：真实模型里它是上一个算子刚写出的
  作废  测量期间显存频率低于 1,000 MHz，或者命令队列曾经跑空，整轮重测
  噪声  默认路径放两份互相比较，中位数偏差超过 2%，这一配置不计入，重测，最多三遍
下限  读取一遍权重的时间，按同一次测到的读带宽计算，即 PyTorch 对那块 2 GB 显存求和的速度。它不是理论上限（864 GB/s），较快的内核可能略低于 1 倍"""
import argparse
import glob
import json
import math
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import judge as J  # noqa: E402
import torch_linear as TL  # noqa: E402

SHAPES = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (24576, 4096), "down": (4096, 12288), "lm_head": (151936, 4096)}  # Qwen3-8B，(N, K)
LAYER = ["qkv", "o", "gate_up", "down"]  # 一层里的四个
TS = [1, 8, 64, 16, 128, 4, 32, 256, 2]  # 要紧的先测
KEY = (1, 8, 64)  # 登记的标准只看这三档
GROUPS, LOW_MHZ, OFF_BY, MORE, VERSION = 16, 1000, 0.02, 75, 1
DEV, AGAIN = J.DEV, "原样（再测）"
BOOT = "-".join(J.sha(x)[:6] for x in (os.uname().nodename, open("/proc/sys/kernel/random/boot_id").read()))
pct = lambda xs, p: sorted(xs)[round(p / 100 * (len(xs) - 1))]
med = statistics.median  # 普通的中位数，别人拿原始记录重算对得上
short = lambda c: "{kind} {BM}×{BN}×{BK} U{U} SK{SK} ROT{ROT} {num_warps}波 {num_stages}级".format(**{"SK": 1, "ROT": 1, "U": 1, **c}).replace(" U1 ", " ") if c else "—"


class Clock:
    """后台每 5 毫秒读一次显存频率、核心频率（MHz）、热点温度、功耗。读的是驱动给的文件，只有 AMD 有。"""

    def __init__(self):
        self.log, p = [], torch.cuda.get_device_properties(0)
        d = glob.glob(f"/sys/bus/pci/devices/{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0/hwmon/hwmon*") if torch.version.hip else []
        self.files = [(os.path.join(d[0], n), k) for n, k in (("freq2_input", 1e6), ("freq1_input", 1e6), ("temp2_input", 1e3), ("power1_average", 1e6))] if d else []
        self.top = max([int(x) for x in re.findall(r"(\d+)Mhz", open(d[0] + "/device/pp_dpm_mclk").read())], default=0) if d else 0
        if d: threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try: self.log.append((time.perf_counter(), *(int(open(f).read()) / k for f, k in self.files)))
            except OSError: pass
            time.sleep(0.005)

    def during(self, a, b): return [x[1:] for x in self.log if a <= x[0] <= b]


class Heat:
    """连着读一块 2 GB 的显存（卡小就少一点）。读得够快，显存频率才上得到顶。"""

    def __init__(self): self.x = torch.zeros(min(2**31, torch.cuda.get_device_properties(0).total_memory // 8) // 8, dtype=torch.int64, device=DEV)

    def __call__(self, n):
        for _ in range(n): self.x.sum()

    def up(self, clock, least=1.0):
        """读到频率到顶为止，至少 least 秒，最多 10 秒。返回到没到顶。"""
        torch.cuda.synchronize()
        t = time.perf_counter()
        while (a := time.perf_counter()) - t < 10:
            self(8); torch.cuda.synchronize()
            self.ms = (time.perf_counter() - a) / 8 * 1e3
            if a - t > least and (not clock.files or clock.log and clock.log[-1][1] >= clock.top): return True
        return False

    def gbps(self): return self.x.numel() * 8 / self.ms / 1e6


class Pool:
    """权重：每种形状备好几份轮着用，一共至少 total 字节，带行填充和不带行填充各一套。"""

    def __init__(self, names, ty, total):
        self.w, self.x = {}, {}
        for name in names:
            n, k = SHAPES[name]
            one, c = torch.randn(n, k, dtype=ty, device=DEV).mul_(0.05), max(1, math.ceil(total / (n * k * 2)))
            self.w[name, 0], self.w[name, 1] = [one.clone() for _ in range(c)], [TL.pad(one.clone()) for _ in range(c)]
            self.x[name] = torch.randn(256, k, dtype=ty, device=DEV)
        torch.cuda.empty_cache()

    def run(self, name, pad, fn, t):
        ws, x, i = self.w[name, pad], self.x[name][:t], [0]

        def go():
            i[0] = (i[0] + 1) % len(ws)
            fn(x, ws[i[0]])
        return go


def group(runs, reps, heat, pad, mid):
    """跑一组。返回 (每个臂的毫秒数, 队列有没有跑空, 取样开始和结束的时刻)。"""
    ev = lambda: torch.cuda.Event(enable_timing=True)
    order, now, segs = random.sample(range(len(runs)), len(runs)), time.perf_counter, []
    e0, t0 = ev(), now()
    e0.record()
    heat(pad)
    for i in order + order[::-1]:
        heat(mid)
        runs[i]()
        a, b = ev(), ev()
        a.record()
        for _ in range(reps[i]): runs[i]()
        b.record()
        segs.append((i, a, b, (now() - t0) * 1e3))
    segs[-1][2].synchronize()
    t1, ms = now(), [0.0] * len(runs)
    dry = any(h > e0.elapsed_time(a) for _, a, _, h in segs)  # 这一段开始时，后面的命令还没排完
    for i, a, b, _ in segs: ms[i] += a.elapsed_time(b) / reps[i] / 2
    return ms, dry, t0 + e0.elapsed_time(segs[0][1]) / 1e3, t1


def measure(runs, clock, heat, groups, reps=None, aa=(), least=1.0):
    """一格测一遍。aa 是互相比的那几对的下标。"""
    for f in runs: f(); f()
    warm = heat.up(clock, least)
    reps = reps or [max(2, min(12, math.ceil(3 / x))) for x in (group([f], [2], heat, 3, 0)[0][0] for f in runs)]
    pad, mid, got, clk, void = math.ceil(100 / heat.ms), 1, [], [], {}
    while len(got) < groups and sum(void.values()) < max(6, 2 * groups):
        ms, dry, a, b = group(runs, reps, heat, pad, mid)
        c = clock.during(a, b)
        low = bool(c) and min(x[0] for x in c) < LOW_MHZ
        if dry: pad = min(400, pad * 2)
        elif low: mid = min(16, mid * 2); heat.up(clock)
        if dry or low: k = "队列跑空" if dry else "显存频率低"; void[k] = void.get(k, 0) + 1; continue
        got.append([round(x * 1e3, 3) for x in ms])  # 微秒
        clk += c
    side = lambda k, f: round(f([x[k] for x in clk])) if clk else None
    return {"us": got, "reps": reps, "pad": pad, "mid": mid, "warm": warm, "void": void, "gbps": round(heat.gbps(), 1), "aa": [round(med([g[i] / g[j] for g in got]), 4) for i, j in aa] if got else None,
            "clock": {"显存最低": side(0, min), "核心中位": side(1, med), "热点最高": side(2, max), "功耗中位": side(3, med)}}


class Work:
    def __init__(self, a):
        self.a, self.t0, self.ty = a, time.time(), getattr(torch, a.dtype)
        self.path = os.path.join(a.out, a.part + ".jsonl")
        self.env = os.environ.get("ROCBLAS_USE_HIPBLASLT", "")
        self.gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-"
        self.who = J.sha(json.dumps([VERSION, a.part, a.dtype, a.smoke, self.env, self.gpu, BOOT] + [J.sha(open(f, "rb").read()) for f in [os.path.join(HERE, x) for x in ("rowmajor.py", "torch_linear.py", "wvsplitk.py")] + a.files]))
        self.rows = [r for r in read(self.path) if r["who"] == self.who]

    def start(self, names):
        self.clock, self.heat, self.pool = Clock(), Heat(), Pool(names, self.ty, 2**30 if not self.a.smoke else 2**26)

    def put(self, **r):
        r = {"who": self.who, "part": self.a.part, "env": self.env, **r, "gpu": self.gpu, "dtype": self.a.dtype, "boot": BOOT, "time": time.strftime("%F %T")}
        self.rows.append(r)
        open(self.path, "a", encoding="utf-8").write(json.dumps(r, ensure_ascii=False) + "\n")
        return r

    def late(self): return self.a.budget and time.time() - self.t0 > self.a.budget

    def cell(self, t, names, arms, **more):
        """一格：T 行，names 里几个形状一起测。arms(形状) 给出 [(名字, 是否用带行填充的权重, 函数)]，第一个是原样。"""
        runs, tags = [], []
        for name in names:
            todo = arms(name)
            for label, pad, fn in [todo[0], (AGAIN, *todo[0][1:])] + todo[1:]:
                runs.append(self.pool.run(name, pad, fn, t)); tags.append([name, label])
        aa = [(i, i + 1) for i, (_, x) in enumerate(tags) if x == tags[0][1]]
        for again in range(1 if self.a.smoke else 3):
            r = measure(runs, self.clock, self.heat, 2 if self.a.smoke else GROUPS, aa=aa)
            if ok := len(r["us"]) >= GROUPS and all(abs(x - 1) <= OFF_BY for x in r["aa"]): break
        torch.backends.cuda.preferred_blas_library("default")
        r = self.put(t=t, set="+".join(names), tags=tags, counts=bool(ok), tries=again + 1, **r, **more)
        show(r)
        return r


def read(path):
    try: return [json.loads(x) for x in open(path, encoding="utf-8") if x.endswith("}\n")]
    except OSError: return []


def best(r, name, keep):
    """这一格里某个形状、名字满足 keep 的臂中最快的：(下标, 中位微秒)。"""
    xs = [(med([g[i] for g in r["us"]]), i) for i, (s, l) in enumerate(r["tags"]) if s == name and keep(l)]
    return min(xs)[::-1] if xs else (None, None)


old = lambda l: l != AGAIN and not l.startswith(("新核", "wvSplitK", "文件"))  # 不写新核的设置


def show(r):
    if not r["us"]: return print(f"T={r['t']} {r['set']}：没有一组有效，作废 {r['void']}", flush=True)
    for s in dict.fromkeys(s for s, _ in r["tags"]):
        n, k = SHAPES[s]
        low = n * k * 2 / r["gbps"] / 1e3
        xs = sorted((med([g[i] for g in r["us"]]), l) for i, (q, l) in enumerate(r["tags"]) if q == s and l != AGAIN)
        base = next(x for x, l in xs if l == "原样")
        print(f"T={r['t']} {s}{'' if r['counts'] else '【不算数】'}：读一遍 {low:.0f} 微秒，原样 {base:.0f}（{base / low:.2f} 倍）；" + "；".join(f"{l} {x:.0f}" for x, l in xs[:6] if l != "原样"), flush=True)
    print(f"    自比 {r['aa']}，作废 {r['void'] or 0}，读带宽 {r['gbps']} GB/s，{r['clock']}", flush=True)


# ---------------------------------------------------------------- 各段
CK = """import torch, torch.nn.functional as F
x, w = (torch.randn(*s, dtype=torch.bfloat16, device="cuda") for s in ((8, 4096), (6144, 4096)))
a = F.linear(x, w).float(); torch.backends.cuda.preferred_blas_library("ck"); b = F.linear(x, w).float()
assert torch.allclose(a, b, rtol=0.05, atol=0.05 * a.abs().max().item()); print(torch.backends.cuda.preferred_blas_library())"""


def usable(w):
    """这份 PyTorch 能用哪几个后端。CK 默认不试，设 CK=1 才在单独的进程里试。返回过滤设置的函数。"""
    lib = torch.backends.cuda.preferred_blas_library
    lib("cublaslt"); lt = "lt" in str(lib()).lower(); lib("default")
    ck = bool(torch.version.hip and os.environ.get("CK")) and subprocess.run([sys.executable, "-c", CK], capture_output=True, timeout=180).returncode == 0
    print(f"PyTorch {torch.__version__}，默认后端 {lib()}；能切到 hipBLASLt：{lt}；能用 CK：{ck}；ROCBLAS_USE_HIPBLASLT={w.env or '没设'}", flush=True)
    return lambda name: [x for x in TL.settings(SHAPES[name][0]) if (lt or "Lt" not in x[0]) and (ck or "CK" not in x[0])]


def sets(ts, names=None): return [(t, s) for t in ts for s in (LAYER, ["lm_head"]) if not names or set(s) & set(names)]


def switch(w):
    done = {(r["t"], r["set"]) for r in w.rows if r["us"]}
    todo = [(t, s) for t, s in sets(KEY if w.env else TS) if (t, "+".join(s)) not in done]
    if not todo: return 0
    w.start(LAYER + ["lm_head"])
    arms = usable(w)
    for t, s in todo:
        if w.late(): return MORE
        w.cell(t, s, arms)
    return 0


def env(w):
    """哪一种环境变量下，不写新核能做到最快：三档每层合计取几何平均。"""
    rows, got = [r for r in read(os.path.join(w.a.out, "switch.jsonl")) if r["set"] == "+".join(LAYER) and r["boot"] == BOOT and r["us"]], {}
    for v in ("", "0", "1"):
        xs = [sum(best(r, s, old)[1] for s in LAYER) for t in KEY for r in [q for q in rows if q["env"] == v and q["t"] == t][-1:]]
        if len(xs) == len(KEY): got[v] = math.prod(xs) ** (1 / len(xs))
    v = min(got, key=got.get, default="")
    if v and got[v] < 0.99 * got.get("", math.inf): print(f"export ROCBLAS_USE_HIPBLASLT={v}")
    print(f"# 每层合计（三档几何平均，微秒）：{ {k or '没设': round(x, 1) for k, x in got.items()} }")
    return 0


def sound(w, K, c, t, memo={}):
    """这组启动参数算得对不对：小形状、垫过的行、奇数 T，两种输入。编不出来也算不行。"""
    key = json.dumps({k: v for k, v in c.items() if k != "ROT"}, sort_keys=True)
    path = os.path.join(w.a.out, "sweep-ok.jsonl")
    if not memo: memo.update({r["key"]: r["ok"] for r in read(path) if r["who"] == w.who}); memo[""] = True
    if key not in memo:
        ok, why, r, u = J.Case(1024, 4096, max(1, t - 1), 1, w.ty).check(lambda x, y: K.run(x, y, {**c, "ROT": 1}))
        memo[key] = ok
        open(path, "a", encoding="utf-8").write(json.dumps({"who": w.who, "key": key, "ok": ok, "why": why, "rmse_x": r}, ensure_ascii=False) + "\n")
    return memo[key]


def cands(K, t, n, k, smoke):
    cs = [{**c, "ROT": 1} for c in K.space(t) if K.fits(n, k, c)]
    return random.Random(t).sample(cs, 6) if smoke else cs


def sweep(w):
    """三轮：全部编译参数各跑一组 → 留 16 组，各配三种起点错开，跑两组 → 留 8 组，跑六组。"""
    import rowmajor as K
    done = {(r["t"], r["shape"]) for r in w.rows}
    todo = [(t, s) for t in TS for s in ["gate_up", "down", "qkv", "o", "lm_head"] if (t, s) not in done]
    if not todo: return 0
    w.start(LAYER + ["lm_head"])
    for t, s in todo:
        if w.late(): return MORE
        (n, k), a = SHAPES[s], time.time()
        cs = cands(K, t, n, k, w.a.smoke)
        all_, cs = len(cs), [c for c in cs if sound(w, K, c, t)]
        rounds, reps = [], max(2, min(8, math.ceil(0.6 / (n * k * 2 / 8e8))))
        for keep, groups in ((16, 1), (8, 2), (8, 6)):
            r = measure([w.pool.run(s, 1, lambda x, y, c=c: K.run(x, y, c), t) for c in cs], w.clock, w.heat, groups, reps=[reps] * len(cs), least=0.05 if rounds else 0.5)
            if not r["us"]: break
            top = sorted(zip([med([g[i] for g in r["us"]]) for i in range(len(cs))], cs), key=lambda z: z[0])
            rounds.append([[round(x, 1), c] for x, c in top])
            cs = [c for _, c in top[:keep]]
            if len(rounds) == 1: cs = [{**c, "ROT": z} for c in cs for z in (0, 1, 5)]
        if len(rounds) < 3: print(f"T={t} {s}：没测成，作废 {r['void']}", flush=True); continue
        w.put(t=t, shape=s, tried=all_, sound=len(rounds[0]), rounds=rounds, gbps=r["gbps"], clock=r["clock"], void=r["void"])
        print(f"T={t} {s}：{all_} 组里 {len(rounds[0])} 组算得对，最快 {rounds[2][0][0]:.0f} 微秒（读一遍 {n * k * 2 / r['gbps'] / 1e3:.0f}），{short(rounds[2][0][1])}；第二 {rounds[2][1][0]:.0f}，{short(rounds[2][1][1])}  用了 {time.time() - a:.0f} 秒", flush=True)
    return 0


def final(w):
    import rowmajor as K
    done = {(r["t"], r["set"]) for r in w.rows if r["us"]}
    found = {(r["t"], r["shape"]): r["rounds"][2] for r in read(os.path.join(w.a.out, "sweep.jsonl")) if r["boot"] == BOOT}
    todo = [(t, s) for t, s in sets(TS) if (t, "+".join(s)) not in done and all((t, x) in found for x in s)]
    if todo:
        w.start(LAYER + ["lm_head"])
        arms, wv = usable(w), None
        if os.path.exists(os.path.join(os.environ.get("WV_DIR") or HERE + "/wv", "wvsplitk.so")):
            p = subprocess.run([sys.executable, os.path.join(HERE, "wvsplitk.py")], capture_output=True, text=True, timeout=300)
            print("\n".join((p.stdout + p.stderr).strip().split("\n")[-15:]), flush=True)
            if p.returncode == 0: import wvsplitk as wv
        if not wv: print("wvSplitK 没有编译或数值检查没有通过，不参与比较", flush=True)
        for t, s in todo:
            if w.late(): return MORE
            new = {}
            for x in s:  # 这个形状、这个 T（和旁边的奇数 T）都算得对，才计时
                for _, c in found[t, x][:4]:
                    if len(new.setdefault(x, [])) < 2 and all(J.Case(*SHAPES[x], q, 1, w.ty).check(lambda a, b: K.run(a, b, c))[0] for q in {t, max(1, t - 1) if x != "lm_head" else t}): new[x].append(c)
            def every(x):
                more = [(f"wvSplitK {g} 组", 1, lambda a, b, g=g: wv.run(a, b, g)) for g in (48, 96)] if wv and t <= wv.MAX_T else []
                return arms(x) + [("新核 " + short(c), 1, lambda a, b, c=c: K.run(a, b, c)) for c in new[x]] + more
            w.cell(t, s, every, cfg={"新核 " + short(c): c for x in s for c in new[x]})
    table = {}
    for r in (r for r in w.rows if r["us"]):
        for x in r["set"].split("+"):
            i, _ = best(r, x, lambda l: l.startswith("新核"))
            if i is not None: table["%d,%d,%d" % (*SHAPES[x], r["t"])] = r["cfg"][r["tags"][i][1]]
    if table: json.dump(table, open(os.path.join(w.a.out, "table.json"), "w"), indent=0)
    # 四个形状用同一种设置时哪种最快，整机那步的「不写新核」就用它
    rs = [r for r in w.rows if r["us"] and r["set"] == "+".join(LAYER) and r["t"] in KEY]
    score = lambda l: math.prod(sum(best(r, x, lambda z: z == l)[1] for x in LAYER) for r in rs)
    if rs: open(os.path.join(w.a.out, "best.txt"), "w").write(min(["垫行"] + [l for l in dict.fromkeys(l for _, l in rs[0]["tags"]) if old(l) and l != "原样" and "切" not in l], key=score) + "\n")
    return 0


def files(w):
    """给几个文件，测里面的 linear(x, w)。文件里写 LAYOUT = "plain" 就使用不带行填充的权重，不写就使用带行填充的。"""
    done = {(r["t"], r["set"]) for r in w.rows if r["us"]}
    ms = [(os.path.basename(f), J.load(f)) for f in w.a.files]
    todo = [(t, s) for t, s in sets(w.a.ts or KEY) if (t, "+".join(s)) not in done]
    if not todo: return 0
    w.start(LAYER + ["lm_head"])
    arms = usable(w)
    for t, s in todo:
        if w.late(): return MORE
        w.cell(t, s, lambda x: arms(x) + [("文件 " + n, int(getattr(m, "LAYOUT", "pad") != "plain"), m.linear) for n, m in ms])
    return 0


# ---------------------------------------------------------------- 汇总
def report(w):
    d, L = w.a.out, []
    rows = [r for p in ("switch", "final", "files") for r in read(os.path.join(d, p + ".jsonl")) if r["us"]]
    rows = [r for r in rows if r["boot"] == max(rows, key=lambda q: q["time"])["boot"]]
    layer = "+".join(LAYER)

    def line(r, s, name):
        n, k = SHAPES[s]
        low = n * k * 2 / r["gbps"] / 1e3
        xs = {l: med([g[i] for g in r["us"]]) for i, (q, l) in enumerate(r["tags"]) if q == s and l != AGAIN}
        return f"- {name}：读一遍 {low:.0f}；" + "；".join(f"{l} {x:.0f}（{x / low:.2f}）" for l, x in sorted(xs.items(), key=lambda z: z[1]))

    def total(r, keep):
        """每组里四个形状各取 keep 里最快的那个臂，加起来。返回 (每组一个数, 用的是哪几个臂)。"""
        ix = [best(r, s, keep)[0] for s in LAYER]
        return ([sum(g[i] for i in ix) for g in r["us"]], [r["tags"][i][1] for i in ix]) if None not in ix else (None, None)

    L += ["单位微秒，每组一个数，写中位数；括号里是「读一遍权重」的几倍。读一遍按当时量到的读带宽算。", ""]
    for part, title in (("switch", "不写新核能到哪"), ("final", "新核和不写新核放在一起测"), ("files", "交上来的文件")):
        rs = sorted((r for r in rows if r["part"] == part), key=lambda r: (r["env"], r["set"] != layer, r["t"]))
        if not rs: continue
        L += [f"## {title}", ""]
        for r in rs:
            L.append(f"### T={r['t']}  {'一层四个' if r['set'] == layer else 'lm_head'}" + (f"  ROCBLAS_USE_HIPBLASLT={r['env']}" if r["env"] else "") + ("" if r["counts"] else "  【不算数：自比偏 2% 以上，或有效组不够】"))
            L += [line(r, s, s) for s in r["set"].split("+")]
            if r["set"] == layer:
                low = sum(math.prod(SHAPES[s]) for s in LAYER) * 2 / r["gbps"] / 1e3
                a, _ = total(r, lambda l: l == "原样")
                b, use = total(r, old)
                same = {x: med(total(r, lambda l, x=x: l == x)[0]) for x in dict.fromkeys(l for _, l in r["tags"]) if old(x) and "切" not in x}
                L.append(f"- 每层合计，四个用同一种设置：" + "；".join(f"{k} {v:.0f}（{v / low:.2f}）" for k, v in same.items()))
                L.append(f"- 每层合计：读一遍 {low:.0f}；原样 {med(a):.0f}（{med(a) / low:.2f}）；不写新核最好 {med(b):.0f}（{med(b) / low:.2f}；{ '、'.join(f'{x} {y}' for x, y in zip(LAYER, use)) }）")
                for head, name in (("新核", "新核"), ("wvSplitK", "wvSplitK"), ("文件", "文件")):
                    c, use = total(r, lambda l: l.startswith(head))
                    if c:
                        q = [x / y for x, y in zip(b, c)]
                        L.append(f"- 每层合计，{name} {med(c):.0f}（{med(c) / low:.2f}）；对原样 {med([x / y for x, y in zip(a, c)]):.2f} 倍，对不写新核最好的 {med(q):.3f} 倍（{pct(q, 10):.3f}–{pct(q, 90):.3f}）")
            L += [f"- 自比 {r['aa']}，作废 {r['void'] or 0}，读带宽 {r['gbps']} GB/s，{r['clock']}", ""]
    t, js, fine = os.path.join(d, "table.json"), read(os.path.join(d, "judge.jsonl")), False
    L += ["## 数值正确性", ""]
    for tab, name in (("", "没有扫描参数时的默认参数"), (J.sha(open(t, "rb").read()) if os.path.exists(t) else "-", "这次选出来的启动参数")):
        new = [r["src"] for r in js if r.get("table") == tab][-1:]
        xs, bad = [{r[k]: r["ok" if k == "case" else "caught"] for r in js if r.get("table") == tab and [r["src"]] == new and k in r} for k in ("case", "wrong")]
        if tab: fine = bool(xs) and all(xs.values())
        L.append(f"- {name}：" + (f"{len(xs)} 个用例，{sum(not v for v in xs.values())} 个不对" if xs else "还没查") + (f"；故意写错的 {len(bad)} 个版本拦下 {sum(bad.values())} 个" if bad else ""))
    L.append("")
    now = {r["t"]: r for r in rows if r["part"] == "final" and r["set"] == layer and r["counts"]}
    if all(t in now for t in KEY):
        q = {t: med([x / y for x, y in zip(total(now[t], old)[0], total(now[t], lambda l: l.startswith("新核"))[0])]) for t in KEY}
        say = "三档都在 1.15 倍以上：换内核有用" if min(q.values()) >= 1.15 else "只改设置已经达到新内核的 0.9 倍以上：改设置就够" if max(q.values()) <= 1 / 0.9 else "两条标准都没有满足：逐档报告，不下结论"
        L += ["## 对照登记的标准", "", "每层合计，新核对不写新核最好的一档：" + "，".join(f"T={t} {x:.3f} 倍" for t, x in q.items()) + "。" + say + ("" if fine else "。（选出的参数还没有全部通过数值检查，这一句暂不成立）"), ""]
    else: L += ["## 对照登记的标准", "", f"T={KEY} 三档还没有测全，不下结论", ""]
    if os.path.exists(t): L += ["## 这次选出来的启动参数（N, K, T 档）", ""] + [f"- {k}：{short(c)}" for k, c in json.load(open(t)).items()] + [""]
    bad = [r for r in read(os.path.join(d, "sweep-ok.jsonl")) if not r["ok"]]
    if bad: L += [f"扫参时 {len(bad)} 组参数编不出来或算不对，没有计时，见 sweep-ok.jsonl", ""]
    open(os.path.join(d, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["switch", "env", "sweep", "final", "files", "report"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--ts", type=int, nargs="*", help="files 那段测哪几档 T，不写就是 1 8 64")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.smoke: small()
    return globals()[a.part](Work(a))


def small():
    """--smoke 用的小形状，只测两档 T。"""
    global KEY
    KEY = (1, 8)
    SHAPES.update({"qkv": (1536, 1024), "o": (1024, 1024), "gate_up": (17408, 1024), "down": (1024, 3072), "lm_head": (18944, 1024)})
    TS[:] = [1, 8]


if __name__ == "__main__":
    sys.exit(main())
