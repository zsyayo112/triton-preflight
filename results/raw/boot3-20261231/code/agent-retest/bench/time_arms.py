#!/usr/bin/env python3
"""一条命令：先查对错，再计时。对错没过的臂自动不计时（只当对照的 hk-dsl 除外，表里会写明它没过）。每测完一格就落盘；断了、崩了，再跑同一条命令接着做。

  python bench/time_arms.py --sgl SGLang算子目录 --out 结果目录 [臂名 ...]     不写 --cells 就测确认集，规则写在 PROTOCOL.md
  加 --budget 秒数：到点就在两格之间停下，退出码 75，再跑同一条命令接着做。和别人合用一张卡时用

对错  先过 judge/judge.py 的全部边角形状和故意写错的版本；计时前再拿这一格自己的形状查一遍
计时  同一张卡、同一个进程里，默认核和各臂轮流跑。规矩先定后测：
  预热  连着读一块 2 GB 的显存，读到显存频率升到顶（W7900 是 1124 MHz）才开测。不拿默认核热身：它读得太慢，频率会停在 456 或 772
  一组  先读 100 毫秒那块 2 GB 垫着（不取样；只读 30 毫秒，头几次还会慢 1.5%），让 CPU 赶在显卡前面把后面的命令全排进队列；再按随机顺序每个臂跑一段，然后倒过来再跑一遍。段和段之间也读它一遍，免得一串慢的把频率拖下来
  一段  同一个臂连跑几次，头一次丢掉，其余每次单独计时。一组里这个臂的耗时是两段的平均
  作废  这一组进行中显存频率低过 1000 MHz（只有 AMD 读得到），或者队列跑空过，整组作废重测
  噪声  默认核放两份互相比。中位数偏离 1.00 超过 2%，这一格不算数，重测，最多三遍
  间隔  命令早就排在队列里，两次启动之间没有空档：空过 0.1 秒，下一次会慢一两成
  缓存  KV 备好几份轮着用，总量 1 GB 以上：真模型是一层接一层，上一层的 KV 不会留在卡上的缓存里等着
结果  结果目录/table.md。每组一个数，写中位数和 p10、p90，单位是每层毫秒；倍数也是每组自己除完再取。编译和首次调用不算在内"""
import argparse
import glob
import importlib
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
import types

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "kernels"), os.path.join(ROOT, "judge")]
import judge as J  # noqa: E402

A, B = (24, 4, 256), (32, 8, 128)  # 查询头、KV 头、头维
# 一格：头数、历史长度、新 token 数、几个请求一起来。每个请求长短不一时，两个长度都写成一串
# A 组，对外报的 14 格，按要紧的排先后。挑块的时候用过
CELLS = [(m, 32768, t, 1) for t in (64, 256, 1024, 16, 4) for m in (A, B)] + [(m, p, 64, 1) for p in (8192, 131072) for m in (A, B)]
# B 组，挑块时没碰过的 14 格：历史、新 token 数、头数、混批都换新的，只用来看块表是不是光对着上面那几格调的。混批的长度是种子 7 抽的
CELLS += [(A, 16384, 24, 1), (B, 65536, 24, 1), (A, 65536, 96, 1), (B, 16384, 96, 1), (A, 16384, 384, 1), (B, 65536, 384, 1),
          ((40, 8, 128), 16384, 24, 1), ((16, 8, 128), 65536, 24, 1), ((28, 4, 128), 16384, 96, 1), ((40, 8, 128), 65536, 96, 1), ((16, 8, 128), 16384, 384, 1), ((28, 4, 128), 65536, 384, 1),
          (A, (10053, 6223), (120, 11), 2), (B, (18098, 11290, 4811, 16725), (9, 49, 11, 12), 4)]
SET = {json.dumps(c): "AB"[i > 13] for i, c in enumerate(CELLS)}
# 默认核只换块参数和提示。新核要是赢不了这几组，改改参数就够了，不用换内核。扫过 33 种，各格最快的都在这几组和原样里面
BLOCKS = [{"BLOCK_M": m, "BLOCK_N": n, "num_warps": w, **h} for m, n, w, h in ((32, 64, 4, {}), (32, 64, 4, {"HINTS": 0}), (64, 64, 8, {}), (64, 64, 4, {"HINTS": 0}), (64, 32, 4, {}), (32, 32, 4, {}))]
DEF, AGAIN = "默认核", "默认核（再测）"
PUBLIC = {(A, 32768, 64): 1.14, (A, 32768, 256): 4.45, (A, 32768, 1024): 17.4}  # hk-dsl 自己公开的 W7900D 数，每层毫秒
GROUPS, LOW_MHZ, OFF_BY = 16, 1000, 0.02
VERSION = 5  # 脚本版本，记在每条结果里。1：拿默认核热身。2：读 2 GB 显存热身，组间、段间也用它垫；参数里可以写 HINTS=0。4：一组开头真的垫满 100 毫秒（第 2 版把读一遍的时间算大了，有的格只垫了几毫秒；第 3 版没改全，正式计时没用过它）；加了 vLLM 自动调优的候选，换了默认核的几组参数，一批里的请求可以长短不一。5：热身那块显存按总显存定大小，不看驱动报的空闲；它多大、读一遍几毫秒，记进结果
HINTS = ("waves_per_eu", "matrix_instr_nonkdim", "kpack")  # 给 AMD 数据中心卡调的编译提示。参数里写 HINTS=0 就全去掉
BOOT = "-".join(J.sha(x)[:6] for x in (os.uname().nodename, open("/proc/sys/kernel/random/boot_id").read()))  # 前一半换一台（或重建一次）云主机就变，后一半物理机重启才变。用来数「几次方向一致」
pct = lambda xs, p: sorted(xs)[round(p / 100 * (len(xs) - 1))]
each = lambda x, b: [x] * b if isinstance(x, int) else list(x)  # 一批里每个请求的长度
say = lambda x: str(x) if isinstance(x, int) else "+".join(map(str, x))


def label(cfg):
    if "arm" not in cfg: return f"默认核 {cfg['BLOCK_M']}×{cfg['BLOCK_N']}/{cfg['num_warps']}" + "　去提示" * ("HINTS" in cfg)
    return " ".join([cfg["arm"]] + [f"{k}={v}" for k, v in cfg.items() if k != "arm"])


def reference(cfg):
    """只当对照的臂：误差过了线也照样计时。"""
    return "arm" in cfg and getattr(importlib.import_module("arms." + cfg["arm"]), "REFERENCE", False)


def tries(names, cell):
    """有的臂另有几组参数只在计时时试（SWEEP），或者每一格另有一串候选（vLLM 的自动调优）：全测。"""
    (H, KH, D), p, t, b = cell
    ps, ts = each(p, b), each(t, b)
    ms = [(n, m) for n in names for m in [importlib.import_module("arms." + n)] if not m.supports({"q_lens": ts, "prefix_lens": ps, "dim": D, "heads": H, "kv_heads": KH})]
    return [{"arm": n, **c} for n, m in ms for c in getattr(m, "SWEEP", [])] + [{"arm": n, "TRY": i} for n, m in ms if hasattr(m, "tries") for i in range(len(m.tries(b, max(ts), sum(ps) // b + max(ts), H, KH, D)))]


class Clock:
    """后台每 5 毫秒读一次显存频率、核心频率（MHz）、热点温度、功耗。读的是驱动给的文件，只有 AMD 有。"""

    def __init__(self):
        self.log, p = [], torch.cuda.get_device_properties(0)
        d = glob.glob(f"/sys/bus/pci/devices/{getattr(p, 'pci_domain_id', 0):04x}:{p.pci_bus_id:02x}:{p.pci_device_id:02x}.0/hwmon/hwmon*") if J.HIP else []
        self.files = [(os.path.join(d[0], n), k) for n, k in (("freq2_input", 1e6), ("freq1_input", 1e6), ("temp2_input", 1e3), ("power1_average", 1e6))] if d else []
        self.top = max([int(x) for x in re.findall(r"(\d+)Mhz", open(d[0] + "/device/pp_dpm_mclk").read())], default=0) if d else 0
        try: self.card = J.sha(open(d[0] + "/device/unique_id").read())[:6]  # 哪一张卡
        except (OSError, IndexError): self.card = None
        if d: threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while True:
            try: self.log.append((time.perf_counter(), *(int(open(f).read()) / k for f, k in self.files)))
            except OSError: pass
            time.sleep(0.005)

    def during(self, a, b): return [x[1:] for x in self.log if a <= x[0] <= b]


class Heat:
    """连着读一块 2 GB 的显存（卡小就少一点）。读得够快，显存频率才上得到顶。"""

    def __init__(self): self.x = torch.zeros(min(2**31, torch.cuda.get_device_properties(0).total_memory // 8) // 8, dtype=torch.int64, device=J.DEV)  # 按总显存算。空闲显存不能信：驱动会把同一台主机上别的卡的占用也减掉，报过 0。真放不下，这里会报错

    def __call__(self, n):
        for _ in range(n): self.x.sum()

    def up(self, clock):
        """读到频率到顶为止，至少 1 秒，最多 10 秒。返回到没到顶。"""
        torch.cuda.synchronize()  # 前面排着的活先做完，不然会算到读一遍的时间里
        t = time.perf_counter()
        while (a := time.perf_counter()) - t < 10:
            self(8); torch.cuda.synchronize()
            self.ms = (time.perf_counter() - a) / 8 * 1e3  # 读一遍要几毫秒。只看最后这 8 遍，头几遍带着加载的时间
            if a - t > 1 and (not clock.files or clock.log[-1][1] >= clock.top): return True
        return False


def bare(fn, *x, **kw):
    """不带那几个编译提示跑一次。"""
    from triton.runtime.jit import JITFunction

    real = JITFunction.run
    JITFunction.run = lambda f, *a, grid, warmup, **k: real(f, *a, grid=grid, warmup=warmup, **{n: v for n, v in k.items() if n not in HINTS})
    try: fn(*x, **kw)
    finally: JITFunction.run = real


class Cell:
    """一格：一种头数、前缀长度、新 token 数、几个请求一起来。"""

    def __init__(self, cell, default, ty):
        m, p, t, b = cell
        self.default, self.ext = default, sys.modules[default.__module__]
        self.sizes, self.case = self.ext._get_block_sizes_for_extend_attention, J.Case(m, each(t, b), each(p, b), False, ty)

    def arm(self, cfg):
        """把一组配置包成裁判认得的样子。"""
        if "HINTS" in cfg:
            m, kw = self.arm({k: v for k, v in cfg.items() if k != "HINTS"})
            return types.SimpleNamespace(supports=m.supports, fwd=lambda *x, **k: bare(m.fwd, *x, **k), _buf=getattr(m, "_buf", {})), kw
        if "arm" in cfg: return importlib.import_module("arms." + cfg["arm"]), {k: v for k, v in cfg.items() if k != "arm"}

        def fwd(*x, **k):
            self.ext._get_block_sizes_for_extend_attention = lambda q, v: (*self.sizes(q, v)[:3], cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["num_warps"])
            try: self.default(*x, **k)
            finally: self.ext._get_block_sizes_for_extend_attention = self.sizes
        return types.SimpleNamespace(supports=lambda s: None, fwd=fwd), {}

    def check(self, cfgs):
        """这一格的形状上各臂对不对。返回 {名字: 结论}。"""
        jd = J.Judge(self.default)
        return {DEF: {k: v for k, v in jd.base(self.case).items() if k in ("ok", "why", "rmse_x", "max_over_ulp")}, **{label(c): jd.look(self.case, *self.arm(c)) for c in cfgs}}

    def load(self):
        """换成计时用的输入：前缀连着放，KV 备好几份。"""
        c, P = self.case, sum(self.case.p)
        s, n = c.made[0], max(2, math.ceil(2**30 / (2 * P * c.KH * c.D * 2)))
        kbs, vbs, o = [c.kb[:P].clone() for _ in range(n)], [c.vb[:P].clone() for _ in range(n)], torch.empty_like(s["q"])
        fixed, more = (c.qo, c.kv, torch.arange(P, device=J.DEV), None, True, None, max(c.q), 1.0, 1.0, c.scale), {"extend_seq_lens_cpu": c.q}
        self.case, self.copies, self.turn = None, n, 0
        torch.cuda.empty_cache()

        def run(fn, kw):
            def go():
                self.turn = i = (self.turn + 1) % n
                fn(s["q"], s["k"], s["v"], o, kbs[i], vbs[i], *fixed, **more, **kw)
            return go
        return run


def group(runs, reps, heat, pad, mid):
    """跑一组。返回 (每个臂的毫秒数, 队列有没有跑空, 取样开始和结束的时刻)。"""
    ev = lambda: torch.cuda.Event(enable_timing=True)
    order, now = random.sample(range(len(runs)), len(runs)), time.perf_counter
    e0, segs, t0 = ev(), [], now()
    e0.record()
    heat(pad)
    for i in order + order[::-1]:
        heat(mid)
        es, hs = [ev()], []
        es[0].record()
        for _ in range(1 + reps[i]):
            runs[i]()
            hs.append((now() - t0) * 1e3)
            es.append(ev())
            es[-1].record()
        segs.append((i, es, hs))
    es[-1].synchronize()
    t1, ms, dry = now(), [[] for _ in runs], False
    for i, es, hs in segs:
        dry |= any(h > e0.elapsed_time(e) for h, e in zip(hs, es))  # 显卡已经做到这里了，命令才刚下来
        ms[i] += [es[k].elapsed_time(es[k + 1]) for k in range(1, len(es) - 1)]
    return [sum(x) / len(x) for x in ms], dry, t0 + e0.elapsed_time(segs[0][1][0]) / 1e3, t1


def measure(runs, copies, clock, heat, groups):
    """一格测一遍。返回这一格的记录。"""
    one = lambda f, n: [f() for _ in range(n)]
    for f in runs: one(f, copies)  # 每份 KV 都先走一遍：有的臂头一次见到要做准备
    warm = heat.up(clock)
    rough = [group([f], [2], heat, 4, 0)[0][0] for f in runs]
    reps, pad, mid = [max(2, min(8, math.ceil(3 / x))) for x in rough], math.ceil(100 / heat.ms), 1
    got, clk, void = [], [], {}
    while len(got) < groups and sum(void.values()) < 2 * groups:
        ms, dry, a, b = group(runs, reps, heat, pad, mid)
        c = clock.during(a, b)
        low = bool(c) and min(x[0] for x in c) < LOW_MHZ
        if dry: pad = min(400, pad * 2)
        elif low: mid = min(16, mid * 2); heat.up(clock)
        if dry or low: void["队列跑空" if dry else "显存频率低"] = void.get("队列跑空" if dry else "显存频率低", 0) + 1; continue
        got.append([round(x, 5) for x in ms])
        clk += c
    side = lambda k, f: round(f([x[k] for x in clk])) if clk else None
    return {"t": got, "reps": reps, "pad": pad, "mid": mid, "warm": warm, "heat": [heat.x.numel() * 8, round(heat.ms, 3)], "void": void, "aa": round(pct([g[0] / g[1] for g in got], 50), 4) if got else None,
            "clock": {"显存最低": side(0, min), "核心中位": side(1, lambda v: pct(v, 50)), "热点最高": side(2, max), "功耗中位": side(3, lambda v: pct(v, 50))}}


def programs(run):
    """这个臂在这一格启动了哪些内核、多少个工作组、什么块。"""
    from triton.runtime.jit import JITFunction

    got, real = [], JITFunction.run

    def spy(f, *x, grid, warmup, **k):
        got.append(f"{f.__name__} {'×'.join(str(int(y)) for y in grid)}＝{math.prod(int(y) for y in grid)} 组 " + " ".join(f"{n}={v}" for n, v in k.items() if n in ("BM", "BN", "SPLITS", "N_SPLITS", "BLOCK_M", "BLOCK_N", "block_m", "block_n", "num_warps", *HINTS)))
        return real(f, *x, grid=grid, warmup=warmup, **k)
    JITFunction.run = spy
    try: run()
    finally: JITFunction.run = real
    return got


def table(rows, path):
    L = ["每层毫秒：中位数（p10–p90）。后面是默认核的耗时除以它的耗时，每组自己除完再取中位数。", ""]
    for r in rows:
        (H, KH, D), p, t, b = r["cell"]
        L += [f"## {H}/{KH}/{D}，前缀 {say(p)}，新 token {say(t)}" + (f"，{b} 个请求一起来" if b > 1 else "") + ("" if r["counts"] else "  【不算数：默认核自己比自己差 2% 以上，或有效组不够】"), f"噪声：默认核比默认核 {r['aa']}；{len(r['t'])} 组有效，作废 {r['void'] or 0}；{r['clock']}"]
        tried = {}
        for i, n in sorted(enumerate(r["names"]), key=lambda x: pct([g[x[0]] for g in r["t"]], 50) if r["t"] else 0):
            if " TRY=" in n:
                a = n.split(" TRY=")[0]
                tried[a] = tried.get(a, 0) + 1
                if tried[a] > 1: continue  # 只写最快的候选，其余在 time.jsonl 里
            xs, rs = [g[i] for g in r["t"]], [g[0] / g[i] for g in r["t"]]
            v = r["numeric"].get(n, {"ok": True})
            if xs: L.append(f"- {n}：{pct(xs, 50):.3f}（{pct(xs, 10):.3f}–{pct(xs, 90):.3f}），{pct(rs, 50):.2f} 倍（{pct(rs, 10):.2f}–{pct(rs, 90):.2f}）" + ("" if v["ok"] else f"  【对错没过：{v['why'][:60]}。只当对照】"))
        if b == 1 and (pub := PUBLIC.get((tuple(r["cell"][0]), p, t))): L.append(f"- 对照：hk-dsl 自己公开的数 {pub}，不是我们测的")
        L += [f"- {a} 的自动调优：{k} 个候选里最快的写在上面" for a, k in tried.items()]
        L += [f"- 没计时 {n}：{v['why'][:80]}" for n, v in r["numeric"].items() if n not in r["names"]] + [""]
    open(path, "w", encoding="utf-8").write("\n".join(L) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="只比这几个臂；不写就是 kernels/arms/ 里的全部")
    ap.add_argument("--sgl", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--cells", nargs="*", help="只测这几格，写成 24,4,256,32768,64；最后再加一个数就是几个请求一起来，长短不一就写成 24,4,256,4096+9000,64+17")
    ap.add_argument("--more", default="[]", help='再加几组参数，JSON，例如 [{"arm": "vllm_segmented", "GROUPS": 512}]')
    ap.add_argument("--groups", type=int, default=GROUPS)
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--no-tries", action="store_true", help="不测 vLLM 自动调优的那串候选")
    ap.add_argument("--skip-judge", action="store_true", help="冒烟用：不先跑边角形状")
    a, t0 = ap.parse_args(), time.time()
    names = a.names or sorted(f[:-3] for f in os.listdir(os.path.join(ROOT, "kernels", "arms")) if f.endswith(".py") and not f.startswith("_"))
    os.makedirs(a.out, exist_ok=True)
    ty, log, out = getattr(torch, a.dtype), os.path.join(a.out, "judge.jsonl"), os.path.join(a.out, "time.jsonl")
    if not a.skip_judge:
        while (rc := subprocess.call([sys.executable, os.path.join(ROOT, "judge", "judge.py"), DEF, *[n for n in names if not reference({"arm": n})], "--sgl", a.sgl, "--dtype", a.dtype, "--out", log])) == J.MORE: pass
        if rc not in (0, 1): return rc
    # 边角形状全过的才留下。一个臂的 JUDGE 参数（逼出空段用的）没过，这个臂就全不要
    src = {n: J.stamp(n) for n in names}
    need = {J.Case(m, q, p, f, None).name for m in J.MODELS for q, p in J.EDGES for f in (True, False)}
    rs = [r for r in J.read(log) if r["how"] is None and r["dtype"] == a.dtype and src.get(r["arm"]) == r["src"]]
    good = lambda n, c: a.skip_judge or need <= {r["case"] for r in rs if (r["arm"], r["cfg"]) == (n, c)} and all(r["ok"] is not False for r in rs if (r["arm"], r["cfg"]) == (n, c))
    cfgs = []
    for n in names:
        m = importlib.import_module("arms." + n)
        sound = all(good(n, c) for c in getattr(m, "JUDGE", []))
        for c in m.CONFIGS:
            if sound and good(n, c) or reference({"arm": n}): cfgs.append({"arm": n, **c})
            else: print(f"不计时 {label({'arm': n, **c})}：对错没过，或者没查完", flush=True)
    cfgs += json.loads(a.more) + BLOCKS
    default, clock, heat, gpu = J.default_kernel(a.sgl), Clock(), Heat(), torch.cuda.get_device_name(0)
    who = J.sha(json.dumps([VERSION, src, cfgs, a.dtype, gpu, BOOT], sort_keys=True))  # 脚本、源码、参数、精度、卡、开机有一样变了就从头测，不和旧的混
    num = lambda x: tuple(map(int, x.split("+"))) if "+" in x else int(x)
    cells = [(tuple(map(int, x[:3])), num(x[3]), num(x[4]), int(x[5]) if len(x) > 5 else x[3].count("+") + 1) for x in (c.split(",") for c in a.cells)] if a.cells else CELLS
    old = [r for r in J.read(out) if r["who"] == who]
    put = lambda r: open(out, "a", encoding="utf-8").write(json.dumps({"who": who, **r}, ensure_ascii=False) + "\n")
    rows = {json.dumps(r["cell"]): r for r in old if "t" in r}
    for cell in cells:
        k, tag = json.dumps(cell), f"{'/'.join(map(str, cell[0]))} 前缀 {say(cell[1])} 新 {say(cell[2])}" + f" × {cell[3]} 个请求" * (cell[3] > 1)
        if k in rows: continue
        if a.budget and time.time() - t0 > a.budget: print("先停在这里，再跑一遍接着测", flush=True); return J.MORE
        if sum(json.dumps(r["cell"]) == k for r in old) > 1: print(f"跳过 {tag}：前两次测到这里都没做完", flush=True); continue
        put({"cell": cell, "start": time.strftime("%F %T")})
        c = Cell(cell, default, ty)
        now = cfgs + tries(names, cell) * (not a.no_tries)
        num = c.check(now)
        use = [x for x in now if num[label(x)]["ok"] or reference(x) and "rmse_x" in num[label(x)]]
        arms, wrap = [c.arm(x) for x in use], c.load()
        runs = [wrap(default, {}), wrap(default, {})] + [wrap(m.fwd, kw) for m, kw in arms]
        prog = {n: programs(f) for n, f in zip([DEF, AGAIN] + [label(x) for x in use], runs) if n != AGAIN}
        for again in range(3):
            r = measure(runs, c.copies, clock, heat, a.groups)
            r["counts"] = len(r["t"]) >= a.groups and abs(r["aa"] - 1) <= OFF_BY
            if r["counts"]: break
        r = {"cell": cell, "set": SET.get(k, ""), "names": [DEF, AGAIN] + [label(x) for x in use], **r, "tries": again + 1, "copies": c.copies, "numeric": num, "programs": prog, "gpu": gpu, "dtype": a.dtype, "script": VERSION, "boot": BOOT, "card": clock.card, "time": time.strftime("%F %T")}
        put(r)
        rows[k] = r
        table(rows.values(), os.path.join(a.out, "table.md"))
        md = lambda i: pct([g[i] for g in r["t"]], 50) if r["t"] else float("nan")
        print(f"{tag}{'' if r['counts'] else '【不算数】'}：默认核 {md(0):.3f} ms，自比 {r['aa']}；" + "；".join(f"{n} {md(i):.3f}" for i, n in enumerate(r["names"]) if i > 1) + f"  作废 {r['void'] or 0}  {r['clock']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
