"""提速题要上卡的两步。做法都用现成的：对错是 judge/ 的整套边角形状和误差线，测速是 bench/ 的预热、随机顺序和作废规则。

  python speed.py check --before before.py --file x.py --out x.jsonl                    3 种头数 × 15 种形状 × 2 种分布，90 个用例。错到 4 个就停
  python speed.py time --before before.py --file x.py --out x.json --cells 格子 ...     原来的内核和候选在同一张卡上轮流跑
  python speed.py time ... --file a.py b.py --refs                                       再加上参照：换了块的默认内核、现成的快内核

退出码：0 做完了，结果看文件；3 时间片用完，再跑一遍接着查；4 没有显卡；5 这个脚本自己出错。别的都是崩了或卡死了。
没有 AMD 显卡也能查对错、走一遍流程，但那样测出来的快慢不算数。"""
import argparse, faulthandler, json, math, os, statistics, sys, time, traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(HERE), "bench"), HERE, os.path.join(HERE, "tasks")]
import torch
import time_arms as T  # 它会把 judge/ 排到最前面，所以下面的 judge 是 judge/judge.py，不是旁边那个
import spy
from extend import parse

J, STUCK, ENOUGH = T.J, 300, 4  # 一个用例或一格 5 分钟还没完就当卡死了；错几个就不往下查了
ARMS = ("own_blocks", "vllm_segmented", "sgl_splitkv", "flaggems_packed")


def refs(cell):
    """参照：能接上、算得对的现成内核，每组参数都要，连 vLLM 自动调优的那串候选；再加换了块的默认内核。只在全部跑完以后用"""
    return [{"arm": n, **c} for n in ARMS for c in T.importlib.import_module("arms." + n).CONFIGS] + T.tries(ARMS, cell) + T.BLOCKS


class Held:
    """候选存在模块里反复用的张量。裁判在第二遍之前把它们涂成 NaN，读了没写过的地方就会露馅"""
    def __init__(self, mod): self.mod = mod

    def values(self, x=None, deep=0):
        for v in list((vars(self.mod) if x is None else x).values() if x is None or isinstance(x, dict) else x):
            if isinstance(v, torch.Tensor):
                if v.is_floating_point(): yield v
            elif isinstance(v, (dict, list, tuple)) and deep < 3: yield from self.values(v, deep + 1)


def arm_of(mod): return SimpleNamespace(supports=lambda s: None, fwd=mod.extend_attention_fwd, _buf=Held(mod))


def blocks(before, cfg):
    """默认内核只换块参数。写了 HINTS=0 就把那几个编译提示也去掉"""
    if "HINTS" in cfg: inner = blocks(before, {k: v for k, v in cfg.items() if k != "HINTS"}); return SimpleNamespace(supports=inner.supports, fwd=lambda *x, **k: T.bare(inner.fwd, *x, **k))
    was = before._get_block_sizes_for_extend_attention

    def fwd(*x, **k):
        before._get_block_sizes_for_extend_attention = lambda q, v: (*was(q, v)[:2], cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["num_warps"])
        try: before.extend_attention_fwd(*x, **k)
        finally: before._get_block_sizes_for_extend_attention = was
    return SimpleNamespace(supports=lambda s: None, fwd=fwd)


def launched(f):
    """跑一次，记下启动了哪些内核、多大的网格"""
    got = []
    with spy.wrap(lambda run0, fn, args, grid, kw: got.append([fn.__name__, [int(x) for x in grid]]) or run0(fn, *args, grid=grid, warmup=False, **kw)): f()
    return got


def check(a, before):
    """一个用例一行，边查边落盘"""
    old, t0 = J.read(a.out), time.time()
    put = lambda r: (old.append(r), open(a.out, "a", encoding="utf-8").write(json.dumps(r, ensure_ascii=False) + "\n"))
    torch.use_deterministic_algorithms(True, warn_only=True)  # 新分配的内存先填 NaN，漏写的地方藏不住
    try: arm = arm_of(spy.load(a.file[0]))
    except Exception as e: put(dict(case="导入", ok=False, why=spy.brief(e))); return 0
    jd, seen = J.Judge(before.extend_attention_fwd), {r["case"] for r in old}
    for c in (J.Case(m, q, p, flat, getattr(torch, a.dtype)) for m in J.MODELS for q, p in J.EDGES for flat in (True, False)):
        if sum(not r["ok"] for r in old) >= ENOUGH: break
        if c.name in seen: continue
        if time.time() - t0 > a.sec: return 3
        print("查", c.name, file=sys.stderr, flush=True)  # 崩了的话，日志最后一行就是崩在哪个用例
        faulthandler.dump_traceback_later(STUCK, exit=True); r = jd.look(c, arm, {}); faulthandler.cancel_dump_traceback_later()
        put(dict(case=c.name, ok=bool(r["ok"]), why=r["why"], **{k: r[k] for k in ("rmse_x", "max_over_ulp", "against") if k in r}, card=torch.cuda.get_device_name(0)))
        if r.get("dead"): break
    return 0


def clocked(a, before):
    """一格一格测。每组一个倍数，写中位数和 p10、p90"""
    clock, heat, out = T.Clock(), T.Heat(), []
    if heat.x.numel() * 8 < 2**30: heat.x = torch.zeros(2**31 // 8, dtype=torch.int64, device=J.DEV)  # 驱动有时把同一台主机上别的卡的占用也算进来，报空闲 0，热身用的这一块就成了空的。真放不下，这里会报错
    mine = [(os.path.basename(f)[:-3], arm_of(spy.load(f, f"candidate{i}")), {}) for i, f in enumerate(a.file)]
    for name in a.cells:
        cell = parse(name); arms = mine + [(T.label(x), *((T.importlib.import_module("arms." + x["arm"]), {k: v for k, v in x.items() if k != "arm"}) if "arm" in x else (blocks(before, x), {}))) for x in (refs(cell) if a.refs else [])]
        faulthandler.dump_traceback_later(STUCK * (1 + len(arms) // 4), exit=True); c, jd = T.Cell(cell, before.extend_attention_fwd, torch.bfloat16), J.Judge(before.extend_attention_fwd)
        num = {n: jd.look(c.case, m, kw) for n, m, kw in arms}
        use = [x for x in arms if num[x[0]]["ok"]]; wrap = c.load()
        names, runs = ["原来", "原来（再测）", *(n for n, _, _ in use)], [wrap(before.extend_attention_fwd, {}), wrap(before.extend_attention_fwd, {}), *(wrap(m.fwd, kw) for _, m, kw in use)]
        first = [launched(f) for f in runs]
        for again in range(3):
            r = T.measure(runs, c.copies, clock, heat, a.groups); r["counts"] = len(r["t"]) >= a.groups and abs(r["aa"] - 1) <= T.OFF_BY
            if r["counts"]: break
        three = lambda xs: [round(v, 4) for v in (statistics.median(xs), T.pct(xs, 10), T.pct(xs, 90))]
        (H, KH, D), p, t, b = cell
        out.append(dict(case=name, ms={n: three([g[i] for g in r["t"]]) for i, n in enumerate(names)}, x={n: three([g[0] / g[i] for g in r["t"]]) for i, n in enumerate(names)}, launches=dict(zip(names, first)),
                        same=[launched(f) for f in runs] == first, read_gb=2 * sum(T.each(p, b)) * KH * D * 2 / 1e9, numeric=num, tries=again + 1, **r))
        del runs, wrap, c; torch.cuda.empty_cache(); faulthandler.cancel_dump_traceback_later()
        with open(a.out + ".part", "w", encoding="utf-8") as f: json.dump(dict(cells=out), f, ensure_ascii=False)
    p = torch.cuda.get_device_properties(0)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(card=p.name, arch=getattr(p, "gcnArchName", ""), units=p.multi_processor_count, card_gbps=round(heat.x.numel() * 8 / heat.ms / 1e6), boot=T.BOOT, groups=a.groups, cells=out, when=time.strftime("%F %T %z")), f, ensure_ascii=False)
    return 0


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("do", choices=("check", "time")); ap.add_argument("--before", required=True); ap.add_argument("--file", required=True, nargs="+"); ap.add_argument("--out", required=True)
    ap.add_argument("--cells", nargs="*", default=[]); ap.add_argument("--refs", action="store_true"); ap.add_argument("--groups", type=int, default=T.GROUPS); ap.add_argument("--sec", type=float, default=1e9); ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args(); real = T.J.HIP
    if not real:  # N 卡的编译器不认这几个选项，去掉不影响算什么
        from triton.runtime.jit import JITFunction
        run0 = JITFunction.run; JITFunction.run = lambda f, *x, grid, warmup=False, **k: run0(f, *x, grid=grid, warmup=warmup, **{n: v for n, v in k.items() if n not in T.HINTS})
    return (check if a.do == "check" else clocked)(a, spy.load(a.before, "before"))


if __name__ == "__main__":
    if not torch.cuda.is_available(): sys.exit(4)
    try: rc = main()
    except Exception: traceback.print_exc(); rc = 5
    sys.stdout.flush(); sys.stderr.flush(); os._exit(rc)
