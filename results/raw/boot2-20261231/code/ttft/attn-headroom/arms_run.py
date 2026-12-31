#!/usr/bin/env python3
"""多臂对比：同一张卡、同一份输入上，几个注意力内核谁快、快多少、算得对不对。规则见 PROTOCOL.md「多臂对比」，先定后跑。

  check 名字   只查对错：录下的真实张量加边角用例。给写内核的人用。--set 给它自己的参数，JSON
  selftest     裁判自己考：故意写错的内核要全部拦下，默认核和换块的默认核要全部放过
  compile      把各臂要用的内核先编进缓存（吃 CPU，不计时）
  judge        各臂过裁判
  noise        默认对默认，全部格子
  rotate       各臂轮着测全部格子；--pass 2 是倒过来再测一遍

一条记录写一行，随时能断；退出码 75 表示这一段到时间了，再跑一次接着做。结果由 arms_report.py 汇总。
"""
import argparse
import json
import os
import queue
import sys
import time

import bench as B
import common as C
import judge as J

BLOCKS = [(32, 32, 4), (64, 32, 4), (128, 32, 8), (64, 64, 8)]
NEW = (64, 4, 256, 1024)
# (头数, 前缀, 各新 token 数)，按要紧程度排：停手线看的那一格最先
CELLS = [("h32k8d128", 32768, NEW), ("h24k4d256", 32768, NEW), ("h32k8d128", 8192, NEW), ("h24k4d256", 8192, NEW)]
EXTRA = [("h32k8d128", 131072, (64, 4, 1024))]  # 时间有剩才测
TINY = [("h32k8d128", 512, (64, 4)), ("h32k8d128", 1024, (256,))]  # 冒烟只用一种头数：头维 256 的大块在老架构上编一个要几分钟
cell_id = lambda m, p, n: f"{m}-p{p}-n{n}"
HEAT = 100.0  # 每组开头连续读显存多少毫秒：真卡上读够 100 毫秒，默认核头几次只慢 0.1%–0.4%
BROKEN = ("illegal", "device-side", "hardware exception", "hsa_status", "hiperror")  # 出现这些，显卡上下文已经坏了，后面的数都不可信


# ---------------------------------------------------------------- 有哪些臂
def key(cfg):
    """臂的名字，也是记录里的主键。None 是默认核。"""
    if cfg is None:
        return "默认核"
    if "arm" not in cfg:
        return f"默认核 ({cfg['BLOCK_M']},{cfg['BLOCK_N']})/{cfg['num_warps']}" + (f" 流水{cfg['num_stages']}" if cfg.get("num_stages", 1) != 1 else "")
    own = {k: v for k, v in cfg.items() if k != "arm"}
    return cfg["arm"] + ("[" + ",".join(f"{k}={v}" for k, v in own.items()) + "]" if own else "")


def arm_list(a, ops):
    """[(名字, 参数)]，第一个永远是默认核。载不进来的臂只报一声，不影响别的。"""
    import arms

    if a.arms_file:
        cfgs = json.load(open(a.arms_file))
    else:
        cfgs = [{"BLOCK_M": m, "BLOCK_N": n, "num_warps": w, "num_stages": 1} for m, n, w in BLOCKS]
        for n in arms.names():
            try:
                cfgs += [{"arm": n, **c} for c in getattr(arms.load(n), "CONFIGS", [{}])]
            except Exception as e:  # noqa: BLE001
                print(f"臂 {n} 载不进来：{type(e).__name__}: {e}"[:300], flush=True)
    out = {"默认核": None}
    for c in cfgs:
        if c is not None:
            out.setdefault(key(c), c)
    return list(out.items())


def refuse(cfg, shape):
    """这个臂不支持这个形状时，返回原因。"""
    import arms

    f = getattr(arms.load(cfg["arm"]), "supports", None) if cfg and "arm" in cfg else None
    return f(shape) if f else None


def same_as_default(ops, c, cfg):
    """换块的默认核恰好就是这张卡的默认，不重复测。"""
    return bool(cfg) and "arm" not in cfg and ops.default_cfg(c) == cfg


def cell_shapes(a, m, p, news):
    H, KH, D, _ = B.FOLLOW[m]
    return [{"id": cell_id(m, p, n), "op": "extend", "split": "cell", "heads": H, "kv_heads": KH, "dim": D, "q_lens": [n], "prefix_lens": [p], "idx_runs": [[0, p]], "sm_scale": None, "std": a.std,
             "int_types": {"qo": "int64", "kv": "int32", "idx": "int64"}} for n in news]


def info(cfg):
    import arms

    m = arms.load(cfg["arm"]) if cfg and "arm" in cfg else None
    return {"cfg": cfg, "label": getattr(m, "LABEL", None), "source": getattr(m, "SOURCE", None)}


# ---------------------------------------------------------------- 预编译
def worker(a):
    from cases import Case, Ops

    dry = B.compile_only()
    ops, say = Ops(), lambda d: print(json.dumps(d), flush=True)
    say({"ready": True})
    for line in sys.stdin:
        j, t = json.loads(line), time.time()
        try:
            if j["part"] == "real":
                ss = [s for sp in ("dev", "test") for s in B.real_cases(a.real, "extend", sp)]
            elif j["part"] == "edge":
                ss = [g[0] for g in J.edges({j["model"]: B.FOLLOW[j["model"]]}, a.std, a.tier == "tiny") if g[0]["id"].endswith("平-0")]  # 平的尖的、几个种子都是同一种编译结果
            else:
                ss = [s for m, p, n in a.cells + (EXTRA if a.tier != "tiny" else []) if m == j["model"] for s in cell_shapes(a, m, p, n)]
            for s in ss:
                if refuse(j["cfg"], s) is None:
                    ops.run(Case(s, copies=1, dry=dry).attach(ops), 0, j["cfg"])
                say({"tick": 1})
            r = {"ok": True}
        except Exception as e:  # noqa: BLE001
            r = {"ok": False, "why": f"{type(e).__name__}: {e}"[:300]}
        say({**r, "s": round(time.time() - t, 2)})


def do_compile(a, arms_):
    path = os.path.join(a.out, "arms_compile.jsonl")
    done, jobs = {r["key"] for r in C.rows(path)}, queue.Queue()
    for part in ("cell", "edge", "real"):  # 先编计时要用的
        for nm, cfg in arms_:
            for m in dict.fromkeys(x[0] for x in a.cells) if part != "real" else ("qwen3-0.6b",):
                j = {"key": f"{part}|{m}|{nm}", "part": part, "model": m, "cfg": cfg}
                if j["key"] not in done:
                    jobs.put(j)
    return B.pool(a, jobs, path, [os.path.abspath(__file__), "worker", "--shapes", a.shapes, "--real", a.real, "--tier", a.tier], "不提前编，测的时候现编")


# ---------------------------------------------------------------- 裁判
class Judge:
    def __init__(self, ops):
        self.ops = ops

    def base(self, cs):
        """比较对象：默认核先和尺子比，过了就用默认核，没过就用尺子。cs 是同一个用例的几份种子。"""
        d, r = self.pool(cs, None), J_pool([J.score(c.ruler(), c.reference()) for c in cs])
        v = J.verdict(d["score"], r, d["oob"])
        return {"default": d["score"], "ruler": r, "default_ok": v["ok"], "default_vs_ruler": v, "score": d["score"] if v["ok"] else r}

    def pool(self, cs, cfg):
        s, oob = [], False
        for c in cs:
            s.append(J.score(c.output(self.ops, cfg), c.reference()))
            oob |= c.oob
        return {"score": J_pool(s), "oob": oob}

    def look(self, cs, cfg, base):
        """一个臂在一个用例上过不过。显卡上下文坏了就往外抛，别的错算没过。"""
        why = refuse(cfg, cs[0].s)
        if why:
            return {"ok": None, "why": why}
        try:
            r = self.pool(cs, cfg)
        except Exception as e:  # noqa: BLE001
            if any(x in str(e).lower() for x in BROKEN):
                raise
            if type(e).__name__ == "OutOfResources":  # 工作组内共享内存超上限：这张卡放不下，不算算错
                return {"ok": None, "why": f"这张卡放不下，{e}"[:300], "failed": True}
            return {"ok": False, "why": f"跑不了，{type(e).__name__}: {e}"[:300], "failed": True}
        return {**J.verdict(r["score"], base["score"], r["oob"]), "score": r["score"]}


def J_pool(xs):
    """几份种子合成一份：均方根合起来算，最大误差取最大，ULP 取最大的那份。"""
    bad = [x for x in xs if not x["finite"]]
    if bad:
        return {"finite": False, "bad_values": sum(x["bad_values"] for x in bad)}
    return {"finite": True, "rmse": (sum(x["rmse"] ** 2 for x in xs) / len(xs)) ** 0.5, "max": max(x["max"] for x in xs), "ulp": max(x["ulp"] for x in xs)}


def judge_cases(a):
    """[(用例名, 几份种子的形状)]：先边角，再真实张量。"""
    ed = J.edges({m: B.FOLLOW[m] for m in dict.fromkeys(x[0] for x in a.cells)}, a.std, a.tier == "tiny")
    return [(g[0]["id"][:-2], g) for g in ed] + [("真实-" + s["id"], [s]) for s in B.real_cases(a.real, "extend", "dev")]


def open_cases(ss, ops):
    from cases import Case

    cs = []
    for s in ss:
        cs.append(Case(s, copies=1, share=cs[0] if cs else None, guard=J.GUARD).attach(ops))
    return cs


def do_judge(a, ops, arms_):
    import arms

    path, t0, mark = os.path.join(a.out, "arms_judge.jsonl"), time.time(), C.Mark(a.out)
    rows = C.rows(path)
    done, dead = {(r["arm"], r["case"]) for r in rows}, {}
    for r in rows:
        dead[r["arm"]] = dead.get(r["arm"], 0) + bool(r.get("crashed"))
    # 有的臂另给了只查对错的参数（例如强行多切几段，逼出空段）
    extra = [(key(c), c) for n in dict.fromkeys(x["arm"] for _, x in arms_ if x and "arm" in x) for c in ({"arm": n, **y} for y in getattr(arms.load(n), "JUDGE", []))]
    todo, jd, n_new = judge_cases(a), Judge(ops), 0
    for i, (case, ss) in enumerate(todo):
        left = [(nm, cfg) for nm, cfg in arms_ + extra if (nm, case) not in done]
        if not left:
            continue
        if late(a) or (n_new and time.time() - t0 > a.budget):
            print(f"[judge] 还剩 {len(todo) - i} 个用例" + ("，到时限了，不查" if late(a) else ""), flush=True)
            return 0 if late(a) else B.MORE
        n_new += 1
        cs = open_cases(ss, ops)
        base = jd.base(cs)
        for nm, cfg in left:
            me = ["judge", case, nm]
            if mark.crashes(me) or dead.get(nm, 0) > 1:
                dead[nm] = dead.get(nm, 0) + bool(mark.crashes(me))
                C.append(path, {"arm": nm, "case": case, "ok": False, "why": "测这一项时进程崩溃或卡死" if mark.crashes(me) else "前面崩了两次，不再测", "crashed": bool(mark.crashes(me))})
                continue
            if cfg is None:
                C.append(path, {"arm": nm, "case": case, "ok": base["default_ok"], **{k: base["default_vs_ruler"].get(k) for k in ("why", "rmse_x", "max_over_ulp")}, "score": base["default"], "ruler": base["ruler"]})
                continue
            if same_as_default(ops, cs[0], cfg):
                C.append(path, {"arm": nm, "case": case, "ok": None, "why": "就是这张卡的默认，不重复查"})
                continue
            mark.start(me)
            C.append(path, {"arm": nm, "case": case, "against": "默认核" if base["default_ok"] else "尺子", **jd.look(cs, cfg, base)})
            mark.done()
        cs = None
    rows = C.rows(path)
    bad = sorted({r["arm"] for r in rows if r["ok"] is False})
    print(f"[judge] 做完，{len(todo)} 个用例。没全过的：" + ("、".join(bad) or "没有"), flush=True)
    return 0


def do_check(a, ops):
    """给写内核的人：逐条报过没过。"""
    cfg = {"arm": a.name, **json.loads(a.set)} if a.name != "默认核" else None
    jd, bad, n = Judge(ops), 0, 0
    print(f"查 {key(cfg)}，精度 {str(cs_dtype()).split('.')[-1]}")
    for case, ss in judge_cases(a):
        cs = open_cases(ss, ops)
        b = jd.base(cs)
        r = jd.look(cs, cfg, b) if cfg else {**b["default_vs_ruler"]}
        n, bad = n + (r["ok"] is not None), bad + (r["ok"] is False)
        print(f"  {'过  ' if r['ok'] else '不支持' if r['ok'] is None else '不过'} {case}  " + (f"均方根误差 {r['rmse_x']:.3f} 倍，最大误差差 {r['max_over_ulp']:+.2f} ULP" if "rmse_x" in r else "") + ("  " + r["why"] if r.get("why") else "") + ("" if b["default_ok"] else "  （默认核自己没过，和尺子比的）"), flush=True)
    print(f"{n} 个用例，{bad} 个不过")
    return 1 if bad else 0


def do_selftest(a, ops):
    """裁判自己考：写错的一个不能放过，对的一个不能误杀。"""
    jd, cs_, miss, kill = Judge(ops), judge_cases(a), [], []
    caught = {h: [] for h in J.WRONG}
    good = [(key(c), c) for c in ({"BLOCK_M": m, "BLOCK_N": n, "num_warps": w, "num_stages": 1} for m, n, w in BLOCKS)]
    worst, unfit = {k: [0, -99] for k, _ in good + [("默认核", None)]}, {}
    for case, ss in cs_:
        cs = open_cases(ss, ops)
        b = jd.base(cs)
        for h in J.WRONG:
            if jd.look(cs, {"arm": "_wrong", "how": h}, b)["ok"] is False:
                caught[h].append(case)
        for nm, cfg in good + [("默认核", None)]:
            r = jd.look(cs, cfg, b) if cfg else b["default_vs_ruler"]
            if "rmse_x" in r:
                worst[nm] = [max(worst[nm][0], r["rmse_x"]), max(worst[nm][1], r["max_over_ulp"])]
            if r["ok"] is None:
                unfit[nm] = r["why"]
            elif not r["ok"]:
                kill.append((nm, case, r["why"]))
        print(f"  查完 {case}", flush=True)
    for h, why in J.WRONG.items():
        print(f"  {'拦下' if caught[h] else '漏了'} {h:10s}{why}：{len(caught[h])}/{len(cs_)} 个用例上现形")
        miss += [] if caught[h] else [h]
    for nm, (x, u) in worst.items():
        print(f"  正确的 {nm}：" + (f"最差的用例上均方根误差 {x:.3f} 倍，最大误差多 {u:+.2f} ULP" if x else "") + (f"（{unfit[nm]}）" if nm in unfit else ""))
    for x in kill:
        print("  误杀", *x)
    print(f"裁判自测：写错的 {len(J.WRONG)} 种拦下 {len(J.WRONG) - len(miss)} 种；正确的 {sum(x > 0 for x, _ in worst.values())} 种，误杀 {len(kill)} 次" + (f"；放不下没考的 {sum(not x for x, _ in worst.values())} 种" if unfit else ""))
    C.save(os.path.join(a.out, "selftest.json"), json.dumps({"caught": caught, "missed": miss, "false_kills": kill, "unfit": unfit, "worst_of_correct": worst, "cases": len(cs_), "dtype": str(cs_dtype())}, ensure_ascii=False, indent=1))
    return 1 if miss or kill else 0


def cs_dtype():
    from cases import DTYPE

    return DTYPE


# ---------------------------------------------------------------- 计时
late = B.late


class Track:
    """几个臂在一个形状上轮着测。"""

    def __init__(self, a, ops, gpu):
        from cases import Thermo

        self.a, self.ops, self.b, self.thermo = a, ops, B.Bench(a, ops, gpu), Thermo()
        self.heat = HEAT

    def open(self, m, p, news):
        """同一份前缀上的几个新 token 数，共用 KV。"""
        import torch
        from cases import Case

        self.cs = None
        torch.cuda.empty_cache()
        cs = self.cs = []
        for s in cell_shapes(self.a, m, p, news):
            cs.append(Case(s, share=cs[0] if cs else None).attach(self.ops))
        cs[0].rot, cs[0].gate_ms = 0, 5.0
        return cs

    def rough(self, c, cfg):
        """粗量一次启动要多久，定每个样本启动几次。"""
        e0, e1 = self.b.event(), self.b.event()
        self.ops.run(c, 0, cfg)
        self.b.gate(1.0)
        e0.record()
        for j in range(3):
            self.ops.run(c, j, cfg)
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) / 3

    def launched(self, c, cfg):
        """这个臂在这个形状上启动了哪些内核、多少个工作组、什么块。看不到就算了。"""
        from triton.runtime.jit import JITFunction

        got, real = [], JITFunction.run

        def run(f, *x, grid, warmup, **k):
            try:
                got.append({"kernel": getattr(f, "__name__", "?"), "grid": [int(y) for y in grid], **{n: v for n, v in k.items() if isinstance(v, int) and not isinstance(v, bool) and (n.isupper() or n in ("num_warps", "num_stages"))}})
            except Exception:  # noqa: BLE001
                pass
            return real(f, *x, grid=grid, warmup=warmup, **k)

        JITFunction.run = run
        try:
            self.ops.run(c, 0, cfg)
        finally:
            JITFunction.run = real
        return got

    def once(self, c, cfgs, runs):
        """一组：空转 → 连续读显存热身（把显存频率顶到最高档）→ 温度计 → 各臂正着、倒着各一个样本 → 温度计。"""
        b, g, h = self.b, self.b.gpu, self.cs[0]
        g.cool()
        order = list(range(len(cfgs))) + list(range(len(cfgs)))[::-1]
        th0, ev0, ev1, ev = g.thermal_us(), b.event(), b.event(), [b.event() for _ in range(len(order) + 3)]
        ev0.record()
        b.gate(h.gate_ms)
        ev1.record()
        t = time.perf_counter()
        b.heat(self.heat)
        ev[0].record()
        self.thermo()
        ev[1].record()
        for i, x in enumerate(order):
            for _ in range(runs[x]):
                self.ops.run(c, h.rot, cfgs[x])
                h.rot += 1
            ev[i + 2].record()
        self.thermo()
        ev[-1].record()
        cpu = (time.perf_counter() - t) * 1e3
        ev[1].synchronize()
        since = time.time()
        ss = [C.at_end(g, ev[i + 2], ev[i + 3], since) for i in range(len(order))]
        ev[-1].synchronize()
        ts, st = [[] for _ in cfgs], [[] for _ in cfgs]
        for i, x in enumerate(order):
            ts[x].append(ev[i + 1].elapsed_time(ev[i + 2]) / runs[x])
            st[x].append(ss[i])
        spun, hot = ev0.elapsed_time(ev1), ev1.elapsed_time(ev[0])
        temp = [ev[0].elapsed_time(ev[1]), ev[-2].elapsed_time(ev[-1])]
        b.gate.fix(h.gate_ms, spun)
        why = C.bad_group(ss[0], ss[-1], th0, g.thermal_us(), g.mem_floor())
        if cpu > spun + hot and min(map(min, ts)) < cpu / sum(runs):
            why.append("命令没排满队列")
        if abs(temp[0] - temp[1]) > 0.05 * max(temp):
            why.append("温度计前后差 5% 以上")
            self.heat = min(2 * HEAT, self.heat * 2)  # 热身不够长，频率还没稳住：加长
        h.gate_ms = min(200.0, max(0.5, 1.5 * cpu - hot))
        return {"t": [[round(y, 6) for y in x] for x in ts], "thermo": [round(x, 5) for x in temp], "why": why}, [C.mix(x) for x in st]

    def cell(self, c, arms_):
        """一格测完：[(名字, 参数)] 轮着来。返回一条记录。"""
        cfgs = [x for _, x in arms_]
        rough = [self.rough(c, x) for x in cfgs]
        most = max(1, min(28, 240 // len(cfgs)))
        runs = [max(1, min(most, round(self.a.sample_ms / max(t, 1e-3)))) for t in rough]
        self.b.soak(c)
        for _ in range(2):
            self.once(c, cfgs, runs)
        gs, st, good, want = [], [], 0, self.a.groups
        while good < want and len(gs) < 2 * want:
            r, s = self.once(c, cfgs, runs)
            gs.append(r)
            st.append(s)
            good += not r["why"] or self.a.smoke
            if r["why"] and not self.a.smoke:
                time.sleep(0.2)
        return {"arms": [n for n, _ in arms_], "runs": runs, "groups": gs, "kv_copies": c.copies, "work": c.work(), "heat_ms": self.heat, **B.state([s[0] for s in st]),
                "arm_state": [B.state([s[i] for s in st]) for i in range(len(arms_))], "timing_valid": not self.a.smoke}


AGAIN = "默认核·再测"  # 默认核放两份，两份之比就是噪声


def do_time(a, ops, gpu, arms_):
    two = a.passno == 2
    path, t0, mark = os.path.join(a.out, "arms_noise.jsonl" if a.stage == "noise" else "arms_rotate.jsonl"), time.time(), C.Mark(a.out)
    done = {(r["cell"], r.get("pass", 0), r["batch"]) for r in C.rows(path)}
    passno = 0 if a.stage == "noise" else a.passno
    plan = [(m, p, list(n)[::-1] if two else list(n)) for m, p, n in (a.cells[::-1] if two else a.cells)]
    others = [x for x in arms_ if x[1] is not None]
    if two:
        others = others[::-1]
    size = 7
    batches = [[]] if a.stage == "noise" else [others[i: i + size] for i in range(0, len(others), size)] or [[]]
    tr, jd, n_new, total = None, Judge(ops), 0, sum(len(n) for _, _, n in plan) * len(batches)
    # 哪个臂在哪一格把进程弄崩过，之后那一格就不再测它；在裁判那一步崩过两次的，全都不测
    crash, last = os.path.join(a.out, "arms_crash.jsonl"), mark.last.get("key") or [""]
    if last[0] == "arm":
        C.append(crash, {"cell": last[1], "arm": last[2]})
        mark.last = {}
    crashed, judged = {(r["cell"], r["arm"]) for r in C.rows(crash)}, [r["arm"] for r in C.rows(os.path.join(a.out, "arms_judge.jsonl")) if r.get("crashed")]
    for m, p, news in plan:
        todo = [(n, i) for n in news for i in range(len(batches)) if (cell_id(m, p, n), passno, i) not in done]
        if not todo:
            continue
        cs = None
        for n, i in todo:
            if late(a) or (n_new and time.time() - t0 > a.budget):
                left = total - len(done)
                print(f"[{a.stage}] 还剩 {left} 格" + ("，到时限了，不测" if late(a) else f"，约 {left / n_new * (time.time() - t0) / 60:.0f} 分钟"), flush=True)
                return 0 if late(a) else B.MORE
            cid = cell_id(m, p, n)
            me = [a.stage, cid, passno, i]
            row = {"cell": cid, "model": m, "prefix": p, "new": n, "pass": passno, "batch": i}
            if mark.crashes(me) > 1:
                C.append(path, {**row, "status": "crashed", "why": "测这一格时进程崩了两次"})
                done.add((cid, passno, i))
                continue
            mark.start(me)
            if tr is None:
                tr = Track(a, ops, gpu)
            if cs is None:
                cs = {c.s["q_lens"][0]: c for c in tr.open(m, p, news)}
            c, num, use, prog = cs[n], {}, [("默认核", None)], {}
            base = jd.base([c])
            num["默认核"] = {**base["default_vs_ruler"], "score": base["default"]}
            for nm, cfg in batches[i]:
                if same_as_default(ops, c, cfg):
                    continue
                if (cid, nm) in crashed or judged.count(nm) > 1:
                    num[nm] = {"ok": False, "why": "这一格上它把进程弄崩了" if (cid, nm) in crashed else "裁判那一步崩了两次，不再测", "failed": True}
                    continue
                mark.start(["arm", cid, nm])
                num[nm] = jd.look([c], cfg, base)
                if num[nm]["ok"] is not None and not num[nm].get("failed"):
                    use.append((nm, cfg))
            mark.start(me)
            for nm, cfg in use:
                prog[nm] = tr.launched(c, cfg)
            r = tr.cell(c, [use[0], (AGAIN, None)] + use[1:])
            C.append(path, {**row, "status": "ok", **r, "numeric": num, "programs": prog})
            mark.done()
            done.add((cid, passno, i))
            n_new += 1
            show(a.stage, row, r, num)
    print(f"[{a.stage}] 做完，共 {len(C.rows(path))} 格", flush=True)
    return 0


def ratios(row, base, arm):
    """每组里「基准两次之和 ÷ 这个臂两次之和」。返回 (各组的比值, 是不是有效组太少)。"""
    i, j = row["arms"].index(base), row["arms"].index(arm)
    f = lambda gs: [sum(g["t"][i]) / sum(g["t"][j]) for g in gs]
    good = [g for g in row["groups"] if not g["why"] or not row["timing_valid"]]
    shaky = len(good) * 2 < len(row["groups"]) or len(good) < 4
    return f(row["groups"] if shaky else good), shaky


def show(stage, row, r, num):
    ms = lambda i: C.pct([sum(g["t"][i]) / 2 for g in r["groups"]], 50)
    bad = sum(bool(g["why"]) for g in r["groups"])
    print(f"  {row['cell']}  默认 {ms(0):.3f} ms" + "".join(f"；{'再测' if n == AGAIN else n} {C.pct(ratios({**row, **r}, '默认核', n)[0], 50):.3f}×" + ("" if n == AGAIN or num[n]["ok"] else "（对错没过）") for n in r["arms"][1:])
          + "".join(f"；{n} {'不支持' if x['ok'] is None else '跑不了'}" for n, x in num.items() if n not in r["arms"]) + (f"  作废 {bad}/{len(r['groups'])} 组" if bad else ""), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["check", "selftest", "compile", "judge", "noise", "rotate", "worker"])
    ap.add_argument("name", nargs="?", default="", help="check 用：查哪个臂；写「默认核」就查默认核自己")
    ap.add_argument("--set", default="{}", help="check 用：给这个臂的参数，JSON")
    ap.add_argument("--arms-file", default="", help="只比这个 JSON 文件里写的几组；不给就是默认核换四种块，加 arms/ 里的全部")
    ap.add_argument("--pass", dest="passno", type=int, choices=[1, 2], default=1, help="2：臂和格子的顺序都倒过来")
    ap.add_argument("--extra", action="store_true", help="rotate 用：只测加测的那几格（前缀 131072）")
    ap.add_argument("--shapes", default=os.path.join(C.HERE, "shapes", "shapes.json"))
    ap.add_argument("--real", default=os.path.join(C.HERE, "shapes", "real.pt"))
    ap.add_argument("--out", default="results/arms")
    ap.add_argument("--budget", type=float, default=60)
    ap.add_argument("--until", type=float, default=0)
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--compile-timeout", type=float, default=180)
    ap.add_argument("--min-mem-mb", type=int, default=2500)
    ap.add_argument("--groups", type=int, default=16)
    ap.add_argument("--sample-ms", type=float, default=4.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tier", choices=["arms", "tiny"], default="arms")
    a = ap.parse_args()
    a.base = ""
    a.std = next(s["std"] for s in json.load(open(a.shapes))["shapes"] if s["op"] == "extend")
    a.cells = TINY if a.tier == "tiny" else EXTRA if a.extra else CELLS
    if a.stage == "worker":
        return worker(a)
    if a.tier == "tiny":
        a.groups, a.sample_ms = 3, 1.0
    a.jobs = a.jobs or max(1, min(C.cpus() - 1, C.mem_mb() // 2500, 16))
    os.makedirs(a.out, exist_ok=True)
    import cases
    from cases import Ops

    cases.SMOKE = a.smoke
    ops = Ops()
    if a.stage == "check":
        return do_check(a, ops)
    if a.stage == "selftest":
        return do_selftest(a, ops)
    dev = C.device()
    if a.stage in ("noise", "rotate") and not a.smoke and not C.matrix_unit_ok(dev):
        raise SystemExit("这张卡比 sm_80 老，Triton 用不上张量核，正式计时没有代表性。只能加 --smoke 冒烟")
    arms_, gpu = arm_list(a, ops), C.Gpu()
    C.append(os.path.join(a.out, "arms_sessions.jsonl"), {"stage": a.stage, "pass": a.passno, "device": dev, "vram": dict(zip(("free", "total", "driver_free"), C.vram())), "telemetry": gpu.src, "telemetry_errors": gpu.err, "kernels": ops.origin, "arms": {n: info(c) for n, c in arms_}, "smoke": a.smoke, "tier": a.tier,
                                                          "jobs": a.jobs, "dtype": str(cs_dtype()).split(".")[-1], "groups": a.groups, "sample_ms": a.sample_ms, "time": time.strftime("%F %T")})
    if a.stage == "compile":
        return do_compile(a, arms_)
    if a.stage == "judge":
        return do_judge(a, ops, arms_)
    r = do_time(a, ops, gpu, arms_)
    if gpu.waits:
        print("等降温", gpu.waits, flush=True)
    return r


if __name__ == "__main__":
    sys.exit(main())
