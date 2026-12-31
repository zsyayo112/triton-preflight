#!/usr/bin/env python3
"""裁判：一个注意力内核算得对不对。只管对错，不管快慢。要真显卡，A 卡 N 卡都行。

  python judge/judge.py                       kernels/arms/ 里的全部臂，加故意写错的版本
  python judge/judge.py sgl_splitkv           只查一个臂；写「默认核」就只查 SGLang 默认核自己
  python judge/judge.py --dtype float16       默认 bfloat16。float16 尾数多 3 位，查得更细
  python judge/judge.py --out x.jsonl         逐条落盘。同一个文件再跑一遍就是接着跑；--budget 秒数 到点就停，退出码 75
  python judge/judge.py --while "命令"         和别人合用一张卡时用：每查一个用例之前先跑这条命令，不成功就停，退出码 75

规则先定后跑：
  参考      同样的半精度输入，全程 float64，直接算 softmax 注意力
  尺子      同精度的朴素实现：分数和累加用 fp32，概率舍到半精度再乘 V
  比较对象  SGLang 1.0.1 的 extend_attention_fwd，一个字不改。它自己先和尺子比；没过的用例，改拿尺子当比较对象
  算过      均方根误差 <= 比较对象的 1.2 倍；最大误差 <= 比较对象 + 1 个 ULP；没有 NaN、漏写、越界写
            ULP 取这个用例输出最大值处、所用半精度的那一档
  写错的    在每个臂自己的内核源码上改一处，重新编译。名单在 wrong.py，必须全部拦下
两个容易漏的地方也管：输出前后各垫 256 行哨兵；每个用例跑两遍，第二遍之前把臂的临时显存全涂成 NaN，没置零的空段会露馅。"""
import argparse
import hashlib
import importlib
import importlib.util
import json
import math
import os
import random
import sys
import tempfile
import time
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
KERNELS = os.path.join(os.path.dirname(HERE), "kernels")
RMSE_X, MAX_ULP, FLOOR_ULP, GUARD, MORE = 1.2, 1.0, 0.01, 256, 75
DEV, HIP = torch.device("cuda"), torch.version.hip is not None
MODELS = [(32, 8, 128), (24, 4, 256), (28, 4, 128)]  # 查询头、KV 头、头维。第一个是 Qwen3-8B；第三个 7 个查询头共用一个 KV 头，不是 2 的幂
STD = {"q": 1.612, "k": 3.849, "v": 2.810, "kb": 3.528, "vb": 2.562}  # Qwen3-0.6B 推理时录下的真实张量的标准差
# 边角：[新 token 数], [前缀长度]。差一格、空前缀、前缀比段数还少、长短不一的批
EDGES = [([1], [4095]), ([1], [4097]), ([5], [4095]), ([5], [4097]), ([17], [4095]), ([17], [4097]), ([17], [0]), ([1], [0]), ([5], [1]), ([64], [31]), ([65], [4096]), ([300], [8193]), ([1, 17, 5, 64], [4097, 0, 1, 4095]), ([200, 3], [4097, 129]), ([200], [4097])]
QUICK = {128: [([4], [4097]), ([17], [4095]), ([17], [0]), ([64], [31]), ([65], [4096]), ([1, 17, 5, 64], [4097, 0, 1, 4095])], 256: [([5], [4095]), ([17], [0])]}  # 只想先排除大错时用
BROKEN = ("illegal", "device-side", "hardware exception", "hsa_status", "hiperror", "cuda error")  # 显卡上下文坏了，后面的数都不可信


# ---------------------------------------------------------------- SGLang 默认核
def default_kernel(root):
    """只取 extend_attention.py 这一个算子，不导入整个 SGLang（那要半分钟、一个多 GB）。它要的几样小东西按 1.0.1 的行为补上。"""
    p, pkg = torch.cuda.get_device_properties(0), "sglang.kernels.ops.attention"
    gfx, cap = getattr(p, "gcnArchName", "") if HIP else "", None if HIP else tuple(torch.cuda.get_device_capability(0))
    arch = types.SimpleNamespace(props=p, num_sms=p.multi_processor_count, is_sm=lambda a, b=None: cap is not None and cap[0] == a and b in (None, cap[1]), is_sm_at_least=lambda a, b=0: cap is not None and cap >= (a, b))

    class Envs:  # 开关都是关的，只有这一个默认开（srt/environ.py）
        def __getattr__(self, n): return types.SimpleNamespace(get=lambda: n == "SGLANG_TRITON_COMPACT_EXTEND_ATTENTION")

    def put(name, path=None, **kw):
        m = sys.modules[name] = types.ModuleType(name)
        m.__dict__.update(kw)
        if path is not None: m.__path__ = [path]

    for n in ("sglang", "sglang.kernels", "sglang.kernels.ops", "sglang.srt"): put(n, "")
    d = os.path.join(root, "kernels", "ops", "attention")
    put(pkg, d if os.path.isdir(d) else root)
    put(pkg + ".dflash_block_splitkv", dflash_block_splitkv=None)
    put("sglang.kernels.arch", current_arch=lambda: arch)
    put("sglang.srt.environ", envs=Envs())
    put("sglang.srt.utils", is_hip=lambda: HIP, is_gfx95_supported=lambda: "gfx95" in gfx, is_gfx1250_supported=lambda: "gfx1250" in gfx, get_device_core_count=lambda i=0: p.multi_processor_count)
    return importlib.import_module(pkg + ".extend_attention").extend_attention_fwd


# ---------------------------------------------------------------- 用例
class Case:
    """一个边角形状、一种概率分布。输出太少时多备几份种子，凑够 65536 个数，免得靠运气。"""

    def __init__(self, model, q, p, flat, ty):
        (self.H, self.KH, self.D), self.q, self.p, self.ty = model, q, p, ty
        self.name = f"{'x'.join(map(str, model))}-新{'_'.join(map(str, q))}-前缀{'_'.join(map(str, p))}-{'平' if flat else '尖'}"
        self.shape = {"heads": self.H, "kv_heads": self.KH, "dim": self.D, "q_lens": q, "prefix_lens": p}
        self.scale, self.flat, self.made = self.D**-0.5, flat, None

    def make(self):
        """造张量。平的一种把 Q 缩到 0.15 倍，概率摊得很开，舍入误差最容易露出来。"""
        if self.made: return self.made
        n, P, H, KH, D = sum(self.q), sum(self.p), self.H, self.KH, self.D
        r, g = random.Random(self.name), torch.Generator().manual_seed(zlib_(self.name))
        rnd = lambda s, *shape: (torch.randn(*shape, generator=g) * s).to(DEV, self.ty)
        # 缓存里多放 64 行别人的数，槽位切成小段打乱：不看槽位表的内核会读到不该读的
        slots, runs = [], []
        a = 0
        while a < P + 64:
            m = min(P + 64 - a, r.randint(1, 97))
            runs.append(range(a, a + m))
            a += m
        r.shuffle(runs)
        for x in runs: slots += x
        idx = slots[:P]
        if len(self.p) > 3 and min(self.p[0], self.p[3]) >= 1000: idx[P - self.p[3]: P - self.p[3] + 1000] = idx[:1000]  # 两个请求共用一段前缀
        at = lambda lens, t: torch.tensor([sum(lens[:i]) for i in range(len(lens) + 1)], device=DEV, dtype=t)
        self.kb, self.vb = rnd(STD["kb"], P + 64, KH, D), rnd(STD["vb"], P + 64, KH, D)
        self.idx, self.qo, self.kv = torch.tensor(idx, device=DEV, dtype=torch.int64), at(self.q, torch.int64), at(self.p, torch.int32)  # 整数类型和服务里一样
        self.made = []
        for _ in range(min(16, max(1, math.ceil(65536 / (n * H * D))))):
            s = {"q": rnd(STD["q"] * (0.15 if self.flat else 1), n, H, D), "k": rnd(STD["k"], n, KH, D), "v": rnd(STD["v"], n, KH, D)}
            s["ref"] = self.plain(s, torch.float64)
            self.made.append(s)
        return self.made

    def plain(self, s, wide=torch.float32):
        """朴素注意力。wide=float64 是参考；float32 是尺子，概率先舍到半精度再乘 V，和快内核一个精度。"""
        H, KH, D, G, out = self.H, self.KH, self.D, self.H // self.KH, torch.empty_like(s["q"], dtype=wide)
        for i, p in enumerate(self.p):
            a, b, c = sum(self.q[:i]), sum(self.q[:i + 1]), sum(self.p[:i])
            ix = self.idx[c: c + p]
            K, V = (torch.cat([x[ix], y[a:b]]).to(wide).transpose(0, 1) for x, y in ((self.kb, s["k"]), (self.vb, s["v"])))  # [KV 头, 前缀加新 token, 头维]
            see = p + torch.arange(b - a, device=DEV).repeat_interleave(G)  # 每行能看到的最后一个位置：自己
            for e in range(0, b - a, 128):
                m = min(128, b - a - e)
                w = torch.bmm(s["q"][a + e: a + e + m].to(wide).reshape(m, KH, G, D).transpose(0, 1).reshape(KH, m * G, D), K.transpose(1, 2)) * self.scale
                w.masked_fill_(torch.arange(K.shape[1], device=DEV)[None, None] > see[e * G: (e + m) * G][None, :, None], float("-inf"))
                w = torch.exp(w - w.amax(-1, keepdim=True))
                y = torch.bmm(w if wide == torch.float64 else w.to(self.ty).to(wide), V) / w.sum(-1, keepdim=True)
                out[a + e: a + e + m] = y.reshape(KH, m, G, D).transpose(0, 1).reshape(m, H, D)
        return out if wide == torch.float64 else out.to(self.ty)

    def launch(self, fn, s, cfg):
        """跑一次，返回 (输出, 有没有越界写)。"""
        n = sum(self.q)
        box = torch.full((n + 2 * GUARD, self.H, self.D), -77.0, dtype=self.ty, device=DEV)
        o = box[GUARD: GUARD + n].fill_(float("nan"))  # 没写到的地方就是 NaN
        fn(s["q"], s["k"], s["v"], o, self.kb, self.vb, self.qo, self.kv, self.idx, None, True, None, max(self.q), 1.0, 1.0, self.scale, extend_seq_lens_cpu=list(self.q), **cfg)
        torch.cuda.synchronize()
        return o, bool((box[:GUARD] != -77.0).any() or (box[GUARD + n:] != -77.0).any())


def zlib_(s): return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


# ---------------------------------------------------------------- 打分
def score(outs, case):
    """几份种子合起来算：均方根一起算，最大误差取最大。"""
    bad, sq, top, worst, n = 0, 0.0, 0.0, 0.0, 0
    for o, s in zip(outs, case.made):
        if not torch.isfinite(o).all(): bad += int((~torch.isfinite(o)).sum()); continue
        e = (o.double() - s["ref"]).abs()
        sq, n, worst, top = sq + float(e.pow(2).sum()), n + e.numel(), max(worst, float(e.max())), max(top, float(s["ref"].abs().max()))
    return {"bad": bad} if bad else {"bad": 0, "rmse": (sq / n) ** 0.5, "max": worst, "ulp": torch.finfo(case.ty).eps * 2.0 ** math.floor(math.log2(top))}


def verdict(new, base, oob):
    if oob: return {"ok": False, "why": "写到输出范围外面了"}
    if new["bad"]: return {"ok": False, "why": f"有 {new['bad']} 个数是 NaN、无穷大或没写到"}
    u = new["ulp"]
    x, over = max(new["rmse"], FLOOR_ULP * u) / max(base["rmse"], FLOOR_ULP * u), (new["max"] - base["max"]) / u
    why = [f"均方根误差是比较对象的 {x:.2f} 倍"] * (x > RMSE_X) + [f"最大误差多了 {over:.2f} 个 ULP"] * (over > MAX_ULP)
    return {"ok": not why, "why": "；".join(why), "rmse_x": round(x, 4), "max_over_ulp": round(over, 4)}


class Judge:
    def __init__(self, default): self.default, self.bases = default, {}

    def base(self, c):
        """比较对象：默认核过得了尺子就用默认核，过不了就用尺子。"""
        if c.name not in self.bases:
            r = score([c.plain(s) for s in c.make()], c)
            try:
                outs = [c.launch(self.default, s, {}) for s in c.made]
                d = score([o for o, _ in outs], c)
                v = verdict(d, r, any(x for _, x in outs))
            except Exception as e:  # noqa: BLE001
                if type(e).__name__ != "OutOfResources": raise
                d, v = None, {"ok": None, "why": f"这张卡装不下，{e}"[:200]}
            self.bases[c.name] = {**v, "score": d if v["ok"] else r, "against": "默认核" if v["ok"] else "尺子", "default": d, "ruler": r}
        return self.bases[c.name]

    def look(self, c, arm, cfg):
        """一个臂在一个用例上过不过。不支持这个形状就返回原因，不算过也不算不过。"""
        why = arm.supports(c.shape)
        if why: return {"ok": None, "why": why}
        b, outs = self.base(c), []
        try:
            for s in c.made:
                for again in (0, 1):  # 第二遍之前把临时显存涂成 NaN：谁读了没写过的地方，立刻现形
                    outs.append((s, c.launch(arm.fwd, s, cfg)))
                    for t in vars(arm).get("_buf", {}).values():
                        if isinstance(t, torch.Tensor): t.fill_(float("nan"))
        except Exception as e:  # noqa: BLE001
            if type(e).__name__ == "OutOfResources": return {"ok": None, "why": f"这张卡装不下，{e}"[:200], "nofit": True}
            return {"ok": False, "why": f"跑不了，{type(e).__name__}: {e}"[:300], "dead": any(x in str(e).lower() for x in BROKEN)}
        two = [verdict(score([o for _, (o, _) in outs[i::2]], c), b["score"], any(x for _, (_, x) in outs[i::2])) for i in (0, 1)]
        return {**next((v for v in two if not v["ok"]), two[1]), "against": b["against"]}


# ---------------------------------------------------------------- 主流程
def read(path):
    if not path or not os.path.exists(path): return []
    out = []
    for l in open(path, encoding="utf-8"):
        try: out.append(json.loads(l))
        except ValueError: pass  # 被杀时写了半行
    return out


sha = lambda s: hashlib.sha256(s.encode()).hexdigest()[:12]


def source(name, how="", edits=()):
    """一个臂的源码。给了 edits 就改几处：原文必须正好出现指定的次数，免得改空了还以为拦下了。"""
    src = open(os.path.join(KERNELS, "arms", name + ".py"), encoding="utf-8").read()
    for old, new, times in edits:
        assert src.count(old) == times, f"{name} / {how}：原文出现 {src.count(old)} 次，应该是 {times} 次：{old}"
        src = src.replace(old, new)
    return src


def stamp(name):
    """一个臂的源码指纹，连它引用的文件（PARTS）一起算。"""
    return sha("".join(source(n) for n in (name, *getattr(importlib.import_module("arms." + name), "PARTS", ()))))


def load(src, tmp):
    """把一份源码存成文件再导入。"""
    mod = "wrong_" + sha(src)
    path = os.path.join(tmp, mod + ".py")
    open(path, "w", encoding="utf-8").write(src)
    spec = importlib.util.spec_from_file_location(mod, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--quick", action="store_true", help="只查 8 个形状，每个臂只查默认参数。先排除大错，不能代替全查")
    ap.add_argument("--only", choices=["right", "wrong"], help="right：只查臂本身；wrong：只考故意写错的")
    ap.add_argument("--sgl", help="SGLang 1.0.1 的 sglang/ 目录，或者只放了那几个算子文件的目录；不写就找已安装的")
    ap.add_argument("--out", default="")
    ap.add_argument("--budget", type=float, default=0)
    ap.add_argument("--while", dest="gate", default="")
    a = ap.parse_args()
    sys.path[:0] = [KERNELS, HERE]
    from wrong import WRONG

    t0, ty = time.time(), getattr(torch, a.dtype)
    root = a.sgl or next(iter((importlib.util.find_spec("sglang") or sys.exit("没找到 SGLang，用 --sgl 指给我")).submodule_search_locations))
    jd = Judge(default_kernel(root))
    names = a.names or ["默认核"] + sorted(f[:-3] for f in os.listdir(os.path.join(KERNELS, "arms")) if f.endswith(".py") and not f.startswith("_"))
    cases = [Case(m, q, p, flat, ty) for m in MODELS for q, p in (QUICK[m[2]] if a.quick else EDGES) for flat in (True, False)]
    import triton

    env = {"dtype": a.dtype, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__}
    done = {(r["arm"], r["how"], r["src"], r["dtype"], r["gpu"], r["triton"], json.dumps(r["cfg"], sort_keys=True), r["case"]): r for r in read(a.out)}
    rows = []

    def once(arm, how, src, cfg, case, work):
        """查过的不再查；到时间就停。"""
        k = (arm, how, src, env["dtype"], env["gpu"], env["triton"], json.dumps(cfg, sort_keys=True), case)
        if k in done: rows.append(done[k]); return done[k]
        if a.budget and time.time() - t0 > a.budget or a.gate and os.system(a.gate): print("先停在这里，再跑一遍接着查", flush=True); sys.exit(MORE)
        r = {"arm": arm, "how": how, "cfg": cfg, "case": case, **work(), "src": src, **env}
        if how and r["ok"] is False and "跑不了" in r["why"]: r.update(ok=None, broke=True)  # 写错的版本要能跑、算出错数，才算考到裁判
        rows.append(r)
        if a.out:
            with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        if r["ok"] is False and not how: print(f"  不过 {arm} {cfg or ''} {case}：{r['why']}", flush=True)
        if r.get("dead"): print("显卡上下文坏了，这一条已记成不过。再跑一遍接着查", flush=True); sys.exit(MORE)
        return r

    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            if n == "默认核":
                for c in cases: once(n, None, "sglang 1.0.1", {}, c.name, lambda: {k: v for k, v in jd.base(c).items() if k in ("ok", "why", "rmse_x", "max_over_ulp")} | {"against": "尺子"})
                continue
            arm = importlib.import_module("arms." + n)
            for cfg in [] if a.only == "wrong" else [{}] if a.quick else arm.CONFIGS + getattr(arm, "JUDGE", []):
                for c in cases: once(n, None, stamp(n), cfg, c.name, lambda: jd.look(c, arm, cfg))
            for how, cfg, edits in WRONG.get(n, []) if a.only != "right" else []:
                src, bad, caught = source(n, how, edits), None, None
                first = ([17], [5], [1, 17, 5, 64])  # 一个用例拦下就算数，先挑编得快、最容易现形的
                for c in sorted(cases, key=lambda c: (c.D, -c.flat, first.index(c.q) if c.q in first else 9)):
                    if arm.supports(c.shape): continue
                    bad = bad or load(src, tmp)
                    r = once(n, how, sha(src), cfg, c.name, lambda: jd.look(c, bad, cfg))
                    if r["ok"] is False: caught = r; break
                    if r.get("broke"): break
                print(f"  {'拦下' if caught else '没编过，不算数' if r.get('broke') else '漏了'} {n} / {how}" + (f"：{r['case']}，{r['why']}" if caught or r.get("broke") else ""), flush=True)

    fail = 0
    for key in dict.fromkeys((r["arm"], json.dumps(r["cfg"], ensure_ascii=False)) for r in rows if r["how"] is None):
        rs = [r for r in rows if r["how"] is None and (r["arm"], json.dumps(r["cfg"], ensure_ascii=False)) == key]
        got, no = [r for r in rs if r["ok"] is not None], [r for r in rs if r["ok"] is False]
        fail, big = fail + len(no), sum("装不下" in (r["why"] or "") for r in rs if r["ok"] is None)
        x = [r for r in got if "rmse_x" in r]
        print(f"{'过  ' if not no else '不过'} {key[0]} {'' if key[1] == '{}' else key[1]}  {len(got)} 个用例，{len(no)} 个不过" + (f"，{big} 个这张卡装不下" if big else "") + (f"，{len(rs) - len(got) - big} 个不支持" if len(rs) - len(got) - big else "") + (f"；最差：均方根误差 {max(r['rmse_x'] for r in x):.3f} 倍，最大误差 {max(r['max_over_ulp'] for r in x):+.2f} ULP" if x else ""))
    hows = dict.fromkeys((r["arm"], r["how"]) for r in rows if r["how"])
    miss = [h for h in hows if not any((r["arm"], r["how"]) == h and r["ok"] is False for r in rows)]
    if hows: print(f"故意写错的 {len(hows)} 个，拦下 {len(hows) - len(miss)} 个" + (f"，漏了：{miss}" if miss else ""))
    return 1 if fail or miss else 0


if __name__ == "__main__":
    sys.exit(main())
