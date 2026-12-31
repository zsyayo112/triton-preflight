#!/usr/bin/env python3
"""裁判：一个 linear(x, w) 算得对不对。只管对错，不管快慢。要真显卡，A 卡 N 卡都行。

  python judge/judge.py 某文件.py                    查这个文件里的 linear(x, w)
  python judge/judge.py kernels/rowmajor.py --wrong  再把 wrong.py 里故意写错的版本过一遍，一个都不能放过
  另有 --dtype float16、--out 逐条落盘的文件、--quick 只查几个用例

约定  x 是 [T, K]，连续；w 是 [N, K]，行可以隔开放（stride(0) 比 K 大），隔开的位置里是乱七八糟的大数；返回 [T, N]，类型和 x 一样
规则先定后跑：
  参考  同样的半精度输入，全程 float64 直接乘
  尺子  F.linear。它自己先和「float64 的结果舍到半精度」比，均方根误差超过 1.2 倍的用例，改拿后者当尺子
  算过  均方根误差不超过尺子的 1.2 倍；最大误差不超过尺子的加 1 个 ULP（ULP 取输出最大值那一档）；没有 NaN、漏写、越界写，输入没被改
  输入  两种都要过：普通随机数；K 方向的块边界上放几个大 30 倍的数，漏乘、多乘一个都看得出来
怎么看漏写和越界写：函数里新开的张量前后各垫一大段，全填 NaN，跑完看垫的地方动没动"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import tempfile
import zlib

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RMSE_X, MAX_ULP, DEV = 1.2, 1.0, torch.device("cuda")
MANT = {torch.bfloat16: 7, torch.float16: 10}
# 用例：N、K、T、垫不垫行。T 取奇数、比块窄、刚过一块
EDGES = [(n, k, t, p) for n, k in ((4096, 4096), (6144, 4096), (4096, 12288)) for t in (1, 2, 3, 5, 8, 9, 15, 17, 31, 33, 63, 65, 127, 129, 255) for p in (1, 0)]
BIG = [(24576, 4096, t, 1) for t in (1, 3, 7, 17, 64, 255)] + [(151936, 4096, t, 1) for t in (1, 5, 64)]
QUICK = [(4096, 4096, 1, 1), (4096, 4096, 5, 0), (6144, 4096, 17, 1), (4096, 12288, 65, 1), (6144, 4096, 255, 1)]
sha = lambda s: hashlib.sha256(s if isinstance(s, bytes) else s.encode()).hexdigest()[:12]


class Guard:
    """函数里新开的半精度、fp32 张量前后各垫 256 行，全填 NaN。"""

    def __enter__(self):
        self.box, real = [], torch.empty
        self.real = [(torch, "empty", torch.empty), (torch, "empty_like", torch.empty_like), (torch.Tensor, "new_empty", torch.Tensor.new_empty)]

        def empty(*s, dtype=None, device=None, **kw):
            s = tuple(s[0]) if len(s) == 1 and not isinstance(s[0], int) else s
            if dtype not in (torch.bfloat16, torch.float16, torch.float32) or device is None or torch.device(device).type != "cuda" or not s: return real(*s, dtype=dtype, device=device, **kw)
            n, g = math.prod(s), 256 * s[-1]
            b = real(n + 2 * g, dtype=dtype, device=device).fill_(float("nan"))
            self.box.append((b, g, n))
            return b[g:g + n].view(s)
        torch.empty = empty
        torch.empty_like = lambda x, dtype=None, device=None, **kw: empty(*x.shape, dtype=dtype or x.dtype, device=device or x.device)
        torch.Tensor.new_empty = lambda x, *s, dtype=None, device=None, **kw: empty(*s, dtype=dtype or x.dtype, device=device or x.device)
        return self

    def __exit__(self, *_):
        for o, n, f in self.real: setattr(o, n, f)

    def touched(self): return any(not (b[:g].isnan().all() and b[g + n:].isnan().all()) for b, g, n in self.box)


class Case:
    def __init__(self, n, k, t, pad, dtype=torch.bfloat16):
        self.n, self.k, self.t, self.pad, self.dtype = n, k, t, pad, dtype
        self.name = f"N={n} K={k} T={t}{' 垫行' if pad else ''}"
        self.rows = {}

    def make(self, spike):
        n, k, t, ty = self.n, self.k, self.t, self.dtype
        g = torch.Generator(DEV).manual_seed(zlib.crc32(f"{n},{k},{t},{spike}".encode()))
        rand = lambda *s: torch.randn(*s, generator=g, device=DEV, dtype=ty)
        step = k + (128 // 2 if self.pad else 0)
        box_x, box_w = rand(t * k + 2 * k).fill_(1000.0), rand(n * step + 2 * k)  # 末尾多留两行，读过头也不至于读到别人的内存
        x, w = box_x[:t * k].view(t, k), box_w[:n * step].view(n, step)
        x.copy_(rand(t, k))
        w.mul_(0.05)
        w[:, k:], box_w[n * step:] = 1000.0, 1000.0
        if spike: x[:, sorted({0, 1, k - 2, k - 1} | {j + d for j in range(0, k, 1024) for d in (63, 64, 127, 128, 255, 256, 511, 512) if j + d < k})] *= 30
        return x, w[:, :k], box_x, box_w

    def score(self, y, ref):
        e = y.double() - ref
        return e.square().mean().sqrt().item(), e.abs().max().item()

    def check(self, fn, spikes=(False, True)):
        """返回 (过没过, 哪里不对, 均方根误差是尺子的几倍, 最大误差比尺子多几个 ULP)。"""
        worst = [0.0, -math.inf]
        for s in spikes:
            x, w, bx, bw = self.make(s)
            if s not in self.rows:
                ref = torch.cat([x.double() @ w[i:i + 8192].double().T for i in range(0, self.n, 8192)], 1)
                lin, best = self.score(F.linear(x, w), ref), self.score(ref.to(self.dtype), ref)
                self.rows[s] = (ref.cpu() if self.n > 50000 else ref, lin if lin[0] <= RMSE_X * best[0] else best, 2.0 ** (math.floor(math.log2(ref.abs().max().item())) - MANT[self.dtype]), lin[0] / best[0])
            ref, base, ulp, _ = self.rows[s]
            total = lambda: (bx.float().sum().item(), bw.view(torch.int16).sum().item())
            was = total()
            try:
                with Guard() as g: y = fn(x, w)
                bad = "形状或类型不对" if tuple(y.shape) != (self.t, self.n) or y.dtype != self.dtype else "越界写" if g.touched() else "有 NaN（漏写或算错）" if y.isnan().any() else "改了输入" if total() != was else ""
            except Exception as ex: return False, f"报错 {type(ex).__name__}：{str(ex)[:160]}", None, None
            if bad: return False, bad, None, None
            r, m = self.score(y, ref.to(DEV))
            worst = [max(worst[0], r / base[0]), max(worst[1], (m - base[1]) / ulp)]
            if worst[0] > RMSE_X: return False, f"均方根误差是尺子的 {worst[0]:.2f} 倍", *worst
            if worst[1] > MAX_ULP: return False, f"最大误差比尺子多 {worst[1]:.1f} 个 ULP", *worst
        return True, "", *worst


def load(path, src=None):
    """按路径装一个 .py。src 给了就用这份源码（故意写错的版本）。"""
    if src is not None:
        d = tempfile.mkdtemp()
        table = os.path.join(os.path.dirname(os.path.abspath(path)), "table.json")
        if os.path.exists(table): open(os.path.join(d, "table.json"), "w").write(open(table).read())
        path = os.path.join(d, "wrong_" + sha(src) + ".py")
        open(path, "w", encoding="utf-8").write(src)
    name = "arm_" + sha(os.path.abspath(path))
    spec = importlib.util.spec_from_file_location(name, path)
    m = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def wrongs(path, dtype):
    """故意写错的版本：(说明, 启动参数, 模块)。"""
    from wrong import WRONG
    src = open(path, encoding="utf-8").read()
    for what, cfg, edits in WRONG:
        s = src
        for a, b in edits:
            assert s.count(a) >= 1, f"{what}：源码里没有「{a}」"
            s = s.replace(a, b.replace("CUT", {torch.bfloat16: "-65536", torch.float16: "-8192"}[dtype]))
        yield what, cfg, load(path, s)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--wrong", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--small", action="store_true", help="显存小的卡：不查 gate_up 和 lm_head 两种大形状")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--out")
    a = ap.parse_args()
    ty, bad, tab = getattr(torch, a.dtype), 0, os.environ.get("LINEAR_TABLE", "")
    tab = tab and sha(open(tab, "rb").read())
    put = lambda **r: a.out and open(a.out, "a", encoding="utf-8").write(json.dumps({"gpu": torch.cuda.get_device_name(0), "dtype": a.dtype, "table": tab, **r}, ensure_ascii=False) + "\n")
    cases = [Case(*c, ty) for c in (QUICK if a.quick else EDGES + ([] if a.small else BIG))]
    for f in a.files:
        m, stamp, fail, top = load(f), sha(open(f, "rb").read()), [], [0, -9]
        for c in cases:
            ok, why, r, u = c.check(m.linear)
            put(file=os.path.basename(f), src=stamp, case=c.name, ok=ok, why=why, rmse_x=r, over_ulp=u, linear_vs_round=c.rows and [round(v[3], 4) for v in c.rows.values()])
            if ok: top = [max(top[0], r), max(top[1], u)]
            else: fail.append(f"{c.name}：{why}")
        bad += bool(fail)
        print(f"{os.path.basename(f)} {'过' if not fail else '没过'}：{len(cases)} 个用例，{len(fail)} 个不对；均方根误差最多是 F.linear 的 {top[0]:.3f} 倍，最大误差最多多 {top[1]:.2f} 个 ULP", *fail[:8], sep="\n  ", flush=True)
        if a.wrong:
            for what, cfg, w in wrongs(f, ty):
                hit = None
                for n, k, t, p in ((4096, 4096, 17, 1), (4096, 4096, 17, 0), (6144, 4096, 3, 1), (4096, 4096, 65, 1), (4096, 12288, 5, 1)):
                    if not w.fits(n, k, cfg): continue
                    ok, why, r, u = Case(n, k, t, p, ty).check(lambda x, y: w.run(x, y, cfg))
                    if not ok: hit = f"N={n} K={k} T={t}：{why}"; break
                put(file=os.path.basename(f), src=stamp, wrong=what, cfg=cfg, caught=bool(hit), why=hit)
                bad += not hit or "报错" in hit
                print(f"  故意写错「{what}」：{'拦下了，' + hit if hit else '没拦住！'}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
