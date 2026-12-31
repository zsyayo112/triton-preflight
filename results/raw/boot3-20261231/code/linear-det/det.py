#!/usr/bin/env python3
"""补测：SGLang 的 --enable-deterministic-inference 在 W7900 上有多快。它是这张卡上唯一能让线性层不走 F.linear 的启动参数，
会把 aten::mm 换成 SGLang 自带的 Triton 内核（srt/batch_invariant_ops 里的 matmul_persistent）。

  python det.py --out 目录      环境变量 LINEAR 指向「只确认」包，默认 /workspace/linear。只读它的测速、裁判和封存的参数，不往里写

规矩先定后测：
  测什么  Qwen3-8B 一层的四个线性层，T = 1、8、64，bf16。和原样、不写新核的全部设置、新核（第 2 次开机封存的参数）放在同一轮里随机轮流。只量单层，不起服务
  怎么测  全用包里的 bench.py。三条不算数的规矩照旧：显存频率低过 1000 MHz 或队列跑空，整组重测；原样自比偏 2% 以上，这一格不算数。计时前先查对错
  怎么判  它算一种「不写新核的设置」。每个形状各取最快的一种，把它放进去重算对手；倍数只会变小，停手线 b 按重算的判
  没测成  哪一档没测成就写「没测」，不拿别的数推。它在这张卡上启动不了（共享内存超限）也算没测成，原因照抄
计完时再核一遍走的是不是同一条路：打开那个模式，数 F.linear 调了几次 matmul_persistent，结果要逐位相同"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

LIN = os.environ.get("LINEAR") or "/workspace/linear"
os.environ["SEAL"] = os.path.join(LIN, "sealed")
sys.path[:0] = [os.path.join(LIN, x) for x in ("bench", "kernels", "judge")]
import bench as B  # noqa: E402
import confirm as C  # noqa: E402  参数表也由它指到 sealed/table.json
import judge as J  # noqa: E402
import rowmajor as K  # noqa: E402
from sglang.srt.batch_invariant_ops import batch_invariant_ops as S  # noqa: E402

NAME = "确定性推理"


def det(x, w): return S.matmul_persistent(x, w.t())


def why(w, x, t, pad, fn):
    """算得对就返回空的，不对返回原因。"""
    for q in sorted({t, max(1, t - 1)}):
        ok, text, *_ = J.Case(*B.SHAPES[x], q, pad, w.ty).check(fn)
        if not ok: return f"T={q}：{text}"
    return ""


def time_all(w):
    done = {r["t"] for r in w.rows if r["us"]}
    todo = [t for t in B.KEY if t not in done]
    if not todo: return
    w.start(B.LAYER)
    arms = B.usable(w)
    for t in todo:
        if w.late(): return
        cfg = {x: K.pick(*B.SHAPES[x], t) for x in B.LAYER}
        new = {x: lambda a, b, c=cfg[x]: K.run(a, b, c) for x in B.LAYER}
        bad = {**{x: why(w, x, t, 0, det) for x in B.LAYER}, **{"新核 " + x: why(w, x, t, 1, new[x]) for x in B.LAYER}}
        bad = {k: v for k, v in bad.items() if v}
        if bad: print(f"T={t}，这几个不计时：{bad}", flush=True)
        w.cell(t, B.LAYER, lambda x: arms(x) + ([] if "新核 " + x in bad else [("新核 " + B.short(cfg[x]), 1, new[x])]) + ([] if x in bad else [(NAME, 0, det)]), cfg=cfg, bad=bad)


def same(w):
    """真的打开那个模式，看 F.linear 走的是不是 det() 这条路。打开以后不关，所以放在最后。"""
    out = []
    for x in B.LAYER:
        n, k = B.SHAPES[x]
        a, b, old, seen = torch.randn(8, k, dtype=w.ty, device=B.DEV), torch.randn(n, k, dtype=w.ty, device=B.DEV) * 0.05, S.matmul_persistent, []
        try:
            S.enable_batch_invariant_mode()
            S.matmul_persistent = lambda *p, **q: (seen.append(1), old(*p, **q))[1]
            got = {"equal": torch.equal(F.linear(a, b), old(a, b.t()))}
        except Exception as e: got = {"equal": False, "error": f"{type(e).__name__}：{str(e)[:200]}"}
        finally: S.matmul_persistent = old
        out.append({"shape": x, "calls": len(seen), **got})
    json.dump(out, open(os.path.join(w.a.out, "same.json"), "w"), ensure_ascii=False)
    print("打开那个模式以后，F.linear：", out, flush=True)
    return all(r["calls"] == 1 and r["equal"] for r in out)


def report(w, ok):
    med, L, left = B.med, ["# 补测：--enable-deterministic-inference 的那条核", "", "一层四个线性层合计，微秒；倍数每组先除再取中位数，括号里是自助法 95% 区间。", ""], []
    for t in B.KEY:
        r = next((r for r in w.rows[::-1] if r["t"] == t and r["us"]), None)
        only, new = r and C.total(r, lambda s, l: l == NAME), r and C.total(r, lambda s, l: l.startswith("新核"))
        if not r or not r["counts"] or not new: left.append(t); L.append(f"- T={t}：没测（{'没轮到' if not r else '自比偏 2% 以上' if not r['counts'] else r['bad']}）"); continue
        plain, was, now = C.total(r, lambda s, l: l == "原样"), C.total(r, lambda s, l: B.old(l) and l != NAME), C.rival(r)
        a, b = C.ratio(was[0], new[0]), C.ratio(now[0], new[0])
        if not only: left.append(t)
        L.append(f"- T={t}：原样 {med(plain[0]):.1f}；" + (f"{NAME} {med(only[0]):.1f}（对原样 {C.say(C.ratio(plain[0], only[0]))}）" if only else f"{NAME} 没测成（{r['bad']}）") + f"；新核 {med(new[0]):.1f}；不写新核最好，不算它 {med(was[0]):.1f}，算上它 {med(now[0]):.1f}（{'、'.join(f'{x} {y}' for x, y in zip(B.LAYER, now[1]))}）。新核对不写新核最好：不算它 {C.say(a)}，算上它 {C.say(b)}{'，还在 1.15 倍以上' if b[0] >= C.USEFUL else '，不到 1.15 倍'}")
    L += ["", f"打开那个模式以后，F.linear 走的是同一条路：{'是' if ok else '没有核实成，见 same.json'}", ""]
    open(os.path.join(w.a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L))
    print("\n".join(L), flush=True)
    return left


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget", type=float, default=110, help="过了这么多秒就不再开新的一档")
    ap.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    ap.add_argument("--smoke", action="store_true", help="小形状，只看走不走得通")
    a = ap.parse_args()
    a.part, a.files = "det", [os.path.join(C.SEAL, "table.json"), os.path.abspath(__file__), S.__file__]
    os.makedirs(a.out, exist_ok=True)
    if a.smoke: B.small()
    w = B.Work(a)
    time_all(w)
    ok = same(w)
    return 0 if not report(w, ok) and ok else 75


if __name__ == "__main__":
    sys.exit(main())
