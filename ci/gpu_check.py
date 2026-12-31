"""把一次预检的记录写成贴在 PR 下面的结果表。共享内存超限的，再换几种启动选项重新编译，写明哪一种能启动。

  python ci/gpu_check.py 记录.jsonl --out comment.md [--fix] [--sgl 源码目录] [--lang zh|en] [--seconds 132]

退出码与预检相同：0 全部能启动，1 有启动失败，2 有无法判断的启动。只改启动选项，不改内核代码。"""
import argparse, collections, os, re, subprocess, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preflight.core import COMP, EDGE, FAILS, GPUS, MEM, NONE, STARTS
from preflight.report import skipped
from preflight.runner import code, marked, recompile, sgl_dir, unique

CARDS = {"gfx942": "MI300X", "gfx950": "MI350X", "gfx1100": "Radeon PRO W7900", "gfx1151": "Strix Halo", "gfx1200": "RX 9060 XT", "gfx1201": "RX 9070 XT", "sm_75": "RTX 2070", "sm_80": "A100",
         "sm_86": "RTX 3090", "sm_89": "RTX 4090", "sm_90": "H100", "sm_120": "RTX PRO 6000", "sm_121": "DGX Spark"}
BAD = (MEM, COMP, NONE, EDGE)  # 同一格里有几次启动时，写最差的那次
TEXT = {
    "zh": dict(title="显卡兼容性检查", ok="通过", fail="未通过", none="有无法判断的项", kernel="内核", over="超", full="刚好用满", left="只剩", comp="编译报错", unknown="无法判断", threads="线程数", sep="、",
               head="{k} 在 {n} 种显卡中有 **{m} 种启动失败**。", many="{k} 个内核 × {n} 种显卡，**{m} 格启动失败**。", good="{k} 个内核在 {n} 种显卡上都能启动。", cell="格内是共享内存用量与芯片上限，单位为字节。",
               why="占用来源", fix="可用的改法", fixed="`{a}`：{g} 降到 {s} 字节，能启动{k}", note="以上已重新编译确认；速度和数值是否正确，需要在真实显卡上另测。", nofix="试过的启动选项都不能启动：{o}。",
               how="检查方法", body="只用 CPU，不需要显卡：执行 SGLang 自己的启动代码，截取启动参数，用 Triton {t} 为每种芯片编译，再把编译器给出的共享内存用量与芯片上限比较。内核没有实际运行，因此不说明速度和数值是否正确。", sec="用时 {s} 秒。"),
    "en": dict(title="GPU launch check", ok="passed", fail="failed", none="some launches undecided", kernel="Kernel", over="over by", full="exactly full", left="only left", comp="compile error", unknown="undecided", threads="threads", sep=", ",
               head="{k} **fails to launch on {m}** of {n} GPUs.", many="{k} kernels × {n} GPUs, **{m} cells fail to launch**.", good="{k} kernel(s) launch on all {n} GPUs.", cell="Each cell shows shared memory needed / chip limit, in bytes.",
               why="Where it goes", fix="Options that launch", fixed="`{a}`: {g} down to {s} bytes, launches{k}", note="Confirmed by recompiling. Speed and numerical correctness still need a real GPU.", nofix="None of the options tried launches: {o}.",
               how="How this works", body="CPU only, no GPU: run SGLang's own launch code, capture the launch, compile it with Triton {t} for each chip, and compare the compiler's shared-memory figure with the chip limit. The kernel is never executed, so this says nothing about speed or correctness.", sec="Took {s} seconds.")}


def cell(r, T):
    if r is None: return "—"
    size = f"<br>{r['shared']:,} / {r['limit']:,}" if r["shared"] is not None and r["limit"] else ""
    if r["verdict"] == MEM: return (f"❌ {T['over']} {r['shared'] - r['limit']:,}" if r["shared"] > r["limit"] else f"❌ {T['threads']} {r['threads']} / {r['max_threads']}") + size
    if r["verdict"] == COMP: return f"❌ {T['comp']}"
    if r["verdict"] == NONE: return f"❔ {T['unknown']}"
    return ("✅" if r["verdict"] != EDGE else f"⚠️ {T['full']}" if r["margin"] == 0 else f"⚠️ {T['left']} {r['margin']:,}") + size


def options(r):
    """共享内存超限时试的几种启动选项，改得最少的在前"""
    w, s = r["opts"].get("num_warps") or 4, r["opts"].get("num_stages") or 1
    wide = 2 * w * GPUS[r["gpu"]][2] <= (256 if GPUS[r["gpu"]][0] == "hip" else 1024)  # 一个工作组最多几个线程
    return [o for o in ({"num_warps": 2 * w} if wide else None, {"num_stages": s - 1} if s > 1 else None, {"num_warps": 2 * w, "num_stages": s - 1} if wide and s > 1 else None) if o]


def repair(bad, sgl, jobs):
    """返回 ([(改动, 重编的记录)]，试过的改动)，只留能启动的"""
    todo = [dict(r, opts={**r["opts"], **o}, case={**r["case"], "opts": {**r["case"]["opts"], **o}}, was=f"{r['launch']} {i}", tried=" ".join(f"{k} {r['opts'].get(k)} → {v}" for k, v in o.items())) for r in bad for i, o in enumerate(options(r))]
    keep, got = "kernel gpu triton sglang consts opts source grid case was cores cores_from tried".split(), {}
    for t in dict.fromkeys(x["triton"] for x in todo): got.update({(r["gpu"], r["was"]): r for r in recompile([{k: x.get(k) for k in keep} for x in todo if x["triton"] == t], t, sgl_dir(sgl)[0], {}, jobs, 300)})
    return [(x["tried"], r) for x in todo if (r := got.get((x["gpu"], x["was"]))) and r["verdict"] in STARTS], list(dict.fromkeys(x["tried"] for x in todo))


def annotate(bad, T):
    """在 PR 的代码行上直接标出来。同名文件不止一个时不标"""
    files = collections.defaultdict(list)
    for p in subprocess.run(["git", "ls-files", "*.py"], capture_output=True, text=True).stdout.splitlines(): files[os.path.basename(p)].append(p)
    spots = collections.defaultdict(list)
    for r in bad:
        m = re.search(r"([\w.]+\.py):(\d+)", (r.get("why") or "").partition("越过上限的是")[2])
        if m and len(files[m[1]]) == 1: spots[files[m[1]][0], m[2]].append(r)
    for (f, n), rs in spots.items(): print(f"::error file={f},line={n},title={T['title']}::{T['sep'].join(dict.fromkeys(CARDS[r['gpu']] for r in rs))}：{T['over']} {max(r['shared'] - r['limit'] for r in rs):,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("records", nargs="+"); ap.add_argument("--out", required=True); ap.add_argument("--lang", choices=list(TEXT), default="zh"); ap.add_argument("--fix", action="store_true")
    ap.add_argument("--sgl"); ap.add_argument("--jobs", type=int, default=2); ap.add_argument("--seconds", type=int); ap.add_argument("--annotate", action="store_true")
    a = ap.parse_args(); T = TEXT[a.lang]
    rs = unique(r for f in a.records for r in marked(f)); status = code(rs)
    launches = [r for r in rs if r["kernel"] and not skipped(r)]
    gpus, kernels, worst = list(dict.fromkeys(r["gpu"] for r in rs if r["gpu"])), list(dict.fromkeys(r["kernel"] for r in launches)), {}
    rank = lambda r: (BAD.index(r["verdict"]) if r["verdict"] in BAD else 9, r["margin"] if r["margin"] is not None else 0)
    for r in launches: worst[r["kernel"], r["gpu"]] = min(worst.get((r["kernel"], r["gpu"]), r), r, key=rank)
    bad = [r for r in worst.values() if r["verdict"] in FAILS]; lost = [r for r in rs if not r["kernel"]]
    out = ["<!-- triton-preflight -->", f"## {'✅❌❔'[status]} {T['title']}：{(T['ok'], T['fail'], T['none'])[status]}".replace("：", ": " if a.lang == "en" else "："), ""]
    if bad: out.append(T["head"].format(k=f"`{kernels[0]}`", n=len(gpus), m=len(bad)) if len(kernels) == 1 else T["many"].format(k=len(kernels), n=len(gpus), m=len(bad)))
    elif kernels: out.append(T["good"].format(k=len(kernels), n=len(gpus)))
    out += ["", f"| {T['kernel']} | " + " | ".join(f"{CARDS[g]}<br><sub>{g}</sub>" for g in gpus) + " |", "|---|" + ":-:|" * len(gpus),
            *(f"| `{k}` | " + " | ".join(cell(worst.get((k, g)), T) for g in gpus) + " |" for k in kernels), "", T["cell"], ""]
    whys = collections.defaultdict(list)
    for r in bad:
        text = (r.get("why") or r["error"] or "").partition("越过上限的是 ")[2].partition("。垫在下面")[0] or (r["error"] or "").strip().splitlines()[-1:] or ""
        if isinstance(text, list): text = text[0][:200] if text else ""
        if a.lang == "en" and (m := re.match(r"([\w.]+\.py:[\d、]+)", text)): text = m[1].replace("、", ", ")
        if text: whys[r["kernel"], text].append(CARDS[r["gpu"]])
    out += [f"**{T['why']}**（{T['sep'].join(g)}）：{t}".replace("（", " (" if a.lang == "en" else "（").replace("）：", "): " if a.lang == "en" else "）：", 1) + "\n" for (k, t), g in whys.items()]
    memory = [r for r in bad if r["verdict"] == MEM and r.get("case")]
    if a.fix and memory:
        fixes, tried = repair(memory, a.sgl, a.jobs); same = collections.defaultdict(list)
        single = {(r["kernel"], r["gpu"]) for o, r in fixes if o.count("→") == 1}  # 只改一项就行的，不再列同时改两项的
        for o, r in fixes:
            if o.count("→") == 1 or (r["kernel"], r["gpu"]) not in single: same[o, r["kernel"], r["shared"]].append(CARDS[r["gpu"]])
        lines = ["- " + T["fixed"].format(a=o, k=f"（`{k}`）" if len(kernels) > 1 else "", g=T["sep"].join(g), s=f"{s:,}") for (o, k, s), g in same.items()]
        out += [f"**{T['fix']}**", "", *lines, "", T["note"], ""] if lines else [T["nofix"].format(o=T["sep"].join(f"`{o}`" for o in tried)), ""]
    if lost: out += [f"❔ {T['unknown']}：" + "；".join(f"{r['source']} {CARDS.get(r['gpu'], '')} {(r['error'] or '')[:160]}" for r in lost[:5]), ""]
    out += [f"<details><summary>{T['how']}</summary>", "", T["body"].format(t="、".join(dict.fromkeys(r["triton"] for r in rs if r["triton"]))) + (" " * (a.lang == "en") + T["sec"].format(s=a.seconds) if a.seconds else ""), "", "</details>", ""]
    with open(a.out, "w", encoding="utf-8") as f: f.write("\n".join(out))
    if a.annotate: annotate(memory, T)
    return status


if __name__ == "__main__": sys.exit(main())
