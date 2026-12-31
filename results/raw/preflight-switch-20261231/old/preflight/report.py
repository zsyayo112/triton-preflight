"""把记录写成表。"""
import collections

from .core import EDGE, FAILS, GPUS, NONE, STARTS


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |" for r in rows)])


def why(r):
    """为什么不行。共享内存超了，说清楚是谁占的；别的写报错：头一行加最后一行，编译器的原因多半在最后"""
    if r.get("why") and not r["why"].startswith("说不清"): return r["why"]
    lines = [l.strip() for l in (r["error"] or "").splitlines() if l.strip()]
    return "" if not lines else lines[0][:160] + (f" …… {lines[-1][:200]}" if len(lines) > 1 else "")


def skipped(r): return bool(r.get("tuning")) and r["verdict"] in FAILS


def num(n): return "—" if n is None else f"{n:,}"


def gap(r):
    """离上限多少字节，写成人话"""
    m = r.get("margin")
    return "—" if m is None else f"超 {-m:,}" if m < 0 else f"还剩 {m:,}"


# 各代 AMD 卡的矩阵指令认哪几种元素类型（中间代码里的写法）。查法：LLVM 的 AMDGPU 指令表里 v_mfma_*、v_wmma_* 的名字
UNIT = {"gfx9": "f64 f32 f16 bf16 i8 f8E4M3FN f8E5M2 f8E4M3FNUZ f8E5M2FNUZ", "gfx11": "f16 bf16 i8", "gfx12": "f16 bf16 i8 f8E4M3FN f8E5M2"}


def idle(r):
    """起得来、有矩阵乘，机器码里却一条矩阵指令都没有：说明原因。没这回事就返回空的。只查 AMD 卡"""
    if r["verdict"] not in STARTS or r["matmul"] or not r.get("dots") or GPUS.get(r["gpu"], "?")[0] != "hip": return None
    kinds = {part.split(" ")[0] for d in r["dots"] for part in d.split(" · ")}
    none = sorted(kinds - set(next(v for k, v in UNIT.items() if r["gpu"].startswith(k)).split()))
    return f"这张卡本来就没有 {'、'.join(none)} 的矩阵指令" if none else f"这张卡有 {'、'.join(sorted(kinds))} 的矩阵指令，被启动选项或块大小挡掉了，会慢很多"


def by_version(records):
    """同一次启动在不同 Triton 版本下，一个起得来、一个起不来"""
    groups = collections.defaultdict(dict)
    for r in records:
        if r.get("launch"): groups[r["launch"], r["gpu"], r["sglang"]][r["triton"]] = r
    return [g for g in groups.values() if any(r["verdict"] in STARTS for r in g.values()) and any(r["verdict"] in FAILS for r in g.values())]


def versions(records):
    """最前面写清楚用的是哪一份 Triton"""
    used = {(r["triton"], GPUS[r["gpu"]][0]) for r in records if r["triton"] and r["gpu"] in GPUS}
    if not used: return []
    out = ["用的 Triton（完整版本号）：" + "、".join(sorted({t for t, _ in used})) + "。"]
    if any(kind == "hip" and "+" not in t for t, kind in used):
        out.append("注意：版本号里没有「+」的，是 PyPI 上公开的那一份。AMD 镜像里装的多半是 AMD 自己编的，版本号一样、构建不一样，结论可能不一样。请到目标机器上看完整版本号，用同一份再查一遍（怎么看：python -m preflight -h）。")
    return out + [""]


def report(records):
    launches, broken = [r for r in records if r["kernel"]], [r for r in records if not r["kernel"]]
    count, own = collections.Counter(r["verdict"] for r in launches), [r for r in broken if (r["error"] or "").startswith("入口自己报错")]
    lines = [*versions(records), f"不同的启动 {len(launches)} 次：" + "，".join(f"{v} {count[v]}" for v in (*STARTS, *FAILS, NONE)) + "。",
             *([f"起不来的里面有 {sum(map(skipped, launches))} 次只在 triton.autotune 试档位时启动过：真卡上会被拒、换下一档，不会挂服务。表里标了「会跳过」。"] if any(map(skipped, launches)) else []),
             f"没结论占 {count[NONE] / len(launches):.1%}。" if launches else "一次启动都没截到。",
             *([f"起得来的里面有 {sum(map(bool, map(idle, launches)))} 次有矩阵乘、却没用上矩阵单元，列在后面。结论不变，只是慢。"] if any(map(idle, launches)) else []),
             f"另有 {len(broken)} 个用例没跑完，里面没截到的启动不在上面。" if broken else "没有中断的用例。",
             *([f"其中 {len(own)} 个是入口自己报错、没走到启动：可能是这组参数在这张卡上配不出来，也可能是影子里的数据是假的。文件和行号在后面。"] if own else []),
             "核心数按：" + "；".join(sorted({f"{r['gpu']} = {r['cores']}（{r['cores_from']}）" for r in records if r.get("cores")})) + "。", ""]
    groups = collections.defaultdict(list)
    for r in launches: groups[r["kernel"], r["gpu"], r["triton"], r["sglang"]].append(r)
    rows = []
    for (k, g, t, s), rs in sorted(groups.items(), key=str):
        c = collections.Counter(r["verdict"] for r in rs)
        sized = [r for r in rs if r["margin"] is not None]
        tight = min(sized, key=lambda r: r["margin"], default={})
        rows.append([f"`{k}`", g, t, s, len(rs), *(c[v] or "" for v in (*STARTS, *FAILS, NONE)), num(tight.get("shared")), gap(tight), max((r["vgpr_spill"] or 0 for r in rs), default=0)])
    lines += [table(["算子", "显卡", "Triton", "SGLang", "启动", *STARTS, *FAILS, NONE, "最多要几字节", "离上限", "溢出最多"], rows), ""]
    bad = [r for r in launches if r["verdict"] in (*FAILS, NONE, EDGE)]
    if bad:
        lines += ["## 起不来、压线、没结论的", "", table(["算子", "显卡", "Triton", "结论", "要几字节", "离上限", "启动选项", "说明", "哪来的"],
                  [[f"`{r['kernel']}`", r["gpu"], r["triton"], r["verdict"] + "（会跳过）" * skipped(r), num(r["shared"]), gap(r), opts(r), why(r), r["source"]] for r in bad]), ""]
    slow = [r for r in launches if idle(r)]
    if slow:
        lines += ["## 起得来，但没用上矩阵单元", "", table(["算子", "显卡", "Triton", "矩阵乘", "启动选项", "原因", "编译器说的", "哪来的"],
                  [[f"`{r['kernel']}`", r["gpu"], r["triton"], "；".join(r["dots"][:3]), opts(r), idle(r), (r.get("notes") or [""])[0], r["source"]] for r in slow]), ""]
    flip = by_version(records)
    if flip:
        lines += ["## 看版本：换个 Triton 结论就反过来", "", table(["算子", "显卡", "启动选项", "各版本要几字节"],
                  [[f"`{next(iter(g.values()))['kernel']}`", next(iter(g.values()))["gpu"], opts(next(iter(g.values()))),
                    "；".join(f"{t}：{num(r['shared'])}（{r['verdict']}，{gap(r)}）" for t, r in sorted(g.items()))] for g in flip]), ""]
    if broken: lines += ["## 没跑完的用例", "", table(["用例", "显卡", "Triton", "原因"], [[r["source"] or "—", r["gpu"] or "—", r["triton"] or "—", why(r)] for r in broken]), ""]
    return "\n".join(lines)


def opts(r): return " ".join(f"{k}={v}" for k, v in (r["opts"] or {}).items() if v is not None)


def deepest(pairs):
    """每个用例 × 算子 × 显卡 × 版本：起得来的最深一档。比它深的有一档没结论，就不敢说"""
    groups = collections.defaultdict(dict)
    for source, r in pairs:
        if r["kernel"] and r["opts"].get("num_stages"): groups[r["kernel"], source, r["gpu"], r["triton"]][r["opts"]["num_stages"]] = r
    rows = []
    for (k, source, g, t), by in groups.items():
        best = None
        for s in sorted(by, reverse=True):
            if by[s]["verdict"] in FAILS: continue
            best = s if by[s]["verdict"] in STARTS else NONE
            break
        rows.append([f"`{k}`", source, g, t, best or "一档都起不来",
                     "；".join(f"{s} 档 {num(r['shared'])}（{r['verdict']}，{gap(r)}）" for s, r in sorted(by.items(), reverse=True))])
    return rows
