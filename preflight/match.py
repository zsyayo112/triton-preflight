"""离线的答案和真卡的结果，按「同一次启动」逐次对。只读记录，不启动、不编译。

  python -m preflight.match --offline 目录 --real 目录... [--before 目录...] --out 目录

每个目录里是 run 写下的记录和流水。--real 可以给几个：先跑的一遍，和把显存放宽后补跑的一遍。--before 是以前核对过的，只用来数重叠。
对外说「误报」，只指一种：离线说共享内存放不下，真卡上却启动了。"""
import argparse, collections, glob, json, os

from .core import COMP, MEM, NONE, STARTS
from .report import num, opts, table, why
from .runner import load, marked

AGREE_UP, AGREE_DOWN, FALSE_ALARM, MISS = "两边都起得来", "两边都起不来", "误报：离线说不行，真卡起来了", "漏报：离线说行，真卡被拒"


def gather(dirs):
    """{启动: 记录}, {用例: [结果, 原因, 碰到的启动]}, {启动: 真卡上走到的最后一步}"""
    launches, cases, step = {}, {}, {}
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "*.jsonl"))):
            if ".log." in p or os.path.basename(p) in ("files.jsonl", "skipped.jsonl"): continue
            for r in marked(p):
                if not r.get("launch"): continue
                old = launches.get(r["launch"])
                if old is None or old["verdict"] == NONE: launches[r["launch"]] = r
                if old and not r.get("tuning"): launches[r["launch"]].pop("tuning", None)
        for p in sorted(glob.glob(os.path.join(d, "*.log.jsonl"))):
            for e in load(p):
                if e["event"] == "at": step[e["launch"]] = e["step"] if step.get(e["launch"]) != "跑完返回" else "跑完返回"
                elif e["event"] == "test":
                    key = "::".join(x for x in (e["file"], e["test"]) if x)
                    old = cases.get(key)
                    if old is None or (old[0] == "中断" and e["outcome"] != "中断"): cases[key] = [e["outcome"], e.get("why"), set(e.get("launches", ()))]
                    else: old[2] |= set(e.get("launches", ()))
    return launches, cases, step


def reason(text):
    """没跑到的原因，归成几类"""
    for word, name in (("out of memory", "显存封顶，测试要的张量放不下"), ("aiter", "装着的 aiter 太旧，测试导入不了"), ("launch failure", "同一个用例里前面的 C++ 算子在卡上出错"), ("退出码", "进程中途没了"),
                       ("超时", "用例超时"), ("没有动静", "卡住，杀掉了"), ("限时", "整个文件限时到了")):
        if word in (text or ""): return name
    return "用例自己报错" if text else "没有原因"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", nargs="+", required=True); ap.add_argument("--real", nargs="+", required=True); ap.add_argument("--before", nargs="*", default=[]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (off, oc, _), (real, rc, step) = gather(a.offline), gather(a.real)
    before = gather(a.before)[0] if a.before else {}
    rows, where = [], collections.defaultdict(list)
    for c, (_, _, ids) in oc.items():
        for i in ids: where[i].append(c)
    for i, o in off.items():
        r, note = real.get(i), None
        if r and r["verdict"] != NONE and o["verdict"] != NONE:
            up, ok = r["verdict"] in STARTS, o["verdict"] in STARTS
            kind = AGREE_UP if up and ok else FALSE_ALARM if up else MISS if ok else AGREE_DOWN
            if COMP in (o["verdict"], r["verdict"]): kind = "编译报错，两边一样" if o["verdict"] == r["verdict"] else "编译报错，两边不一样"
        elif o["verdict"] == NONE: kind, note = "离线没结论", why(o)
        elif r: kind, note = "真卡没结论", why(r)
        elif step.get(i) == "编译" and o["verdict"] == COMP: kind, note = "编译报错，两边一样", "真卡这边编译器直接退出，进程没了"
        else:
            kind = "真卡没跑到"
            ends = [(rc.get(c) or ["没轮到", "这个用例真卡上没轮到", set()])[:2] for c in where[i]]
            hit = next((e for e in ends if e[0] == "中断"), None) or next((e for e in ends if e[0] == "跳过"), None) or (ends or [["", None]])[0]
            note = f"进程没了，停在「{step[i]}」" if i in step else reason(hit[1]) if hit[0] == "中断" else "真卡上测试自己跳过了" if hit[0] == "跳过" else "用例跑完了，但走的是别的启动参数" if hit[0] == "跑完" else hit[1] or hit[0]
        rows.append(dict(launch=i, kernel=o["kernel"], source=o["source"], result=kind, note=note, offline=o["verdict"], card=r and r["verdict"], offline_shared=o["shared"], card_shared=r and r["shared"], limit=o["limit"],
                         tuning=bool(o.get("tuning")), returned=step.get(i) == "跑完返回", opts=o["opts"], card_error=r and r["error"], also_before=i in before))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "match.jsonl"), "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)

    n, of = collections.Counter(r["result"] for r in rows), lambda k: [r for r in rows if r["result"] == k]
    files = lambda rs: len({r["source"].split("::")[0] for r in rs})
    main4 = [AGREE_UP, AGREE_DOWN, FALSE_ALARM, MISS]
    sized = [r for r in rows if r["offline_shared"] is not None and r["card_shared"] is not None]
    judged = [r for k in main4 for r in of(k)]
    lines = ["# SGLang 自带的测试：离线答案和真卡逐次对", "",
             f"离线截到 {len(off)} 次不同的启动，真卡上截到 {len(real)} 次。两边都有结论、不算编译报错的 {len(judged)} 次。", "",
             table(["结果", "不同的启动", "其中只在自动调优试档位时出现", "算子", "测试文件"], [[k, n[k], sum(r["tuning"] for r in of(k)), len({r["kernel"] for r in of(k)}), files(of(k))] for k in main4]), "",
             f"- 误报占离线所有判定的 {n[FALSE_ALARM]} / {len(judged)}；占离线说「放不下」的 {n[FALSE_ALARM]} / {n[FALSE_ALARM] + n[AGREE_DOWN]}。",
             f"- 两边都读到字节数的 {len(sized)} 次，字节数完全相同 {sum(r['offline_shared'] == r['card_shared'] for r in sized)} 次。",
             f"- 两边都起得来的 {n[AGREE_UP]} 次里，真卡上确实跑完、返回了的 {sum(r['returned'] for r in of(AGREE_UP))} 次。",
             f"- 和以前那轮（{len(before)} 次）重叠 {sum(r['also_before'] for r in judged)} 次，新的 {sum(not r['also_before'] for r in judged)} 次。" if before else "", "",
             "## 编译报错，另列（真卡用的是同一个编译器，两边一样不算本事）", "", table(["结果", "不同的启动", "算子", "测试文件"], [[k, n[k], len({r["kernel"] for r in of(k)}), files(of(k))] for k in ("编译报错，两边一样", "编译报错，两边不一样")]), "",
             "## 没对上的", "", table(["哪一种", "原因", "不同的启动", "测试文件"], [[k, w, c, files([r for r in of(k) if (r["note"] or "—")[:80] == w])]
                                                             for k in ("离线没结论", "真卡没结论", "真卡没跑到") for w, c in collections.Counter((r["note"] or "—")[:80] for r in of(k)).most_common()]), "",
             f"只在真卡上截到的 {len(real.keys() - off.keys())} 次（{'，'.join(f'{k} {c}' for k, c in collections.Counter(real[i]['verdict'] for i in real.keys() - off.keys()).most_common()) or '—'}）：离线名单里没有，不计分。", ""]
    odd = of(FALSE_ALARM) + of(MISS) + of("编译报错，两边不一样") + [r for r in sized if r["offline_shared"] != r["card_shared"]]
    if odd:
        lines += ["## 对不上的，逐条", "", table(["算子", "结果", "离线字节", "真卡字节", "上限", "启动选项", "真卡说明", "哪来的"],
                  [[f"`{r['kernel']}`", r["result"], num(r["offline_shared"]), num(r["card_shared"]), num(r["limit"]), opts(r), (r["card_error"] or "—")[:200].replace("\n", " "), r["source"]] for r in odd]), ""]
    down = of(AGREE_DOWN)
    if down:
        lines += ["## 两边都起不来的，按算子", "", table(["算子", "次数", "要几字节", "其中自动调优在试", "测试文件"],
                  [[f"`{k}`", len(rs), "、".join(num(x) for x in sorted({r["offline_shared"] for r in rs})), sum(r["tuning"] for r in rs), "、".join(sorted({r["source"].split("::")[0].split("/")[-1] for r in rs}))]
                   for k, rs in sorted(((k, [r for r in down if r["kernel"] == k]) for k in {r["kernel"] for r in down}), key=lambda x: -len(x[1]))]), ""]
    with open(os.path.join(a.out, "match.md"), "w", encoding="utf-8") as f: f.write("\n".join(lines))
    print("\n".join(lines[2:14]))


if __name__ == "__main__": main()
