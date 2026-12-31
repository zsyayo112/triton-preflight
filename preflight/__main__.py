"""体检：在没有目标显卡的普通电脑上，查 SGLang 的 Triton 算子在某张 AMD 显卡上起不起得来。

第一步，到目标机器上看装的是哪一份 Triton，要完整的版本号，带「+」后面那段：
  python -c "from importlib.metadata import distributions as d; print([x.name + ' ' + x.version for x in d() if 'triton' in x.name.lower()])"
  别用 triton.__version__：AMD 自己发的 3.7.0+amd.rocm7.2.0.git89002410，它只印 3.7.0，和 PyPI 上的 3.7.0 分不开，而这两份的结论会不一样。
第二步，用同一份 Triton 来查。--triton 后面写完整的版本号；本机没有这一份时，工具会说去哪里下。
第三步，把别的也对齐：目标机器上设了的 SGLANG_ 开头的环境变量，照样设上（官方 Strix Halo 镜像设了 SGLANG_USE_AITER=0）；
  SGLang 走 ROCm 时要 aiter，把同一个提交的源码放进 PYTHONPATH，不用编译。没有也能查：工具垫一个空壳，谁真的用到它，那个用例记「没结论」。

  python -m preflight run      --gpu gfx1151 --triton 3.9.0 --tests 文件... --out x.jsonl   跑测试文件，截下每次启动，只编译
  python -m preflight run      --gpu gfx942 --triton 3.8.0 --tests-root <上游仓库>/test/registered --workers 6 --out x.jsonl   全扫
  python -m preflight record   --out x.jsonl -- 起服务的命令…                                  在能跑的卡上录：一次真实服务用到了哪些算子、什么参数
  python -m preflight run      --gpu gfx1151 --triton 3.6.0 --from x.jsonl                    照录下来的，换卡、换 Triton 重编
  python -m preflight kernel   --file x.py --case x.jsonl --gpus gfx1100,gfx1201 --triton 3.9.0   单独查改过的算子
  python -m preflight depth    --op matmul --dtype bf16 --layout C --gpu gfx1151 --triton 3.6.0   起得来的最深一档 num_stages
  python -m preflight report   x.jsonl...                                                    出表
  python -m preflight selftest                                                               把公开过的真卡数字重算一遍
  python -m preflight tests    --root <上游仓库>/test/registered                              数上游有多少测试、哪些在 AMD 卡上跑
  python -m preflight truth    --out 目录 --tests-root <上游仓库>/test/registered              在真卡上启动一遍，和离线结果逐条对比

退出码：0 全起得来；1 有起不来的（自动调优自己会跳过的档位不算）；2 没有起不来的，但有没结论的，或者命令写错了。"""
import argparse, collections, json, os, re, sys, tempfile

from .core import GPUS, NONE, STARTS, no_dump
from .report import deepest, idle, num, report, table
from .runner import by_case, code, kernel, marked, replay, run, run_many, unique
from .upstream import ordered, summary


def main():
    ap = argparse.ArgumentParser(prog="preflight", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    csv = lambda s: [x for x in s.split(",") if x]
    ints = lambda s: [int(x) for x in csv(s)]

    def common(p, gpu="--gpu"):
        p.add_argument(gpu, required=True, type=csv, dest="gpus", help="可以写几个，逗号隔开：" + " ".join(GPUS))
        p.add_argument("--triton", required=True, type=csv, dest="tritons", help="目标机器上的 Triton 版本，必须一致。写几个就各算一遍，结论不一致的会标「看版本」")
        p.add_argument("--sgl", help="SGLang 源码目录；不写就用已安装的")
        p.add_argument("--out", help="记录写到哪（JSONL）。同一个文件再跑一遍就是接着跑")
        p.add_argument("--jobs", type=int, default=2, help="同时编几个")
        p.add_argument("--compile-sec", type=int, default=300, help="一次编译最多用多少秒 CPU，超了记没结论")
    p = sub.add_parser("run"); common(p)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--tests", nargs="+", help="测试文件，或自带入口 case:...（写法见 cases.py）")
    g.add_argument("--tests-root", help="上游的 test/registered 目录：登记在 AMD 卡上跑的全跑，注意力 → 矩阵乘 → MoE → 其余")
    g.add_argument("--from", dest="source", help="record 录下来的记录（别的记录也行）：参数照记录里的，不重新选")
    p.add_argument("--name", help="配合 --from：只查这个算子")
    p.add_argument("--only", choices=["mi300", "mi35x"], help="配合 --tests-root：只要上游在这种机器上跑的文件")
    p.add_argument("--skip", type=csv, default=[], help="不跑这些文件，写文件名，逗号隔开。比如 test_rope.py：几千个用例，全是 C++ 算子，一次 Triton 都不启动")
    p.add_argument("--workers", type=int, default=1, help="分给几个进程同时跑。每个约 1 GB 内存，外加 --jobs 个编译进程")
    p.add_argument("--stages", type=ints, default=[], help="强制 num_stages，例如 3,2,1。这样得到的不是真实启动参数，记录里会标 forced")
    p.add_argument("--test-sec", type=int, default=120, help="一个用例最多用多少秒 CPU")
    p.add_argument("--max-rss-mb", type=int, default=4000)
    p.add_argument("--stuck-sec", type=int, default=900, help="多久没动静算卡死，杀掉从下一个用例接着跑")
    p.add_argument("--cores", type=int, help="这张卡有几个核心（torch 报的 multi_processor_count）。不写：离线按显卡表，真卡现场读")
    p.add_argument("--card-name", help="换一个卡名，写 torch 报的那个。SGLang 拿它找调优配置文件")
    p.add_argument("--real", action="store_true", help="不冒充，在真卡上真的启动")
    p = sub.add_parser("record"); p.add_argument("--out", required=True, help="录到哪（JSONL）。文件已经有了就接着往后加"); p.add_argument("command", nargs=argparse.REMAINDER, help="-- 后面写起服务的命令，原样执行")
    p = sub.add_parser("kernel"); common(p, "--gpus")
    p.add_argument("--file", required=True, help="改过的算子源码")
    p.add_argument("--case", required=True, help="run 截下来的记录（JSON 或 JSONL）")
    p.add_argument("--name", help="只查这个算子")
    p.add_argument("--borrow", action="store_true", help="某张卡没截过参数时，借别的卡的。记录里会标 borrowed")
    p.add_argument("--heavy", action="store_true", help="不走轻路，整个文件导入一遍再查。慢，用来核对")
    p = sub.add_parser("depth"); common(p)
    p.add_argument("--op", type=csv, default=["matmul"], help="matmul、bmm、extend，可以写几个"); p.add_argument("--dtype", type=csv, default=["bf16", "fp16", "fp32"])
    p.add_argument("--layout", type=csv, default=["C", "T"], help="C = 权重连续存放，T = 权重是转置视图")
    p.add_argument("--shape", type=csv, default=["512x4096x4096"], help="MxKxN，可以写几个"); p.add_argument("--batch", type=csv, default=["2"], help="bmm 的批大小")
    p.add_argument("--tests", nargs="+", help="不用自带入口，改用这些测试文件")
    p.add_argument("--stages", type=ints, default=[3, 2, 1])
    p.add_argument("--cells", help="另存一份：每个用例 × 每一档一行（JSONL）")
    p = sub.add_parser("report"); p.add_argument("files", nargs="+")
    p = sub.add_parser("selftest"); p.add_argument("--out"); p.add_argument("--sgl"); p.add_argument("--jobs", type=int, default=2)
    p = sub.add_parser("tests"); p.add_argument("--root", required=True); p.add_argument("--list", action="store_true", help="列出在 AMD 卡上跑的文件")
    p = sub.add_parser("truth"); p.add_argument("--out"); p.add_argument("--tests-root"); p.add_argument("--sgl")
    p.add_argument("--gpu", choices=list(GPUS), help="写了就只算离线，不碰真卡。要同时写 --triton")
    p.add_argument("--triton", type=csv, dest="tritons", help="不写就用这台机器装着的")
    p.add_argument("--real-workers", type=int, default=5, help="几个进程同时在卡上跑。续跑时别改"); p.add_argument("--offline-workers", type=int, default=3)
    p.add_argument("--jobs", type=int, default=2, help="每个离线进程同时编几个"); p.add_argument("--minutes", type=float, help="到点就停")
    p.add_argument("--stuck-sec", type=int, default=400, help="多久没动静算卡死"); p.add_argument("--max-rss-mb", type=int, default=6000)
    p.add_argument("--stagger", type=float, default=2, help="两个进程隔几秒启动"); p.add_argument("--smoke", action="store_true", help="只跑几个，查流程通不通")
    p.add_argument("--offline", nargs="+", default=[], help="上卡前就算好的离线记录，写文件或目录"); p.add_argument("--compare-only", action="store_true", help="不跑，只重出对比表。要写 --triton")
    p.add_argument("--no-files", action="store_true", help="只跑自带入口，不跑上游测试")
    p.add_argument("--pack", help="不跑，打成包。要同时写 --sgl、--tests-root"); p.add_argument("--vendor", nargs="+", help="一起打进包的纯 Python 小包")
    a = ap.parse_args()
    for g in getattr(a, "gpus", ()):
        if g not in GPUS: ap.error(f"不认识 {g}，可选：{' '.join(GPUS)}")

    if a.cmd == "tests": return summary(a.root, a.list)
    if a.cmd == "record":
        from .record import start
        cmd = a.command[a.command[:1] == ["--"]:]
        return start(a.out, cmd) if cmd else ap.error("-- 后面要写起服务的命令")
    if a.cmd == "truth":
        from .truth import truth
        return truth(a)
    if a.cmd == "report":
        rs = unique(r for f in a.files for r in marked(f))
        print(report(rs)); return code(rs)
    tmp = tempfile.TemporaryDirectory()
    out = a.out or os.path.join(tmp.name, "x.jsonl")
    if a.cmd == "selftest": return selftest(a, out)
    if a.cmd == "kernel":
        rs = kernel(a)
        print(report(rs)); return code(rs)
    if a.cmd == "depth":
        kinds = a.tests or [f"case:{op}:{d}" + (f":{l}:{b}{s}" if op != "extend" else "") for op in a.op for d in a.dtype for l in (a.layout if op != "extend" else [""])
                            for s in (a.shape if op != "extend" else [""]) for b in ([x + "x" for x in a.batch] if op == "bmm" else [""])]
        rs = run(a.gpus, a.tritons, a.sgl, kinds, out, a.stages, a.jobs, cpu_sec=a.compile_sec)
        pairs = by_case(os.path.abspath(out), rs)
        if a.cells:
            keep = "kernel gpu triton sglang cores verdict shared limit margin threads max_threads launch error".split()
            with open(a.cells, "w", encoding="utf-8") as f:
                for case, r in pairs:
                    names = dict(zip(("op", "dtype", "layout", "shape"), case.split(":")[1:])) if case.startswith("case:") else {}
                    f.write(json.dumps({"case": case, **names, "num_stages": (r["opts"] or {}).get("num_stages"), **{k: r.get(k) for k in keep}}, ensure_ascii=False) + "\n")
        rows = deepest(pairs)
        print(table(["算子", "用例", "显卡", "Triton", "起得来的最深一档", "试过的每一档"], rows))
        broken = [r for r in rs if not r["kernel"]]
        for r in broken: print(f"没跑完：{r['source']} {r['gpu']} {r['triton']}：{r['error']}")
        return 1 if any(r[4] == "一档都起不来" for r in rows) else 2 if broken or not rows or any(r[4] == NONE for r in rows) else 0
    if a.source:
        rs = replay(a)
        print(report(rs)); return code(rs)
    kw = dict(stages=a.stages, jobs=a.jobs, real=a.real, cores=a.cores, card_name=a.card_name, cpu_sec=a.compile_sec, test_sec=a.test_sec, stuck_sec=a.stuck_sec, max_rss_mb=a.max_rss_mb)
    tests = a.tests or [str(f) for f in ordered(a.tests_root, a.only)]
    if a.workers > 1: rs = run_many(a.workers, a.gpus, a.tritons, a.sgl, tests, out, skip=a.skip, **kw)
    else: rs = run(a.gpus, a.tritons, a.sgl, [t for t in tests if os.path.basename(t) not in a.skip], out, **kw)
    print(report(rs)); return code(rs)


def selftest(a, out):
    """公开过的真卡数字各重算一遍。每条原始记录都落盘，旁边写上真卡报的数和出处"""
    from .cases import COPY, KNOWN, UNIT
    groups, recs = collections.defaultdict(list), []
    for c, g, t, *_ in (*KNOWN, *UNIT, *COPY): groups[g, t].append(c)
    for (g, t), cs in groups.items():
        recs += [r for r in run([g], [t], a.sgl, cs, out, jobs=a.jobs) if r["triton"] in (t, None)]
    pairs, rows, bad, none = by_case(os.path.abspath(out), recs), [], 0, 0
    for c, g, t, want, src in KNOWN:
        mine = [r for case, r in pairs if (case, r["gpu"], r["triton"]) == (c, g, t) and r["shared"] is not None]
        top = max(mine, key=lambda r: r["shared"], default=None)
        for r in mine: r.update(card_shared=want if r is top else None, card_source=src)
        have = top and top["shared"]
        bad += have is not None and have != want; none += have is None
        rows.append([c, g, t, num(want), num(have), "没算出来" if have is None else "对上" if have == want else f"差 {have - want}", src])
    with open(out, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print(table(["用例", "显卡", "Triton", "真卡报的", "离线算的", "结果", "出处"], rows))
    print(f"\n{len(KNOWN)} 个数，对上 {len(KNOWN) - bad - none}，不一致 {bad}，没算出来 {none}\n")
    rows, wrong = [], 0
    for c, g, t, want in UNIT:
        mine = [r for case, r in pairs if (case, r["gpu"], r["triton"]) == (c, g, t) and r["kernel"] and r["dots"]]
        have = bool(mine) and not any(map(idle, mine)); wrong += not mine or have != want
        rows.append([c, g, t, "用上了" if want else "没用上", "没算出来" if not mine else "用上了" if have else "没用上"])
    print(table(["只改一个编译提示", "显卡", "Triton", "矩阵单元应该", "算出来"], rows))
    print(f"\n{len(UNIT)} 条，不对的 {wrong}\n")
    rows, no, lack = [], 0, []  # lack：轻装的 SGLang 查不了这一项，写明缺哪个包，不算对也不算错
    for c, g, t, want in COPY:
        got = [r for case, r in pairs if (case, r["gpu"], r["triton"]) == (c, g, t)]
        have = [r["verdict"] in STARTS for r in got if r["kernel"] and r["verdict"] != NONE]; ok = bool(have) and all(h == want for h in have)
        miss = [] if have else re.findall(r"No module named '([\w.]+)'", " ".join(r["error"] or "" for r in got)); lack += miss; no += not ok and not miss
        rows.append([c, g, t, "全编得过" if want else "全编不过", f"{sum(have)} 种过，{len(have) - sum(have)} 种不过", "对上" if ok else f"没查，缺 {miss[0]}" if miss else "不对"])
    print(table(["搬输入，启动五次", "显卡", "Triton", "真卡上", "离线算的（一样的启动算一种）", "结果"], rows))
    print(f"\n{len(COPY)} 条，不对的 {no}" + (f"，没查的 {len(lack)}：缺 {'、'.join(dict.fromkeys(lack))}，要装全套 SGLang" if lack else ""))
    wrong += no
    return 1 if bad or wrong else 2 if none or lack else 0


if __name__ == "__main__":
    no_dump()
    sys.exit(main())
