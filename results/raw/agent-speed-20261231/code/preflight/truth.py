"""真卡核对：同一批用例，一边在这张卡上真的启动，一边在影子里离线算，逐条对比。

  python -m preflight truth --gpu gfx1100 --triton 3.6.0 --no-files --out 目录          上卡之前，先把离线那边算好存盘
  python -m preflight truth --out 结果目录 --tests-root 上游的 test/registered [--sgl SGLang 源码目录] [--offline 算好的 jsonl...]

随时可以停，再跑一遍就是接着跑。每条记录当场落盘，对比表每分钟重写一次。两边各编各的，不共用编译缓存。"""
import collections, json, os, signal, sys, tarfile, threading, time

from . import upstream
from .core import EDGE_BYTES, FAILS, GPUS, NONE, STARTS
from .report import gap, num, opts, table, why
from .runner import ROOT, die, load, log_of, probe, run, setting, triton_dir

# 先跑自带入口：数字最全的几个算子，几分钟出结果。
# 第一组原样启动。后面几组故意改档数和块大小，凑出一批压线的、刚超一点的，看真卡是不是正好在上限那里翻脸。
# 矩阵乘给两组形状：一组边长都是 16 的倍数，一组都不是，编出来的代码不一样
DT = ("bf16", "fp16", "fp32")


def cells(names, keys=(), *sizes):
    """每个用例 × 每组块大小 × 4、3、2、1 档，各写成一个用例名"""
    return [f"{n}@" + ",".join(f"{k}={v}" for k, v in zip((*keys, "num_stages"), (*z, s))) for n in names for z in sizes or [()] for s in (4, 3, 2, 1)]


PLAN = [
    "case:lean:int32", "case:lean:int64", "case:moe:bf16", "case:moe:fp16",
    *(f"case:decode:{d}:{g}" for d in DT for g in (8, 1)),
    *(f"case:extend:{d}:{n}" for d in DT for n in (128, 64, 96, 160, 192, 256) if (d, n) != ("fp32", 256)),  # fp32 的 256 维编一次要 4 分钟
    *cells(["case:extend:bf16:128", "case:extend:bf16:192", "case:extend:fp16:128"], B := ("BLOCK_M", "BLOCK_N", "BLOCK_N_PREFIX"), (64, 64, 64), (64, 128, 128)),
    *cells(["case:extend:bf16:128", "case:extend:fp16:128"], B, (128, 128, 128)),  # 192 维这么大的块，编一次超过 5 分钟
    *cells([f"case:{op}:{d}:{l}:{b}{s}" for s in ("512x4096x4096", "257x4095x2561") for op, b in (("matmul", ""), ("bmm", "2x")) for d in DT for l in "CT"]),
    *cells([f"case:decode:{d}:{g}" for d in ("bf16", "fp32") for g in (8, 1)], ("BLOCK_N",), (64,), (128,), (256,)),
    *cells(["case:moe:bf16", "case:moe:fp16"], ("BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K"), (64, 64, 32), (64, 128, 64), (128, 128, 64)),
]
SMOKE = ["case:lean:int64", "case:extend:fp16", "case:moe:fp16", *cells(["case:matmul:fp16:T", "case:bmm:fp32:C"]), *cells(["case:decode:fp16"], ("BLOCK_N",), (256,))]


def parts(out, mode, version): return sorted(os.path.join(out, f) for f in os.listdir(out) if f.startswith(f"{mode}-{version}-") and f.endswith(".jsonl") and ".log." not in f)


def gather(files, version):
    """返回 ({启动编号: 记录}, {跑完的用例: 碰到的启动}, 没跑完的)。启动编号里没有 Triton 版本，所以只收这一版的，免得串了。
    厂商自己编的包，版本号后面多一截（3.6.0+rocm7.2.4……），只比前面"""
    main, launches, cases, broken = lambda v: (v or "").split("+")[0], {}, {}, []
    for f in files:
        rs = [r for r in load(f) if main(r["triton"]) == main(version)]
        for r in rs:
            if r.get("launch"): launches.setdefault(r["launch"], r)
            else: broken.append(r)
        for key in dict.fromkeys(setting(r) for r in rs if r["gpu"]):
            for e in load(log_of(f, key)):
                if e["event"] == "test" and e["outcome"] in ("跑完", "跳过"): cases["::".join(x for x in (e["file"], e["test"]) if x)] = set(e.get("launches", ()))
    return launches, cases, broken


def compare(out, info, version, before=()):
    """before：上卡前就算好的离线记录"""
    (real, rc, rb), (off, oc, ob) = gather(parts(out, "real", version), version), gather([*before, *parts(out, "shadow", version)], version)
    both = [(real[i], off[i]) for i in real if i in off]
    sized = [(r, o) for r, o in both if r["shared"] is not None and o["shared"] is not None]
    judged = [(r, o) for r, o in both if r["verdict"] != NONE and o["verdict"] != NONE]
    same = lambda r, o: (r["verdict"] in STARTS) == (o["verdict"] in STARTS)
    own = sum(r["launch"] in {i for c, ids in rc.items() if "@" not in c for i in ids} for r, _ in both)  # 按流水数：同一次启动，原样的和改过参数的用例可能都碰到
    pct = lambda a, b: f"{a} / {b}" + (f"（{a / b:.2%}）" if b else "")
    count = lambda rs: "，".join(f"{k} {n}" for k, n in collections.Counter(r["verdict"] for r in rs).most_common())
    lines = [f"# 真卡核对：{info['name']}（{info['gpu']}），Triton {version}", "",
             f"- 真卡：{len(real)} 次不同的启动（{count(real.values())}），{len(rc)} 个用例跑完，{len(rb)} 条没跑完或出错。",
             f"- 离线：{len(off)} 次不同的启动（{count(off.values())}），{len(oc)} 个用例跑完，{len(ob)} 条没跑完或出错。",
             f"- 两边都有的启动 {len(both)} 次。字节数完全相同：{pct(sum(r['shared'] == o['shared'] for r, o in sized), len(sized))}。结论一致：{pct(sum(same(r, o) for r, o in judged), len(judged))}。",
             f"- 这 {len(both)} 次里，SGLang 自己算出来的参数 {own} 次，故意改过档数或块大小的 {len(both) - own} 次。",
             f"- 对不上号的：只在真卡跑过 {len(real) - len(both)} 次，只在离线跑过 {len(off) - len(both)} 次。是两边名单不一样，不是结果冲突，不计分。",
             f"- 上限：真卡读出来 {num(info['limit'])}。核心数：真卡读出来 {info['cores']}，离线用的 {'、'.join(sorted({str(r.get('cores')) for r in off.values()})) or '—'}。", ""]
    # 最能说明问题的是上限两边：正好压着的应当启动，超一点点的应当被拒
    near = [r for r, _ in sized if -4096 <= r["margin"] < EDGE_BYTES and r.get("card")]
    for title, rs in (("压线（离上限不到 1,024 字节）", [r for r in near if r["margin"] >= 0]), ("刚超一点（超出不超过 4,096 字节）", [r for r in near if r["margin"] < 0])):
        up = sum(r["card"]["started"] for r in rs)
        lines[-1:] = [f"- {title}的 {len(rs)} 次：真卡启动了 {up} 次，拒绝了 {len(rs) - up} 次。", ""]
    bad = [(r, o) for r, o in both if r["shared"] != o["shared"] or r["verdict"] != o["verdict"]]
    if bad:
        lines += ["## 不一致的", "", table(["算子", "启动选项", "真卡字节", "离线字节", "真卡结论", "离线结论", "真卡报错", "哪来的"],
                  [[f"`{r['kernel']}`", opts(r), num(r["shared"]), num(o["shared"]), r["verdict"], o["verdict"], why(r) or why(o), r["source"]] for r, o in bad]), ""]
    fails = [r for r in real.values() if r["verdict"] in FAILS]
    if fails:
        lines += ["## 真卡上起不来的", "", table(["算子", "启动选项", "要几字节", "离上限", "真卡报错原文", "离线怎么说", "哪来的"],
                  [[f"`{r['kernel']}`", opts(r), num(r["shared"]), gap(r), why(r), off[r["launch"]]["verdict"] if r["launch"] in off else "还没算", r["source"]] for r in fails]), ""]
    # 两边都跑完的用例，碰到的启动应当一样。不一样，说明影子里算出来的参数和真卡上不同
    odd = [(c, rc[c] - oc[c], oc[c] - rc[c]) for c in rc if c in oc and rc[c] != oc[c]]
    lines += [f"两边都跑完的用例 {len(rc.keys() & oc.keys())} 个，启动参数完全一样的 {len(rc.keys() & oc.keys()) - len(odd)} 个。", ""]
    if odd:
        name = lambda i, d: f"`{d[i]['kernel']}`" if i in d else i
        lines += ["## 启动参数对不上的用例", "", table(["用例", "只有真卡有", "只有离线有"], [[c, "、".join(sorted({name(i, real) for i in a})) or "—", "、".join(sorted({name(i, off) for i in b})) or "—"] for c, a, b in odd[:200]]), ""]
    for title, broken in (("真卡", rb), ("离线", ob)):
        if broken:
            top = collections.Counter((why(r) or "？")[:160] for r in broken)
            lines += [f"## {title}没跑完的，按原因数", "", table(["次数", "原因"], [[n, k] for k, n in top.most_common(40)]), ""]
    path = os.path.join(out, f"compare-{version}.md")
    with open(path + ".tmp", "w", encoding="utf-8") as f: f.write("\n".join(lines))
    os.replace(path + ".tmp", path)
    return f"真卡 {len(real)}，离线 {len(off)}，都有 {len(both)}，字节相同 {sum(r['shared'] == o['shared'] for r, o in sized)}/{len(sized)}，结论一致 {sum(same(r, o) for r, o in judged)}/{len(judged)}"


def truth(a):
    if a.pack: return pack(a)
    a.offline = [f for x in a.offline for f in ([os.path.join(x, n) for n in sorted(os.listdir(x))] if os.path.isdir(x) else [x]) if f.endswith(".jsonl") and ".log." not in f]
    if a.compare_only:
        for v in a.tritons:
            with open(os.path.join(a.out, f"card-{v}.json"), encoding="utf-8") as f: print(v, compare(a.out, json.load(f), v, a.offline))
        return 0
    out = os.path.abspath(a.out or die("要写 --out 结果目录")); os.makedirs(out, exist_ok=True)
    tests = list(SMOKE if a.smoke else PLAN)
    if a.tests_root and not a.no_files: tests += [os.path.join(a.tests_root, "kernels/ops/attention/test_lean_attention.py")] if a.smoke else [str(f) for f in upstream.ordered(a.tests_root)]
    start, ends = time.time(), time.time() + a.minutes * 60 if a.minutes else None
    for v in a.tritons or [None]:
        if a.gpu:  # 上卡之前先把离线那边算好
            info = dict(gpu=a.gpu, name=GPUS[a.gpu][6], cores=GPUS[a.gpu][3], limit=GPUS[a.gpu][4], triton=v, note="没碰真卡，照显卡表填的"); a.real_workers = 0
        else: info = probe(triton_dir(v) if v else "", v or "现有")
        if info["gpu"] not in GPUS: die(f"显卡表里没有 {info['gpu']}，先在 core.py 里加上")
        if v and info["triton"].split("+")[0] != v.split("+")[0]: die(f"要的是 Triton {v}，导入的是 {info['triton']}")
        if v is None: import importlib.metadata; v = importlib.metadata.version("triton")
        with open(os.path.join(out, f"card-{v}.json"), "w", encoding="utf-8") as f: json.dump(info, f, ensure_ascii=False, indent=1)
        print(json.dumps(info, ensure_ascii=False), flush=True)
        jobs = []
        for mode, n in (("real", a.real_workers), ("shadow", a.offline_workers)):
            kw = dict(real=mode == "real", quiet=True, jobs=a.jobs, cores=info["cores"] if mode == "real" else None, test_sec=900 if mode == "real" else 120, stuck_sec=a.stuck_sec, max_rss_mb=a.max_rss_mb)
            jobs += [threading.Thread(target=run, args=([info["gpu"]], [v], a.sgl, tests[i::n], os.path.join(out, f"{mode}-{v}-{i}.jsonl")), kwargs=kw, daemon=True) for i in range(min(n, len(tests)))]
        for t in jobs: t.start(); time.sleep(a.stagger)
        while any(t.is_alive() for t in jobs):
            for t in jobs: t.join(60 / len(jobs))
            print(f"[{(time.time() - start) / 60:.0f} 分钟] {compare(out, info, v, a.offline)}", flush=True)
            if ends and time.time() > ends:
                print("到时间了，停在这里。再跑一遍就是接着跑", flush=True)
                os.killpg(0, signal.SIGTERM)
        compare(out, info, v, a.offline)
    return 0


def pack(a):
    """打成一个包：这个小工具、SGLang 的 Python 源码、上游测试、跑测试要的纯 Python 小包"""
    if not (a.sgl and a.tests_root): die("打包要写 --sgl 和 --tests-root")
    top = "preflight-truth/"
    keep = lambda t: None if "__pycache__" in t.name or t.name.endswith((".pyc", ".so")) else (setattr(t, "uname", "") or setattr(t, "gname", "") or setattr(t, "uid", 0) or setattr(t, "gid", 0) or t)
    with tarfile.open(a.pack, "w:gz", compresslevel=6) as f:
        f.add(os.path.join(ROOT, "preflight"), top + "preflight", filter=keep)
        f.add(os.path.join(ROOT, "preflight", "truth.sh"), top + "run.sh", filter=keep)
        f.add(os.path.join(a.sgl, "sglang"), top + "sglang/sglang", filter=keep)
        f.add(a.tests_root, top + "test/registered", filter=keep)
        for p in a.vendor or []: f.add(p, top + "vendor/" + os.path.basename(p.rstrip("/")), filter=keep)
    print(f"{a.pack}  {os.path.getsize(a.pack) >> 20} MB")
    return 0
