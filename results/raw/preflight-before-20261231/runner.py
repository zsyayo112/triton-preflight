"""找对版本、拉起工作进程、盯着它、读写记录。"""
import ast, importlib.metadata, json, os, re, subprocess, sys, tempfile, threading, time

from .core import COMP, FAILS, GPUS, NONE, record

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("PREFLIGHT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "triton-preflight")


def die(why): print(why, file=sys.stderr); sys.exit(2)


# ---------------------------------------------------------------- 找对版本
def triton_dir(version):
    """要放进 PYTHONPATH 的目录；现在的环境装的就是这一版，返回空串。没有就教人怎么装，不自己动手"""
    try:
        if importlib.metadata.version("triton") == version: return ""
    except importlib.metadata.PackageNotFoundError: pass
    base = os.environ.get("PREFLIGHT_TRITON_DIR") or CACHE
    site = os.path.join(base, f"triton-{version}", "site")
    if os.path.isfile(os.path.join(site, "triton", "__init__.py")): return site
    print(f"本机没有 Triton {version}。版本必须和目标机器一致，差一版结论就可能反过来。装到单独的目录，不动现有环境：\n"
          f"  pip install --no-deps --target {os.path.join('$PREFLIGHT_TRITON_DIR', f'triton-{version}', 'site')} triton=={version}\n"
          f"（先把 PREFLIGHT_TRITON_DIR 设成一个目录；不设就用 ~/.cache/triton-preflight）", file=sys.stderr)
    return None


def sgl_dir(where):
    """返回 (要放进 PYTHONPATH 的目录, 版本名)"""
    if where in (None, "", "installed"):
        try: return "", importlib.metadata.version("sglang")
        except importlib.metadata.PackageNotFoundError: return "", "没装"
    for d in (where, os.path.join(where, "python")):
        if os.path.isfile(os.path.join(d, "sglang", "__init__.py")):
            for f in (os.path.join(d, "COMMIT"), os.path.join(where, "COMMIT")):  # 取旧提交时顺手写下的提交号
                if os.path.isfile(f): return os.path.abspath(d), open(f).read().strip()
            v = os.path.join(d, "sglang", "_version.py")
            if os.path.isfile(v):
                ns = {}; exec(open(v).read(), ns); return os.path.abspath(d), ns["__version__"]
            return os.path.abspath(d), f"没标版本（{os.path.basename(os.path.abspath(where))}）"
    die(f"{where} 里没有 sglang/")


def child_env(tdir, sdir, version, real=False):
    e = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
             TRITON_CACHE_DIR=os.path.join(CACHE, f"compiled-{'real-' * real}{version}"),  # 真卡和离线各编各的，不共用结果
             MALLOC_MMAP_THRESHOLD_="131072")  # 大块内存每次都向系统要新的：内容是零，不碰就不占
    if not real: e["CUDA_VISIBLE_DEVICES"] = "9"  # 不存在的卡。不能是空串，上游测试工具要取第一个字符
    else: e.update(CUDA_LAUNCH_BLOCKING="1", HIP_LAUNCH_BLOCKING="1", AMD_SERIALIZE_KERNEL="3")  # 一次一个，崩了才知道是谁
    e["PYTHONPATH"] = os.pathsep.join(p for p in (tdir, sdir, ROOT, os.environ.get("PYTHONPATH")) if p)
    return e


# ---------------------------------------------------------------- 读写记录
def load(path):
    """读 JSONL。没有这个文件就当是空的"""
    if not os.path.exists(path): return []
    out = []
    for line in open(path, encoding="utf-8"):
        try: out.append(json.loads(line))
        except ValueError: pass  # 被杀时写了半行
    return out


def setting(r):
    """同一套条件下的结果才能放在一起。核心数也算：它改了，SGLang 算出来的常量就跟着变"""
    return r["gpu"], r.get("cores"), r["triton"], r["sglang"]


def log_of(out, key):
    """每个用例的流水：开始、结束、碰到了哪几次启动"""
    return out.removesuffix(".jsonl") + "." + re.sub(r"[^\w.]+", "_", "{}-{}c-{}-{}".format(*key)) + ".log.jsonl"


def by_case(out, records):
    """同一次启动只记一条，写的是第一个碰到它的用例。这里照流水把每个用例碰到的都配上：[(用例, 记录)]"""
    index = {(setting(r), r["launch"]): r for r in records if r.get("launch")}
    pairs = [(r["source"], r) for r in records if not r.get("launch")]
    for key in dict.fromkeys(setting(r) for r in records if r["gpu"]):
        for e in load(log_of(out, key)):
            if e["event"] == "test":
                pairs += [("::".join(x for x in (e["file"], e["test"]) if x), index[key, i]) for i in e.get("launches", ()) if (key, i) in index]
    return pairs


def code(records):
    v = {r["verdict"] for r in records}
    return 1 if v & set(FAILS) else 2 if NONE in v or not v else 0


# ---------------------------------------------------------------- 盯着工作进程
def supervise(cfg, env, stuck_sec, max_rss_mb, screen):
    """崩了、卡死、吃内存太多就收掉，那个用例记「没结论」，从下一个接着跑"""
    mine = lambda r: setting(r) == setting(cfg)
    cfg["log"] = log_of(cfg["out"], setting(cfg))
    while True:
        events, seen = load(cfg["log"]), {r["launch"] for r in load(cfg["out"]) if r.get("launch") and mine(r)}
        done = [(e["file"], e["test"]) for e in events if e["event"] == "test" and seen.issuperset(e.get("launches", ()))]  # 用例跑完了、编译结果没落盘的，重跑
        whole = {e["file"] for e in events if e["event"] == "file"} | {f for f, _ in done if f.startswith("case:")}
        cfg.update(done=done, seen=list(seen))
        left = [t for t in cfg["tests"] if t[0] not in whole]
        if not left: return
        p = subprocess.Popen([sys.executable, "-m", "preflight.worker"], stdin=subprocess.PIPE, stdout=screen, stderr=screen, env=env, cwd=tempfile.gettempdir())
        p.stdin.write(json.dumps(dict(cfg, tests=left)).encode()); p.stdin.close()
        idle, size, why = 0, None, None  # 数自己醒了几次，不看钟：整组进程被暂停时不算卡死
        while p.poll() is None:
            time.sleep(0.5)
            now = tuple(os.path.getsize(f) if os.path.exists(f) else 0 for f in (cfg["log"], cfg["out"]))
            idle, size = (0, now) if now != size else (idle + 0.5, size)
            if idle > stuck_sec: why = f"{stuck_sec} 秒没有动静"
            elif rss_mb(p.pid) > max_rss_mb: why = f"内存超过 {max_rss_mb} MB"
            if why: p.kill()
        if p.returncode == 0: return
        events = load(cfg["log"])
        begun, ended = [(e["file"], e["test"]) for e in events if e["event"] == "begin"], {(e["file"], e["test"]) for e in events if e["event"] == "test"}
        dead = next((b for b in reversed(begun) if b not in ended), None)
        why = why or f"工作进程退出，退出码 {p.returncode}"
        if dead is None:
            dead = (left[0][0], "(启动)")  # 一个用例都没开始就死了：影子没装起来，再试也一样
        with open(cfg["log"], "a") as f: f.write(json.dumps(dict(event="test", file=dead[0], test=dead[1], outcome="中断", why=why, calls=0, new=0), ensure_ascii=False) + "\n")
        with open(cfg["out"], "a") as f:
            f.write(json.dumps(record(gpu=cfg["gpu"], cores=cfg["cores"], triton=cfg["triton"], sglang=cfg["sglang"], verdict=NONE, error=f"用例没跑完：{why}", source="::".join(x for x in dead if x)), ensure_ascii=False) + "\n")
        print(f"  {dead[0]} {dead[1]}：{why}", file=sys.stderr)
        if dead[1] == "(启动)": return


def rss_mb(pid):
    try:
        with open(f"/proc/{pid}/statm") as f: return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") >> 20
    except (OSError, IndexError): return 0


def probe(tdir="", version="现有"):
    """另起一个进程读这张真卡"""
    p = subprocess.run([sys.executable, "-m", "preflight.real"], capture_output=True, text=True, env=child_env(tdir, "", version, real=True), cwd=tempfile.gettempdir())
    try: return json.loads(p.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError): die(f"读不到真卡：{p.stderr[-800:]}")


def run(gpus, tritons, sgl, tests, out, stages=(), jobs=2, real=False, cpu_sec=300, test_sec=120, stuck_sec=900, max_rss_mb=4000, quiet=False, cores=None):
    """返回这次涉及的全部记录。同一个 out 再跑一遍就是接着跑"""
    if real and not cores:
        info = probe(triton_dir(tritons[0]) or "", tritons[0])
        if [info["gpu"]] != gpus: die(f"这台机器上是 {info['gpu']}，不是 {'、'.join(gpus)}")
        cores = info["cores"]
    sdir, sglang = sgl_dir(sgl)
    out = os.path.abspath(out); os.makedirs(os.path.dirname(out), exist_ok=True)
    pairs, missing = [], False
    for t in tests:
        if t.startswith("case:"): pairs.append((t, t)); continue
        full = os.path.abspath(t)
        if not os.path.isfile(full): die(f"没有这个文件：{t}")
        pairs.append((short(full), full))
    for v in tritons:
        tdir = triton_dir(v)
        if tdir is None: missing = True; continue
        for g in gpus:
            t0 = time.time()
            if not quiet: print(f"{g}  Triton {v}  SGLang {sglang}  {len(pairs)} 个文件", file=sys.stderr)
            os.makedirs(os.path.join(CACHE, "screen"), exist_ok=True)  # 屏幕输出里有本机路径，不和结果放一起
            with open(os.path.join(CACHE, "screen", os.path.basename(out).removesuffix(".jsonl") + f".{g}-{v}.txt"), "ab") as screen:
                supervise(dict(gpu=g, cores=cores or GPUS[g][3], triton=v, sglang=sglang, tests=pairs, out=out, stages=list(stages), jobs=jobs, cpu_sec=cpu_sec, test_sec=test_sec, real=real),
                          child_env(tdir, sdir, v, real), stuck_sec, max_rss_mb, screen)
            if not quiet: print(f"  用时 {time.time() - t0:.0f} 秒", file=sys.stderr)
    want = {(g, cores or GPUS[g][3], t, sglang) for g in gpus for t in tritons}
    rs = [r for r in load(out) if setting(r) in want]
    if missing: rs.append(record(verdict=NONE, error="本机没有要的 Triton 版本"))
    return rs


def unique(records):
    """几个文件并在一起时，同一次启动只留一条"""
    seen, out = set(), []
    for r in records:
        k = (setting(r), r["launch"]) if r.get("launch") else id(r)
        if k not in seen: seen.add(k); out.append(r)
    return out


def run_many(workers, gpus, tritons, sgl, tests, out, **kw):
    """分给几个进程同时跑，各写各的文件：x.0.jsonl、x.1.jsonl……续跑时 workers 不能改"""
    got = [[] for _ in range(workers)]

    def one(i): got[i] = run(gpus, tritons, sgl, tests[i::workers], f"{out.removesuffix('.jsonl')}.{i}.jsonl", quiet=i > 0, **kw)
    threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(min(workers, len(tests)))]
    for t in threads: t.start(); time.sleep(2)
    for t in threads: t.join()
    return unique(r for rs in got for r in rs)


def short(path):
    """记录里不写本机路径：上游测试从 test/ 写起，别的只写当前目录往下的一段或文件名"""
    parts, rel = path.split(os.sep), os.path.relpath(path)
    return "/".join(parts[parts.index("test"):]) if "test" in parts else os.path.basename(path) if rel.startswith("..") else rel


def kernel(a):
    """单独查一个改过的算子，每张卡、每个 Triton 版本各一条记录"""
    from .single import is_jit
    with open(a.case, encoding="utf-8") as f: text = f.read()
    try: cases = json.loads(text)
    except ValueError: cases = load(a.case)
    cases = [r for r in (cases if isinstance(cases, list) else [cases]) if r.get("case") and a.name in (None, r["kernel"])]
    blank = lambda g, t, verdict, why: record(kernel=a.name or "|".join(sorted({r["kernel"] for r in cases})) or "?", gpu=g, triton=t, verdict=verdict, error=why, source=short(os.path.abspath(a.file)))
    everywhere = lambda verdict, why: [blank(g, t, verdict, why) for t in a.tritons for g in a.gpus]

    def go():
        try:
            with open(a.file, "rb") as f: tree = ast.parse(f.read())
        except SyntaxError as e: return everywhere(COMP, f"源码有语法错误：第 {e.lineno} 行，{e.msg}")
        here = {n.name for n in tree.body if is_jit(n)}
        mine = [r for r in cases if r["kernel"] in here]
        if not mine: return everywhere(NONE, f"源码里的算子（{'、'.join(sorted(here)) or '一个都没有'}）和记录里的（{'、'.join(sorted({r['kernel'] for r in cases})) or '一个都没有'}）对不上")
        modules = {r["case"]["module"] for r in mine}
        if len(modules) > 1: die(f"这几个模块里都有同名算子：{'、'.join(sorted(modules))}。请只留一个模块的记录")
        rs, sdir = [], sgl_dir(a.sgl)[0]
        for t in a.tritons:
            todo, tdir = [], triton_dir(t)
            for g in a.gpus:
                if tdir is None: rs.append(blank(g, t, NONE, "本机没有要的 Triton 版本")); continue
                own = [r for r in mine if r["gpu"] == g]
                use = [r for r in own if r["triton"] == t] or own or (mine if a.borrow else [])
                if not use: rs.append(blank(g, t, NONE, "记录里没有这张卡的启动参数。先用 run 在这张卡上截一遍，或者加 --borrow 借别的卡的"))
                for r in {r["launch"]: r for r in use}.values():
                    todo.append(dict(kernel=r["kernel"], gpu=g, triton=t, sglang=r["sglang"], consts=r["consts"], opts=r["opts"], source=f"{short(os.path.abspath(a.file))}（参数来自 {r['source']}）",
                                     grid=r["grid"], case=r["case"], was=r["launch"], cores=r.get("cores"), cores_from=r.get("cores_from") if own else f"参数借自 {r['gpu']}", **({} if own else {"borrowed": r["gpu"]})))
            if not todo: continue
            with tempfile.TemporaryDirectory() as tmp:
                part, cfg = os.path.join(tmp, "part.jsonl"), dict(overlay={next(iter(modules)): os.path.abspath(a.file)}, todo=todo, jobs=a.jobs, cpu_sec=a.compile_sec, heavy=a.heavy)
                p = subprocess.run([sys.executable, "-m", "preflight.single"], input=json.dumps(dict(cfg, out=part)).encode(), env=child_env(tdir, sdir, t), cwd=tmp,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                got = load(part)
            have = {(r["gpu"], r["was"]) for r in got}
            rs += got + [record(**dict(x, verdict=NONE, error=f"查的进程退出，退出码 {p.returncode}：{p.stderr.decode(errors='replace')[-600:]}")) for x in todo if (x["gpu"], x["was"]) not in have]
        return sorted(rs, key=lambda r: (a.tritons.index(r["triton"]), a.gpus.index(r["gpu"])))
    rs = go()
    if a.out:
        with open(a.out, "a", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    return rs
