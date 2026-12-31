"""判定规则、显卡参数、读编译结果。不碰 torch，也不碰 SGLang。"""
import ctypes, functools, hashlib, importlib.metadata, importlib.util, json, os, re, resource, signal, struct, sys, tempfile

OK, EDGE, MEM, COMP, NONE = "起得来", "压线", "起不来·内存", "起不来·编译", "没结论"
STARTS, FAILS = (OK, EDGE), (MEM, COMP)
EDGE_BYTES = 1024  # 离上限不到这么多字节，单独标「压线」

# 核心数 = 驱动报的 multi_processor_count。SGLang 拿它算发射规模和 NUM_SMS、total_programs 这类常量，有几处还拿它选走哪条路。
# RDNA 卡报的是 WGP 数，等于 CU 数的一半；CDNA 卡没有 WGP，按 CU 数填。
CU, WGP, PUBLIC = "规格表的 CU 数，待真卡核对", "规格表的 CU 数折半，待真卡核对", "真卡读数，见 sgl-project/sglang#48969"
# 最后一列是 torch 报的卡名。SGLang 拿它找调优配置文件，名字对不上就走默认档位。同一代有好几种卡时，用 --card-name 换。
# N 卡的共享内存上限：CUDA Programming Guide 的 Compute Capabilities 一节，「Maximum amount of shared memory per thread block」。
GPUS = {  # 型号: (后端, 架构, 一个 warp 几道, 核心数, 共享内存上限, 显存 GB, 有代表性的卡, 核心数的来源, 卡名)
    "gfx942": ("hip", "gfx942", 64, 304, 65536, 192, "Instinct MI300X", CU, "AMD Instinct MI300X"),
    "gfx950": ("hip", "gfx950", 64, 256, 163840, 288, "Instinct MI350X", CU, "AMD Instinct MI355X"),
    "gfx1100": ("hip", "gfx1100", 32, 48, 65536, 48, "Radeon PRO W7900", PUBLIC, "AMD Radeon Graphics"),
    "gfx1151": ("hip", "gfx1151", 32, 20, 65536, 96, "Strix Halo (Radeon 8060S)", PUBLIC + "；AMD 官方模拟器里也是", "AMD Radeon Graphics"),
    "gfx1200": ("hip", "gfx1200", 32, 16, 65536, 16, "Radeon RX 9060 XT", WGP, "AMD Radeon RX 9060 XT"),
    "gfx1201": ("hip", "gfx1201", 32, 32, 65536, 32, "Radeon AI PRO R9700", WGP, "AMD Radeon AI PRO R9700"),
    "sm_75": ("cuda", 75, 32, 36, 65536, 8, "GeForce RTX 2070", "真卡读的", "NVIDIA GeForce RTX 2070"),
    "sm_80": ("cuda", 80, 32, 108, 166912, 40, "A100", "规格表的 SM 数", "NVIDIA A100-SXM4-40GB"),
    "sm_86": ("cuda", 86, 32, 82, 101376, 24, "GeForce RTX 3090", "规格表的 SM 数", "NVIDIA GeForce RTX 3090"),
    "sm_89": ("cuda", 89, 32, 128, 101376, 24, "GeForce RTX 4090", "规格表的 SM 数", "NVIDIA GeForce RTX 4090"),
    "sm_90": ("cuda", 90, 32, 132, 232448, 80, "H100", "规格表的 SM 数", "NVIDIA H100 80GB HBM3"),
    "sm_120": ("cuda", 120, 32, 188, 101376, 96, "RTX PRO 6000 Blackwell", "规格表的 SM 数", "NVIDIA RTX PRO 6000 Blackwell Server Edition"),
    "sm_121": ("cuda", 121, 32, 48, 101376, 128, "GB10（DGX Spark）", "规格表的 SM 数", "NVIDIA GB10"),
}

# 对外的记录格式。前面这些键永远都在，没有就是 null
FIELDS = ("kernel gpu triton sglang verdict shared limit over margin vgpr vgpr_spill sgpr_spill scratch matmul insts "
          "sec error consts opts source").split()


class Missing(Exception):
    """编译结果里缺字段。绝不能当成 0。"""


def judge(shared, limit, threads, max_threads):
    """规则照 PROTOCOL.md。返回 (结论, 说明)"""
    if not all(isinstance(x, int) for x in (shared, limit, threads, max_threads)):
        raise Missing(f"共享内存={shared!r} 线程={threads!r} 线程上限={max_threads!r}")
    if shared > limit:
        return MEM, f"共享内存要 {shared} 字节，上限 {limit}，超出 {shared - limit}"
    if threads > max_threads:
        return MEM, f"线程数要 {threads}，上限 {max_threads}"
    return (EDGE if limit - shared < EDGE_BYTES else OK), None


def triton_version():
    """装着的 Triton 的完整版本号，带「+」后面那段编译批次。不能看 triton.__version__：AMD 自己发的 3.7.0，那里也只写 3.7.0"""
    spec = importlib.util.find_spec("triton")
    if not spec or not spec.origin: return None
    return next((d.version for d in importlib.metadata.distributions(path=[os.path.dirname(os.path.dirname(spec.origin))]) if d.name in ("triton", "pytorch-triton-rocm")), None)


def scrub(text):
    """报错里不留本机路径：装好的包从包名写起，别的只留文件名"""
    cut = lambda m: next((m[0].split(k, 1)[1] for k in ("/site-packages/", "/site/") if k in m[0]), os.path.basename(m[0]))
    return re.sub(r"/(?:home|Users|root|tmp|workspace|opt|usr|mnt|var)/[^\s:'\"<>|,)]+", cut, text)


def record(**kw):
    """补齐对外的键，顺序固定"""
    r = {k: kw.pop(k, None) for k in FIELDS}
    if r["error"]: r["error"] = scrub(r["error"])
    if r["gpu"] in GPUS: kw = {"cores": GPUS[r["gpu"]][3], "cores_from": GPUS[r["gpu"]][7], **kw}
    return {**r, **kw}


def encode(v):
    """常量参数写成 JSON。写不了的抛 TypeError"""
    if v is None or isinstance(v, (bool, int, float, str)): return v
    if isinstance(v, (tuple, list)): return {"tuple": [encode(i) for i in v]}
    kind = type(v).__name__
    if kind == "dtype" and hasattr(v, "name"): return {"dtype": v.name}
    if kind == "constexpr": return {"constexpr": encode(v.value)}
    if hasattr(v, "_src"): return {"jit": v.__name__, "module": v.__module__}
    raise TypeError(kind)


def soft(v):
    try: return encode(v)
    except TypeError as e: return {"?": str(e)}


def describe(fn, signature, constexprs, attrs, opts):
    """一次启动交给编译器的全部参数，照它就能在别的卡、别的 Triton 上重编"""
    on = switches()
    return dict(module=fn.__module__, name=fn.__name__, signature={k: list(v) if isinstance(v, tuple) else v for k, v in signature.items()},
                constexprs=[[list(k), soft(v)] for k, v in constexprs.items()], attrs=[[list(k), v] for k, v in attrs.items()], opts=opts, **({"knobs": on} if on else {}))


def switches():
    """启动时被临时改过的 Triton AMD 编译开关。SGLang 有两处会改：MI350X 上关掉异步拷贝、关掉 buffer 指令。没改过就是空的"""
    amd = getattr(getattr(sys.modules.get("triton"), "knobs", None), "amd", None)  # 旧版 Triton 没有 knobs
    return {k: v for k, v in (vars(amd) if amd is not None else {}).items() if isinstance(v, (bool, int, str))}


def named(fn, case):
    """常量参数的名字和值，给人看的"""
    names = [p.name for p in fn.params]
    return {".".join([names[k[0]], *map(str, k[1:])]): v for k, v in case["constexprs"]} if case else {}


def options(fn, kw):
    """启动时按关键字写的选项。内核参数也可以叫 num_warps 这类名字，Triton 会把它既当参数又当选项，两边都要记"""
    names = {p.name for p in fn.params}
    return {k: v for k, v in kw.items() if k not in names or k in option_names()}


@functools.lru_cache(None)
def option_names():
    from triton.backends.amd.compiler import HIPOptions
    from triton.backends.nvidia.compiler import CUDAOptions
    return frozenset(HIPOptions.__dataclass_fields__) | frozenset(CUDAOptions.__dataclass_fields__)


def launch_id(fn, case):
    """同一次启动的编号：算子源码 + 参数类型 + 常量 + 哪些参数能被 16 整除 + 启动选项。
    不含显卡和 Triton 版本，所以能跨卡、跨版本对照。各版本给参数贴的别的标记不一样，不能算进来。"""
    aligned = [path for path, marks in case["attrs"] if any(m[0] == "tt.divisibility" for m in marks)]
    key = [fn.__module__, getattr(fn, "_src", None) or fn.src, case["signature"], case["constexprs"], aligned, case["opts"]]
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]


def cubin_regs(blob):
    """N 卡：每个线程占几个寄存器。写在 ELF 里 .text 段 sh_info 的高 8 位"""
    shoff, = struct.unpack_from("<Q", blob, 40)
    size, num, strndx = struct.unpack_from("<HHH", blob, 58)
    heads = [struct.unpack_from("<IIQQQQIIQQ", blob, shoff + i * size) for i in range(num)]
    names = heads[strndx][4]
    for h in heads:
        end = blob.index(b"\0", names + h[0])
        if blob[names + h[0]:end].startswith(b".text."):
            return h[7] >> 24
    raise Missing("cubin 里找不到 .text 段")


DOT = re.compile(r"= tt\.dot .*?: tensor<((?:\d+x)+)(\w+)[^*]*\* tensor<((?:\d+x)+)(\w+)")


def dots(kernel):
    """算子里有哪几种矩阵乘：元素类型和大小。读的是编译结果里的中间代码，不看源码。一种都没有就是空的。
    要读最早那一份：矩阵指令用不上时，编译器会把输入先换成 f32 再算，读后面的就看不出原来是 bf16"""
    return sorted({f"{a} {m[:-1]} · {b} {n[:-1]}" for m, a, n, b in DOT.findall(kernel.asm.get("ttir") or "")})


def read(kernel, gpu, limit=None):
    """从编译结果里取数。共享内存只认 metadata.shared：Triton 启动前自己查的就是它。
    汇编里的 group_segment_fixed_size 在 AMD 上恒为 0，不能用。limit 不给就按显卡表，真卡模式给现场读的。"""
    m, limit = kernel.metadata, limit or GPUS[gpu][4]
    shared, threads = getattr(m, "shared", None), m.num_warps * GPUS[gpu][2]
    if "amdgcn" in kernel.asm:
        asm = kernel.asm["amdgcn"]

        def g(name):
            hit = re.search(rf"^\s*(?:- )?\.{name}:\s*(\d+)", asm, re.M)
            if not hit:
                raise Missing(f"汇编里找不到 .{name}")
            return int(hit[1])
        out = {k: g(n) for k, n in dict(vgpr="vgpr_count", vgpr_spill="vgpr_spill_count", sgpr_spill="sgpr_spill_count",
                                       scratch="private_segment_fixed_size", max_threads="max_flat_workgroup_size").items()}
        out["insts"] = len(re.findall(r"^\s+[a-z][a-z0-9_]+(?=\s|$)", asm.split(".amdgpu_metadata")[0], re.M))
        out["matmul"] = sorted(set(re.findall(r"\bv_(?:wmma|mfma)_\w+", asm)))
    else:
        ptx, regs = kernel.asm["ptx"], cubin_regs(kernel.asm["cubin"])
        # 一个 SM 有 65,536 个 32 位寄存器，每线程按 8 个一档分配；一个块最多 1,024 线程
        out = dict(vgpr=regs, max_threads=min(1024, 65536 // (max(regs, 1) + 7 & ~7) // 32 * 32), insts=ptx.count(";"),
                   matmul=sorted(set(re.findall(r"\b(?:mma|wgmma|tcgen05)\.[a-z]+", ptx))))
    verdict, why = judge(shared, limit, threads, out["max_threads"])
    return dict(out, verdict=verdict, error=why, shared=shared, limit=limit, threads=threads, dots=dots(kernel),
                over=max(0, shared - limit), margin=limit - shared)


def tell(e):
    """报错写成文字。子函数里出的错，外层只说是哪次调用，真正的原因挂在里面，把最里层那句也带上"""
    text, inner = f"{type(e).__name__}: {e}"[:1600], e
    while inner.__cause__ or inner.__context__: inner = inner.__cause__ or inner.__context__
    return text if inner is e or str(inner) in text else f"{text}\n里层：{type(inner).__name__}: {inner}"[:2000]


def warm_up():
    """Triton 在每个进程里第一次编译时，要把自己的安装目录整个算一遍哈希，约 4 秒。fork 之前先算好，子进程直接用"""
    from triton.runtime import cache
    getattr(cache, "triton_key", lambda: None)()  # 3.5 以前没有
    import triton.compiler.code_generator


def compile_and_read(compile_, src, target, opts, gpu):
    hit = []
    try:
        from triton import knobs
        knobs.compilation.listener = lambda **k: hit.append(k["cache_hit"])
    except ImportError: pass  # 3.4 以前没有
    kernel = compile_(src, target=target, options=opts)
    try: r = dict(read(kernel, gpu), cached=any(hit))  # cached：结果是从磁盘缓存读的，耗时不能当编译耗时
    except Exception as e: raise Missing(f"{type(e).__name__}: {e}")
    if r["shared"] > r["limit"]:
        from .blame import explain
        r["_then"] = lambda: explain(kernel, target, opts, r["limit"])
    return r


def no_dump():
    """编译器崩了不存转储，一份就是一两 GB。转储走管道时内核不认 0，只认 1。子进程会继承"""
    hard = resource.getrlimit(resource.RLIMIT_CORE)[1]
    keep = 1 if hard == resource.RLIM_INFINITY else min(hard, 1)
    resource.setrlimit(resource.RLIMIT_CORE, (keep, keep))


ENV_ERRORS = (OSError, MemoryError, ImportError, Missing)  # 这些怪环境，不怪算子：没结论


class Compiler:
    """每次编译都放进一个 fork 出来的子进程：卡死能杀，编译器自己崩了也不连累别人，还能同时编几个。
    结果写进 Triton 自己的磁盘缓存，主进程要用时再读。"""

    def __init__(self, jobs, cpu_sec, done):
        self.jobs, self.cpu_sec, self.done, self.running = jobs, cpu_sec, done, {}
        home = os.environ.get("TRITON_CACHE_DIR")  # 每个 Triton 版本一个目录
        self.slow_file, self.slow = home and os.path.join(home, "timeouts.jsonl"), {}
        if home and os.path.exists(self.slow_file):
            with open(self.slow_file) as f:
                for x in map(json.loads, f): self.slow[x["launch"], x["gpu"]] = max(x["cpu_sec"], self.slow.get((x["launch"], x["gpu"]), 0))

    def submit(self, tag, work):
        """work() 在子进程里跑，返回 dict。done(tag, dict) 在主进程里收"""
        tried = self.slow.get((tag.get("launch"), tag.get("gpu")), 0)
        if tried >= self.cpu_sec:  # 同一个启动不反复重编。要再试，把 --compile-sec 调大
            return self.done(tag, dict(verdict=NONE, error=f"编译超时：以前试过，用满 {tried} 秒 CPU，这次没再编", sec=0))
        while len(self.running) >= self.jobs:
            self.reap(block=True)
        out, err = tempfile.TemporaryFile(), tempfile.TemporaryFile()
        sys.stdout.flush(), sys.stderr.flush()
        pid = os.fork()
        if not pid:
            self._child(work, out, err)
        self.running[pid] = (tag, out, err)
        self.reap()

    def _child(self, work, out, err):
        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 父进程没了，自己也退
        for s in (signal.SIGALRM, signal.SIGPROF, signal.SIGXCPU):
            signal.signal(s, signal.SIG_DFL)
        signal.setitimer(signal.ITIMER_PROF, 0)
        # 限的是 CPU 时间，不是墙上时间：机器忙的时候结论不会变
        resource.setrlimit(resource.RLIMIT_CPU, (self.cpu_sec, self.cpu_sec + 5))
        no_dump()
        signal.alarm(self.cpu_sec * 20)
        os.dup2(err.fileno(), 2)
        t = _cpu()
        try:
            r = work()
        except ENV_ERRORS as e:
            r = dict(verdict=NONE, error=f"{type(e).__name__}: {e}"[:600])
        except Exception as e:
            r = dict(verdict=COMP, error=tell(e))
        except BaseException as e:
            r = dict(verdict=NONE, error=f"{type(e).__name__}: {e}"[:600])
        then = r.pop("_then", None)
        out.write(json.dumps(dict(r, sec=round(_cpu() - t, 2), **({"why": "说不清：查到一半，进程没了"} if then else {}))).encode())
        out.flush()
        if then:  # 结论已经写好了，再去查共享内存是谁占的。这一步崩了也不影响上面那行
            try: more = then()
            except Exception as e: more = dict(why=scrub(f"说不清。{type(e).__name__}: {e}")[:300])
            out.write(b"\n" + json.dumps(more).encode())
            out.flush()
        os._exit(0)

    def reap(self, block=False):
        for pid in list(self.running):
            got, status = os.waitpid(pid, 0 if block and pid == next(iter(self.running)) else os.WNOHANG)
            if not got:
                continue
            tag, out, err = self.running.pop(pid)
            out.seek(0), err.seek(0)
            text = out.read()
            noise = "\n".join(l for l in err.read().decode(errors="replace").splitlines() if l.strip() and not re.search(r"UserWarning|warn_once|warnings\.warn", l))
            if text:
                r = {}
                for line in text.splitlines():
                    try: r.update(json.loads(line))
                    except ValueError: pass  # 写到一半被杀
                if r["verdict"] == COMP and noise:  # 编译器报错的原文多半在 stderr
                    r["error"] += "\n" + noise[-1500:]
                elif "intrinsic" in noise:  # 没报错，但编译器抱怨用不上矩阵指令
                    r["notes"] = sorted({scrub(l.strip())[:300] for l in noise.splitlines() if "intrinsic" in l})[:5]
            else:
                sig = os.WTERMSIG(status) if os.WIFSIGNALED(status) else 0
                if sig in (signal.SIGXCPU, signal.SIGALRM):
                    r = dict(verdict=NONE, error=f"编译超时：用满 {self.cpu_sec} 秒 CPU", sec=self.cpu_sec)
                    if self.slow_file and tag.get("launch"):
                        os.makedirs(os.path.dirname(self.slow_file), exist_ok=True)
                        with open(self.slow_file, "a") as f: f.write(json.dumps(dict(launch=tag["launch"], gpu=tag["gpu"], kernel=tag["kernel"], cpu_sec=self.cpu_sec)) + "\n")
                elif "LLVM ERROR" in noise or "Assertion" in noise:  # 编译器自己报错后退出
                    r = dict(verdict=COMP, error=noise[-2000:])
                else:
                    r = dict(verdict=NONE, error=f"编译进程异常退出（信号 {sig}）{noise[-600:]}")
            self.done(tag, r)

    def drain(self):
        while self.running:
            self.reap(block=True)


def _cpu():
    return sum(sum(resource.getrusage(w)[:2]) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
