"""影子启动：让 SGLang 以为自己跑在目标显卡上，走它自己的启动代码，把真实的启动参数截下来，只编译、不启动。

必须在 import sglang 之前装好：它在导入时就把「是不是 AMD、是哪一代」定死了。"""
import collections, types

import torch
from torch.overrides import TorchFunctionMode

from .core import COMP, GPUS, NONE, compile_and_read, launch_id, record


class Gap(AttributeError):
    """影子没模拟到的接口。怪影子，不怪算子。"""


# ---------------------------------------------------------------- 假的显卡张量
CARD = torch.device("cuda", 0)


class OnCard(torch.Tensor):
    """数据在内存里，自称在显卡上。SGLang 有近两百个文件先看 is_cuda 再决定走哪条路，骗不过就截不到启动。"""
    device = property(lambda s: CARD)
    is_cuda = property(lambda s: True)
    is_cpu = property(lambda s: False)

    def get_device(self): return 0


def _is_card(d):
    if isinstance(d, torch.device): return d.type == "cuda"
    return isinstance(d, str) and d.split(":")[0] == "cuda" or type(d) is int


def _tree(f, x):
    if isinstance(x, torch.Tensor): return f(x)
    if isinstance(x, tuple) and hasattr(x, "_fields"): return type(x)(*(_tree(f, i) for i in x))
    if isinstance(x, (list, tuple)): return type(x)(_tree(f, i) for i in x)
    return x


def _up(t): return t if isinstance(t, OnCard) else t.as_subclass(OnCard)
def _down(t): return t.as_subclass(torch.Tensor) if isinstance(t, OnCard) else t


class ToMemory(TorchFunctionMode):
    """凡是要放到显卡上的，一律放内存，再贴上「在显卡上」的标签"""
    default = None  # torch.set_default_device 设的
    makers = None   # 会新建张量的函数

    def __torch_function__(self, func, types_, args=(), kwargs=None):
        kw, name = dict(kwargs or {}), getattr(func, "__name__", "")
        kw.pop("pin_memory", None)
        if name in ("cuda", "cpu") and args and isinstance(args[0], torch.Tensor):
            return (_up if name == "cuda" else _down)(args[0])
        if name == "pin_memory": return args[0]
        if name == "is_pinned": return False
        dest = kw.get("device")
        if dest is None and name == "to":  # x.to("cuda")、x.to(别的张量)
            dest = next((a.device if isinstance(a, torch.Tensor) else a for a in args[1:]
                         if isinstance(a, (str, torch.device, torch.Tensor))), None)
        if dest is None and self.default and func in self.makers: dest = self.default
        if dest is None: return self._run(func, name, args, kw)
        card = _is_card(dest)
        fix = lambda a: "cpu" if isinstance(a, (str, torch.device)) and _is_card(a) else _down(a) if name == "to" and isinstance(a, torch.Tensor) else a
        args = args[:1] + tuple(fix(a) for a in args[1:]) if name == "to" else args
        if "device" in kw or name != "to": kw["device"] = "cpu" if card else dest
        return _tree(_up if card else _down, self._run(func, name, args, kw))

    @staticmethod
    def _run(func, name, args, kw):
        # 大块随机数不真的生成，省内存省时间；值不影响启动参数
        if name in ("normal_", "uniform_") and args[0].numel() > BIG: return args[0]
        if name in ("randn", "rand", "randn_like", "rand_like"):
            like = args[0] if name.endswith("like") else None
            size = like.shape if like is not None else kw.get("size") or (args[0] if args and not isinstance(args[0], int) else args)
            if torch.Size(size).numel() > BIG:
                kw.pop("generator", None), kw.pop("size", None)
                func, name, args = (torch.empty_like, "empty_like", args) if like is not None else (torch.empty, "empty", (tuple(size),))
        out = func(*args, **kw)
        # 没初始化的内存一律清零，结果才能重复。大块的由系统现给，本来就是零（见 worker 里的 MALLOC_MMAP_THRESHOLD_）
        if name in ("empty", "empty_like", "new_empty", "empty_strided") and out.numel() * out.element_size() < 1 << 18: out.zero_()
        return out


BIG = 1 << 22


class Dummy:
    """流、事件、图捕获的替身：什么都不做"""
    device, cuda_stream, stream_id = CARD, 0, 0
    def __init__(self, *a, **k): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def query(self): return True
    def elapsed_time(self, *a): return 1.0
    def pool(self): return (0, 0)
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return lambda *a, **k: None


class Generator(torch.Generator):
    def __new__(cls, device="cpu"): return super().__new__(cls, device="cpu")
    device = property(lambda s: CARD)


def fake_torch(gpu):
    backend, arch, _, cores, _, mem, title, _ = GPUS[gpu]
    hip, c = backend == "hip", torch.cuda
    major, minor = (int(arch[3:-2]), int(arch[-2], 16)) if hip else divmod(arch, 10)
    props = types.SimpleNamespace(name=title, major=major, minor=minor, total_memory=mem << 30, multi_processor_count=cores,
                                  is_integrated=0, is_multi_gpu_board=0, **({"gcnArchName": arch} if hip else {}))
    torch.version.hip, torch.version.cuda = ("7.2.4", None) if hip else (None, "13.0")
    const = lambda v: lambda *a, **k: v
    for names, f in {
        "is_available is_initialized is_bf16_supported": const(True), "device_count": const(1), "current_device": const(0),
        "get_device_properties": const(props), "get_device_name": const(title), "get_device_capability": const((major, minor)),
        "get_arch_list": const([arch if hip else gpu]), "mem_get_info": const((mem << 30, mem << 30)), "memory_stats": lambda *a, **k: collections.defaultdict(int),
        "memory_allocated max_memory_allocated memory_reserved max_memory_reserved": const(0),
        "current_stream default_stream": lambda *a, **k: torch.cuda.Stream(), "graph_pool_handle": lambda *a, **k: Dummy(),
        "is_current_stream_capturing": const(False), "get_rng_state": lambda *a, **k: torch.get_rng_state(),
        "_lazy_init synchronize empty_cache ipc_collect set_device set_stream manual_seed manual_seed_all set_rng_state set_sync_debug_mode "
        "reset_peak_memory_stats reset_max_memory_allocated _sleep init": const(None),
        "Stream Event CUDAGraph graph stream device": Dummy,
    }.items():
        for n in names.split():  # 每个名字各给一份：torch._dynamo 导入时会查重，同一个对象不能有两个名字
            setattr(c, n, type(n, (f,), {}) if isinstance(f, type) else types.FunctionType(f.__code__, f.__globals__, n, None, f.__closure__))
    acc = torch.accelerator
    acc.current_accelerator, acc.is_available, acc.device_count = const(torch.device("cuda")), const(True), const(1)
    acc.synchronize, acc.current_device_index = const(None), const(0)
    torch.Generator, torch.compile = Generator, lambda f=None, **k: f if f is not None else (lambda g: g)
    torch.__future__.set_overwrite_module_params_on_conversion(True)  # nn.Module.to() 换新参数，标签才不会丢
    from torch.utils._device import _device_constructors
    ToMemory.makers = _device_constructors()

    def set_default(d): ToMemory.default = d
    torch.set_default_device = set_default
    torch.get_default_device = lambda: CARD if ToMemory.default and _is_card(ToMemory.default) else torch.device(ToMemory.default or "cpu")


def fake_driver(gpu):
    from triton.backends.compiler import GPUTarget
    from triton.backends.driver import DriverBase
    from triton.runtime.driver import driver
    backend, arch, warp, cores, limit, *_ = GPUS[gpu]

    class Utils:
        def get_device_properties(self, d=0):
            return dict(max_shared_mem=limit, multiprocessor_count=cores, warpSize=warp, max_num_regs=0, sm_clock_rate=0, mem_clock_rate=0,
                        mem_bus_width=0, max_threads_per_sm=0, cooperativeLaunch=0, arch=arch)
        def __getattr__(self, n): raise Gap(f"影子驱动没有 utils.{n}")

    class Shadow(DriverBase):
        utils = Utils()
        def __init__(self): pass
        @staticmethod
        def is_active(): return True
        def get_current_target(self): return GPUTarget(backend, arch, warp)
        def get_current_device(self): return 0
        def set_current_device(self, d): pass
        def get_current_stream(self, d=None): return 0
        def get_device_capability(self, d=None): return torch.cuda.get_device_capability()
        def get_active_torch_device(self): return CARD
        def get_device_interface(self): return torch.cuda
        def get_benchmarker(self): return lambda f, *a, **k: (f(), 1.0)[1]  # 不计时，只跑一遍
        def map_python_to_cpp_type(self, ty):
            import importlib
            return importlib.import_module(f"triton.backends.{'amd' if backend == 'hip' else 'nvidia'}.driver").ty_to_cpp(ty)
        def __getattr__(self, n): raise Gap(f"影子驱动没有 {n}")
    driver.set_active(Shadow())


# ---------------------------------------------------------------- 截启动参数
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


class Pending:
    """编译结果的占位。真有人读它才等编译完"""
    def __init__(self, launch, load): self.launch, self._load = launch, load
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return getattr(self._load(), n)


class Recorder:
    def __init__(self, gpu, labels, compiler, seen, emit, stages=()):
        self.gpu, self.labels, self.compiler, self.seen, self.emit = gpu, labels, compiler, seen, emit
        self.stages, self.forced = [s if isinstance(s, dict) else {"num_stages": s} for s in stages], None
        self.source, self.calls, self.new, self.now, self.raised = "", 0, 0, {}, None
        self.hits = {}  # 这个用例碰到的启动。同一次启动只编一次、只记一条，靠这个查还有谁碰到过

    def variants(self, kw):
        """平时就是原样。强制改参数时，一次启动变成几次。只改启动代码里本来就写了的，改了等于没改的只留一次"""
        done = []
        for force in self.stages or (None,):
            self.forced = {k: v for k, v in (force or {}).items() if k in kw or k == "num_stages"} or None
            new = dict(kw, **(self.forced or {}))
            if new not in done: done.append(new); yield new

    def describe(self, fn, args, grid, kw):
        names = [p.name for p in fn.params]
        self.now = dict(opts={k: v for k, v in kw.items() if k not in names}, grid=grid)
        if callable(grid):  # 发射规模可能是函数，用真实参数算一遍
            bound = {p.name: p.default for p in fn.params if p.has_default}
            bound.update(zip(names, args)); bound.update({k: v for k, v in kw.items() if k in names})
            try: self.now["grid"] = grid(bound)
            except Exception: self.now["grid"] = None
        if self.now["grid"] is not None: self.now["grid"] = [int(g) for g in self.now["grid"]]

    def case(self, fn, signature, constexprs, attrs):
        return dict(module=fn.__module__, name=fn.__name__, signature={k: list(v) if isinstance(v, tuple) else v for k, v in signature.items()},
                    constexprs=[[list(k), soft(v)] for k, v in constexprs.items()], attrs=[[list(k), v] for k, v in attrs.items()], opts=self.now["opts"])

    def base(self, fn, case):
        names = [p.name for p in fn.params]
        consts = {".".join([names[k[0]], *map(str, k[1:])]): v for k, v in case["constexprs"]} if case else {}
        return dict(kernel=fn.__name__, gpu=self.gpu, **self.labels, consts=consts, opts=self.now["opts"], source=self.source,
                    grid=self.now["grid"], case=case, **({"forced": self.forced} if self.forced else {}))

    def finish(self, tag, result):
        self.emit(record(**{**tag, **result}))


def pretend(gpu):
    """从这一刻起，这个进程以为自己有这张卡"""
    fake_torch(gpu)
    fake_driver(gpu)
    ToMemory().__enter__()


def install(gpu, recorder, real=False):
    """real=True：在真卡上跑，什么都不冒充，只记录"""
    if real:
        from . import real as R
        return R.install(gpu, recorder)
    pretend(gpu)
    from triton.runtime.jit import JITFunction
    run0, R = JITFunction.run, recorder

    def do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        cache, _, target, *_ = self.device_caches[device]
        src, compile_, opts = self.ASTSource(self, signature, constexprs, attrs), self.compile, dict(options.__dict__)
        case = R.case(self, signature, constexprs, attrs)
        rid = launch_id(self, case)
        if rid not in R.seen:
            R.seen.add(rid); R.new += 1
            R.compiler.submit(dict(R.base(self, case), launch=rid), lambda: compile_and_read(compile_, src, target, opts, gpu))

        def load():
            R.compiler.drain()
            return compile_(src, target=target, options=opts)
        cache[key] = k = Pending(rid, load)
        return k

    def run(self, *args, grid, warmup=False, **kw):
        for kw in R.variants(kw):
            R.calls += 1
            R.describe(self, args, grid, kw)
            try: out = run0(self, *args, grid=grid, warmup=True, **kw)
            except Exception as e:  # 还没编译就被拒：参数类型不对、选项不认识
                R.new += 1; R.raised = e
                R.finish(R.base(self, None), dict(verdict=NONE if isinstance(e, Gap) else COMP, error=f"启动参数没被接受。{type(e).__name__}: {e}"[:2000]))
                raise
            R.hits[out.launch] = None
        return out
    JITFunction._do_compile, JITFunction.run = do_compile, run
