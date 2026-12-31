"""加载候选、记下它每次启动内核用的参数。体检和裁判共用。"""
import contextlib, importlib.util, os, sys


class Wrong(Exception):
    """候选算错了。话要写给改代码的人看"""


class CantTell(Exception):
    """裁判自己没法判。不能算候选对，也不能算错"""


def load(path, name="candidate"):
    """每次都当新模块加载：里面的「是不是 AMD、哪一代」在导入时就定死了。同目录和题目目录里的模块一起重来"""
    sys.modules.pop("splitk", None)
    spec = importlib.util.spec_from_file_location(name, path)
    m = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def plain(v):
    if v is None or isinstance(v, (bool, int, float, str)): return v
    if isinstance(v, (tuple, list)): return [plain(i) for i in v]
    return getattr(v, "__name__", None) or str(v)


def describe(fn, args, kw):
    """一次启动 = 内核 + 常量参数 + 启动选项。张量大小、步长这些不算"""
    names = [p.name for p in fn.params]
    bound = {**dict(zip(names, args)), **{k: v for k, v in kw.items() if k in names}}
    return dict(kernel=fn.__name__, consts={p.name: plain(bound[p.name]) for p in fn.params if p.is_constexpr and p.name in bound},
                opts={k: plain(v) for k, v in kw.items() if k not in names})


@contextlib.contextmanager
def wrap(launch):
    """期间每次启动内核都改走 launch(run0, fn, args, grid, kw)，用完还原"""
    from triton.runtime.jit import JITFunction
    run0 = JITFunction.run
    JITFunction.run = lambda self, *args, grid, warmup=False, **kw: launch(run0, self, args, grid, kw)
    try: yield
    finally: JITFunction.run = run0


def brief(e):
    """报错留最后几行，路径只留文件名"""
    import traceback
    at = [f"{os.path.basename(f.filename)}:{f.lineno} {f.line}" for f in traceback.extract_tb(e.__traceback__) if os.path.basename(f.filename) in ("candidate.py", "before.py", "splitk.py", "fix.py")]
    return "\n".join([f"{type(e).__name__}: {str(e).strip()[:1200]}", *at[-3:]])
