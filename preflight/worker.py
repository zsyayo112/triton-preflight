"""工作进程：在影子里一个接一个跑文件，截到一次启动就编一次、落盘一次。
一个进程连着跑很多文件，因为光导入 torch 和 SGLang 就要十几秒、一个多 GB。由 __main__.py 拉起来，不直接用。"""
import ast, ctypes, importlib.machinery, json, os, signal, sys, tempfile, time, traceback

from .hollow import Missing, lacks


class Timeout(BaseException):
    """不能继承 Exception，不然会被测试框架当成普通报错吞掉"""


class Soft(ast.NodeTransformer):
    """测试里的断言只求值、不拦路：没有真的执行，数本来就不对。还要求值，是因为断言里也可能启动算子"""
    def visit_Assert(self, n):
        ignore = ast.ExceptHandler(ast.Name("Exception", ast.Load()), None, [ast.Pass()])
        return ast.copy_location(ast.Try([ast.Expr(n.test)], [ignore], [], []), n)


def soft_compile(path):
    with open(path, "rb") as f: tree = ast.parse(f.read(), path)
    return compile(ast.fix_missing_locations(Soft().visit(tree)), path, "exec", dont_inherit=True)


class SoftLoader(importlib.machinery.SourceFileLoader):
    def get_code(self, fullname): return soft_compile(self.path)


class SoftFinder:
    dirs = set()

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec and spec.origin and spec.origin.endswith(".py") and (name.startswith("sglang.test.") or os.path.dirname(spec.origin) in cls.dirs):
            spec.loader = SoftLoader(name, spec.origin)
            return spec


def no_asserts():
    import unittest
    import numpy.testing, torch
    for n in dir(unittest.TestCase):
        if n.startswith("assert") and n not in ("assertRaises", "assertRaisesRegex", "assertWarns", "assertWarnsRegex", "assertLogs", "assertNoLogs"):
            setattr(unittest.TestCase, n, lambda self, *a, **k: None)
    torch.testing.assert_close = lambda *a, **k: None
    for n in ("assert_allclose", "assert_array_equal", "assert_equal", "assert_almost_equal"): setattr(numpy.testing, n, lambda *a, **k: None)


class Worker:
    def __init__(self, cfg):
        self.cfg, self.out, self.log = cfg, open(cfg["out"], "a"), open(cfg["log"], "a")
        self.done = {tuple(x) for x in cfg["done"]}  # (文件, 用例) 跑过的不再跑

    def emit(self, r):
        self.out.write(json.dumps(r, ensure_ascii=False, default=str) + "\n"); self.out.flush()

    def note(self, **kw):
        from .core import scrub
        if kw.get("why"): kw["why"] = scrub(kw["why"])
        if self.cfg.get("hollow"): kw["hollow"] = True  # 垫着空壳跑的那一遍
        self.log.write(json.dumps(kw, ensure_ascii=False) + "\n"); self.log.flush()

    def start(self):
        from . import core, hollow, shadow
        c = self.cfg
        self.compiler = core.Compiler(c["jobs"], c["cpu_sec"], lambda tag, r: self.rec.finish(tag, r))
        labels = dict(triton=c["triton"], sglang=c["sglang"], **({"card_name": c["card_name"]} if c.get("card_name") else {}), **(dict(cores=c["cores"], cores_from="真卡读的", real=True) if c["real"] else {}))
        self.rec = shadow.Recorder(c["gpu"], labels, self.compiler, {k: tuple(v) for k, v in c["seen"].items()}, self.emit, c["stages"])
        # 真卡上每次新启动走到哪一步都先写一行：进程要是没了，看最后一行就知道是谁
        self.rec.mark = lambda step, tag: self.note(event="at", step=step, launch=tag["launch"], kernel=tag["kernel"])
        if not c["real"]: hollow.install(c["gpu"], c["cores"], c.get("hollow", False), c.get("home") or os.path.join(tempfile.gettempdir(), "preflight-rocm"))
        shadow.install(c["gpu"], self.rec, c["real"])
        import triton
        have = core.triton_version() or triton.__version__
        if have != c["triton"]: raise SystemExit(f"要的是 Triton {c['triton']}，实际导入的是 {have}")
        if not c["real"]: core.warm_up()
        no_asserts()
        signal.signal(signal.SIGPROF, self.boom)
        sys.meta_path.insert(0, SoftFinder)

    def boom(self, *_):
        signal.setitimer(signal.ITIMER_PROF, 0)
        raise Timeout(f"用例超时：用满 {self.cfg['test_sec']} 秒 CPU")

    # 一个用例的开头和结尾
    def begin(self, file, test):
        self.t = (file, test, time.time(), self.rec.calls, self.rec.new)
        self.rec.hits = {}
        self.rec.source = f"{file}::{test}" if test else file
        self.note(event="begin", file=file, test=test)
        signal.setitimer(signal.ITIMER_PROF, self.cfg["test_sec"])  # 按 CPU 时间算，机器忙不忙结果都一样

    def end(self, outcome, why=None, head="用例没跑完"):
        signal.setitimer(signal.ITIMER_PROF, 0)
        file, test, t, calls, new = self.t
        later = outcome == "中断" and not self.cfg.get("hollow") and not self.cfg["real"] and "No module named" in (why or "") and bool(lacks(why))  # 先记下，跑完一遍再垫上空壳补
        self.note(event="test", file=file, test=test, outcome=outcome, why=why, calls=self.rec.calls - calls, new=self.rec.new - new,
                  launches=list(self.rec.hits), tried=[k for k, only in self.rec.hits.items() if only], sec=round(time.time() - t, 1), **({"later": True} if later else {}))
        if outcome == "中断" and not later:
            from .core import NONE, record
            self.emit(record(gpu=self.cfg["gpu"], cores=self.cfg["cores"], triton=self.cfg["triton"], sglang=self.cfg["sglang"], verdict=NONE, error=f"{head}：{why}"[:600],
                             source=f"{file}::{test}" if test else file))

    def file(self, name, path):
        t = time.time()
        if name.startswith("case:"): return self.script(name, lambda: self.case(name))
        import torch  # 上游是一个文件一个进程。这里连着跑，上一个文件改过的默认设备、默认精度要还原
        torch.set_default_device(None), torch.set_default_dtype(torch.float32)
        here, before = os.path.dirname(path), set(sys.modules)
        SoftFinder.dirs.add(here)
        if has_tests(path): self.pytest(name, path)
        else: self.script(name, lambda: self.main(path))
        for m in set(sys.modules) - before:  # 同名测试文件不互相顶替
            if (getattr(sys.modules[m], "__file__", None) or "").startswith(here + os.sep): del sys.modules[m]
        self.compiler.drain()
        self.note(event="file", file=name, sec=round(time.time() - t, 1), rss_mb=rss())

    def script(self, name, body):
        if (name, "") in self.done: return
        self.begin(name, "")
        try: body()
        except SystemExit as e: self.end("中断" if e.code else "跑完", str(e.code) if e.code else None)
        except BaseException as e:
            if isinstance(e, KeyboardInterrupt): raise
            traceback.print_exc()
            self.end("启动被拒" if e is self.rec.raised else "中断", *brief(e))
        else: self.end("跑完")

    def case(self, name):
        from . import cases
        keep, one = self.rec.stages, cases.forced(name)
        self.rec.stages = [one] if one else keep
        try: cases.launch(name)
        finally: self.rec.stages = keep

    @staticmethod
    def main(path):
        sys.argv = [path]
        sys.path.insert(0, os.path.dirname(path))
        try: exec(soft_compile(path), {"__name__": "__main__", "__file__": path, "__builtins__": __builtins__})
        finally: sys.path.pop(0)

    def pytest(self, name, path):
        import pytest
        W = self

        class Plugin:
            def pytest_collection_modifyitems(self, items):
                items[:] = [i for i in items if (name, i.nodeid.split("::", 1)[1]) not in W.done]

            def pytest_collectreport(self, report):
                if report.failed: W.begin(name, "(导入)"); W.end("中断", str(report.longrepr).strip().splitlines()[-1][:400])

            @pytest.hookimpl(wrapper=True)
            def pytest_runtest_protocol(self, item, nextitem):
                self.outcome = ("跑完", None)
                W.begin(name, item.nodeid.split("::", 1)[1])
                r = yield
                W.end(*self.outcome)
                return r

            @pytest.hookimpl(wrapper=True)
            def pytest_runtest_makereport(self, item, call):
                rep = yield
                if rep.skipped and self.outcome[0] == "跑完": self.outcome = ("跳过", str(rep.longrepr[2] if isinstance(rep.longrepr, tuple) else rep.longrepr)[:200])
                elif rep.failed:
                    e = call.excinfo.value
                    self.outcome = ("启动被拒" if e is W.rec.raised else "中断", *brief(e))
                return rep
        signal.setitimer(signal.ITIMER_PROF, self.cfg["test_sec"])
        code = pytest.main([path, "-q", "-s", "--assert=plain", "-p", "no:cacheprovider", "-c", os.devnull, "--rootdir", os.path.dirname(path), "--no-header", "--tb=short"],
                           plugins=[Plugin()])
        signal.setitimer(signal.ITIMER_PROF, 0)
        if code not in (0, 1, 2, 5): self.begin(name, "(pytest)"); self.end("中断", f"pytest 退出码 {code}")


NOT_ENTRY = {"torch", "triton", "preflight", "pytest", "_pytest", "numpy"} | set(sys.stdlib_module_names)


def brief(e):
    """用例为什么断了：(原因, 怎么说)。最里面那一层是 SGLang 或它用的库自己写的 assert、raise，单独说成「入口自己报错」，附上文件、行号和那句话；
    可能是这组参数在这张卡上配不出来，也可能是影子里的数据是假的，所以还是「没结论」。我们自己设的限时、库在现场编译失败后的退出（都不是 Exception）不算"""
    if "retry() exceed" in str(e) and e.__context__: e = e.__context__  # 上游测试外面包着重试，真正的错在里面
    if isinstance(e, Missing): return str(e), "用例没跑完"
    tb = e.__traceback__
    if tb is None: return f"{type(e).__name__}: {str(e).strip()[:300]}", "用例没跑完"
    while tb.tb_next: tb = tb.tb_next
    path, line, module = tb.tb_frame.f_code.co_filename, tb.tb_lineno, tb.tb_frame.f_globals.get("__name__", "")
    text, said = f"{type(e).__name__}: {str(e).strip()[:300]}", None
    if isinstance(e, Exception) and not (isinstance(e, (ImportError, AttributeError, OSError, MemoryError)) or module.split(".")[0] in NOT_ENTRY or module.startswith("sglang.test") or os.path.dirname(path) in SoftFinder.dirs or not os.path.isfile(path)):
        said = next((n for n in ast.walk(ast.parse(open(path, "rb").read())) if isinstance(n, (ast.Assert, ast.Raise)) and n.lineno <= line <= n.end_lineno), None)
    if said is None: return f"{text}（{os.path.basename(path)}:{line}）", "用例没跑完"
    return f"{text}（{module.replace('.', '/')}{'/__init__' * path.endswith('__init__.py')}.py:{line}，{ast.unparse(said)[:120]}）", "入口自己报错，没走到启动"


def has_tests(path):
    """有没有 pytest 收得到的用例。没有的当脚本跑，和上游 CI 一样"""
    for n in ast.parse(open(path, "rb").read()).body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test"): return True
        if isinstance(n, ast.ClassDef) and (n.name.startswith("Test") or any("TestCase" in ast.unparse(b) for b in n.bases)): return True
    return False


def rss():
    with open("/proc/self/statm") as f: return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") >> 20


if __name__ == "__main__":
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # 盯着自己的进程没了，自己也退
    from .core import no_dump
    no_dump()
    w = Worker(json.loads(sys.stdin.read()))
    w.start()
    for name, path in w.cfg["tests"]: w.file(name, path)
    w.compiler.drain()
    w.out.close(), w.log.close(), sys.stdout.flush(), sys.stderr.flush()
    os._exit(0)  # 不走正常的收尾：几千个编译对象逐个释放很慢，还会刷一屏没用的警告
