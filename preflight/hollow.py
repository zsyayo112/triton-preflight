"""没装的库给个空壳，只让导入过得去。谁真的调用它、读它的值，当场断掉：这个用例记「没结论」，写明缺什么，不会当成起得来。
要它是因为：SGLang 走 ROCm 时，一导入就要 AMD 的 aiter，没有 AMD 卡的电脑上多半没装。

aiter 装了也缺一块：它的 C++ 部分要在有卡的机器上现编。aiter.ops.triton 是纯 Python 加 Triton 算子，放上源码就能照常查，C++ 那块垫空壳。"""
import enum, importlib.machinery, importlib.util, os, re, sys

LIBS = ("aiter", "tilelang")


class Missing(BaseException):
    """不能继承 Exception，不然会被 SGLang 的 except 接住，改走一条真机上不走的路"""


def lacks(why):
    """用例是不是断在没装这几个库。返回库名，不是就返回 None"""
    m = re.search(rf"No module named '({'|'.join(LIBS)})\b|缺 ({'|'.join(LIBS)})\b", why or "")
    return m and (m[1] or m[2])


class Num(enum.Enum):
    def __int__(self): return self.value
    __index__ = __int__


def numbers(name):
    """aiter 一导入就要取三个 C++ 枚举（QuantType 这些），拿去当函数的默认值，空壳顶不了。照它自带的头文件建一个真的"""
    root = os.path.dirname(os.path.dirname(importlib.util.find_spec("aiter").origin))
    for f in (os.path.join(root, d, "csrc", "include", "aiter_enum.h") for d in ("", "aiter_meta")):
        body = os.path.isfile(f) and re.search(rf"enum class {name}\b[^{{]*{{([^}}]*)}}", open(f, encoding="utf-8").read())
        if not body: continue
        n, out = -1, {}
        for part in filter(None, map(str.strip, body[1].split(","))):
            k, _, v = part.partition("="); n = int(v) if v else n + 1; out[k.strip()] = n
        return Num(name, out)


class Kind(type):
    """拿空壳当父类时，给它一个空的类型"""
    def __getattr__(c, n):
        if n.startswith("__"): raise AttributeError(n)
        return Hollow(f"{c.__name__}.{n}")


class Hollow:
    __doc__ = "Members:"  # aiter 看到这几个字就不去核对 C++ 函数的参数表
    def __init__(self, name): self.__dict__["name_"] = name
    def __getattr__(self, n):
        if n.startswith("__"): raise AttributeError(n)
        return Hollow(f"{self.name_}.{n}")
    def __mro_entries__(self, bases): return (Kind(self.name_, (), {}),)
    def __repr__(self): return f"<空壳 {self.name_}>"

    def used(self, *a, **k):
        if self.name_.startswith("aiter.jit.module_aiter_core.") and (real := numbers(self.name_.split(".")[-1])): return real(*a)
        f, how = sys._getframe(1), "aiter 的 C++ 部分，没有卡跑不了" if self.name_.startswith("aiter.jit.") else f"{self.name_.split('.')[0]}，请装和目标机器一样的那一份"
        raise Missing(f"缺 {how}（{os.path.basename(f.f_code.co_filename)}:{f.f_lineno} 要用 {self.name_}）")


for op in "call bool int float index len iter next getitem setitem contains hash eq ne lt le gt ge add radd sub rsub mul rmul truediv floordiv mod pow neg and or invert enter exit setattr".split(): setattr(Hollow, f"__{op}__", Hollow.used)


class Fill:
    """放在搜索路径的最后：真有的一律用真的"""
    whole = False  # 连整个库都没有时，要不要垫

    @classmethod
    def find_spec(cls, name, path=None, target=None):
        if name.startswith("aiter.jit.module_") or cls.whole and name.split(".")[0] in LIBS: return importlib.machinery.ModuleSpec(name, cls, origin="空壳", is_package=True)

    @staticmethod
    def create_module(spec): return None

    @staticmethod
    def exec_module(m):
        def get(n):
            if n.startswith("__"): raise AttributeError(n)
            return Hollow(f"{m.__name__}.{n}")
        m.__file__, m.__getattr__ = "空壳", get


TOOLS = {"rocminfo": "printf 'Agent 1\\n  Name: {gpu}\\n  Device Type: GPU\\n  Compute Unit: {cu}\\n'", "hipconfig": "echo {rocm}"}


def install(gpu, cores, whole, home, rocm="7.2.4"):
    """whole：没装的库整个垫空壳。装了 aiter 的，另外给它备两个小程序：它靠 rocminfo、hipconfig 认这是什么卡、什么版本"""
    Fill.whole = whole; sys.meta_path.append(Fill)
    spec = importlib.util.find_spec("aiter")
    if spec is None or spec.loader is Fill or not gpu.startswith("gfx"): return
    os.makedirs(os.path.join(home, "bin"), exist_ok=True)
    for name, body in TOOLS.items():
        p, text = os.path.join(home, "bin", name), "#!/bin/sh\n" + body.format(gpu=gpu, cu=cores * (1 if gpu.startswith("gfx9") else 2), rocm=rocm) + "\n"  # RDNA 的一个核心是两个 CU
        if os.path.isfile(p) and open(p).read() == text: continue
        with open(f"{p}.{os.getpid()}", "w") as f: f.write(text)
        os.chmod(f.name, 0o755); os.replace(f.name, p)  # 几个进程同时起，别读到写了一半的
    os.environ.update(PATH=os.path.join(home, "bin") + os.pathsep + os.environ.get("PATH", ""), ROCM_HOME=home)
