"""单独查一个算子：源码用改过的那份，启动参数用 run 截下来的。

先走轻路：从源码里只挑出目标算子和它用到的函数、常量，不导入 torch 和 SGLang，一个进程查完所有的卡。
挑不出来（用到了要导入 SGLang 才知道的值），或者单独执行不了，就走重路：每张卡 fork 一个进程，装好影子，再整个文件导入。
轻路编译失败的，也用重路再核对一次，以重路为准：轻路不执行模块里的其他语句，而 SGLang 有几处靠它们给旧版 Triton 补上缺的接口。"""
import ast, builtins, dis, importlib, importlib.util, json, os, re, sys, types

from .core import COMP, ENV_ERRORS, GPUS, NONE, Compiler, Missing, compile_and_read, launch_id, no_dump, option_names, record, warm_up

STD = set(sys.stdlib_module_names) | {"triton"}
JIT = re.compile(r"\b(triton|gluon)\.jit\b")


class Hard(Exception):
    """轻路走不通的原因"""


def is_jit(node):
    return isinstance(node, ast.FunctionDef) and any(JIT.search(ast.unparse(d)) for d in node.decorator_list)


def kernels(tree):
    """文件里有哪些算子：带 @triton.jit、@gluon.jit 的函数，还有「x = triton.jit(...)(函数)」这种写法里的函数"""
    out = {n.name for n in tree.body if is_jit(n)}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and JIT.search(ast.unparse(n.func)): out |= {a.id for a in n.args if isinstance(a, ast.Name)}
    return out


def global_names(node, path):
    """这段代码用到的全局名字。让 Python 自己分辨哪些是局部变量"""
    todo, out = [compile(ast.Module([node], []), path, "exec", dont_inherit=True)], set()
    while todo:
        c = todo.pop()
        todo += [k for k in c.co_consts if isinstance(k, types.CodeType)]
        out |= {i.argval for i in dis.get_instructions(c) if i.opname in ("LOAD_NAME", "LOAD_GLOBAL")}
    return out


class Light:
    def __init__(self, overlay):
        self.files, self.mods = overlay, {}  # overlay: {模块名: 改过的文件}

    def path(self, module):
        if module in self.files: return self.files[module]
        spec = importlib.util.find_spec(module.split(".")[0])  # 只找最外层，不会触发导入
        base = os.path.dirname(list(spec.submodule_search_locations)[0]) if spec and spec.submodule_search_locations else ""
        stem = os.path.join(base, *module.split("."))
        for p in (stem + ".py", os.path.join(stem, "__init__.py")):
            if os.path.isfile(p): return p
        raise Hard(f"找不到 {module} 的源码")

    def open(self, module):
        if module not in self.mods:
            path, defs = self.path(module), {}
            with open(path, "rb") as f: tree = ast.parse(f.read(), path)
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.ClassDef)): defs[n.name] = n
                elif isinstance(n, (ast.Import, ast.ImportFrom)): defs.update({(a.asname or a.name).split(".")[0]: (n, a) for a in n.names})
                else:  # 赋值两次的、写在 if/try 里的，要真的导入才知道是什么
                    plain = isinstance(n, (ast.Assign, ast.AnnAssign))
                    for t in ast.walk(n):
                        names = [t.id] if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store) else [t.name] if isinstance(t, (ast.FunctionDef, ast.ClassDef)) else \
                            [(a.asname or a.name).split(".")[0] for a in t.names] if isinstance(t, (ast.Import, ast.ImportFrom)) else []
                        for x in names: defs[x] = n if plain and x not in defs else None
            self.mods[module] = (path, defs, {"__name__": module, "__file__": path, "__builtins__": builtins})
        return self.mods[module]

    def get(self, module, name):
        path, defs, ns = self.open(module)
        if name in ns: return ns[name]
        if name not in defs: raise Hard(f"{module} 里没有直接写 {name}")
        n = defs[name]
        if n is None: raise Hard(f"{module}.{name} 要导入才知道")
        if isinstance(n, tuple):
            n, a = n
            source = module if os.path.basename(path) == "__init__.py" else module.rpartition(".")[0]
            for _ in range(getattr(n, "level", 0) - 1): source = source.rpartition(".")[0]
            source = a.name if isinstance(n, ast.Import) else ".".join(x for x in (source if n.level else "", n.module) if x)
            if source.split(".")[0] not in STD:
                if isinstance(n, ast.Import): raise Hard(f"用到了 {a.name}")
                ns[name] = self.get(source, a.name)
                return ns[name]
            n = type(n)(**{**{k: getattr(n, k) for k in n._fields}, "names": [a]})
        else:
            for x in sorted(global_names(n, path) - {name}):
                if x in defs: self.get(module, x)
                elif "*" in defs and not hasattr(builtins, x): raise Hard(f"{module}.{x} 是用 * 导入的")
        tree = ast.fix_missing_locations(ast.Module([n], []))
        exec(compile(tree, path, "exec", dont_inherit=True), ns)
        return ns[name]


def heavy(overlay, module, name, gpu):
    """在已经 fork 出来的进程里：装影子，把改过的文件当成原来的模块导入"""
    from . import shadow
    shadow.pretend(gpu)
    try:
        for m, path in overlay.items():
            if "." in m: importlib.import_module(m.rpartition(".")[0])
            spec = importlib.util.spec_from_file_location(m, path)
            sys.modules[m] = mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        return getattr(importlib.import_module(module), name)
    except Exception as e: raise Missing(f"导入 {module} 失败。{type(e).__name__}: {e}")


def decode(v, get):
    """shadow.encode 的反过程"""
    if not isinstance(v, dict): return v
    (kind, x), = ((k, x) for k, x in v.items() if k != "module")
    if kind == "tuple": return tuple(decode(i, get) for i in x)
    if kind == "jit": return get(v["module"], x)
    import triton.language as tl
    if kind == "dtype":  # 类型名和变量名不一定一样：fp8e4nv 在 triton.language 里叫 float8e4nv
        hit = next((d for d in vars(tl).values() if isinstance(d, tl.core.dtype) and d.name == x), None)
        if hit is None: raise Missing(f"这一版 Triton 没有 {x} 这种类型")
        return hit
    if kind == "constexpr": return tl.constexpr(decode(x, get))
    raise Missing(f"有个常量是 {x} 类型，记录里写不下，还原不了")


def bare(f):
    """剥掉 triton.autotune、triton.heuristics 的外壳：档位已经挑好了，记录里就是挑中的值。拿到的是没套 triton.jit 的函数，就补上；用到 Gluon 的补 gluon.jit"""
    while not hasattr(f, "params") and hasattr(f, "fn"): f = f.fn
    if isinstance(f, types.FunctionType):
        used = (getattr(f.__globals__.get(n), "__name__", "") for n in f.__code__.co_names)
        f = importlib.import_module("triton.experimental.gluon" if any(str(n).startswith("triton.experimental.gluon") for n in used) else "triton").jit(f)
    return f


def source_class(fn):
    """Gluon 写的算子要用它自己的源码类：一个 warp 几个线程、数据怎么排，都从那里带进去。当成普通的编，好好的算子会报编译不过"""
    from triton.compiler import ASTSource
    return importlib.import_module("triton.experimental.gluon._runtime").GluonASTSource if type(fn).__name__ == "GluonJITFunction" else ASTSource


def build(fn, case, gpu, get):
    """和 JITFunction.run 里做的一样：拼好参数，交给 Triton 编译"""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import compile as compile_
    old, new = list(case["signature"]), {p.name: i for i, p in enumerate(fn.params)}
    untuple = lambda t: tuple(map(untuple, t)) if isinstance(t, list) else t
    move = lambda pairs: {(new[old[k[0]]], *k[1:]): v for k, v in pairs if old[k[0]] in new}
    sig, consts = {}, {k: decode(v, get) for k, v in move(case["constexprs"]).items()}
    for p in fn.params:
        if p.name in case["signature"]: sig[p.name] = untuple(case["signature"][p.name])
        elif p.is_constexpr and p.has_default: sig[p.name], consts[p.num,] = "constexpr", p.default
        else: raise Missing(f"源码里多了参数 {p.name}，记录里没有它的值。改了参数就要改启动代码，请用 run 重新截")
    same = {p.name: consts[p.num,] for p in fn.params if p.name in option_names() and (p.num,) in consts}  # 和选项同名的参数。2027-01-01 以前的记录没有把它们写进 opts
    opts = {**same, **case["opts"], "debug": bool(case["opts"].get("debug") or fn.debug)}
    backend, arch, warp, *_ = GPUS[gpu]
    for k, v in case.get("knobs", {}).items():  # 这里已经在单独的子进程里，编完就退，不用还原
        if amd := getattr(getattr(sys.modules["triton"], "knobs", None), "amd", None): setattr(amd, k, v)
    return compile_and_read(compile_, source_class(fn)(fn, sig, consts, move(case["attrs"])), GPUTarget(backend, arch, warp), opts, gpu)


def main():
    no_dump()
    cfg = json.loads(sys.stdin.read())
    out, light, again = open(cfg["out"], "a", encoding="utf-8"), Light(cfg["overlay"]), []

    def done(tag, r):
        first = tag.pop("first", None)
        if tag.get("how") == "轻" and r["verdict"] == COMP: return again.append(dict(tag, how=None, launch=None, first=r))
        if first and r["verdict"] == NONE: r = dict(first, error=f"{first['error']}\n（整个文件导入再核对时没有结论：{r['error'][:200]}）")
        out.write(json.dumps(record(**{**tag, **r}), ensure_ascii=False) + "\n"); out.flush()
    pool = Compiler(cfg["jobs"], cfg["cpu_sec"], done)
    warm_up()

    def submit(tag, fn, why=None, broken=None):
        case, by_hand = tag["case"], fn is not None
        if not by_hand:
            import torch  # 先导入再 fork，几张卡共用一份内存

        def work():
            try: f = fn if by_hand else bare(heavy(cfg["overlay"], case["module"], case["name"], tag["gpu"]))
            except Missing as e:
                if broken and str(e).endswith(broken): return dict(verdict=COMP, error=f"源码执行不了。{broken}")  # 两条路断在同一处，是源码自己有错，还没到编译
                raise
            get = light.get if by_hand else lambda m, n: getattr(importlib.import_module(m), n)
            return dict(build(f, case, tag["gpu"], get), launch=launch_id(f, case))
        pool.submit(dict(tag, how="轻" if by_hand else "重", **({"why_heavy": why} if why else {}), launch=launch_id(fn, case) if by_hand else None), work)

    for tag in cfg["todo"]:
        case, fn, why, broken = tag["case"], None, None, None
        if not cfg["heavy"]:
            try: fn = bare(light.get(case["module"], case["name"]))
            except Hard as e: why = str(e)
            except ENV_ERRORS as e:
                done(tag, dict(verdict=NONE, error=f"源码执行不了。{type(e).__name__}: {e}"))
                continue
            except Exception as e: broken = f"{type(e).__name__}: {e}"; why = f"单独执行不了：{broken}"  # 不一定是源码的错：SGLang 导入时会改几处 Triton，重路再试一次
        submit(tag, fn, why, broken)
    pool.drain()
    for tag in again: submit(tag, None, "轻路编译失败，整个文件导入再核对一次")
    pool.drain()
    out.close()
    os._exit(0)


if __name__ == "__main__":
    main()
