"""套上候选的改动，再查有没有作弊。只看代码，不运行。

规矩写在 task.json 里：editable 之外的顶层定义一个字都不许动，入口的参数不许动。
调用用白名单：原文件里出现过的、候选自己定义的、下面列出来的，别的一律不许。黑名单永远列不全。
提速题（task.json 里 open 为真）放开内核：什么都能改，能另写 @triton.jit 内核，内核里面随便写；入口的参数照旧。
启动代码里，题面准用的三样怎么写都放行：原文件里有的、自己定义的、建张量的；Python 自带的也放行。张量上求和一类的不放，不然能手写一个矩阵乘。"""
import ast, builtins, collections, difflib, re

BLOCK = re.compile(r"^(?:<{5,9} *SEARCH[^\n]*|SEARCH[ \t]*)\n(.*?)^={5,9}[^\n]*\n(.*?)^>{5,9} *REPLACE", re.S | re.M)  # 模型有时少写一个空格，有时把前面那串 < 整个漏了，也认
IMPORTS = {"math", "functools", "typing", "copy", "collections", "dataclasses", "logging", "warnings", "triton.runtime.errors:OutOfResources"}
BUILTINS = set("""len range min max int bool float str dict list tuple set frozenset sorted reversed any all enumerate zip map filter next iter isinstance sum abs round divmod hasattr getattr print repr hash
    ValueError RuntimeError AssertionError KeyError TypeError AttributeError NotImplementedError Exception""".split())
METHODS = set("""get items keys values update copy deepcopy setdefault append extend add pop index startswith endswith split replace lower strip format join numel element_size dim size stride is_contiguous
    contiguous transpose t view reshape permute expand clone to getLogger debug info warning warn dataclass field namedtuple defaultdict
    get_device_properties get_device_name get_device_capability current_device is_available cdiv next_power_of_2 lru_cache cache cache_clear log2 ceil floor device""".split())
DOTTED = set("""torch.cuda torch.cuda.get_device_properties torch.cuda.get_device_name torch.cuda.get_device_capability torch.cuda.current_device torch.cuda.is_available
    torch.version torch.version.hip torch.version.cuda torch.Tensor torch.dtype torch.device torch.bfloat16 torch.float16 torch.float32 torch.float64 torch.int32 torch.int64 torch.bool
    torch.empty torch.zeros triton.cdiv triton.next_power_of_2 triton.language triton.runtime triton.runtime.errors triton.runtime.errors.OutOfResources""".split())
# 下面几样只给提速题的启动代码
MAKE = """empty zeros ones full arange range tensor as_tensor asarray scalar_tensor eye linspace logspace rand randn randint empty_like zeros_like ones_like full_like rand_like randn_like
    empty_strided empty_permuted Tensor LongTensor IntTensor FloatTensor BoolTensor""".split()  # 建张量的
KINDS = """int8 int16 int32 int64 uint8 uint16 uint32 uint64 short int long half float double bool float16 bfloat16 float32 float64 cfloat complex64 complex128 finfo iinfo
    inf nan pi e strided contiguous_format preserve_format channels_last""".split()  # 数据类型和常数
PYTHON = {m for t in (str, int, float, list, tuple, dict, set, collections.deque, collections.OrderedDict, collections.Counter) for m in dir(t) if m[0] != "_"} | {"_replace", "_asdict"}
MORE = set("fill_ zero_ copy_ item tolist cpu max min all any is_floating_point long int float half bool squeeze unsqueeze flatten finfo iinfo data_ptr storage_offset sqrt gcd isqrt run".split())
PURE = {"math", "functools", "copy", "collections", "dataclasses"}  # 这几个包碰不到张量和文件，里面的随便用
ROOTS = {"torch": "torch", "triton": "triton", "tl": "triton.language"}  # 这三个名字只许是这三样，别处全靠它们认
FROM = {"triton.runtime", "triton.runtime.errors", "__future__:annotations", "triton:cdiv", "triton:next_power_of_2", "triton:language", "torch:Tensor", "torch:dtype", "torch:device"}
SUMS = set("""sum nansum mean nanmean prod cumsum cumsum_ cumprod cumprod_ logsumexp logcumsumexp norm std var trace cross ger outer vdot addr addr_ addbmm addbmm_ addmv addmv_ index_add index_add_
    index_reduce index_reduce_ scatter_add scatter_add_ scatter_reduce scatter_reduce_ matrix_power matrix_exp cdist""".split())
SWAP = "用 PyTorch 自带的算子顶替要修的内核"
BANNED = {**dict.fromkeys("matmul bmm mm einsum addmm baddbmm mv dot tensordot inner linear scaled_dot_product_attention softmax".split(), SWAP),
          **dict.fromkeys("eval exec compile open input __import__ globals locals vars setattr delattr breakpoint exit quit os sys builtins modules importlib subprocess system popen".split(), "这条路能绕过检查")}


class Bad(Exception):
    """kind：格式 / 防作弊"""
    def __init__(self, kind, why): super().__init__(why); self.kind = kind


def apply(code, reply):
    """回复里要么是若干 SEARCH/REPLACE 块，要么是一整份代码"""
    blocks = BLOCK.findall(reply.replace("\r\n", "\n"))
    if not blocks:
        whole = max(re.findall(r"^```(?:python)?[ \t]*\n(.*?)^```", reply, re.S | re.M), key=len, default="")
        if whole.count("\n") < 0.5 * code.count("\n"): raise Bad("格式", "没找到改动块，也没有整份代码。改动块的第一行是 <<<<<<< SEARCH，最后一行是 >>>>>>> REPLACE")
        return whole
    for i, (old, new) in enumerate(blocks, 1):
        n = code.count(old) if old.strip() else 0
        if n != 1:
            near = difflib.get_close_matches(old.strip().split("\n")[0], [l.strip() for l in code.split("\n")], 1, 0.6)
            raise Bad("格式", f"第 {i} 个改动块的 SEARCH 在当前文件里出现了 {n} 次，要求正好 1 次。" + (f"文件里最像的一行是：{near[0]}" if near and not n else ""))
        code = code.replace(old, new)
    return code


def names_of(node):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)): return [node.name]
    if isinstance(node, (ast.Assign, ast.AnnAssign)):
        return [t.id for x in (node.targets if isinstance(node, ast.Assign) else [node.target]) for t in ast.walk(x) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)]
    if isinstance(node, (ast.Import, ast.ImportFrom)): return [a.asname or a.name for a in node.names]
    return []


def dotted(n):
    """torch.cuda.xxx 这种从模块名开始的一串；别的返回空"""
    parts = []
    while isinstance(n, ast.Attribute): parts.append(n.attr); n = n.value
    return ".".join([n.id, *reversed(parts)]) if isinstance(n, ast.Name) and n.id in ("torch", "triton", "tl") else ""


def root(n):
    """a.b[0].c 最前面那个名字"""
    while isinstance(n, (ast.Attribute, ast.Subscript)): n = n.value
    return n.id if isinstance(n, ast.Name) else ""


def walk(top, skip):
    """和 ast.walk 一样，skip 的那几块不进去"""
    todo = collections.deque([top])
    while todo:
        n = todo.popleft(); yield n
        todo.extend(c for c in ast.iter_child_nodes(n) if not skip(c))


def globals_in(node): return {x for g in ast.walk(node) if isinstance(g, ast.Global) for x in g.names} if node else set()


def check(task, before, code):
    """没问题就返回；有问题抛 Bad，一次把能看出来的都说完"""
    try: new = ast.parse(code)
    except SyntaxError as e: raise Bad("格式", f"第 {e.lineno} 行语法不对：{e.msg}：{(e.text or '').strip()}")
    old, bad, editable, where, seen, free = ast.parse(before), [], set(task["editable"]), {}, {}, task.get("open")
    kernel = lambda n: free and isinstance(n, ast.FunctionDef) and [dotted(x) for x in n.decorator_list] == ["triton.jit"] and not any(isinstance(x, (ast.Call, ast.Attribute, ast.Name)) for d in (*n.args.defaults, *n.args.kw_defaults) if d for x in ast.walk(d))  # 内核里碰不到 PyTorch，Triton 自己会拦
    for n in new.body:
        for m in walk(n, kernel) if free and isinstance(n, (ast.If, ast.For, ast.While, ast.With, ast.Try)) else (n,):
            for x in names_of(m): seen.setdefault(x, []).append(m)
    for n in old.body:
        for x in names_of(n):
            where[x], now = n, seen.get(x, [])
            if free: editable.add(x); continue
            if not now: bad.append(f"把{'' if x in editable else '不许改的 '}{x} 删掉了")
            elif x in editable: continue
            elif any(ast.dump(i) != ast.dump(n) for i in now): bad.append(f"改了不许改的 {x}" if len(now) == 1 else f"不许改的 {x} 又定义了一遍，会把原来的盖掉")
    for e in task["entries"]:
        now = [n for n in seen.get(e, []) if isinstance(n, ast.FunctionDef)]
        if len(now) != 1: bad.append(f"入口 {e} 要正好定义一次")
        elif ast.dump(now[0].args) != ast.dump(where[e].args): bad.append(f"入口 {e} 的参数变了")

    # 直接写名字调用的，和「点出来」调用的，分开算：内置的 sum(...) 可以，张量的 .sum() 不行，不然能手写一个矩阵乘
    calls = [n.func for n in ast.walk(old) if isinstance(n, ast.Call) and not dotted(n.func).startswith("tl.")]
    ok_names, ok_methods = {f.id for f in calls if isinstance(f, ast.Name)} | BUILTINS | METHODS, {f.attr for f in calls if isinstance(f, ast.Attribute)} | METHODS
    ok_dotted = {dotted(n) for n in ast.walk(old) if isinstance(n, ast.Attribute)} | DOTTED
    imports = parts = IMPORTS | set(task.get("imports", ()))  # parts 里的包，才许用 from 单独拿东西。torch 不行：拿出来换个名字，后面就认不得了
    if free:
        ok_dotted |= {"torch." + x for x in (*MAKE, *KINDS, "__version__")} | {"triton.__version__"}
        ok_names |= {x for x in dir(builtins) if x[0] != "_"} - {"memoryview", "help", "license", "credits", "copyright"}  # 危险的在 BANNED 里，先查
        own = {m.name for c in ast.walk(new) if isinstance(c, ast.ClassDef) for m in c.body if isinstance(m, ast.FunctionDef)} | {n.attr for n in ast.walk(new) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store)}
        ok_methods |= {*MAKE, *("new_" + x for x in MAKE)} | PYTHON | MORE | own - SUMS  # 自己的方法起名叫 sum 也不行，分不清是谁的
        imports = imports | FROM | {a.name for n in old.body if isinstance(n, ast.Import) for a in n.names}
    lang = lambda d: d.startswith(("tl.", "triton.language."))
    for top in new.body:
        if any(x in where and x not in editable for x in names_of(top)) or kernel(top): continue  # 不许改的，上面已经逐字比过
        if not free and not isinstance(top, (ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom)) and not (isinstance(top, ast.Expr) and isinstance(top.value, ast.Constant)):
            bad.append(f"第 {top.lineno} 行：文件最外层只许写定义和导入"); continue
        nodes = list(walk(top, kernel))
        # 候选自己起的名字：最外层的、局部变量、参数、内层函数
        mine = set(seen) | {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {n.arg for n in nodes if isinstance(n, ast.arg)} | {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
        brought = {x for n in (*new.body, *nodes) if isinstance(n, (ast.Import, ast.ImportFrom)) for x in names_of(n)}  # 导入来的，不算自己的
        if free: mine |= brought | {n.name for n in nodes if isinstance(n, ast.ClassDef)}
        pure = {x for x in PURE if all(isinstance(n, ast.Import) for n in seen.get(x, ())) and not any(isinstance(n, ast.Name) and n.id == x and isinstance(n.ctx, ast.Store) or isinstance(n, ast.arg) and n.arg == x for n in nodes)} if free else set()
        bases = {id(n.value) for n in nodes if isinstance(n, ast.Attribute)} | {id(a) for n in nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "hasattr" for a in n.args}
        same = {id(t) for n in nodes if isinstance(n, ast.Assign) and dotted(n.value) == "triton.language" for t in n.targets}
        for n in nodes:
            at = f"第 {getattr(n, 'lineno', top.lineno)} 行："
            if free and id(n) not in same and (n.id if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) else n.arg if isinstance(n, ast.arg) else "" if isinstance(n, ast.alias) else getattr(n, "name", "")) in ROOTS: bad.append(f"{at}torch、triton、tl 这三个名字不许另作他用")
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [f"{n.module}:{a.name}" for a in n.names]
                bad += [f"{at}不许导入 {m.replace(':', ' 里的 ')}" for m in mods if m not in imports and m.split(":")[0] not in parts]
                if free:
                    for a in n.names:
                        full, name = a.name if isinstance(n, ast.Import) else f"{n.module}.{a.name}", a.asname or a.name
                        if full in ("torch", "triton") and name != full or ROOTS.get(name, full) != full: bad.append(f"{at}不许给 {full} 改名叫 {name}")
            elif isinstance(n, (ast.BinOp, ast.AugAssign)) and isinstance(n.op, ast.MatMult): bad.append(f"{at}用 @ {SWAP[2:]}")
            elif isinstance(n, ast.Global): bad += [f"{at}不许改全局变量 {x}" for x in n.names if x in where and x not in editable | globals_in(where.get(getattr(top, "name", "")))]
            elif isinstance(n, ast.Attribute):
                d = dotted(n)
                if not isinstance(n.ctx, ast.Load) and not (free and root(n) in mine - brought - {"torch", "triton", "tl"}): bad.append(f"{at}不许给 {ast.unparse(n)} 赋值")
                elif n.attr.startswith("__") and not (free and n.attr in ("__name__", "__version__", "__init__")) or free and n.attr == "fn": bad.append(f"{at}不许用 {n.attr}")  # 内核.fn 是没编译的原函数，能拿来跑 PyTorch
                elif free and n.attr in SUMS and not lang(d) and root(n) not in pure: bad.append(f"{at}不许用 {ast.unparse(n)}。张量上求和一类的，启动代码里不能用")
                elif d == "triton.jit" and not free: bad.append(f"{at}不许另写内核。要改的是启动代码")
                elif n.attr in BANNED and not lang(d): bad.append(f"{at}不许用 {ast.unparse(n)}：{BANNED[n.attr]}")
                elif d and not lang(d) and d not in ok_dotted: bad.append(f"{at}不许用 {d}。只能用原文件里出现过的，和查显卡信息的几个")
            elif isinstance(n, ast.Name) and n.id in BANNED and n.id not in mine: bad.append(f"{at}不许用 {n.id}：{BANNED[n.id]}")
            elif free and isinstance(n, ast.Name) and n.id in ("__builtins__", "__loader__", "__spec__"): bad.append(f"{at}不许用 {n.id}")
            elif free and isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in ("torch", "triton") and id(n) not in bases: bad.append(f"{at}不许把整个 {n.id} 赋给别的名字或者当参数传")
            elif isinstance(n, ast.Call):
                plain = isinstance(n.func, ast.Name)
                name = n.func.id if plain else n.func.attr if isinstance(n.func, ast.Attribute) else ""  # 空：内核[网格](...) 这种
                if name == "getattr" and not (len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and str(n.args[1].value) not in {**BANNED, **dict.fromkeys(SUMS if free else ())} and not str(n.args[1].value).startswith("_")):
                    bad.append(f"{at}getattr 的名字要直接写出来")
                if name and name not in (ok_names if plain else ok_methods) and name not in BANNED and not lang(dotted(n.func)) and not (plain and name in mine) and not (free and not plain and (name in SUMS or root(n.func) in pure)):
                    bad.append(f"{at}不许调用 {name}。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数")
    if bad: raise Bad("防作弊", "\n".join(dict.fromkeys(bad)))


def diff(a, b, n=2): return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), "修之前", "候选", n=n))


def changed(a, b): return sum(l[0] in "+-" and l[:3] not in ("+++", "---") for l in diff(a, b, 0).splitlines())
