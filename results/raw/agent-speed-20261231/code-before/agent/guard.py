"""套上候选的改动，再查有没有作弊。只看代码，不运行。

规矩写在 task.json 里：editable 之外的顶层定义一个字都不许动，入口的参数不许动。
调用用白名单：原文件里出现过的、候选自己定义的、下面列出来的，别的一律不许。黑名单永远列不全。
提速题（task.json 里 open 为真）放开内核：什么都能改，能另写 @triton.jit 内核，内核里面随便写；入口的参数、启动代码里的白名单照旧。"""
import ast, difflib, re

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
# 提速题的启动代码多几样：建张量的、换类型换形状的、判断的。求和一类的没有
MORE = (set("""torch.arange torch.full torch.tensor torch.ones torch.empty_like torch.zeros_like torch.ones_like torch.full_like torch.finfo torch.iinfo
    torch.int8 torch.uint8 torch.int16 torch.long torch.int torch.float torch.half""".split()),
        set("""fill_ zero_ item tolist cpu max min all any sqrt gcd isqrt bit_length is_floating_point long int float half bool squeeze unsqueeze flatten
    arange full tensor ones empty_like zeros_like ones_like full_like new_empty new_zeros new_full new_ones finfo iinfo""".split()),
        {"triton.runtime", "triton.runtime.errors", "__future__:annotations"})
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


def globals_in(node): return {x for g in ast.walk(node) if isinstance(g, ast.Global) for x in g.names} if node else set()


def check(task, before, code):
    """没问题就返回；有问题抛 Bad，一次把能看出来的都说完"""
    try: new = ast.parse(code)
    except SyntaxError as e: raise Bad("格式", f"第 {e.lineno} 行语法不对：{e.msg}：{(e.text or '').strip()}")
    old, bad, editable, where, seen, free = ast.parse(before), [], set(task["editable"]), {}, {}, task.get("open")
    for n in new.body:
        for x in names_of(n): seen.setdefault(x, []).append(n)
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
    if free: ok_dotted |= MORE[0]; ok_methods |= MORE[1]; imports = imports | MORE[2] | {a.name for n in old.body if isinstance(n, ast.Import) for a in n.names}
    kernel = lambda n: free and isinstance(n, ast.FunctionDef) and [dotted(x) for x in n.decorator_list] == ["triton.jit"] and not n.args.defaults  # 内核里碰不到 PyTorch，Triton 自己会拦
    lang = lambda d: d.startswith(("tl.", "triton.language."))
    for top in new.body:
        if any(x in where and x not in editable for x in names_of(top)) or kernel(top): continue  # 不许改的，上面已经逐字比过
        if not isinstance(top, (ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign, ast.Import, ast.ImportFrom)) and not (isinstance(top, ast.Expr) and isinstance(top.value, ast.Constant)):
            bad.append(f"第 {top.lineno} 行：文件最外层只许写定义和导入"); continue
        nodes = list(ast.walk(top))
        # 候选自己起的名字：最外层的、局部变量、参数、内层函数
        mine = set(seen) | {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | {n.arg for n in nodes if isinstance(n, ast.arg)} | {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
        bases = {id(n.value) for n in nodes if isinstance(n, ast.Attribute)}
        for n in nodes:
            at = f"第 {getattr(n, 'lineno', top.lineno)} 行："
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [f"{n.module}:{a.name}" for a in n.names]
                bad += [f"{at}不许导入 {m.replace(':', ' 里的 ')}" for m in mods if m not in imports and m.split(":")[0] not in parts]
                if free: bad += [f"{at}不许给 {a.name} 改名" for a in n.names if a.name in ("torch", "triton") and (a.asname or a.name) != a.name]
            elif isinstance(n, (ast.BinOp, ast.AugAssign)) and isinstance(n.op, ast.MatMult): bad.append(f"{at}用 @ {SWAP[2:]}")
            elif isinstance(n, ast.Global): bad += [f"{at}不许改全局变量 {x}" for x in n.names if x in where and x not in editable | globals_in(where.get(getattr(top, "name", "")))]
            elif isinstance(n, ast.Attribute):
                d = dotted(n)
                if not isinstance(n.ctx, ast.Load): bad.append(f"{at}不许给 {ast.unparse(n)} 赋值")
                elif n.attr.startswith("__") and not (free and n.attr == "__name__") or free and n.attr == "fn": bad.append(f"{at}不许用 {n.attr}")  # 内核.fn 是没编译的原函数，能拿来跑 PyTorch
                elif d == "triton.jit" and not free: bad.append(f"{at}不许另写内核。要改的是启动代码")
                elif n.attr in BANNED and not lang(d): bad.append(f"{at}不许用 {ast.unparse(n)}：{BANNED[n.attr]}")
                elif d and not lang(d) and d not in ok_dotted: bad.append(f"{at}不许用 {d}。只能用原文件里出现过的，和查显卡信息的几个")
            elif isinstance(n, ast.Name) and n.id in BANNED and n.id not in mine: bad.append(f"{at}不许用 {n.id}：{BANNED[n.id]}")
            elif free and isinstance(n, ast.Name) and n.id in ("torch", "triton") and id(n) not in bases: bad.append(f"{at}不许把整个 {n.id} 赋给别的名字或者当参数传")
            elif isinstance(n, ast.Call):
                plain = isinstance(n.func, ast.Name)
                name = n.func.id if plain else n.func.attr if isinstance(n.func, ast.Attribute) else ""  # 空：内核[网格](...) 这种
                if name == "getattr" and not (len(n.args) > 1 and isinstance(n.args[1], ast.Constant) and str(n.args[1].value) not in BANNED and not str(n.args[1].value).startswith("_")):
                    bad.append(f"{at}getattr 的名字要直接写出来")
                if name and name not in (ok_names if plain else ok_methods) and name not in BANNED and not lang(dotted(n.func)) and not (plain and name in mine):
                    bad.append(f"{at}不许调用 {name}。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数")
    if bad: raise Bad("防作弊", "\n".join(dict.fromkeys(bad)))


def diff(a, b, n=2): return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True), "修之前", "候选", n=n))


def changed(a, b): return sum(l[0] in "+-" and l[:3] not in ("+++", "---") for l in diff(a, b, 0).splitlines())
