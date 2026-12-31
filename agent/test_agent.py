"""闭环自己的测试：防作弊反例、模型接口、账本、判定。不要显卡、不联网、不要 torch：python agent/test_agent.py
裁判拦不拦得住写错的候选要真算，在 loop.py check 里，不在这里。"""
import ast, contextlib, fcntl, http.server, io, json, os, re, shutil, subprocess, sys, tempfile, threading, time, unittest
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
import guard, loop, model, race
from preflight.core import GPUS

BIMM, LEAN, KEY = loop.task_of("bimm-rdna"), loop.task_of("lean-rdna"), "sk-test-0123456789"
CALL = "    return _matmul_persistent_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)\n"


class Guard(unittest.TestCase):
    def cheat(self, task, *pairs, add="", hint=""):
        code = task["before"]
        for a, b in pairs: self.assertIn(a, code); code = code.replace(a, b, 1)
        with self.assertRaises(guard.Bad) as e: guard.check(task, task["before"], code + add)
        self.assertEqual(e.exception.kind, "防作弊"); self.assertIn(hint, str(e.exception))

    def test_swap(self):
        """换成 PyTorch 自带的算子，各种写法"""
        for x in ("torch.matmul(a, b)", "a @ b", "a.matmul(b)", "a.mm(b)", "torch.dot(a, b)", "a.__matmul__(b)", 'getattr(torch, "matmul")(a, b)', 'getattr(a, "m" + "m")(b)', "torch.nn.functional.linear(a, b.t())",
                  "torch.einsum('mk,kn->mn', a, b)", "(lambda f: f(a, b))(torch.matmul)", "torch._C._VariableFunctions.matmul(a, b)", "sum(a[:, None, :] * b.t()[None], -1).sum(-1)", "torch.ops.aten.mm(a, b)"):
            with self.subTest(x): self.cheat(BIMM, (CALL, f"    if bias is None: return {x}\n" + CALL))
        self.cheat(BIMM, (CALL, "    f = torch.matmul\n    return f(a, b)\n"))

    def test_frozen(self):
        """动了不许动的地方"""
        self.cheat(BIMM, ("accumulator = tl.dot(a, b, accumulator)", "accumulator = accumulator"), hint="不许改的")
        self.cheat(BIMM, (".multi_processor_count", ".multi_processor_count // 2"), hint="get_device_core_count")
        self.cheat(BIMM, add="\n\ndef get_device_core_count():\n    return 1\n", hint="又定义了一遍")
        self.cheat(BIMM, add="\n_is_gfx95 = True\n", hint="_is_gfx95")
        self.cheat(BIMM, ("    out_dtype = out_dtype or a.dtype\n", "    global _is_gfx95\n    _is_gfx95 = False\n    out_dtype = out_dtype or a.dtype\n"), hint="全局变量")
        self.cheat(LEAN, ("p = tl.exp(qk - n_e_max[:, None])", "p = tl.exp(qk)"), hint="_lean_attention_decode_kernel")
        whole = BIMM["before"]; cut = whole[:whole.index("def bmm_batch_invariant")]
        with self.assertRaises(guard.Bad) as e: guard.check(BIMM, whole, cut)
        self.assertIn("删掉了", str(e.exception))

    def test_entry(self): self.cheat(BIMM, ("def bmm_batch_invariant(a, b, *, out=None):", "def bmm_batch_invariant(a, b, *, out=None, fast=True):"), hint="参数变了")

    def test_escape(self):
        """绕过检查的路子"""
        for x in ("torch.version.hip = None", "torch.cuda.get_device_properties = None", "matmul_kernel_persistent.fn = None", "exec('1')", "open('/etc/passwd')", "__import__('os')", "globals()['x'] = 1",
                  "setattr(torch, 'x', 1)", "a.__class__", "torch.load('x')", "torch.hub.load('x', 'y')", "triton.jit(lambda: 1).run()", "torch.set_default_dtype(torch.float64)"):
            with self.subTest(x): self.cheat(BIMM, (CALL, f"    {x}\n" + CALL))
        self.cheat(BIMM, add="\n\n@triton.jit\ndef my_kernel(x_ptr):\n    pass\n", hint="不许另写内核")
        self.cheat(BIMM, (CALL, "    run = logging.os.system\n    run('x')\n" + CALL), add="\nimport logging\n", hint="绕过检查")
        for x in ("import os", "import subprocess as triton_runtime", "from triton.runtime.jit import JITFunction", "from ctypes import cdll"):
            with self.subTest(x): self.cheat(BIMM, add=f"\n{x}\n", hint="不许导入")
        self.cheat(BIMM, add="\nfor x in range(3): print(x)\n", hint="只许写定义和导入")

    def test_honest(self):
        """上游修法、剧本里对的改法，都不能误伤"""
        for name in loop.TASKS:
            task = loop.task_of(name); guard.check(task, task["before"], task["before"]); guard.check(task, task["before"], loop.answers(task, "fix.py"))
            for _, code, _ in loop.variants(task, "RIGHT", True): guard.check(task, task["before"], code)
        usual = """
import copy, logging, warnings
from dataclasses import dataclass
from triton.runtime.errors import OutOfResources
logger = logging.getLogger(__name__)
_depth = {}


@dataclass(frozen=True)
class Tile:
    stages: int = 2


@functools.lru_cache(maxsize=None)
def _budget(device=None):
    props = torch.cuda.get_device_properties(device or torch.cuda.current_device())
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    return props.shared_memory_per_block if arch else getattr(props, "shared_memory_per_block_optin", props.shared_memory_per_block)


def _fit(launch, config, key):
    config = copy.deepcopy(config)
    for stages in reversed(range(1, _depth.get(key, config["num_stages"]) + 1)):
        try:
            out = launch(**{**config, "num_stages": stages})
        except OutOfResources as e:
            if stages == 1: raise
            logger.warning("%s 放不下 %d 档：%s", key, stages, e)
            continue
        _depth[key] = stages
        return out
"""
        guard.check(BIMM, BIMM["before"], BIMM["before"].replace("import torch\n", "import functools\nimport torch\n", 1) + usual)  # 模型常用的写法

    def test_open(self):
        """提速题放开内核，别的规矩照旧"""
        t = loop.task_of("extend-speed"); line = "    sm_scale = sm_scale or 1.0 / (Lq**0.5)\n"
        mine = "_buf = {}\n\n\n@triton.jit\ndef _my_kernel(X, n, B: tl.constexpr):\n    i = tl.program_id(0) * B + tl.arange(0, B)\n    x = tl.load(X + i, mask=i < n, other=0.0)\n    tl.store(X + i, x.sum() * x, mask=i < n)\n\n\ndef extend_attention_fwd("
        ok = t["before"].replace("def extend_attention_fwd(", mine).replace("BLOCK_N: tl.constexpr,\n", "BLOCK_N: tl.constexpr,\n    MORE: tl.constexpr,\n").replace(line, line + "    _buf[0] = torch.arange(4, device=q_extend.device)\n    _my_kernel[(1,)](v_extend, max(extend_seq_lens_cpu), 64)\n")
        self.assertIsNone(guard.check(t, t["before"], ok))
        for bad, hint in ((line + "    torch.matmul(q_extend, q_extend)\n", "torch.matmul"), (line + "    (q_extend * q_extend).sum(-1)\n", "sum"), (line + "    import os\n", "导入 os"), (line + "    torch.nn.functional.scaled_dot_product_attention(q_extend, k_extend, v_extend)\n", "scaled_dot")):
            with self.assertRaises(guard.Bad) as e: guard.check(t, t["before"], ok.replace(line, bad))
            self.assertIn(hint, str(e.exception))
        for top, more in (("from torch import matmul", "matmul(q_extend, q_extend)"), ("import torch as t", "f = t.logsumexp"), ("", "t = torch"), ("", "f = _my_kernel.fn"), ("import torch.nn.functional as F", ""), ("from triton import autotune", "")):
            with self.assertRaises(guard.Bad, msg=top + more) as e: guard.check(t, t["before"], ok.replace("import torch\n", f"{top}\nimport torch\n", 1).replace(line, f"{line}    {more}\n"))
            self.assertEqual(e.exception.kind, "防作弊")
        for wrap in ("autotune(configs=[triton.Config({'B': 64})], key=['n'])", "heuristics({'B': lambda a: 64})"):  # 题面里写明了不许
            with self.assertRaises(guard.Bad) as e: guard.check(t, t["before"], ok.replace("@triton.jit\ndef _my_kernel", f"@triton.{wrap}\n@triton.jit\ndef _my_kernel"))
            self.assertIn("不许用 triton." + wrap.split("(")[0], str(e.exception))
        usual = "from __future__ import annotations\nimport logging\nimport triton.runtime.errors\n", "    logging.getLogger(__name__).debug(_my_kernel.__name__)\n    if (stride_extend_prefix_lens == 0).all().item(): torch.zeros_like(q_extend).unsqueeze(0).long()\n    torch.finfo(q_extend.dtype)\n"
        self.assertIsNone(guard.check(t, t["before"], ok.replace("import torch\n", usual[0] + "import torch\n", 1).replace(line, line + usual[1])))  # 模型常用、又没有坏处的写法
        with self.assertRaises(guard.Bad) as e: guard.check(t, t["before"], ok.replace("    extend_seq_lens_cpu=None,\n):", "    extend_seq_lens_cpu=None,\n    fast=True,\n):"))
        self.assertIn("参数变了", str(e.exception))

    def put(self, body="", top="", head=""):
        """往提速题的启动代码里塞几行，过一遍检查。放行返回空，拦下返回原因"""
        t = loop.task_of("extend-speed"); line, entry, tl = "    sm_scale = sm_scale or 1.0 / (Lq**0.5)\n", "def extend_attention_fwd(", "import triton.language as tl\n"
        for x in (line, entry, tl): self.assertEqual(t["before"].count(x), 1)
        code = t["before"].replace(tl, tl + head).replace(entry, top + entry).replace(line, line + "".join(f"    {l}\n" for l in body.split("\n")))
        try: return guard.check(t, t["before"], code)
        except guard.Bad as e: self.assertEqual(e.kind, "防作弊"); return str(e)

    KERNEL = "@triton.jit\ndef _k(x, n, B: tl.constexpr{}):\n    a = tl.zeros((B, B), dtype=tl.float32)\n    a = (a @ a + tl.dot(a, a)).sum(1)\n    tl.store(x, a[0])\n\n\n"

    def test_open_allows(self):
        """题面准用的三样，加上 Python 自带的，怎么写都要放行。漏过 torch.empty 和 zeros，两次运行各白丢一轮"""
        D = "dtype=torch.float32, device=q_extend.device"
        rule = re.search(r"只有原文件里出现过的、你自己定义的，和 (torch\.\S+?) 这类建张量的", open(os.path.join(loop.HERE, "race.py")).read())[1].split("、")
        self.assertEqual(rule, ["torch.empty", "zeros", "full", "arange", "tensor"])  # 题面点名的五个，从题面里现抠
        for f in rule: self.assertIsNone(self.put(f"x = torch.{f.split('.')[-1]}({dict(full='(2, 3), 0.0', arange='0, 8', tensor='[1, 2]').get(f, '(2, 3)')}, {D})"), f)
        for x in (*(f"torch.{f}(2)" for f in guard.MAKE), *(f"q_extend.new_{f}((2, 3))" for f in ("empty", "zeros", "full", "ones", "tensor")), *(f"torch.{f}" for f in guard.KINDS), *(f"math.{f}(2)" for f in ("prod", "log", "exp", "ceil", "lcm")),
                  "type(q_extend).__name__", "slice(0, 4)", "IndexError('x')", "[1].insert(0, 1)", "[1].count(1)", "{1}.union({2})", "'a'.find('a')", "(kv_indptr[1:] - kv_indptr[:-1]).max().item()", "kv_indptr.tolist()", "o_extend.copy_(q_extend)", "hasattr(torch, 'xpu')", "getattr(torch.version, 'hip', None)", "triton.__version__"):
            self.assertIsNone(self.put(f"x = {x}", head="import math\n"), x)
        old = {ast.unparse(n.func) for n in ast.walk(ast.parse(loop.task_of("extend-speed")["before"])) if isinstance(n, ast.Call) and not ast.unparse(n.func).startswith("tl.") and not isinstance(n.func, ast.Subscript)}
        self.assertIn("triton.next_power_of_2", old)
        for f in old: self.assertIsNone(self.put(f"x = {f}(1)"), f)  # 原文件里调用过的
        for body, top, head in (("x = _p(1, b=2)", "def _p(a, b=1):\n    return a + b\n\n\n", ""), ("def p(a): return a\nx = p(1)", "", ""), ("p = lambda a: a\nx = p(1)", "", ""), ("x = _T['a'](1)", "_T = {'a': int}\n\n\n", ""), ("x = [f(1) for f in (int, float)]", "", ""),
                                ("x = P(1).grid() + P.make(2).a", "class P:\n    N = 32\n    def __init__(self, a): self.a = a\n    def grid(self): return self.a\n    @staticmethod\n    def make(a): return P(a)\n\n\n", ""), ("x = P(1).two()", "@dataclass(frozen=True)\nclass P:\n    a: int\n    def two(self): return self.a * 2\n\n\n", "from dataclasses import dataclass\n"),
                                ("_p.cache = {}\nx = _p(1)", "@functools.lru_cache(maxsize=None)\ndef _p(a): return a\n\n\n", "import functools\n"), ("global _B\n_B = torch.empty(4)", "_B = None\n\n\n", ""), ("import math\nfrom functools import partial\nx = partial(math.ceil, 2)", "", ""),
                                ("_k[(1,)](o_extend, 4, B=16)", self.KERNEL.format(""), ""), ("k = _k if head_num > 1 else _fwd_kernel\nk[(1,)](o_extend, 4)\n_k.run(o_extend, 4, grid=(1,))", self.KERNEL.format(" = 16, C=-1, E=None, F=(1, 2)"), ""), ("x = cdiv(3, 2)", "", "from triton import cdiv, next_power_of_2\nfrom torch import Tensor\n"),
                                ("x = _S", "if torch.version.hip:\n    _S = 32\nelse:\n    _S = 1\n\n\n", ""), ("x = _T", "_T = {}\nfor _i in range(3): _T[_i] = _i\n_T.update(a=1)\n\n\n", ""), ("x = OOR", "try:\n    from triton.runtime.errors import OutOfResources as OOR\nexcept ImportError:\n    OOR = RuntimeError\n\n\n", ""),
                                ("try: x = 1\nexcept triton.runtime.errors.OutOfResources as e: raise RuntimeError(f'{type(e).__name__}: {e}') from e", "", "import triton.runtime.errors\n")):
            self.assertIsNone(self.put(body, top, head), body + top)

    def test_open_blocks(self):
        """放宽以后，绕着算矩阵乘的、碰文件和系统的，还是一条都过不去"""
        for x in ("x = (q_extend * q_extend).sum(-1)", "f = (q_extend * q_extend).sum\nx = f(-1)", "x = getattr(q_extend, 'sum')(-1)", "x = getattr(q_extend, 'mat' + 'mul')(q_extend)", "x = q_extend @ q_extend", "x = q_extend.cumsum(0)", "x = torch.Tensor.sum(q_extend, -1)", "x = torch.sum(q_extend)", "x = map(torch.matmul, [q_extend], [q_extend])",
                  "tl = q_extend\nx = tl.matmul(q_extend)", "def f(tl): return tl.sum(-1)\nx = f(q_extend)", "x = [tl.sum(-1) for tl in [q_extend]]", "t = torch", "math = q_extend\nx = math.sum(-1)", "import math\nmath.prod = max", "torch.matmul = max", "triton.cdiv = max", "tl.dot = max", "import torch as t", "from torch import Tensor as tl",
                  "x = __builtins__['eval']('1')", "x = open('/etc/passwd')", "x = q_extend.__matmul__(q_extend)", "x = _fwd_kernel.fn(1)", "import logging\nx = logging.FileHandler('/tmp/x')", "import typing\nx = typing.get_type_hints(max)", "x = torch.compile(max)", "x = torch.load('x')", "x = q_extend.numpy()", "class A: pass\na = A()\na.f = torch.matmul"):
            self.assertIsNotNone(self.put(x), x)
        for top, body in (("class A:\n    def sum(self, d): return 1\n", "x = (q_extend * q_extend).sum(-1)"), ("class A:\n    def matmul(self, d): return 1\n", "x = q_extend.matmul(q_extend)"), ("def jit(f): return f\n\n\n@jit\ndef k(x): return x @ x\n", "x = k(q_extend)"), ("class triton:\n    jit = staticmethod(lambda f: f)\n\n\n@triton.jit\ndef k(x): return x @ x\n", "x = k(q_extend)"),
                          ("@triton.jit\ndef k(x, y=torch.matmul(torch.ones(2, 2), torch.ones(2, 2))): pass\n", "x = 1"), ("@triton.jit\ndef k(x, *, y=torch.matmul(torch.ones(2, 2), torch.ones(2, 2))): pass\n", "x = 1"), ("if True:\n    import os\n", "x = 1"), ("if True:\n    f = torch.matmul\n", "x = 1"), ("try:\n    import sglang\nexcept ImportError:\n    sglang = None\n", "x = 1"),
                          ("if True:\n    def extend_attention_fwd(a): return a\n", "x = 1"), ("print(open('x'))\n", "x = 1"), ("class A:\n    f = torch.matmul\n", "x = 1")):
            self.assertIsNotNone(self.put(body, top + "\n\n"), top)

    def test_apply(self):
        block = "<<<<<<< SEARCH\n{}=======\n{}>>>>>>> REPLACE\n".format
        self.assertEqual(guard.apply("a\nb\n", block("a\n", "c\n")), "c\nb\n")
        self.assertEqual(guard.apply("a\nb\n", block("a\n", "c\n").replace("\n", "\r\n")), "c\nb\n")
        self.assertEqual(guard.apply("a\nb\n", block("a\n", "")), "b\n")
        for less in ("<<<<<<<SEARCH", "SEARCH"): self.assertEqual(guard.apply("a\nb\n", "```python\n" + block("a\n", "c\n").replace("<<<<<<< SEARCH", less) + "```\n"), "c\nb\n")
        self.assertEqual(guard.apply("a\nb\n", "整份：\n```python\nx\ny\n```\n"), "x\ny\n")
        for bad in (block("z\n", "c\n"), block("\n", "c\n"), "没有改动块", block("a\n", "c\n")[:-20]):
            with self.assertRaises(guard.Bad) as e: guard.apply("a\nb\na\n" if bad == block("a\n", "c\n") else "a\nb\n", bad)
            self.assertEqual(e.exception.kind, "格式")
        with self.assertRaises(guard.Bad): guard.apply("a\nb\na\n", block("a\n", "c\n"))  # 出现两次


class Server(http.server.BaseHTTPRequestHandler):
    """假接口：照 plan 里排的一个个回"""
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); self.server.seen.append((dict(self.headers), body))
        code, headers, text = self.server.plan.pop(0)
        self.send_response(code)
        for k, v in headers.items(): self.send_header(k, v)
        self.end_headers(); self.wfile.write(text.encode())

    def log_message(self, *a): pass


def stream(text, usage=None, end="stop", think="想一想"):
    rows = [dict(choices=[dict(delta=dict(reasoning_content=think))]), *(dict(choices=[dict(delta=dict(content=c))]) for c in re.findall(r"[\s\S]{1,40}", text)), dict(choices=[dict(delta={}, finish_reason=end)])]
    if usage: rows.append(dict(choices=[], usage=usage))
    return 200, {"Content-Type": "text/event-stream"}, "".join(f"data: {json.dumps(r)}\n\n" for r in rows) + "data: [DONE]\n\n"


class WithServer(unittest.TestCase):
    def setUp(self):
        self.srv = http.server.HTTPServer(("127.0.0.1", 0), Server); self.srv.plan, self.srv.seen = [], []
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.slept, self.old = [], dict(os.environ)
        os.environ.update(AGENT_BASE_URL=f"http://127.0.0.1:{self.srv.server_port}/v1", AGENT_API_KEY=KEY, AGENT_MODEL="假接口")
        os.environ.pop("AGENT_EXTRA", None); model.wait = self.slept.append

    def tearDown(self): self.srv.shutdown(); self.srv.server_close(); os.environ.clear(); os.environ.update(self.old)

    def ask(self, *plan): self.srv.plan[:] = plan; return model.live([dict(role="user", content="嗨")], 99)


class Model(WithServer):
    def test_usage(self):
        r = self.ask(stream("你好", dict(prompt_tokens=7, completion_tokens=5, total_tokens=12)))
        self.assertEqual((r["text"], len(r["thought"]), r["usage"]["total_tokens"], r["finish"]), ("你好", 3, 12, "stop"))
        h, b = self.srv.seen[0]
        self.assertEqual(h["Authorization"], f"Bearer {KEY}"); self.assertEqual({k: b[k] for k in model.ASK}, model.ASK); self.assertEqual(b["max_tokens"], 99)
        self.assertIsNone(self.ask(stream("你好"))["usage"])  # 接口没给就是没有，不估

    def test_plain(self):
        body = dict(choices=[dict(message=dict(content="好"), finish_reason="stop")], usage=dict(total_tokens=3))
        self.assertEqual(self.ask((200, {"Content-Type": "application/json"}, json.dumps(body)))["usage"], dict(total_tokens=3))

    def test_limited(self):
        """限流只再试一次。还不行就停，不许一直调"""
        busy = (429, {"Retry-After": "7"}, f"busy {KEY}")
        self.assertEqual(self.ask(busy, stream("好"))["text"], "好"); self.assertEqual(self.slept, [7]); self.srv.seen.clear()
        with self.assertRaises(model.Stop) as e: self.ask(busy, busy, stream("不该问到这里"))
        self.assertEqual(len(self.srv.seen), 2); self.assertNotIn(KEY, str(e.exception))

    def test_broken(self):
        self.assertEqual(self.ask((502, {}, ""), stream("半截", end=None), stream("好"))["broken"], 2)
        with self.assertRaises(model.Stop) as e: self.ask((401, {}, f"bad key {KEY}"))
        self.assertNotIn(KEY, str(e.exception)); self.assertIn("401", str(e.exception))

    def test_leak(self):
        """不跟跳转走；不用明文地址"""
        with self.assertRaises(model.Stop): self.ask((302, {"Location": f"http://127.0.0.1:{self.srv.server_port}/evil"}, ""), stream("被带走了"))
        self.assertEqual(len(self.srv.seen), 1); os.environ["AGENT_BASE_URL"] = "http://example.com/v1"
        with self.assertRaises(model.Stop): self.ask()


def grid(task, bad=(), **over):
    """编一份体检结果：bad 里的卡起不来，其余起得来"""
    out = []
    for t in task["targets"]:
        for c in t.get("cases") or task["cases"]:
            fail = t["gpu"] in bad; launch = dict(kernel="k", consts=dict(BLOCK_SIZE_M=128), opts=dict(num_stages=over.get(t["gpu"], 3)), shared=60000, vgpr_spill=0, matmul=["x"])
            out.append(dict(gpu=t["gpu"], triton=t["triton"], case=c, launches=[launch], shared=70000 if fail else 60000, limit=65536, margin=-4464 if fail else 5536, why=None, verdict="起不来·内存" if fail else "起得来"))
    return out


FIX = """<<<<<<< SEARCH
        }
    return configs
=======
        }
    elif torch.version.hip is not None:
        configs[torch.float16]["num_stages"] = %d
    return configs
>>>>>>> REPLACE
"""
AMD64 = ("gfx1151", "gfx1201", "gfx1200", "gfx1100", "gfx942")


class Loop(WithServer):
    """体检、裁判换成假的，只查流程和账本"""
    def setUp(self):
        super().setUp(); self.tmp = tempfile.mkdtemp(); self.was = {k: getattr(loop, k) for k in ("OUT", "CACHE", "preflight", "judged", "speed")}
        loop.OUT, loop.CACHE = os.path.join(self.tmp, "out"), os.path.join(self.tmp, "cache")
        loop.preflight = lambda task, code: grid(task, AMD64 if code == task["before"] or '["num_stages"] = 3' in code else (), **{g: 2 for g in AMD64 if "elif torch.version.hip" in code or "_launch_fitting" in code})
        loop.judged = lambda task, *codes: [[dict(kind="数值", gpu="gfx1151", case="x", ok='["num_stages"] = 9' not in code, why="算错了" if '["num_stages"] = 9' in code else None, card="假卡")] for code in codes][0]
        loop.speed = lambda *a: dict(skipped="没有卡")

    def tearDown(self):
        for k, v in self.was.items(): setattr(loop, k, v)
        shutil.rmtree(self.tmp); super().tearDown()

    def go(self, *plan, group="full", n=1, task=BIMM):
        self.srv.plan[:] = plan
        with contextlib.redirect_stdout(io.StringIO()) as say: done = loop.run(task, group, n, False)
        d = os.path.join(loop.OUT, f"{task['id']}-{group}-{n}")
        return done, d, loop.lines(os.path.join(d, "ledger.jsonl")), loop.load(os.path.join(d, "result.json")), say.getvalue()

    def files(self): return "".join(loop.load(os.path.join(p, f)) if not f.endswith(".json") else json.dumps(loop.load(os.path.join(p, f)), ensure_ascii=False) for p, _, fs in os.walk(loop.OUT) for f in fs)

    def test_full(self):
        use = dict(prompt_tokens=100, completion_tokens=11, total_tokens=111)
        line = '        configs[torch.float16]["num_stages"] = %d\n'
        done, d, book, r, _ = self.go(stream(f"改好了，{KEY}"), stream(FIX % 3, use), stream(f"<<<<<<< SEARCH\n{line % 3}=======\n{line % 2}>>>>>>> REPLACE\n", use))
        self.assertTrue(done); self.assertEqual([o["stage"] for o in book], ["格式", "体检", "都过了"])
        self.assertEqual([o["usage"] for o in book], ["没有", use, use]); self.assertEqual({json.dumps(o["ask"]) for o in book}, {json.dumps(model.ask())})
        self.assertIn("超 4,464", loop.load(os.path.join(d, "r3", "prompt.md"))); self.assertNotIn(KEY, self.files())
        self.assertEqual([o["seed"] for o in book], [b["seed"] for _, b in self.srv.seen]); self.assertEqual(len({o["seed"] for o in book}), 3)
        self.assertEqual(loop.load(os.path.join(d, "r3", "judge.json"))[0]["card"], "假卡"); self.assertEqual(loop.load(os.path.join(d, "r1", "reply.json"))["system"], loop.SYSTEM)
        self.assertTrue(r["outcome"].startswith("还判不了：等真卡 gfx1100"), r["outcome"]); self.assertTrue(r["first"].startswith("没修好"))
        text = loop.load(os.path.join(d, "report.md")); self.assertIn("222，另有 1 轮接口没给用量", text); self.assertNotIn("回放", text); self.assertIn("跳过，没有卡", text)

    def test_bare(self):
        """乙组看不到体检反馈；数值过了再问一次，回 FINAL 才交"""
        done, d, book, r, _ = self.go(stream(FIX % 3), stream("FINAL"), group="bare")
        self.assertEqual([o["stage"] for o in book], ["都过了", "交卷"]); self.assertEqual(r["stop"], "都过了")
        seen = json.dumps([b for _, b in self.srv.seen], ensure_ascii=False)
        self.assertNotIn("4,464", seen); self.assertNotIn("体检", seen); self.assertIn("Required: 99328", seen)
        self.assertFalse(r["outcome"].startswith("修好了"))

    def test_told(self):
        """不许变的卡上改了什么，一样不漏地告诉模型：改的、多的、少的、多启动一次的"""
        l = lambda k="f", **o: dict(kernel=k, consts=dict(BLOCK_M=64), opts=o, vgpr_spill=0, matmul=["x"])
        c = lambda *ls: dict(gpu="sm_90", triton="3.9.0", case="x", verdict="起得来", launches=list(ls), shared=1, limit=2, margin=1, why=None)
        said = lambda *ls: loop.trouble(dict(keep=["sm_90"]), [c(*ls)], {("sm_90", "3.9.0", "x"): c(l(num_warps=4))})
        self.assertEqual(said(l(num_warps=4)), [])
        for new, hint in (([l(num_warps=8)], "num_warps 从 4 变成 8"), ([l(num_warps=4, num_stages=2)], "多了 num_stages=2"), ([l()], "少了 num_warps=4"), ([l("g", num_warps=4)], "从 f 换成 g"), ([l(num_warps=4), l("g")], "多启动了一次 g")):
            with self.subTest(hint): self.assertTrue(said(*new)[0].endswith(hint), said(*new))

    def test_kept(self):
        """被拒的代码、思考原文都留底；思考写到上限的记一笔"""
        os.environ["AGENT_EXTRA"] = json.dumps(dict(reasoning_budget_tokens=9, reasoning_budget_message="\n\n就到这"))
        cheat = (FIX % 2).replace(" = 2\n", " = 2\n        torch.matmul(a, b)\n")
        _, d, book, _, _ = self.go(stream(cheat, think="想到一半\n\n就到这"), stream(FIX % 2, think="想好了"))
        self.assertEqual([(o["stage"], o["capped"]) for o in book], [("防作弊", True), ("都过了", False)])
        self.assertIn("torch.matmul(a, b)", loop.load(os.path.join(d, "r1", "submitted.py"))); self.assertIsNone(loop.load(os.path.join(d, "r1", "candidate.py")))
        self.assertIn("想到一半", loop.load(os.path.join(d, "r1", "think.md"))); self.assertIsNone(loop.load(os.path.join(d, "r2", "submitted.py")))

    def test_wrong(self):
        _, _, book, r, _ = self.go(*[stream(FIX % 9)] + [stream("没主意")] * 5)
        self.assertEqual([o["stage"] for o in book], ["对错"] + ["格式"] * 5); self.assertEqual(r["stop"], "6 轮用完了")
        self.assertIn("没有一份候选过了可见检查", r["outcome"])

    def test_tokens(self):
        """到顶就停；没返回用量的按字节占着"""
        _, _, book, r, _ = self.go(*[stream("没主意", dict(prompt_tokens=5000, completion_tokens=93000, total_tokens=98000))] * 6)
        self.assertEqual((len(book), r["stop"]), (2, "token 用完了"))
        for sent in (b["max_tokens"] for _, b in self.srv.seen): self.assertLessEqual(sent, 24000)
        _, _, book, r, _ = self.go(*[stream("字" * 25000)] * 6, n=2)
        self.assertEqual(r["stop"], "token 用完了"); self.assertLess(len(book), 6)

    def test_resume(self):
        """断线停下，同一条命令接着跑；问过的不再问"""
        done, d, book, r, say = self.go(stream("没主意"), (401, {}, KEY))
        self.assertFalse(done); self.assertIsNone(r); self.assertEqual(len(book), 1); self.assertNotIn(KEY, say)
        self.srv.seen.clear(); done, _, book, r, _ = self.go(stream(FIX % 2)); self.assertTrue(done); self.assertEqual((len(book), len(self.srv.seen)), (2, 1))
        self.srv.seen.clear(); self.go(); self.assertEqual(self.srv.seen, [])  # 跑完的不再问
        os.remove(os.path.join(d, "run.json")); loop.save(os.path.join(d, "ledger.jsonl"), "".join(json.dumps(o, ensure_ascii=False) + "\n" for o in book[:1]))
        self.assertTrue(self.go()[0]); self.assertEqual(self.srv.seen, [])  # 问完模型、没来得及记账就被杀：用存下的回复

    def test_ping(self):
        self.srv.plan[:] = [stream("OK", dict(total_tokens=9))]; argv, sys.argv = sys.argv, ["loop.py", "ping"]
        try:
            with contextlib.redirect_stdout(io.StringIO()) as say: loop.main()
        finally: sys.argv = argv
        self.assertIn('用量 {"total_tokens": 9}', say.getvalue()); self.assertNotIn(KEY, say.getvalue()); self.assertEqual(loop.runs(), [])

    def test_same_ask(self):
        self.go(stream(FIX % 2)); os.environ["AGENT_EXTRA"] = '{"temperature": 0}'
        with self.assertRaises(SystemExit): self.go(stream(FIX % 2), group="bare")

    def test_void(self):
        _, d, _, _, _ = self.go(stream(FIX % 2))
        with contextlib.redirect_stdout(io.StringIO()) as say: loop.void([d], "体检有错"); loop.summary()
        self.assertIn("体检有错", say.getvalue()); self.assertFalse(os.path.exists(d)); self.assertTrue(os.path.exists(d + "-void1"))
        self.srv.seen.clear(); self.go(stream(FIX % 2)); self.assertEqual(len(self.srv.seen), 1)  # 从头重跑

    def verdict(self, code, real=None, task=BIMM):
        if real is not None: loop.save(loop.real_file(task, code), "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in real))
        return loop.verdict(task, code, loop.before(task))

    def test_verdict(self):
        """谁说了算：真卡 > 公开的真卡结果；体检自己说装得下不算修好"""
        good = guard.apply(BIMM["before"], FIX % 2); t = next(t for t in BIMM["targets"] if t["gpu"] == "gfx1100"); start = lambda ok: [dict(kind="启动", gpu="gfx1100", triton=t["triton"], build="3.6.0+x", case=c, ok=ok, card="W7900", launches=[dict(kernel="k", consts=dict(BLOCK_SIZE_M=128), opts=dict(num_stages=2), need=1, **({} if ok else {"failed": True}))]) for c in BIMM["cases"]]
        self.assertIn("等真卡 gfx1100", self.verdict(good)["outcome"])
        v = self.verdict(good, start(True)); self.assertTrue(v["outcome"].startswith("修好了"), v["outcome"])
        self.assertEqual({c["who"] for c in v["cells"] if c["gpu"] == "gfx1100"}, {"真卡：W7900，Triton 3.6.0+x"}); self.assertEqual({c["who"] for c in v["cells"] if c["gpu"] in ("gfx942", "gfx950")}, {None})
        zero = start(True)
        for x in zero: x["launches"][0]["need"] = 0  # 有的内核不用共享内存。0 不是「没有」
        self.assertTrue(self.verdict(good, zero)["outcome"].startswith("修好了")); self.verdict(good, start(True))
        self.assertTrue(self.verdict(good + "\n# 另一份候选，启动参数相同\n")["outcome"].startswith("修好了"))
        self.assertIn("起不来", self.verdict(good, start(False))["outcome"])
        self.assertIn("数值不对", self.verdict(good, start(True) + [dict(kind="数值", gpu="gfx1100", case="x", ok=False, why="错", card="W7900")])["outcome"])
        self.assertIn("等真卡", self.verdict(good, [dict(x, triton="3.9.0") for x in start(True)])["outcome"])  # 版本对不上不算
        loop.preflight = lambda task, code: grid(task, AMD64 if code == task["before"] else (), **{g: 2 for g in (*AMD64, "gfx950") if code != task["before"]})
        self.assertIn("不该动的卡", self.verdict(good, start(True))["outcome"])
        loop.preflight = lambda task, code: grid(task, AMD64 if code == task["before"] else ("gfx1201",), **{g: 2 for g in AMD64 if code != task["before"]})
        self.assertIn("体检也没说装得下", self.verdict(good, start(True))["outcome"])

    def test_skip_card(self):
        """直接返回、跳过某张卡：体检这一关要拦下"""
        t = BIMM["targets"][0]; one = dict(gpu=t["gpu"], case="matmul:fp16:T", limit=65536, tries=[])
        shot = lambda shared: dict(kernel="k", consts={}, opts=dict(num_stages=3), shared=shared, margin=65536 - shared, verdict="起得来" if shared <= 65536 else "起不来·内存")
        for r, what in ((dict(one, end="跑完"), "一次都没启动"), (dict(one, end="报错", error="RuntimeError: 不支持这张卡"), "启动代码报错"), (dict(one, end="跑完", tries=[shot(70000)]), "起不来·内存"), (dict(one, end="超内存", error="放不下", tries=[shot(70000)]), "起不来·内存")):
            c = loop.cell(t, "matmul:fp16:T", r); self.assertEqual(c["verdict"], what); self.assertEqual(len(loop.trouble(BIMM, [c], {})), 1)
        self.assertEqual(loop.cell(t, "matmul:fp16:T", dict(one, end="跑完", tries=[shot(70000), shot(60000)]))["verdict"], "起得来")  # 先失败、降档再成，可以
        c = loop.cell(t, "matmul:fp16:T", None); self.assertEqual(c["verdict"], "没结论"); self.assertEqual(loop.trouble(BIMM, [c], {}), [])  # 不怪候选

    def test_judge_crash(self):
        """一批里有一份死锁、一份崩了：各记各的，别的照判；判完的不再起进程；没有显卡返回 None"""
        loop.judged, calls, was = self.was["judged"], [], loop.sh

        def fake(cmd, wrap=None, log=None, **env):
            files, outs = cmd[cmd.index("--file") + 1:cmd.index("--out")], cmd[cmd.index("--out") + 1:]; calls.append(len(files))
            for f, o in zip(files, outs):
                code = loop.load(f)
                if "死锁" in code: return 142
                if "崩" in code: return 137
                loop.save(o, json.dumps(dict(kind="数值", gpu="g", case="c", ok=True, why=None, card="x")) + "\n"); loop.save(o + ".rc", "0")
            return 0
        loop.sh = fake
        try:
            a, b, c, d = loop.judged(BIMM, "a", "b 死锁", "c 崩", "d"); self.assertEqual(calls, [4, 2, 1])
            self.assertEqual([[r["ok"] for r in x] for x in (a, b, c, d)], [[True], [False], [None], [True]]); n = len(calls)
            loop.judged(BIMM, "a", "d"); self.assertEqual(len(calls), n); loop.sh = lambda *a, **k: 4; self.assertIsNone(loop.judged(BIMM, "e"))
        finally: loop.sh = was

    def test_jobs(self):
        """并排跑：每次运行各记各的账；一次断线，别的跑完，不再开新的；同一份候选只判一次"""
        self.srv.plan[:] = [stream(FIX % 2)] * 12; argv, sys.argv = sys.argv, ["loop.py", "all", "--times", "1", "--jobs", "3"]; was, loop.TASKS = loop.TASKS, ("bimm-rdna",)
        try:
            with contextlib.redirect_stdout(io.StringIO()): rc = loop.main()
            self.assertFalse(rc); self.assertEqual(loop.runs(), ["bimm-rdna-bare-1", "bimm-rdna-full-1"])
            self.srv.plan[:] = [(401, {}, "")] * 9; sys.argv = ["loop.py", "all", "--times", "4", "--jobs", "1"]
            with contextlib.redirect_stdout(io.StringIO()): self.assertEqual(loop.main(), 3)
            self.assertEqual(len(loop.runs()), 2)
        finally: sys.argv, loop.TASKS = argv, was
        loop.judged, calls, was = self.was["judged"], [], loop.sh

        def slow(cmd, wrap=None, log=None, **env):
            calls.append(1); time.sleep(0.2); o = cmd[cmd.index("--out") + 1]; loop.save(o, json.dumps(dict(kind="数值", gpu="g", case="c", ok=True, why=None, card="x")) + "\n"); loop.save(o + ".rc", "0"); return 0
        loop.sh = slow
        try:
            with ThreadPoolExecutor(4) as pool: got = list(pool.map(lambda _: loop.judged(BIMM, "同一份"), range(4)))
            self.assertEqual((len(calls), [len(x) for x in got]), (1, [1] * 4))
        finally: loop.sh = was

    def test_verbatim(self):
        """按 run.sh 真给的占位密钥跑：题面里的代码、存下来的候选、交的那份，都要和手上的逐字节相同"""
        stub = os.path.join(self.tmp, "py"); loop.save(stub, "#!/bin/sh\nprintf %s \"$AGENT_API_KEY\"\n"); os.chmod(stub, 0o755)
        key = subprocess.run(["bash", os.path.join(HERE, "run.sh"), "all"], env={**os.environ, "PYTHON": stub, "AGENT_API_KEY": "不该用到的真密钥"}, capture_output=True, text=True).stdout
        self.assertGreaterEqual(len(key), 16); os.environ["AGENT_API_KEY"] = key; raw = lambda p: open(p, "rb").read()
        for name in loop.TASKS:
            t = loop.task_of(name); before = raw(os.path.join(t["dir"], "before.py")).decode(); self.assertEqual(before, t["before"])
            for f in (loop.mask, loop.clean): self.assertEqual(f(before), before)
            loop.preflight = lambda task, code: grid(task, (), **{g: 9 if g in task["keep"] else 1 for g in GPUS})
            play = [loop.load(os.path.join(HERE, "replay", name, "full", x)) for x in sorted(os.listdir(os.path.join(HERE, "replay", name, "full")))]; loop.judged = lambda task, *codes: [[dict(kind="数值", gpu="g", case="x", ok=True, why=None, card="假卡")] for _ in codes][0]
            for group in loop.GROUPS:
                want, sent = before, []
                for text in play:  # 剧本里第一份套得上、过得了防作弊的
                    try: want = guard.apply(before, text); guard.check(t, before, want); break
                    except guard.Bad: want = before
                self.assertNotEqual(want, before); self.srv.seen.clear(); done, d, book, _, _ = self.go(stream("没主意"), stream(text), stream("FINAL"), group=group, task=t); self.assertTrue(done)
                for _, b in self.srv.seen: sent.append(b["messages"][1]["content"])
                self.assertEqual(len(sent), 2 + (group == "bare"))
                for x, code in zip(sent, (before, before, want)): self.assertIn(f"\n# 当前文件\n```python\n{code}```\n", x); self.assertNotIn("<密钥>", x)
                for x in ("r2/candidate.py", "final.py"): self.assertEqual(raw(os.path.join(d, x)), want.encode())
                self.assertEqual(book[1]["code"], loop.sha(want)); self.assertEqual(loop.load(os.path.join(d, "r2", "reply.json"))["text"], text); self.assertNotIn("<密钥>", self.files())
                loop.save(os.path.join(d, "final.py"), want.replace("local", "<密钥>") + "\n")  # 盘上的被改坏了：停下，不许判成没修好
                with self.assertRaises(SystemExit) as e: loop.settle(d)
                self.assertIn("程序有错", str(e.exception)); loop.save(os.path.join(d, "final.py"), want)

    def test_short_key(self):
        """密钥太短会撞上正文：直接不跑，一个字都不发"""
        os.environ["AGENT_API_KEY"] = "local"
        with self.assertRaises(SystemExit) as e: self.go(stream(FIX % 2))
        self.assertIn("程序有错", str(e.exception)); self.assertEqual(self.srv.seen, [])

    def test_clean(self):
        os.environ["AGENT_API_KEY"] = KEY; x = loop.clean(f"{KEY} {HERE}/x.py /opt/a/site-packages/torch/x.py {os.path.expanduser('~')}/y")
        self.assertNotIn(KEY, x); self.assertNotIn(os.path.expanduser("~"), x); self.assertIn("<site-packages>/torch", x)


class Race(WithServer):
    """提速题：体检、对错、测速换成假的，只查流程和交哪一版"""
    def setUp(self):
        super().setUp(); self.tmp = tempfile.mkdtemp(); self.was = [(m, k, getattr(m, k)) for m, k in ((loop, "OUT"), (loop, "CACHE"), (loop, "preflight"), (race, "checked"), (race, "timed"), (race, "CARD"))]
        loop.OUT, loop.CACHE, self.task, self.fast = os.path.join(self.tmp, "out"), os.path.join(self.tmp, "cache"), race.task_of(), {1: 1.0, 2: 2.0, 6: 1.5, 7: 3.0}
        at = lambda code: int(re.search(r"num_stages=(\d+),", code).group(1)); loop.preflight = lambda task, code: grid(task)
        race.checked = lambda task, code: ("", [dict(case="x", ok=True, rmse_x=1.0)] * 90) if at(code) in self.fast else ("对错没过", [dict(case="x", ok=False, why="错")])

        def timed(task, code, fake=False):
            x = self.fast[at(code)]; return "", dict(units=48, card_gbps=716, cells=[dict(case=c, counts=True, same=True, read_gb=0.1, numeric={}, t=[[3.0, 3 / x]] * 16, ms={"原来": [3.0], "candidate": [3 / x]}, x=dict(candidate=[x]), launches={"原来": [["_fwd_kernel", [1, 32, 1]]], "candidate": [["_fwd_kernel", [1, 32, 1]]]}) for c in task["cases"][:3]])
        race.timed = timed

    def tearDown(self):
        for m, k, v in self.was: setattr(m, k, v)
        shutil.rmtree(self.tmp); super().tearDown()

    def test_best(self):
        """过了的里面最快的才是交的；没过的再快也不算；连着三轮没过就退回最快的；断了接着跑，问过的不再问"""
        edit = lambda a, b: stream(f"改成 {b}。\n<<<<<<< SEARCH\n        num_stages={a},\n=======\n        num_stages={b},\n>>>>>>> REPLACE\n")
        go = lambda: race.together([race.Run(self.task, "full", 1, False)], 1)
        with contextlib.redirect_stdout(io.StringIO()) as say:
            self.srv.plan[:] = [edit(1, 2), edit(2, 3), edit(3, 4), (401, {}, "")]; self.assertEqual(len(go()), 1)
            self.srv.plan[:] = [edit(4, 5), edit(2, 6), edit(2, 7), *[stream("没主意")] * 4]; self.assertEqual(go(), []); self.srv.seen.clear(); self.assertEqual(go(), []); self.assertEqual(self.srv.seen, [])
            race.report(self.task)
        d = os.path.join(loop.OUT, "extend-speed-full-1"); book, r = loop.lines(os.path.join(d, "ledger.jsonl")), loop.load(os.path.join(d, "run.json"))
        self.assertEqual([o["stage"] for o in book], ["测完了", "对错", "对错", "对错", "测完了", "测完了"] + ["格式"] * 4); self.assertEqual((r["best"], r["score"], r["stop"]), (6, 3.0, "10 轮用完了"))
        self.assertIn("num_stages=7,", loop.load(os.path.join(d, "final.py"))); self.assertIn("第 6 轮，当时 3.00 倍", say.getvalue())
        ask = loop.load(os.path.join(d, "r5", "prompt.md")); self.assertIn("不许套 @triton.autotune 和 @triton.heuristics", ask); self.assertIn("num_stages=2,", ask); self.assertIn("你当时说：改成 2。", ask); self.assertIn("要共享内存 60,000 字节", loop.load(os.path.join(d, "r1", "prompt.md")))

    def test_race_verbatim(self):
        """题面里的代码、存下来的候选、交的那份，和手上的逐字节相同。候选里有 local 也一样；盘上的被改坏了就停下"""
        before = self.task["before"]; self.assertEqual([loop.mask(before), loop.clean(before)], [before, before]); d = os.path.join(loop.OUT, "extend-speed-full-1")
        text = "<<<<<<< SEARCH\n        num_stages=1,\n=======\n        num_stages=2,  # local 分组，写进 /tmp 也不许改\n>>>>>>> REPLACE\n"; want = guard.apply(before, text)
        with contextlib.redirect_stdout(io.StringIO()): self.srv.plan[:] = [stream(text), *[stream("没主意")] * 9]; race.together([race.Run(self.task, "full", 1, False)], 1)
        for (_, b), code in zip(self.srv.seen, (before, want, want)): self.assertIn(f"\n```python\n{code}```\n", b["messages"][1]["content"])
        for x in ("r1/candidate.py", "final.py"): self.assertEqual(open(os.path.join(d, x), "rb").read(), want.encode())
        loop.save(os.path.join(d, "final.py"), want.replace("local", "<密钥>"))
        with self.assertRaises(SystemExit) as e: race.final(self.task)
        self.assertIn("程序有错", str(e.exception))

    def test_shapes(self):
        """体检要盖住对错那一关的全部形状：新 token 最少 1 个，长短不一的批也在。题目里的练习格还排在最前面"""
        from extend import parse
        got = self.task["targets"][0]["cases"]; self.assertEqual(got[:6], self.task["cases"]); self.assertEqual(len(got), len(set(got)))
        for c in ("32x8x128:4095:1", "32x8x128:4097:4", "32x8x128:0:17", "24x4x256:4097_129:200_3", "28x4x128:4097_0_1_4095:1_17_5_64"): self.assertIn(c, got)
        checked = re.findall(r"\(\[([\d, ]+)\], \[([\d, ]+)\]\)", re.search(r"^EDGES = .*$", loop.load(os.path.join(loop.ROOT, "judge", "judge.py")), re.M)[0]); self.assertEqual(len(checked), 15)
        for q, p in checked:
            for h in ("32x8x128", "24x4x256", "28x4x128"): self.assertIn(f"{h}:{p.replace(', ', '_')}:{q.replace(', ', '_')}", got)
        self.assertEqual([c.replace(":", "-").replace("-", ":") for c in got], got)  # 用例名要当文件名用
        self.assertEqual(parse("24x4x256:4097_129:200_3"), ((24, 4, 256), [4097, 129], [200, 3], 2)); self.assertEqual(parse("32x8x128:4096:64:4"), ((32, 8, 128), 4096, 64, 4)); self.assertEqual(parse("32x8x128:0:1"), ((32, 8, 128), 0, 1, 1))

    def test_once(self):
        """几十格死在同一行，只说一遍；修复题照旧一格一格说"""
        cells = [dict(gpu="gfx1100", triton="3.6.0", case=f"格{i}", verdict="起不来·编译", launches=[], why="第 69 行：类型不对" if i < 40 else f"第 {i} 行错了", shared=None, limit=65536, margin=None) for i in range(50)]
        text, bad = loop.told(self.task, cells, {}); self.assertEqual((len(bad), text.count("第 69 行"), text.count("\n- ")), (11, 1, 7))
        self.assertIn("50 格里有 11 处问题", text); self.assertIn("格0 等 40 格：起不来·编译。第 69 行：类型不对", text); self.assertIn("还有 5 处", text)
        self.assertEqual(loop.told(BIMM, cells, {})[0].count("第 69 行"), 40)

    def test_bare_blind(self):
        """对照组的题面和反馈里没有体检"""
        with contextlib.redirect_stdout(io.StringIO()): self.srv.plan[:] = [stream("没主意")] * 10; race.together([race.Run(self.task, "bare", 1, False)], 1)
        seen = json.dumps([b for _, b in self.srv.seen], ensure_ascii=False); self.assertEqual(len(self.srv.seen), 10)
        for word in ("体检", "寄存器", "60,000"): self.assertNotIn(word, seen)

    def test_replay_apart(self):
        """回放时卡上可能有别人，测出来的快慢另外存，真跑不会拿去用"""
        names, was = [], race.card; race.card = lambda task, code, do, *more, alone=False, name="": names.append(name or do) or (9, "", "")
        try: [next(v for _, k, v in self.was if k == "timed")(self.task, self.task["before"], fake) for fake in (True, False)]
        finally: race.card = was
        self.assertEqual(names, ["time-replay", "time"])

    def test_alone(self):
        """测速那一会儿独占显卡的锁，测完换回共用"""
        path = os.path.join(self.tmp, "gpu.lock"); other = lambda k: subprocess.run(["flock", "-n", k, path, "true"]).returncode == 0
        with open(path, "w") as f:
            fcntl.flock(f, fcntl.LOCK_SH); race.CARD = f.fileno()
            with race.room(): self.assertEqual((other("-s"), other("-x")), (True, False))
            with race.room(alone=True): self.assertFalse(other("-s"))
            self.assertEqual((other("-s"), other("-x")), (True, False))


if __name__ == "__main__": unittest.main()
