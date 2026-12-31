"""matrix_instr_nonkdim 和 kpack 在不同 AMD 芯片上改不改机器码。SGLang 自己的 extend_attention，参数走它自己的启动代码，只替换这两个选项。
比的是汇编正文（去掉注释和调试信息）的 sha256。用法: knobs.py <显卡>"""
import sys, json, re, hashlib, os, resource
resource.setrlimit(resource.RLIMIT_CORE, (1, 1))  # 崩了也不往 C 盘存内存转储
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import shadow
gpu = sys.argv[1]; shadow.install(gpu)
import triton
from triton.runtime.jit import JITFunction
import sglang.kernels.ops.attention.extend_attention as X
SET, OUT = {}, []
run0 = JITFunction.run
def run(self, *a, grid, warmup, **kw):
    kw.update(SET); k = run0(self, *a, grid=grid, warmup=warmup, **kw)
    if k is not None:
        s = k.asm["amdgcn"]; body = "\n".join(l for l in (re.sub(r"\s*;.*", "", x).rstrip() for x in s.splitlines()) if l and not re.match(r"\s*\.(loc|file|ident|section\s+\.debug)", l))
        body = body.split(".rodata")[0]
        OUT.append(dict(kernel=self.__name__, opts={n: kw.get(n) for n in ("num_warps", "num_stages", "matrix_instr_nonkdim", "kpack")}, sha=hashlib.sha256(body.encode()).hexdigest()[:16], lines=body.count("\n"), wmma=len(re.findall(r"v_wmma_", s)), mfma=len(re.findall(r"v_mfma_", s)), shared=json.loads(k.asm["json"])["shared"] if "json" in k.asm else None))
    return k
JITFunction.run = run
HQ, HKV, D, prefix, new = 32, 8, 128, 8192, 256
q = torch.empty(new, HQ, D, dtype=torch.bfloat16); k = torch.empty(new, HKV, D, dtype=torch.bfloat16); kb = torch.empty(prefix, HKV, D, dtype=torch.bfloat16)
import inspect
def go():
    v = torch.empty_like(k); o = torch.empty_like(q); vb = torch.empty_like(kb)
    X.extend_attention_fwd(q, k, v, o, kb, vb, torch.tensor([0, new], dtype=torch.int32), torch.tensor([0, prefix], dtype=torch.int32),
                         torch.arange(prefix, dtype=torch.int32), None, True, None, new, 1.0, 1.0)
def once(**s):
    SET.clear(); SET.update(s); c = len(OUT)
    try: go()
    except Exception as e: print(json.dumps(dict(set=s, gpu=gpu, triton=triton.__version__, error=f'{type(e).__name__}: {e}'[:200])), flush=True); return
    if len(OUT) == c: print(json.dumps(dict(set=s, gpu=gpu, triton=triton.__version__, error='编译没有产物（见 err 文件）')), flush=True); return
    r = dict(OUT[c], gpu=gpu, triton=triton.__version__, set=s); print(json.dumps(r), flush=True)
once(); once()
for kp in (0, 1, 2): once(kpack=kp)
for nk in (0, 16, 32): once(matrix_instr_nonkdim=nk)
once(matrix_instr_nonkdim=32, kpack=0)
once(matrix_instr_nonkdim=8)  # 放最后：有的芯片会直接让编译器中止
