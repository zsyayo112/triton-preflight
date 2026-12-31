"""A10 上要启动的一批：两个批不变矩阵乘 + 注意力，算子源码原样取自 SGLang 1.0.1（裁成单文件），只强制改流水级数和块大小，好落在上限两边。
同一份文件用两次：在没有这张卡的电脑上交给体检算；再到真卡上逐个真的启动。每条只启动一次。"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "kern"))
import torch, triton
from triton.runtime.jit import JITFunction
import mm, ext
TY = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)
HIP_ONLY = ("waves_per_eu", "matrix_instr_nonkdim", "kpack")  # N 卡的 Triton 不认这几个，SGLang 在 N 卡上也不传
CASES = {}
for op in ("matmul", "bmm"):
    for ty in TY:
        for lay in "CT":
            for st in (1, 2, 3, 4, 5): CASES[f"{op}-{ty}-{lay}-s{st}"] = (op, ty, lay, dict(num_stages=st))
for ty in ("bf16", "fp16"):
    for m, n in ((32, 64), (64, 64), (64, 128), (128, 64), (128, 128)):
        for st in (1, 2, 3, 4): CASES[f"extend-{ty}-{m}x{n}-s{st}"] = ("extend", ty, "", dict(BLOCK_M=m, BLOCK_N=n, num_stages=st))


class force:
    """启动前换掉几个参数。只换启动代码里本来就写了的"""
    def __init__(self, over): self.over = over

    def __enter__(self):
        self.old = old = JITFunction.run; over = self.over

        def run(fn, *a, grid, warmup=False, **kw):
            for k in HIP_ONLY: kw.pop(k, None)
            for k in over: assert k in kw, k
            return old(fn, *a, grid=grid, warmup=warmup, **dict(kw, **over))
        JITFunction.run = run

    def __exit__(self, *e): JITFunction.run = self.old


def go(name):
    op, ty, lay, over = CASES[name]; dt = TY[ty]
    new = lambda *s: torch.zeros(*s, dtype=dt, device="cuda")
    with force(over):
        if op == "extend":
            H, KH, D, P, T = 8, 2, 128, 2048, 128
            at = lambda x, t: torch.arange(2, device="cuda", dtype=t) * x
            return ext.extend_attention_fwd(new(T, H, D), new(T, KH, D), new(T, KH, D), new(T, H, D), new(P, KH, D), new(P, KH, D), at(T, torch.int64), at(P, torch.int32),
                                            torch.arange(P, device="cuda"), None, True, None, T, 1.0, 1.0, D ** -0.5, extend_seq_lens_cpu=[T])
        lead = () if op == "matmul" else (2,); M, K, N = 256, 256, 1024
        a = new(*lead, M, K); b = new(*lead, N, K).transpose(-1, -2) if lay == "T" else new(*lead, K, N)
        return mm.matmul_persistent(a, b, None) if op == "matmul" else mm.bmm_batch_invariant(a, b)
