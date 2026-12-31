"""只编译、不启动：把要用的内核先编进缓存。张量都在 CPU 上，不占显卡。用法: warm.py 第几份 共几份
编三样：要测的每一格、裁判的全部边角形状、故意写错的版本最先查的几个形状。编不动的不要紧，到用的时候还会再编。"""
import importlib, os, random, sys, tempfile
HERE = os.path.dirname(os.path.abspath(__file__)); me, total = map(int, sys.argv[1:3]); sys.argv[1:] = []
sys.path.insert(0, HERE + "/bench")
import torch
import time_arms as T
from triton.runtime.jit import JITFunction
from wrong import WRONG

J, real, names = T.J, JITFunction.run, os.environ["ARMS"].split()
JITFunction.run = lambda f, *x, grid, warmup, **k: real(f, *x, grid=grid, warmup=True, **k)
default = J.default_kernel(HERE + "/sglang"); arms = {n: importlib.import_module("arms." + n) for n in names}
cell = T.Cell.__new__(T.Cell); cell.default, cell.ext = default, sys.modules[default.__module__]; cell.sizes = cell.ext._get_block_sizes_for_extend_attention
cells = [((H, KH, D), p, t, b[0] if b else 1) for H, KH, D, p, t, *b in ([int(x) for x in c.split(",")] for c in os.environ["CELLS"].split())]
every = lambda more: [{"arm": n, **x} for n in names for x in arms[n].CONFIGS + (getattr(arms[n], "JUDGE", []) if more else [])]
todo = [(m, T.each(t, b), T.each(p, b), cfg, None) for m, p, t, b in cells for cfg in every(False) + T.BLOCKS + [{}] + T.tries(names, (m, p, t, b))]
todo += [(m, q, p, cfg, None) for m in J.MODELS for q, p in J.EDGES for cfg in every(True) + [{}]]
todo += [(J.MODELS[0], q, p, {"arm": n, **cfg}, (n, how, edits)) for n in names for how, cfg, edits in WRONG.get(n, []) for q, p in (([17], [4095]), ([17], [0]), ([1, 17, 5, 64], [4097, 0, 1, 4095]))]
random.Random(0).shuffle(todo)  # 几个进程分着编，大小匀开
with tempfile.TemporaryDirectory() as tmp:
    for (H, KH, D), qs, ps, cfg, wrong in todo[me::total]:
        m, kw = cell.arm(cfg) if cfg else (T.types.SimpleNamespace(supports=lambda s: None, fwd=default), {})
        if wrong: m = J.load(J.source(*wrong), tmp)
        if m.supports({"q_lens": qs, "prefix_lens": ps, "dim": D, "heads": H, "kv_heads": KH}): continue
        t, p, e = sum(qs), sum(ps), lambda *s: torch.empty(*s, dtype=torch.bfloat16)
        at = lambda x, ty: torch.tensor([sum(x[:j]) for j in range(len(x) + 1)], dtype=ty)
        try: m.fwd(e(t, H, D), e(t, KH, D), e(t, KH, D), e(t, H, D), e(p + 64, KH, D), e(p + 64, KH, D), at(qs, torch.int64), at(ps, torch.int32), torch.arange(p), None, True, None, max(qs), 1.0, 1.0, D**-0.5, extend_seq_lens_cpu=list(qs), **kw)
        except Exception as x: print(f"不行 {H},{KH},{D} {qs} {ps} {T.label(cfg) if cfg else '默认核'} {type(x).__name__} {str(x)[:160]}", flush=True)
