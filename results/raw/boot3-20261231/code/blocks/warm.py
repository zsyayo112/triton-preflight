"""只编译、不启动：把要用的内核先编进缓存，张量都在 CPU 上，不占显卡。用法: warm.py 第几份 共几份
编三样：确认集每一格的全部候选、裁判的全部边角形状、故意写错的版本最先查的几个形状。"""
import importlib, os, random, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
me, total = map(int, sys.argv[1:3])
sys.argv[1:] = []
sys.path.insert(0, HERE + "/bench")
import torch
import time_arms as T
from triton.runtime.jit import JITFunction
from wrong import WRONG

J, real = T.J, JITFunction.run
JITFunction.run = lambda f, *x, grid, warmup, **k: real(f, *x, grid=grid, warmup=True, **k)
default = J.default_kernel(HERE + "/sglang")
names = ["auto", "vllm_segmented", "sgl_splitkv", "flaggems_packed"]
arms = {n: importlib.import_module("arms." + n) for n in names}
cell = T.Cell.__new__(T.Cell)
cell.default, cell.ext = default, sys.modules[default.__module__]
cell.sizes = cell.ext._get_block_sizes_for_extend_attention
tmp = tempfile.mkdtemp()

todo = [(c[0], T.each(c[2], c[3]), T.each(c[1], c[3]), cfg, None) for c in T.CELLS for cfg in [{"arm": n, **x} for n in names for x in arms[n].CONFIGS] + T.BLOCKS + [{}] + T.tries(names, c)]
todo += [(m, q, p, cfg, None) for m in J.MODELS for q, p in J.EDGES for cfg in [{"arm": n, **x} for n in names for x in arms[n].CONFIGS + getattr(arms[n], "JUDGE", [])] + [{}]]
todo += [(m, q, p, {"arm": n, **cfg}, (n, how, edits)) for n in names for how, cfg, edits in WRONG.get(n, []) for m in J.MODELS[:1] for q, p in (([17], [4095]), ([17], [0]), ([1, 17, 5, 64], [4097, 0, 1, 4095]))]
random.Random(0).shuffle(todo)  # 几个进程分着编，大小匀开
bad = 0
for i, ((H, KH, D), qs, ps, cfg, wrong) in enumerate(todo):
    if i % total != me: continue
    m, kw = cell.arm(cfg) if cfg else (T.types.SimpleNamespace(supports=lambda s: None, fwd=default), {})
    if wrong: m = J.load(J.source(*wrong), tmp)
    if m.supports({"q_lens": qs, "prefix_lens": ps, "dim": D, "heads": H, "kv_heads": KH}): continue
    t, p, t0 = sum(qs), sum(ps), time.time()
    e = lambda *s: torch.empty(*s, dtype=torch.bfloat16)
    at = lambda x, ty: torch.tensor([sum(x[:j]) for j in range(len(x) + 1)], dtype=ty)
    try: m.fwd(e(t, H, D), e(t, KH, D), e(t, KH, D), e(t, H, D), e(p + 64, KH, D), e(p + 64, KH, D), at(qs, torch.int64), at(ps, torch.int32), torch.arange(p), None, True, None, max(qs), 1.0, 1.0, D**-0.5, extend_seq_lens_cpu=list(qs), **kw)
    except Exception as ex: bad += 1; print(f"不行 {H},{KH},{D} {qs} {ps} {T.label(cfg) if cfg else '默认核'} {type(ex).__name__} {str(ex)[:160]}", flush=True)
print(f"第 {me} 份编完，{bad} 个不行", flush=True)
