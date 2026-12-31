"""只编译、不启动：先把要用的内核编进缓存，张量都在 CPU 上，不占显卡。
用法: warm.py judge或sweep 第几份 共几份 [--smoke] [--dtype float16]"""
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
what, me, total, smoke = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), "--smoke" in sys.argv
import torch

ty = torch.float16 if "float16" in sys.argv else torch.bfloat16
sys.argv[1:] = []
sys.path[:0] = [HERE + "/bench", HERE + "/kernels", HERE + "/judge"]
import bench as B
import judge as J
import rowmajor as K
from triton.runtime.jit import JITFunction

real = JITFunction.run
JITFunction.run = lambda f, *x, grid, warmup, **k: real(f, *x, grid=grid, warmup=True, **k)
if what == "judge": todo = [(K, c) for c in [*K.GUESS, *K.TABLE.values()]] + [(m, c) for _, c, m in J.wrongs(HERE + "/kernels/rowmajor.py", ty)]
else:
    if smoke: B.small()
    todo = [(K, c) for t in B.TS for n, k in B.SHAPES.values() for c in B.cands(K, t, n, k, smoke)]
seen, bad, t0 = set(), 0, time.time()
todo = [(m, c) for m, c in todo if (key := (id(m), str(sorted((a, b) for a, b in c.items() if a != "ROT")))) not in seen and not seen.add(key)]
random.Random(0).shuffle(todo)  # 几个进程分着编，大小匀开
for m, c in todo[me::total]:
    try: m.run(torch.empty(max(1, c["BM"] - 1), 4096, dtype=ty), torch.empty(1024, 4160, dtype=ty)[:, :4096], c)
    except Exception as ex: bad += 1; print(f"编不出来 {B.short(c)}：{type(ex).__name__} {str(ex)[:120]}", flush=True)
print(f"{what} 第 {me} 份：{len(todo[me::total])}/{len(todo)} 个，{bad} 个编不出来，{time.time() - t0:.0f} 秒", flush=True)
