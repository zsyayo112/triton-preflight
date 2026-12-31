"""只换一个编译提示（matrix_instr_nonkdim），默认内核别的都不动，慢多少、算得对不对。计时部分照抄 ext_check.py。
原说明：主会话的独立复核：追问预填充的几格。自己造数、自己对 float64、自己计时，不用乙的裁判和计时脚本；只借它的内核文件，和加载 SGLang 单个算子的那个小函数。
用法：python ext_check.py <arms 目录（下面有 kernels/ 和 judge/）> <SGLang 算子目录> <输出.jsonl> [--cells 24,4,256,32768,64 ...] [--arms JSON]
计时：每个臂在一段里连发若干次，前面用连续读 2 GB 显存垫住，命令全部排好以后才开始；段与段之间也读显存，频率不掉。每轮顺序随机。"""
import argparse, glob, importlib, json, math, random, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("sgl"); ap.add_argument("out"); ap.add_argument("--rounds", type=int, default=15); ap.add_argument("--ms", type=float, default=12)
ap.add_argument("--cells", nargs="*", default=["32,8,128,32768,64", "32,8,128,32768,256", "24,4,256,32768,64"])
ap.add_argument("--arms", default='[]'); a = ap.parse_args()
sys.path[:0] = [a.root + "/kernels", a.root + "/judge"]
import torch, triton
import judge as J
base = J.default_kernel(a.sgl); E = sys.modules[base.__module__]; sizes = E._get_block_sizes_for_extend_attention; DEV = "cuda"
def tuned(m, n, w):                      # 默认内核只换块
    def f(*x, **k):
        E._get_block_sizes_for_extend_attention = lambda q, v: (*sizes(q, v)[:3], m, n, w)
        try: base(*x, **k)
        finally: E._get_block_sizes_for_extend_attention = sizes
    return f
from triton.runtime.jit import JITFunction
run0, FORCE, ASM = JITFunction.run, {}, {}
def run(self, *x, grid, warmup, **kw):
    kw.update(FORCE); kern = run0(self, *x, grid=grid, warmup=warmup, **kw)
    if kern is not None and "amdgcn" in kern.asm and id(kern) not in ASM:
        t = kern.asm["amdgcn"]; ASM[id(kern)] = dict(name=self.__name__, set=dict(FORCE), nonkdim=kw.get("matrix_instr_nonkdim"), kpack=kw.get("kpack"), warps=kw.get("num_warps"), wmma=t.count("v_wmma_"), lines=t.count("\n"), shared=kern.metadata.shared, spill=getattr(kern.metadata, "spill", None))
    return kern
JITFunction.run = run
def hint(**o):
    def f(*x, **k):
        FORCE.update(o)
        try: base(*x, **k)
        finally: FORCE.clear()
    return f
ARMS = {"默认": base, "默认再来": base, "默认 nonkdim=0": hint(matrix_instr_nonkdim=0), "默认 nonkdim=32": hint(matrix_instr_nonkdim=32)}
SUP = {}
for name, kw in json.loads(a.arms):
    m = importlib.import_module("arms." + name); lab = " ".join([name] + [f"{k}={v}" for k, v in kw.items()]); ARMS[lab] = lambda *x, _m=m, _k=kw, **k: _m.fwd(*x, **k, **_k); SUP[lab] = m.supports
ev = lambda: torch.cuda.Event(enable_timing=True); BIG = torch.zeros(1 << 29, dtype=torch.int32, device=DEV)
for _ in range(30): BIG.sum()
_x, _y = ev(), ev(); _x.record(); [BIG.sum() for _ in range(20)]; _y.record(); _y.synchronize(); ONE = _x.elapsed_time(_y) / 20
read = lambda ms: [BIG.sum() for _ in range(max(1, round(ms / ONE)))]
CARD = "/sys/class/drm/" + next(iter(glob.glob("/dev/dri/card*")), "/none").rsplit("/", 1)[1] + "/device"
def mclk():
    try: return int(next(l for l in open(CARD + "/pp_dpm_mclk") if "*" in l).split(":")[1].split("M")[0])
    except Exception: return None
med = lambda v: sorted(v)[len(v) // 2]
for cell in a.cells:
    H, KH, D, P, T = map(int, cell.split(",")); G = H // KH; g = torch.Generator(DEV).manual_seed(P * 7 + T); scale = D ** -0.5
    rnd = lambda *s, x=1.0: (torch.randn(s, generator=g, device=DEV, dtype=torch.float32) * x).to(torch.bfloat16)
    q, k, v = rnd(T, H, D, x=1.3), rnd(T, KH, D, x=1.3), rnd(T, KH, D); n = max(2, math.ceil(2 ** 30 / (P * KH * D * 4)))
    kb, vb = [rnd(P, KH, D, x=1.3) for _ in range(n)], [rnd(P, KH, D) for _ in range(n)]
    at = lambda x, ty: torch.tensor([0, x], device=DEV, dtype=ty); perm = torch.arange(P, device=DEV)
    tail = (at(T, torch.int64), at(P, torch.int32), perm, None, True, None, T, 1.0, 1.0, scale); more = {"extend_seq_lens_cpu": [T]}
    ref = torch.empty(T, H, D, dtype=torch.float64, device=DEV)                       # 参考：全程 float64，逐个 KV 头直接算
    mask = torch.cat([torch.ones(T, P, dtype=torch.bool, device=DEV), torch.tril(torch.ones(T, T, dtype=torch.bool, device=DEV))], 1)
    for h in range(KH):
        K, V = torch.cat([kb[0][:, h], k[:, h]]).double(), torch.cat([vb[0][:, h], v[:, h]]).double()
        for j in range(G): s = (q[:, h * G + j].double() @ K.T) * scale; s.masked_fill_(~mask, float("-inf")); ref[:, h * G + j] = s.softmax(-1) @ V
    R = dict(cell=[H, KH, D, P, T], copies=n, arms={}, triton=triton.__version__, torch=torch.__version__, gpu=torch.cuda.get_device_properties(0).gcnArchName); use, err0 = [], None
    for name, f in ARMS.items():
        why = SUP[name]({"q_lens": [T], "p_lens": [P], "dim": D, "heads": H, "kv_heads": KH}) if name in SUP else None
        if why: R["arms"][name] = dict(skip=why); continue
        o = torch.full_like(q, float("nan"))
        try: f(q, k, v, o, kb[0], vb[0], *tail, **more); torch.cuda.synchronize()
        except Exception as x: R["arms"][name] = dict(skip=f"{type(x).__name__}: {x}"[:160]); continue
        e = float((o.double() - ref).pow(2).mean().sqrt()); err0 = err0 or e
        R["arms"][name] = dict(finite=bool(torch.isfinite(o).all()), rmse_x=round(e / err0, 4), rel=e / float(ref.pow(2).mean().sqrt())); use.append(name)
    o, turn, L, S, bad = torch.empty_like(q), 0, {}, {x: [] for x in use}, 0
    def go(f):
        global turn
        turn += 1; f(q, k, v, o, kb[turn % n], vb[turn % n], *tail, **more)
    globals()["turn"] = 0
    for name in use:
        for _ in range(n): go(ARMS[name])
        read(20); x, y = ev(), ev(); x.record(); [go(ARMS[name]) for _ in range(3)]; y.record(); y.synchronize(); L[name] = max(2, min(40, round(a.ms / (x.elapsed_time(y) / 3))))
    rr, low, pad = random.Random(cell), 9999, 30.0
    for r in range(-1, a.rounds):
        order = use[:]; rr.shuffle(order)
        for _try in range(5):
            read(300 if r < 0 else 5); e0 = ev(); e0.record(); t0 = time.perf_counter(); read(pad); M = []
            for name in order:
                x, y = ev(), ev(); go(ARMS[name]); x.record(); [go(ARMS[name]) for _ in range(L[name])]; y.record(); read(1); M.append((name, x, y))   # 每段第一次不计
            cpu = (time.perf_counter() - t0) * 1e3; c = mclk(); M[-1][2].synchronize(); head = e0.elapsed_time(M[0][1])
            if cpu < head: break
            pad = min(600.0, 1.5 * cpu); bad += 1                                      # 命令没赶在显卡前面排完，这一轮不要
        else: continue
        if r >= 0: low = min(low, c or 9999); [S[name].append(x.elapsed_time(y) / L[name]) for name, x, y in M]
    for name in use: R["arms"][name].update(ms=round(med(S[name]), 4), lo=round(sorted(S[name])[1], 4), hi=round(sorted(S[name])[-2], 4), n=len(S[name]), launches=L[name], raw=[round(z, 4) for z in S[name]])
    R.update(mclk_low=low, requeued=bad, asm=list(ASM.values())); ASM.clear(); open(a.out, "a", encoding="utf-8").write(json.dumps(R, ensure_ascii=False) + "\n"); A = R["arms"]; d = A["默认"]["ms"]; b = min(A[x]["ms"] for x in use if x.startswith("默认"))
    print(cell, f"默认 {d:.3f} 毫秒，自比 {d / A['默认再来']['ms']:.3f}，显存最低 {low} MHz，重排 {bad} |", "；".join(f"{x} {A[x]['ms']:.3f}（对默认 {d / A[x]['ms']:.2f}×，对最好的默认 {b / A[x]['ms']:.2f}×，误差 {A[x]['rmse_x']:.3f}）" for x in sorted(use, key=lambda x: A[x]["ms"])), "|", {x: A[x]["skip"][:40] for x in A if "skip" in A[x]}, flush=True)
    del kb, vb, ref, mask; torch.cuda.empty_cache()
