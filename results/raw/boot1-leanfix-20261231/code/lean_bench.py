"""Lean 解码在 RDNA 上的四个问题：起不起得来、算得对不对、比回退算子快不快、发射多少组合适。主会话写，借用测速包的形状还原和排队工具。
用法：python lean_bench.py <测速包目录> <输出.jsonl> [--compile] [--phase A|B] [--models 16x8,28x4]
内核正文一个字不改，只改启动参数。每格先对数值（float64 参考），再计时：随机轮流、排满命令队列、自己和自己比一组。"""
import argparse, itertools, json, random, sys, time
ap = argparse.ArgumentParser(); ap.add_argument("pkg"); ap.add_argument("out"); ap.add_argument("--compile", action="store_true"); ap.add_argument("--phase", default="A")
ap.add_argument("--models", default="16x8,28x4,32x8"); ap.add_argument("--rounds", type=int, default=15); ap.add_argument("--sample-ms", type=float, default=4.0); ap.add_argument("--arms", default="")
a = ap.parse_args(); sys.path.insert(0, a.pkg)
import torch, triton
from triton.runtime.jit import JITFunction
if a.compile:
    run0 = JITFunction.run
    JITFunction.run = lambda self, *x, grid, warmup=False, **k: run0(self, *x, grid=grid, warmup=True, **k)
import cases as P, kernels
from cases import Case, Ops, Proxy
DEV, D = torch.device("cuda"), 128
ops = Ops(); d = ops.dec; LEAN, G1 = d._lean_attention_decode_kernel, d._fwd_grouped_kernel_stage1; CU = torch.cuda.get_device_properties(0).multi_processor_count
NOHINT = {"waves_per_eu": 0, "matrix_instr_nonkdim": 0, "kpack": 1}
ARMS = {"grouped": {}, "grouped_again": {}, "grouped_w2": dict(g={"num_warps": 2, **NOHINT}), "grouped_w4_nohint": dict(g=NOHINT), "grouped_c32": dict(cap=32), "grouped_w2_c32": dict(g={"num_warps": 2, **NOHINT}, cap=32), "grouped_w1_c32": dict(g={"num_warps": 1, **NOHINT}, cap=32),
        "pr48969": dict(g={"num_warps": 2, **NOHINT}, bar=max(8, 8 * CU // 20)),   # 上游没合并的 #48969，提交 1da9ae2，连它的门：批 × KV 头 小于门槛就保持原样                      # 现在的回退算子；同一个再来一遍；上游未合并的 #48969
        **{f"lean_n{n}_w{w}_x{m}": dict(n=n, w=w, m=m) for n, w in ((64, 4), (128, 8), (64, 8)) for m in (1, 2, 4)}, # n64_w4_x1 = 上游未合并的 #46912；n128_w8_x1 = 只改一个数
        "lean_orig": dict(n=128, w=4, m=1)}                                                                       # SGLang 1.0.1 原样
BUF = {}
def buffers(tp):
    if tp not in BUF:
        f = lambda *s: torch.zeros(s, dtype=torch.float32, device=DEV); M = d._LEAN_BLOCK_M
        BUF[tp] = dict(lean_Mp=f(tp, M), lean_Lp=f(tp, M), lean_Op=f(tp, M, D), lean_locks=torch.zeros(tp, dtype=torch.int32, device=DEV))
    return BUF[tp]
bn0 = d._lean_decode_block_n
def launch(arm, c, j, o=None):
    s = ARMS[arm]; splits, uneven, logits, lse, cap = c.splits_for(s.get("cap", kernels.MAX_SPLITS), ops); kw = dict(uneven_batch=uneven, use_pdl=False)
    try:
        if "n" in s:
            d._lean_decode_block_n = lambda Lk: s["n"]; d._NUM_CU = CU * s["m"]; d._lean_attention_decode_kernel = Proxy(LEAN, {"num_warps": s["w"]})
            tp = d._lean_decode_launch_params(c.s["kv_heads"], c.group)[0]; kw.update(buffers(tp), enable_lean=True)
        else:
            kw["enable_lean"] = False
            if "g" in s and len(c.lens) * c.s["kv_heads"] >= s.get("bar", 0): d._fwd_grouped_kernel_stage1 = Proxy(G1, s["g"])
        i = j % c.copies
        d.decode_attention_fwd(c.q, c.kb[i], c.vb[i], c.o if o is None else o, c.kv, c.idx, logits, lse, splits, cap, c.scale, 1.0, 1.0, **kw)
    finally:
        d._lean_decode_block_n, d._NUM_CU, d._lean_attention_decode_kernel, d._fwd_grouped_kernel_stage1 = bn0, CU, LEAN, G1
def shape(model, name, lens):
    H, KH = map(int, model.split("x")); r = random.Random(name + model); runs, at = [], 0
    for l in lens:                      # 每个请求占一段连续槽位，段与段之间留空隙
        at += r.randint(0, 64); runs.append([at, l]); at += l
    return dict(op="decode", id=f"{model}-{name}", heads=H, kv_heads=KH, dim=D, seq_lens=list(lens), idx_runs=runs, int_types={"kv": "int32", "idx": "int64"})
def ragged(b, lo, hi, seed=1):
    import math; r = random.Random(seed * 1000 + b); return [int(math.exp(r.uniform(math.log(lo), math.log(hi)))) for _ in range(b)]
GRID = {"C": [(f"b1x{k}K", [k * 1024]) for k in (4, 12, 24, 48, 96)] + [(f"b{b}mix1k-24k", ragged(b, 1024, 24576, 7)) for b in (2, 4, 12, 24, 48)],   # 确认集，规则见 PROTOCOL 05:15
        "A": [("b1x65536", [65536]), ("b16x8192", [8192] * 16), ("b16mix1k-16k", ragged(16, 1024, 16384)), ("b64x4096", [4096] * 64)],
        "B": [(f"b{b}x{s}", [s] * b) for b, s in ((1, 8192), (1, 32768), (1, 65536), (4, 8192), (4, 16384), (8, 8192), (8, 16384), (16, 1024), (16, 4096), (16, 8192), (16, 16384), (32, 2048), (32, 8192), (64, 1024), (64, 4096))]
             + [(f"b{b}mix{t}", ragged(b, lo, hi)) for b, t, lo, hi in ((8, "1k-32k", 1024, 32768), (16, "1k-16k", 1024, 16384), (32, "1k-16k", 1024, 16384), (64, "512-8k", 512, 8192))]}
arms = a.arms.split(",") if a.arms else list(ARMS)
def put(r):
    with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
if a.compile:
    for m in a.models.split(","):
        c = Case(shape(m, "compile", [300, 200]), copies=1)
        for arm in arms:
            t = time.time()
            try: launch(arm, c, 0); e = None
            except Exception as x: e = f"{type(x).__name__}: {x}"[:200]
            print("编译", m, arm, round(time.time() - t, 1), "秒", e or "", flush=True)
    sys.exit()
ev = lambda: torch.cuda.Event(enable_timing=True)
BIG = torch.zeros(1 << 29, dtype=torch.int32, device=DEV)   # 2 GB。排队时连续读它：显存一直忙，频率不会掉
for _ in range(20): BIG.sum()
_x, _y = ev(), ev(); _x.record(); [BIG.sum() for _ in range(20)]; _y.record(); _y.synchronize(); ONE = _x.elapsed_time(_y) / 20
def gate(ms): [BIG.sum() for _ in range(max(1, round(ms / ONE)))]
import glob
CARD = "/sys/class/drm/" + next(iter(glob.glob("/dev/dri/card*")), "/none").rsplit("/", 1)[1] + "/device"   # 机器上有 8 张卡，只看分给我们的这张
def clocks():                       # 忙时读：显存 MHz、核心 MHz、热点温度
    try:
        star = lambda f: int(next(l for l in open(f"{CARD}/{f}") if "*" in l).split(":")[1].split("M")[0])
        return star("pp_dpm_mclk"), star("pp_dpm_sclk"), int(open(glob.glob(CARD + "/hwmon/hwmon*/temp2_input")[0]).read()) // 1000
    except Exception: return None
_mem = torch.cuda.mem_get_info
def own_mem(*_):                    # 空闲 = 总量 − 这张卡自己的已用。驱动直接报的空闲会把同一台主机上别的卡的占用也减掉，报过 0：那样 KV 只放一份，会一直留在缓存里，测出来偏快
    total = _mem()[1]; return total - int(open(f"{CARD}/mem_info_vram_used").read()), total
torch.cuda.mem_get_info = own_mem
def med(x): x = sorted(x); n = len(x); return (x[(n - 1) // 2] + x[n // 2]) / 2
done = {(r["cell"], r["phase"]) for r in map(json.loads, open(a.out))} if __import__("os").path.exists(a.out) else set()
env = dict(gpu=torch.cuda.get_device_properties(0).gcnArchName, torch=torch.__version__, triton=triton.__version__, cores=CU, sglang="1.0.1")
for m, (nm, lens) in itertools.product(a.models.split(","), GRID[a.phase]):
    s = shape(m, nm, lens)
    if (s["id"], a.phase) in done: continue
    torch.cuda.empty_cache(); c = Case(s)
    if c.copies < 2: sys.exit(f"{s['id']}：显存不够，KV 放不下两份，不测")
    ref = c.reference(); R = dict(cell=s["id"], phase=a.phase, splits={str(k): sorted(set(c.splits_for(k, ops)[0].tolist())) for k in (kernels.MAX_SPLITS, 32)}, batch=len(lens), tokens=sum(lens), lens=lens if len(set(lens)) > 1 else lens[0], copies=c.copies, free_gb=[round(x()[0] / 2**30, 1) for x in (_mem, own_mem)], floor_bytes=c.work()["bytes"], arms={}, **env); use = []
    for arm in arms:
        try:
            o = torch.full_like(c.q, float("nan")); launch(arm, c, 0, o); torch.cuda.synchronize(); e = o.double() - ref
            R["arms"][arm] = dict(start=True, finite=bool(torch.isfinite(o).all()), rmse=float(e.pow(2).mean().sqrt()), max=float(e.abs().max()), ref_rms=float(ref.pow(2).mean().sqrt())); use.append(arm)
        except Exception as x: R["arms"][arm] = dict(start=False, error=f"{type(x).__name__}: {x}"[:200])
    g = R["arms"]["grouped"]["rmse"]
    for arm in use: R["arms"][arm]["rmse_x"] = round(R["arms"][arm]["rmse"] / g, 4)
    t0 = time.time()
    while time.time() - t0 < 1.0:                       # 热身：用读显存的真算子，至少 1 秒
        for _ in range(8): launch("grouped", c, 0)
        torch.cuda.synchronize()
    L = {}
    for arm in use:
        x, y = ev(), ev(); gate(1.0); x.record(); [launch(arm, c, j) for j in range(4)]; y.record(); y.synchronize(); L[arm] = max(1, min(24, round(a.sample_ms / (x.elapsed_time(y) / 4))))
    T, CK, gms, rot, bad, rr = {k: [] for k in use}, [], 8.0, 0, 0, random.Random(s["id"])
    for r in range(-2, a.rounds):                       # 前两轮不计
        order = use[:]; rr.shuffle(order)
        for tries in range(6):
            E = [ev() for _ in range(len(order) + 2)]; E[0].record(); gate(gms); t = time.perf_counter(); E[1].record()
            for i, arm in enumerate(order):
                for _ in range(L[arm]): launch(arm, c, rot); rot += 1
                E[i + 2].record()
            cpu = (time.perf_counter() - t) * 1e3; ck = clocks(); E[-1].synchronize(); spun = E[0].elapsed_time(E[1]); gms = min(400.0, max(2.0, 1.6 * cpu))
            if cpu < spun or r < 0: break               # 命令在空转结束前全部排好，量到的才是显卡时间
            bad += 1
        if r >= 0: CK.append(ck); [T[arm].append(E[i + 1].elapsed_time(E[i + 2]) / L[arm]) for i, arm in enumerate(order)]
    for arm in use: R["arms"][arm].update(ms=round(med(T[arm]), 5), p10=round(sorted(T[arm])[1], 5), p90=round(sorted(T[arm])[-2], 5), launches=L[arm], raw=[round(x, 5) for x in T[arm]])
    R["requeue"] = bad; R["clocks_busy"] = CK; put(R)
    b = R["arms"]; print(s["id"], f"grouped {b['grouped']['ms']:.3f} ms；自己比自己 {b['grouped']['ms']/b['grouped_again']['ms']:.3f}" if "grouped_again" in b else "", " | ".join(f"{k} {b['grouped']['ms']/v['ms']:.2f}×{'' if v['rmse_x'] < 1.2 and v['finite'] else ' 数值不对'}" if v["start"] else f"{k} 起不来" for k, v in b.items() if k not in ("grouped", "grouped_again")), flush=True)
