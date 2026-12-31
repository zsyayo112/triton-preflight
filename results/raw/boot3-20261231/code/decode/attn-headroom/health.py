#!/usr/bin/env python3
"""机器体检：显卡型号、驱动、torch 和 triton 版本；实测显存带宽、fp16 矩阵乘算力、普通着色单元算力；
再看默认算子在这台机器上编译出来有没有用上矩阵指令。结果写 health.json。

不用厂家标称值：功耗墙会让频率远低于标称。每项都记当时的频率、温度和降频原因，读不到记 null。
退出码：0 可以正式计时；3 正在降频；4 卡太老，只能冒烟。
"""
import argparse
import json
import os
import sys
import time

import torch
import triton
import triton.language as tl

import common as C
from cases import DTYPE

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/health.json")
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--smoke", action="store_true", help="降频也照测，只验证能跑")
a = ap.parse_args()
dev = torch.device("cuda")


@triton.jit
def read_sum(X, OUT, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """只读不写：每块流式读 ITERS×BLOCK 个 fp32 求和。"""
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    base = pid * BLOCK * ITERS
    for i in range(ITERS):
        acc += tl.load(X + base + i * BLOCK + tl.arange(0, BLOCK))
    tl.store(OUT + pid, tl.sum(acc, 0))


@triton.jit
def fma_chain(OUT, seed, BLOCK: tl.constexpr, ITERS: tl.constexpr, HALF: tl.constexpr):
    """不碰显存的乘加链：每个元素每轮 4 个首尾相接的乘加。"""
    pid = tl.program_id(0)
    x = tl.arange(0, BLOCK).to(tl.float32) * 1e-3 + seed
    if HALF:
        x = x.to(tl.float16)
        m, c = tl.full([BLOCK], 0.999, tl.float16), tl.full([BLOCK], 0.001, tl.float16)
    else:
        m, c = tl.full([BLOCK], 0.999, tl.float32), tl.full([BLOCK], 0.001, tl.float32)
    for _ in range(ITERS):
        x = tl.math.fma(x, m, c)
        x = tl.math.fma(x, m, c)
        x = tl.math.fma(x, m, c)
        x = tl.math.fma(x, m, c)
    tl.store(OUT + pid, tl.sum(x.to(tl.float32), 0))


info, gpu, res = C.device(), C.Gpu(), {}
p = info["packages"]
print(f"{info['name']}（{info['arch']}，{info['cores']} 个核心单元，{info['memory_gb']} GB）  驱动 {info['driver']}  {'ROCm' if info['platform'] == 'hip' else 'CUDA'} {info['runtime']}")
print(f"torch {p['torch']}  triton {p['triton']}  numpy {p['numpy']}  Python {info['python']}  CPU 可用 {info['cpus_usable']} 核  算子精度 {str(DTYPE).split('.')[-1]}  状态读取：{gpu.src}" + (f"（{'；'.join(gpu.err)}）" if gpu.src == "none" else ""), flush=True)


def bench(name, launch, amount, unit, label):
    try:
        measure(name, launch, amount, unit, label)
    except Exception as e:  # noqa: BLE001
        res[name] = {"n": 0, "median": None, "throttled": 0, "timing_valid": False, "error": f"{type(e).__name__}: {e}"[:300]}
        print(f"  {label}：测不了，{res[name]['error'][:120]}", flush=True)


def measure(name, launch, amount, unit, label):
    for _ in range(3):
        launch()
    torch.cuda.synchronize()
    xs, st, bad = [], [], []
    while len(xs) < a.reps and len(bad) < 2 * a.reps:
        gpu.cool()
        th = gpu.thermal_us()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        launch()  # 先垫一次，把频率拉起来
        e0.record()
        launch()
        e1.record()
        s = gpu.snap()
        e1.synchronize()
        why = C.bad_group(s, s, th, gpu.thermal_us())
        bad += [why] if why else []
        if why and not a.smoke:
            time.sleep(0.3)
            continue
        xs.append(amount / (e0.elapsed_time(e1) / 1e3) / unit)
        st.append(s)
    r = res[name] = {**(C.summ(xs) if xs else {"n": 0, "median": None}), "throttled": len(bad), "timing_valid": bool(xs) and not (a.smoke and bad), "samples": xs}
    for k in ("sm_mhz", "mem_mhz", "temp_c"):
        v = [s[k] for s in st if s.get(k) is not None]
        r[k] = C.pct(v, 50) if v else None
    print(f"  {label}：" + (f"{r['median']:.1f}（p10 {r['p10']:.1f}，p90 {r['p90']:.1f}）  核心 {r['sm_mhz']} MHz  显存 {r['mem_mhz']} MHz  {r['temp_c']}°C" if xs else "一直在降频，没有可用数据") + (f"  降频 {len(bad)} 次" if bad else ""), flush=True)


free = torch.cuda.mem_get_info()[0]
n = min(256 * 2**20, int(free * 0.3 // 4) // 2**20 * 2**20)  # 最多 1 GiB 的 fp32
x = torch.ones(n, dtype=torch.float32, device=dev)
B, IT = 512, 256
progs = n // (B * IT)
out = torch.empty(max(progs, 4096), dtype=torch.float32, device=dev)
bench("vram_read_gb_s", lambda: read_sum[(progs,)](x, out, BLOCK=B, ITERS=IT, num_warps=4), progs * B * IT * 4, 1e9, "显存读带宽 GB/s")
y = torch.empty_like(x)
bench("vram_copy_rw_gb_s", lambda: y.copy_(x), n * 4 * 2, 1e9, "显存复制带宽（读加写）GB/s")
del y, x
torch.cuda.empty_cache()
for dt in dict.fromkeys((torch.float16, DTYPE)):  # 算子用哪种精度，就把哪种也测了
    q, w = torch.randn(4096, 4096, device=dev, dtype=dt), torch.randn(4096, 4096, device=dev, dtype=dt)
    o, nm = torch.empty_like(q), "fp16" if dt == torch.float16 else "bf16"
    bench(f"matmul_{nm}_tflops", lambda: torch.matmul(q, w, out=o), 2 * 4096**3, 1e12, f"{nm} 矩阵乘 TFLOPS")
    del q, w, o
for half, nm in ((False, "fma_fp32_tflops"), (True, "fma_fp16_tflops")):
    blk, it, pr = 1024, 512, 64 * max(8, info["cores"])
    grid_out = torch.empty(pr, dtype=torch.float32, device=dev)
    bench(nm, lambda: fma_chain[(pr,)](grid_out, 0.5, BLOCK=blk, ITERS=it, HALF=half, num_warps=8), pr * blk * it * 4 * 2, 1e12, f"普通乘加 {'fp16' if half else 'fp32'} TFLOPS")

import asm_count  # noqa: E402  放在后面：它要先编译几个内核

native = asm_count.native()
for k, v in native.items():
    print(f"  默认算子 {k}：矩阵指令 {v['matrix']} 条，普通乘加 {v['fma']} 条（静态条数）" if "error" not in v else f"  默认算子 {k}：看不了，{v['error']}")

mx, s = gpu.max_mem_mhz(), gpu.snap()
low = bool(mx and res["vram_read_gb_s"].get("mem_mhz") and res["vram_read_gb_s"]["mem_mhz"] < 0.9 * mx)
hot = any(r["throttled"] > a.reps // 2 for r in res.values())
state = "old" if not C.matrix_unit_ok(info) else "throttled" if low or hot else "ok"
C.save(a.out, json.dumps({"device": info, "dtype": str(DTYPE).split(".")[-1], "telemetry": gpu.src, "telemetry_errors": gpu.err, "state": state, "smoke": a.smoke, "limits": res, "max_mem_mhz": mx, "native_asm": native, "gpu_after": s, "cooling_waits": gpu.waits,
           "time": time.strftime("%F %T")}, ensure_ascii=False, indent=1))
print({"ok": "体检通过，可以正式计时", "throttled": "显卡正在降频，不能正式计时", "old": "这张卡比 sm_80 老，Triton 用不上张量核，只能冒烟"}[state], flush=True)
sys.exit({"ok": 0, "throttled": 3, "old": 4}[state])
