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
from cases import DTYPE, fma_chain, read_sum

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/health.json")
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--smoke", action="store_true", help="降频也照测，只验证能跑")
a = ap.parse_args()
dev = torch.device("cuda")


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
    """连着跑：垫约 20 毫秒（把核心和显存频率带起来）→ 计时约 10 毫秒 → 再垫一点。计时那段刚跑完、卡还在忙的时候读频率、温度和功耗。"""
    ev = lambda: torch.cuda.Event(enable_timing=True)
    for _ in range(2):
        launch()
    e0, e1 = ev(), ev()
    e0.record()
    launch()
    e1.record()
    e1.synchronize()
    k = max(1, min(200, round((3 if a.smoke else 10) / max(e0.elapsed_time(e1), 1e-3))))
    xs, st, bad = [], [], []
    while len(xs) < a.reps and len(bad) < 2 * a.reps:
        gpu.cool()
        th = gpu.thermal_us()
        e0, e1, e2 = ev(), ev(), ev()
        for _ in range(2 * k):
            launch()
        e0.record()
        for _ in range(k):
            launch()
        e1.record()
        for _ in range(max(1, k // 4)):
            launch()
        e2.record()
        e0.synchronize()
        s = C.at_end(gpu, e1, e2, time.time())
        e2.synchronize()
        why = C.bad_group(s, s, th, gpu.thermal_us())
        bad += [why] if why else []
        if why and not a.smoke:
            time.sleep(0.3)
            continue
        xs.append(amount * k / (e0.elapsed_time(e1) / 1e3) / unit)
        st.append(s)
    r = res[name] = {**(C.summ(xs) if xs else {"n": 0, "median": None}), "throttled": len(bad), "timing_valid": bool(xs) and not (a.smoke and bad), "samples": xs, "launches_per_sample": k}
    m = C.mix(st)
    r.update({x: m[x] for x in ("sm_mhz", "mem_mhz", "temp_c", "power_w", "power_limit_w", "throttle")})
    show = lambda x, u: "" if r[x] is None else f"  {u.format(r[x])}"
    print(f"  {label}：" + (f"{r['median']:.1f}（p10 {r['p10']:.1f}，p90 {r['p90']:.1f}）" + (show("sm_mhz", "核心 {:.0f} MHz") + show("mem_mhz", "显存 {:.0f} MHz") + show("temp_c", "{:.0f}°C") + show("power_w", "{:.0f} W") or "  忙时状态没读到")
                              + ("  顶到功耗上限" if "power_cap" in (r["throttle"] or []) or "sw_power_cap" in (r["throttle"] or []) else "") if xs else "一直在降频，没有可用数据") + (f"  降频 {len(bad)} 次" if bad else ""), flush=True)


n = min(256 * 2**20, int(C.vram()[1] * 0.3 // 4) // 2**20 * 2**20)  # 最多 1 GiB 的 fp32。按总量定，不按空闲定
if not a.smoke:
    C.room(12 * n, "量读写带宽")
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
# 显存频率上不去算降频，只对 NVIDIA 这么判；AMD 的只记下来
low = info["platform"] != "hip" and bool(mx and res["vram_read_gb_s"].get("mem_mhz") and res["vram_read_gb_s"]["mem_mhz"] < 0.9 * mx)
hot = any(r["throttled"] > a.reps // 2 for r in res.values())
state = "old" if not C.matrix_unit_ok(info) else "throttled" if low or hot else "ok"
C.save(a.out, json.dumps({"device": info, "vram": dict(zip(("free", "total", "driver_free"), C.vram())), "dtype": str(DTYPE).split(".")[-1], "telemetry": gpu.src, "telemetry_errors": gpu.err, "state": state, "smoke": a.smoke, "limits": res, "max_mem_mhz": mx, "native_asm": native, "gpu_after": s, "cooling_waits": gpu.waits,
           "time": time.strftime("%F %T")}, ensure_ascii=False, indent=1))
print({"ok": "体检通过，可以正式计时", "throttled": "显卡正在降频，不能正式计时", "old": "这张卡比 sm_80 老，Triton 用不上张量核，只能冒烟"}[state], flush=True)
sys.exit({"ok": 0, "throttled": 3, "old": 4}[state])
