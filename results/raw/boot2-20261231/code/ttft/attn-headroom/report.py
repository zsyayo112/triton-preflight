#!/usr/bin/env python3
"""把原始记录汇总成一个 result.json 和一份简短的 result.md。只读原始记录，不重新测；没跑完也能出，会写明缺什么。"""
import argparse
import json
import os
import random

import common as C
from bench import geo

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--quiet", action="store_true", help="只写文件，不打印")
a = ap.parse_args()
P = lambda *x: os.path.join(a.out, *x)
load = lambda p: json.load(open(P(p))) if os.path.exists(P(p)) else None
CN = {"extend": "预填充 extend", "decode": "解码 decode", "decode_H": "解码 decode（另改每块查询头数）"}


def geo_ci(rs, n=2000):
    """几何平均的区间：每个形状各自按组重抽样取中位数，再合成。"""
    r = random.Random(0)
    out = sorted(geo([C.pct([g[r.randrange(len(g))] for _ in g], 50) for g in (x["ratio_groups"] for x in rs)]) for _ in range(n))
    return [out[int(0.025 * n)], out[int(0.975 * n) - 1]]


def table(rows, fam):
    by = {}
    for r in rows:
        if r["fam"] == fam and r["status"] != "no_default":
            by.setdefault(r["name"], []).append(r)
    res = []
    for nm, rs in by.items():
        ok = [r for r in rs if r["status"] == "ok"]
        row = {"name": nm, "cfg": rs[0]["cfg"], "aa": rs[0]["aa"], "shapes": len(rs), "shapes_ok": len(ok), "status": sorted({r["status"] for r in rs}), "why": next((r["why"] for r in rs if r.get("why")), None)}
        if ok:
            w = min(ok, key=lambda r: r["ratio"])
            row.update(geomean=geo([r["ratio"] for r in ok]), geomean_ci95=geo_ci(ok), worst={"shape": w["shape"], "ratio": w["ratio"], "ci95": w["ci95"]}, best=max(r["ratio"] for r in ok), slower_shapes=sum(r["ratio"] < 1 for r in ok),
                       strict=all(r["numeric"]["strict"] for r in ok), loose=all(r["numeric"]["loose"] for r in ok), discarded_groups=sum(r["discarded"] for r in ok), timing_valid=all(r["timing_valid"] for r in ok),
                       per_shape={r["shape"]: {"ratio": r["ratio"], "ci95": r["ci95"], "default_ms": r["default_ms"]["median"], "new_ms": r["new_ms"]["median"]} for r in ok})
        res.append(row)
    return sorted(res, key=lambda r: -(r.get("geomean") or 0) if r["shapes_ok"] == r["shapes"] else 1)


health, rows = load("health.json"), {s: C.rows(P(f"{s}.jsonl")) for s in ("compile", "follow", "screen", "tune", "test", "numeric", "cases", "sessions", "choices")}
ses = rows["sessions"][-1] if rows["sessions"] else {}
built = [r for r in rows["compile"] if r.get("cfg") and not r["key"].startswith("精测")]  # 参数组；不算默认参数和单列那组的预编译
smoke, notes, ans = any(s["smoke"] for s in rows["sessions"]), [], {}
num = {(r["fam"], r["name"], r["split"]): r for r in rows["numeric"]}


def real_err(fam, nm, split):
    r = num.get((fam, nm, split))
    if not r or not r["cases"]:
        return None
    m = lambda k: max(x.get(k, float("inf")) for x in r["cases"].values())
    return {"cases": len(r["cases"]), "max_err_ref": m("max_err_ref"), "max_err_ref_default": m("max_err_ref_default"), "max_diff_default": m("max_diff_default"), "strict": r["strict"], "loose": r["loose"]}


def add_err(fam, r, split):
    if r is not None:
        r["real_tensor_error"] = real_err(fam, r["name"], split)
    return r


for f in ("extend", "decode", "decode_H"):
    te, tu = table(rows["test"], f), table(rows["tune"], f)
    if not te and not tu:
        continue
    pick = lambda t, k: next((r for r in t if not r["aa"] and r.get(k) and r["shapes_ok"] == r["shapes"]), None)
    main, best = pick(te, "strict"), {}
    for r in rows["tune"]:  # 每个形状各挑最好的参数：开发集上挑的，偏乐观，只当「只调参数」的上限
        if r["fam"] == f and r["status"] == "ok" and r["numeric"]["loose"]:
            best[r["shape"]] = max(best.get(r["shape"], 0), r["ratio"])
    ans[f] = {"clear_headroom": bool(main and main["timing_valid"] and main["geomean"] >= 1.2 and main["geomean_ci95"][0] > 1.1), "test_strict": add_err(f, main, "test"), "test_loose": add_err(f, pick(te, "loose"), "test"),
              "noise_default_vs_default": next((r for r in te if r["aa"]), None) or next((r for r in tu if r["aa"]), None), "tune": [add_err(f, r, "dev") for r in tu], "per_shape_best_geomean_dev": geo(list(best.values())) if best else None}

# 离硬件上限多远：必须读写的字节 ÷ 实测读带宽，和必须做的乘加 ÷ 实测矩阵乘算力，取大的
gap, peak = {}, {}
if health:
    m = lambda *ks: max([v["median"] for k, v in health["limits"].items() if k in ks and v.get("median")], default=None)
    peak = {"read": m("vram_read_gb_s"), "matmul": m("matmul_fp16_tflops", "matmul_bf16_tflops"), "shader": m("fma_fp32_tflops", "fma_fp16_tflops")}


def floor(work):
    if not peak.get("read") or not peak.get("matmul"):
        return None
    f = {"bandwidth_floor_ms": work["bytes"] / peak["read"] / 1e6, "matmul_floor_ms": work["flops"] / peak["matmul"] / 1e9, "shader_floor_ms": work["flops"] / peak["shader"] / 1e9 if peak.get("shader") else None}
    return {**f, "floor_ms": max(f["bandwidth_floor_ms"], f["matmul_floor_ms"])}


for c in {c["shape"]: c for c in rows["cases"]}.values():
    f = floor(c["work"])
    if f:
        t = [r["default_ms"]["median"] for s in ("test", "tune", "screen") for r in rows[s] if r["shape"] == c["shape"] and r["status"] == "ok"]
        t = C.pct(t, 50) if t else c["rough_default_ms"]
        gap[c["shape"]] = {"default_ms": t, **f, "times_above_floor": t / f["floor_ms"]}
follow = [{**r, **(floor(r["work"]) or {} if "work" in r else {})} for r in rows["follow"]]
for r in follow:
    if r.get("ms") and r.get("floor_ms"):
        r["times_above_floor"] = r["ms"]["median"] / r["floor_ms"]
if smoke:
    notes.append("这是冒烟运行：只说明脚本能跑、数值核对能过，所有速度数字都不能用。")
if health and health["state"] != "ok" and not smoke:
    notes.append({"throttled": "体检时显卡在降频。", "old": "这张卡比 sm_80 老，Triton 用不上张量核。"}[health["state"]])
tele = [r for s in ("follow", "screen", "tune", "test") for r in rows[s] if r.get("status", "ok") == "ok" and "sm_mhz" in r]
miss = [n for k, n in (("sm_mhz", "核心频率"), ("mem_mhz", "显存频率"), ("temp_c", "温度")) if tele and all(r[k] is None for r in tele)]
if ses and ses["telemetry"] == "none":
    notes.append("这台机器读不到频率和温度（" + C.why_blind(ses, health) + "），照样测了，但没法判断有没有降频。新旧参数是穿插着成对测的，频率慢慢漂对加速比影响小；绝对毫秒数只能参考。")
elif miss:
    notes.append("读不到" + "、".join(miss) + "，照样测了；这几项在结果里记为空。")
notes += C.clock_note(tele)
if ses.get("tier") == "hour":
    ok = sum(r["ok"] for r in built)
    notes.append(f"限时档：最可能赢的参数先测，做到哪算哪。编好 {ok} 组，粗筛 {len({(r['fam'], r['name']) for r in rows['screen']})} 组。没找到空间不等于全扫也没有。")
if rows["cases"] and any(c["tensors"] == "synthetic" for c in rows["cases"]):
    notes.append("计时用的大形状来自真实请求，张量内容是按录下的标准差造的随机数（速度只由形状决定）；数值核对另用录下的真实张量。")
if no := {r["shape"]: r["why"] for s in ("screen", "tune", "test") for r in rows[s] if r.get("status") == "no_default"}:
    notes.append("**默认核在这张卡上起不来的形状**，没有基准，不比：" + "；".join(f"{k}：{v[:120]}" for k, v in no.items()))
todo = [s for s in ("compile", "follow", "screen", "tune", "test") if not rows[s]]
if todo:
    notes.append("还没跑：" + "、".join(todo))
out = {"device": health and health["device"] or ses.get("device"), "smoke": smoke, "notes": notes, "answer": ans, "health": health, "gap_to_hardware": gap, "follow_up": follow, "tier": ses.get("tier"), "dtype": ses.get("dtype"), "defaults": ses.get("defaults"), "kernels": ses.get("kernels"), "raw": rows}
C.save(P("result.json"), json.dumps(out, ensure_ascii=False))

L, d = [], out["device"] or {}
L.append(f"# 注意力算子提速摸底：{d.get('name')}\n")
L += [f"- {n}" for n in notes] + [""] * bool(notes)
L.append("## 结论\n")
for f, x in ans.items():
    r = x["test_strict"]
    if smoke:
        L.append(f"- {CN[f]}：冒烟跑通，不下结论。")
    elif r:
        L.append(f"- {CN[f]}：{'**有明显空间**' if x['clear_headroom'] else '没到「明显」的标准'}。只调参数，测试集快 {r['geomean']:.2f}×（95% 区间 {r['geomean_ci95'][0]:.2f}–{r['geomean_ci95'][1]:.2f}），"
                 f"最差的形状 {r['worst']['ratio']:.2f}×，{r['shapes']} 个形状里 {r['slower_shapes']} 个变慢。参数 `{r['name']}`。")
    else:
        L.append(f"- {CN[f]}：没有数值严格过关的参数组跑完测试集。")
L.append("\n判定标准：测试集几何平均 ≥1.20×，区间下限 >1.10，数值误差不大于默认。\n")
if health:
    lim = health["limits"]
    g = lambda k: f"{lim[k]['median']:.1f}" if lim.get(k, {}).get("median") else "没测到"
    L += ["## 机器\n", f"- {d['name']}，{d['arch']}，{d['memory_gb']} GB；驱动 {d['driver']}；torch {d['packages']['torch']}，triton {d['packages']['triton']}",
          f"- 实测：显存读 {g('vram_read_gb_s')} GB/s；矩阵乘 fp16 {g('matmul_fp16_tflops')}" + (f"、bf16 {g('matmul_bf16_tflops')}" if "matmul_bf16_tflops" in lim else "") + f" TFLOPS；普通乘加 fp32 {g('fma_fp32_tflops')} TFLOPS",
          f"- 算子用的精度：{health['dtype']}",
          "- 默认算子里的矩阵指令：" + "，".join(f"{k} {v['matrix']} 条" for k, v in health["native_asm"].items() if "matrix" in v), ""]
if ans:
    L.append("## 细数\n")
for f, x in ans.items():
    L.append(f"**{CN[f]}**，默认参数 `{(ses.get('defaults') or {}).get(f.split('_')[0])}`\n")
    lean = sorted({c["shape"] for c in rows["cases"] if c["default"] == "lean 内核" and c["shape"].startswith(f.split("_")[0])})
    if lean:
        L.append(f"- 这几个形状的「默认」是 lean 内核（批大小到 16，服务会自动换）：{'、'.join(lean)}")
    for k, t in (("noise_default_vs_default", "默认对默认（看噪声）"), ("test_strict", "测试集，数值严格过"), ("test_loose", "测试集，数值宽松过")):
        r = x[k]
        if r and r.get("geomean"):
            e = r.get("real_tensor_error")
            L.append(f"- {t}：`{r['name']}` {r['geomean']:.3f}×，最差 {r['worst']['ratio']:.3f}×（{r['worst']['shape']}），作废 {r['discarded_groups']} 组" + (f"；真实张量最大误差 {e['max_err_ref']:.2e}，默认 {e['max_err_ref_default']:.2e}" if e else ""))
    if x["per_shape_best_geomean_dev"]:
        L.append(f"- 每个形状各挑最好的参数（开发集上挑的，偏乐观）：{x['per_shape_best_geomean_dev']:.3f}×")
    L.append("")
if follow:
    from bench import FOLLOW

    L += ["## 长历史、短追问\n", "单列的一组，**形状和张量都是合成的**，不计入上面任何平均。批大小 1，只测默认算子，看耗时随新 token 数怎么变。每格是「耗时毫秒（是硬件下限的几倍）」。\n"]
    for m in dict.fromkeys(r["model"] for r in follow):
        rs = {(r["prefix"], r["new"]): r for r in follow if r["model"] == m}
        ps, ns = sorted({k[0] for k in rs}), sorted({k[1] for k in rs})
        cell = lambda r: "—" if not r or not r.get("ms") else f"{r['ms']['median']:.3f}" + (f"（{r['times_above_floor']:.0f}×）" if r.get("times_above_floor") else "")
        r0 = next((r for r in rs.values() if "default" in r), {"default": "没测成"})
        L += [f"**{FOLLOW[m][3]}**，默认参数 `{r0['default']}`\n", "| 前缀 \\ 新 token | " + " | ".join(map(str, ns)) + " |", "|" + "---|" * (len(ns) + 1)]
        L += [f"| {p} | " + " | ".join(cell(rs.get((p, n))) for n in ns) + " |" for p in ps]
        few, many = rs.get((ps[-1], ns[0])), rs.get((ps[-1], ns[-1]))
        if few and many and few.get("ms") and many.get("ms"):
            L.append(f"\n前缀 {ps[-1]}：新 token 从 {ns[0]} 个到 {ns[-1]} 个，活多了 {many['work']['flops'] / few['work']['flops']:.0f} 倍，耗时是 {many['ms']['median'] / few['ms']['median']:.1f} 倍。启动的程序数 {few['programs']} → {many['programs']}，这张卡有 {d.get('cores')} 个核心。\n")
if gap:
    v = sorted(gap.items(), key=lambda kv: -kv[1]["times_above_floor"])
    L += ["## 离硬件上限多远\n", "下限取两者较大的：必须读写的字节 ÷ 实测读带宽；必须做的乘加 ÷ 实测矩阵乘算力。\n"]
    L += [f"- {k}：默认 {x['default_ms']:.3f} ms，下限 {x['floor_ms']:.3f} ms，差 {x['times_above_floor']:.1f} 倍" for k, x in (v if len(v) <= 6 else v[:3] + v[-3:])]
    L.append("")
fail = [r for r in built if not r["ok"]] + [r for s in ("screen", "tune", "test") for r in rows[s] if r["status"] in ("failed", "discarded", "crashed")]
L.append(f"参数组：编译 {len(built)} 组，粗筛 {len(rows['screen'])} 项，精测 {len(rows['tune'])} 项，测试 {len(rows['test'])} 项；编译失败、跑不了、崩溃或作废 {len(fail)} 项，原因在 result.json。")
C.save(P("result.md"), "\n".join(L) + "\n")
if not a.quiet:
    print("\n".join(L))
