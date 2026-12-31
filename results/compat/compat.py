#!/usr/bin/env python3
"""由封存的扫描记录生成五种 AMD 芯片的启动兼容性总表。只读记录，不重新编译，只需要 Python。

  python3 results/compat/compat.py            重新生成 compat.json 和 README.md 中的各表
  python3 results/compat/compat.py --check    只核对，不写文件：各表与记录一致，交叉核对全部通过

口径
  一次启动：内核名、参数类型、编译期常量、对齐属性和启动选项都相同的算同一次，只计一次。
  启动失败：共享内存超限或编译失败。自动调参会自行跳过的候选不算失败，单独计数。
  未截取：这一芯片的测试没有启动过该内核。它不表示该内核可以启动。
  只统计 SGLang 自带的内核；测试代码自己定义的内核、其他库的内核不计入。"""
import collections, glob, gzip, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__)); RAW = os.environ.get("COMPAT_RAW") or os.path.join(HERE, "..", "raw")
CHIPS = [("gfx942", "Instinct MI300X"), ("gfx950", "Instinct MI350X"), ("gfx1100", "Radeon PRO W7900"), ("gfx1151", "Strix Halo"), ("gfx1201", "Radeon RX 9070 XT")]
IMAGE, PUBLIC = "3.7.0+amd.rocm7.2.0.git89002410", "3.6.0"
SCANS = {IMAGE: ("官方 ROCm 7.2 镜像的 3.7.0", "scan-370amd-20270101"), PUBLIC: ("公开发布的 3.6.0", "scan-360-20270101")}  # Triton 版本: (表中的叫法, 记录所在的目录)
REDO, LATER = "scan-360-newer-20270101", (IMAGE, "3.8.0", "3.9.0")  # 3.6.0 上失败的启动，换用这三份重新编译
MORE = {"scan-360-20270101": ("scan-360-more-20270101",)}  # 补跑：扫描时因为前一个测试文件留下的环境变量，在导入时中断的文件
SLOW = "scan-unknown-20270101"  # 两遍扫描中编译超时的启动，放宽时限又编了一次
RECENT = {"gfx942": ("3.8.0", "scan-20261231", "gfx942-3.8.0"), "gfx950": ("3.9.0", "scan-20261231", "gfx950-3.9.0"), "gfx1100": ("3.9.0", "scan-390-20270101", "gfx1100"), "gfx1151": ("3.9.0", "scan-390-20270101", "gfx1151"),
          "gfx1201": ("3.9.0", "scan-20261231", "gfx1201-3.9.0")}  # 公开发布的更新版本上的扫描，逐次与 3.6.0 比较：(版本, 目录, 子目录)
OK, EDGE, MEM, COMP, NONE = "起得来", "压线", "起不来·内存", "起不来·编译", "没结论"  # 记录中的旧称，对照见 results/raw/README.md
WHY = [("缺少 aiter", r"aiter"), ("缺少其他 Python 库", r"No module named|cannot import name"), ("超过内存上限", r"内存超过"), ("需要真实显卡", r"no ROCm-capable device|HIP error|CUDA error|pinned")]  # 其余的需要读取真实的计算结果，离线时没有
ELSE = "需要真实的计算结果"

# 以下由人工对照 SGLang 1.0.1 源码整理，只覆盖启动失败的内核。每项：(类别, 直接原因, 服务在哪些芯片上会执行它, 哪些服务, 处理办法)
MEMORY, FP8, BUG, API = "共享内存超限", "编译失败：FP8 转换指令", "编译失败：编译器缺陷", "编译失败：缺少接口"
ALL, X950, NEVER = "全部", "gfx950", ""
CVT = "编译器无法为 RDNA 3 生成 FP8 转换指令，报错 Cannot select"; TEXT = "编译器前端不支持把字符串常量传给子函数"; PASS = "编译器优化该内核时报错退出"
DSA, M3 = "采用 DSA 稀疏注意力的模型（DeepSeek-V3.2、GLM-5 等）", "MiniMax-M3，且 KV 缓存以 FP8 保存；默认的 bf16 不受影响"
NEWER, IDLE, BF16 = "换用官方 ROCm 7.2 镜像的 Triton，或公开发布的 3.8.0 以上", "不需要处理", "KV 缓存保持默认的 bf16"
KNOWN = {
    "_lean_attention_decode_kernel": (MEMORY, "超出 512 字节；位置索引为 int64 时超出 1,024 字节", ALL, "选用 Triton 注意力后端的常规模型。Strix Halo 官方镜像的说明要求使用该后端；其他 ROCm 机器默认选用 aiter，不执行该内核", "设置 `SGLANG_DISABLE_LEAN_ATTENTION=1`，改用标准的解码内核。上游已合并的 #55295 在这些显卡上停用它，1.0.1 不含该修复"),
    "bmm_kernel_persistent": (MEMORY, "分块和流水线级数较大，64 KB 的共享内存不足", ALL, "启用确定性推理，且前向计算调用 `torch.bmm` 的模型，主要是采用 MLA 注意力的 DeepSeek 系列", "启动参数写死在源码中，没有设置可以改。MI300X 换用公开发布的 3.8.0 以上即可启动；三种 RDNA 芯片上还需要改小流水线级数，或不启用确定性推理"),
    "_decode_score_kernel": (FP8, CVT, ALL, M3, BF16),
    "_verify_score_kernel": (FP8, CVT, ALL, "启用投机解码的 " + M3, BF16),
    "_sparse_qk_index_gemma_rmsnorm_rope_cache_kernel": (FP8, CVT, ALL, M3, BF16),
    "set_mla_kv_buffer_fp8_quant_kernel": (FP8, CVT, ALL, DSA + "。SGLang 在 RDNA 3 上默认为它们选用 FP8 的 KV 缓存", "加 `--kv-cache-dtype bfloat16`，改用不做 FP8 转换的内核"),
    "_sparse_mla_fused_kernel": (BUG, TEXT, ALL, DSA, NEWER),
    "_sparse_mla_fwd_split_dim_kernel": (BUG, TEXT + "；它是自动调参的候选，但编译错误不会被跳过", ALL, DSA + "，提示词较长时", NEWER),
    "_sparse_mla_split_k_kernel": (BUG, PASS, ALL, DSA + "，且 KV 缓存以 FP8 保存。MI300X 默认使用 bf16，需手动指定 FP8 才会执行", NEWER),
    "_linear_k_group_partials": (BUG, PASS, ALL, "Inkling2 的 MoE 门控，专家采用量化权重时；在 MI300X 和 MI350X 上，注意力的动态卷积和未量化时的门控也会执行", NEWER),
    "_qk_gemma_norm_rope_kernel": (BUG, PASS, X950, "Qwen3-Next，SGLang 只在 MI350X 上启用该内核", NEWER),
    "_qsa_fused_kv_prepare": (BUG, PASS, NEVER, "AMD 上的服务不执行：仅由 FlashInfer 的解码路径调用，SGLang 只在部分 NVIDIA 显卡上启用该路径", IDLE),
    "_pack_kda_inputs": (BUG, "编译器前端不支持从元组中取出的整数", NEVER, "AMD 上的服务不执行：仅由 FlashInfer 的 KDA 预填充调用", IDLE),
    "speculative_sampling_classic_kernel": (BUG, PASS, NEVER, "实际模型不会触发：失败的只有词表大小为 3 的测试用例，其余启动均可编译", IDLE),
}
FAMILY = [  # 只为 MI350X 编写的四组内核，数量多、原因相近，各合并成一行：(显示的名称, 模块名, 内容同上)
    ("`moe/gluon_moe_gfx950/`", r"\.moe\.gluon_moe_gfx950\.", (API, "使用较新的 Gluon 接口，例如 `barrier` 和共享内存的 `gather`", X950, "MoE 层以 MXFP4 量化的 GLM 系列模型，并指定 `--moe-runner-backend gluon`", NEWER)),
    ("`moe/inkling2_experts_gluon`", r"\.moe\.inkling2_experts_gluon$", (API, "使用较新的 Gluon 接口，例如 `barrier`", X950, "专家采用 NVFP4 或 MXFP8 量化权重的 Inkling2", NEWER)),
    ("`attention/dsv4/`", r"\.attention\.dsv4\.", (API, "使用较新的接口，例如 `rint` 和 `scaled_upcast`", X950, "启用 FP4 索引器或压缩注意力的 DeepSeek-V4 系列", NEWER)),
    ("`attention/minimax_sparse/…/nvfp4_decode_gfx950`", r"\.nvfp4_decode_gfx950$", (API, "使用较新的 Gluon 接口，例如 `clamp`", X950, "KV 缓存以 NVFP4 保存的 MiniMax-M3 系列", NEWER)),
]

bad = lambda r: not r.get("skip") and r["verdict"] in (MEM, COMP)
name = lambda r: (r["kernel"], (r.get("case") or {}).get("module") or ""); ours = lambda r: name(r)[1].startswith("sglang.") and not name(r)[1].startswith("sglang.test.")


def about(kernel, module):
    """(显示的名称, 类别, 直接原因, 服务在哪些芯片上会执行它, 哪些服务, 处理办法)。没有整理过的，后五项是 None"""
    for n, p, info in FAMILY:
        if re.search(p, module): return (n, *info)
    return (f"`{kernel}`", *KNOWN.get(kernel, (None,) * 5))


def serves(kernel, module, gpu): on = about(kernel, module)[3]; return on == ALL or on == gpu


def lines(path):
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as h:
        for l in h:
            try: yield json.loads(l)
            except ValueError: pass  # 进程被终止时只写了半行


def files(pattern, log=False):
    "记录（log=False）或逐用例的流水（log=True）所在的文件"
    for f in sorted(glob.glob(os.path.join(RAW, pattern), recursive=True)):
        n = f.removesuffix(".gz")
        if n.endswith(".jsonl") and n.endswith(".log.jsonl") == log: yield f


ELSEWHERE = "由别的进程跑"  # 最慢的一个测试文件拆给几个进程同时编译，流水中这样标记不归本进程的用例


def scan(folder, gpu, chip=None, again=(SLOW,)):
    """{启动编号: 记录}、每个测试文件的情况、中断的用例按原因计数。again：编译超时的启动，到这些目录里找放宽时限以后的结论"""
    direct, tried, launches, tests, stop, cases = set(), set(), {}, collections.defaultdict(collections.Counter), collections.Counter(), {}
    all_ = lambda log=False: (f for d in (folder, *MORE.get(folder, ())) for f in files(f"{d}/{gpu}/*", log=log))
    for f in all_(log=True):
        for e in lines(f):
            if e.get("file"): tests[e["file"]]["打开"] = 1  # 有一个文件只有用例的流水，没有「打开」那一条
            if e["event"] != "test" or e.get("later") or e["outcome"] == ELSEWHERE: continue
            t, l = set(e.get("tried") or ()), set(e.get("launches") or ()); tried |= t; direct |= l - t
            if cases.get((e["file"], e["test"]), e)["outcome"] != "跑完" or (e["file"], e["test"]) not in cases: cases[e["file"], e["test"]] = e  # 同一个用例只计一次，优先取执行完的那次
    ran = {f for f, t in cases if t != "(导入)"}; cases = {k: e for k, e in cases.items() if k[1] != "(导入)" or k[0] not in ran}  # 补跑以后导入成功的，不再算导入失败
    for e in cases.values():
        tests[e["file"]].update({"用例": 1, e["outcome"]: 1, "启动": len(e.get("launches") or ()), "导入失败": e["test"] == "(导入)"})
        if e["outcome"] == "中断": stop[next((k for k, p in WHY if re.search(p, e.get("why") or "")), ELSE)] += 1
    more = {(r["triton"], r["was"]): r for d in again for f in files(f"{d}/*") for r in lines(f) if r["gpu"] == (chip or gpu) and r.get("was") and r["verdict"] != NONE}
    for f in all_():
        for r in lines(f):
            if not r["kernel"] or not ours(r): continue
            k = r.get("launch") or (r["kernel"], r["source"]); x = more.get((r["triton"], r.get("launch"))) if r["verdict"] == NONE else None
            if x: r.update({q: x[q] for q in ("verdict", "shared", "limit", "error")}, again=True)
            own = r["verdict"] == MEM or r["verdict"] == COMP and (r["error"] or "").startswith(("CompileTimeAssertionFailure", "PTXASError"))  # Triton 自动调参只跳过这两种，其他编译错误会直接抛出
            r["skip"] = own and r.get("launch") in tried - direct
            if k not in launches or launches[k]["verdict"] == NONE != r["verdict"]: launches[k] = r
    return launches, tests, stop


def cell(v):
    c = collections.Counter("候选" if r["skip"] else r["verdict"] for r in v)
    return dict(launches=len(v), memory=c[MEM], compile=c[COMP], unknown=c[NONE], skipped=c["候选"], shared=max((r["shared"] for r in v if r["shared"] is not None and not r["skip"]), default=None))


def show(cells):
    cells = [c for c in cells if c]
    if not cells: return "未截取"
    n, a, u = (sum(sum(c[k] for k in ks) for c in cells) for ks in (("memory", "compile"), ("launches",), ("unknown",)))
    return (f"**{n} / {a}**" if n else f"0 / {a}") + (f"（{u} 次无法判断）" if u else "")


def error(v):
    "最常见的报错：第一行，加上最里层的一句"
    e = collections.Counter((r["error"] or "").strip() for r in v if bad(r)).most_common(1)[0][0]; ls = [l.strip() for l in e.splitlines() if l.strip()]
    inner = next((l for l in reversed(ls) if re.search(r"(Error|Failure)\b.*[:(]", l)), ""); return ls[0][:200] + (f" …… {inner[-200:]}" if inner and inner != ls[0] else "")


def pool(*patterns, triton=None):
    out = {}
    for p in patterns:
        for f in files(p):
            for r in lines(f):
                if r.get("kernel") and r.get("launch") and r.get("triton") in (triton, r.get("triton") if triton is None else triton) and (not r.get("case") or ours(r)) and out.get(r["launch"], {"verdict": NONE})["verdict"] == NONE: out[r["launch"]] = r  # 同一次启动有几份记录时，用有结论的那份
    return out


def compare(got, old, size):
    """同一次启动在两份记录中的结论。(对方共几次, 两边都有结论几次, 其中一边无法判断几次, 编号不同但用例和结果都相同几次, 结论不一致的编号)。size：连共享内存的字节数一起比"""
    same = lambda r: (r["verdict"], r["shared"]) if size else r["verdict"]; hit = [k for k in got if k in old]; both = [k for k in hit if NONE not in (got[k]["verdict"], old[k]["verdict"])]
    left, extra = (collections.Counter((r["kernel"], r["source"], r["verdict"], r["shared"]) for k, r in a.items() if k not in b) for a, b in ((old, got), (got, old)))
    return len(old), len(both), len(hit) - len(both), sum((left & extra).values()), [k for k in both if same(got[k]) != same(old[k])]


def checks(got):
    out = []
    for g, c in CHIPS:
        for t, p, n, size in ((PUBLIC, f"scan-20261231/{g}-{PUBLIC}/*", "此前在另一台电脑上完成的扫描", True), (IMAGE, f"scan-image-20261231/{g}-{IMAGE}/*", "此前在另一台电脑上完成的部分扫描", True), (IMAGE, f"{REDO}/{g}.*", "表 5 中的重新编译", False)):
            old = pool(p, triton=t) if g in got.get(t, {}) else {}
            if old: out.append((f"{g}，{SCANS[t][0]}：{n}", *compare(got[t][g][0], old, size)))
    if "gfx1100" in got.get(PUBLIC, {}):
        for n, p in (("SGLang 自带测试", "upstream-tests-w7900-20261231/**/*"), ("边界附近的启动", "w7900-real-20261231/real-3.6.0*")): out.append((f"gfx1100，{SCANS[PUBLIC][0]}：W7900 实机，{n}", *compare(got[PUBLIC]["gfx1100"][0], pool(p), False)))
    return out


def recent(got):
    """公开发布的更新版本上的扫描，与 3.6.0 的扫描逐次比较。[(芯片, 产品, 版本, 测试文件数, 启动数, 没结论几次, 启动失败的内核, 两边都有结论的同一次启动, 由失败变为能启动, 由能启动变为失败的 [内核], 变成候选的几次, 只有这边失败的 [内核])]"""
    out = []
    for g, c in CHIPS:
        t, d, sub = RECENT[g]
        if g not in got or not os.path.isdir(os.path.join(RAW, d, sub)): continue
        a, (b, tests, _) = got[g][0], scan(d, sub, g, (REDO, f"{d}/again")); both = [k for k in a if k in b and NONE not in (a[k]["verdict"], b[k]["verdict"])]
        down = [a[k]["kernel"] for k in both if bad(b[k]) and not bad(a[k])]; lost = sorted({name(r) for r in b.values() if bad(r)})
        out.append((g, c, t, sum(not k.endswith("/test_rope.py") for k in tests), len(b), sum(r["verdict"] == NONE for r in b.values()), lost, len(both), sum(bad(a[k]) and not bad(b[k]) for k in both), down, sum(b[k]["skip"] and a[k]["verdict"] in (OK, EDGE) for k in both)))
    return out


def later(got):
    """3.6.0 上启动失败的那些启动，参数不变，换用更新的 Triton 重新编译。({(内核, 模块): {版本: [能启动, 共几次]}}, 缺了几次)"""
    out, seen = collections.defaultdict(lambda: {t: [0, 0] for t in LATER}), {}
    for f in files(f"{REDO}/*"):
        for r in lines(f):
            g, t, k = r["gpu"], r["triton"], r.get("was")
            if t not in LATER or g not in got or k not in got[g][0] or not bad(got[g][0][k]) or seen.get((g, t, k), NONE) != NONE: continue  # 编译超时的，放宽时限又编过一遍，用有结论的那次
            seen[g, t, k] = r["verdict"]
    for (g, t, k), v in seen.items(): c = out[name(got[g][0][k])][t]; c[1] += v != NONE; c[0] += v in (OK, EDGE)
    return dict(out), sum(map(bad, (r for v in got.values() for r in v[0].values()))) * len(LATER) - sum(v != NONE for v in seen.values())


def moved(got):
    """两份 Triton 上都截取到、且都有结论的同一次启动：(共几次, 由失败变为能启动, 由能启动变为失败的 [(芯片, 内核)], 由能启动变为超限、但属于自动调参候选的 [(芯片, 内核)])"""
    n, up, down, cand = 0, 0, [], []
    for g, _ in CHIPS:
        if not all(g in got.get(t, {}) for t in SCANS): continue
        a, b = got[PUBLIC][g][0], got[IMAGE][g][0]
        for k in a.keys() & b.keys():
            x, y = a[k], b[k]
            if NONE in (x["verdict"], y["verdict"]): continue
            n += 1; f, h = bad(x), bad(y); up += f and not h
            if h and not f: down.append((g, x["kernel"]))
            if x["verdict"] in (OK, EDGE) and y["skip"]: cand.append((g, x["kernel"]))
    return n, up, down, cand


def build(folder):
    got = {g: scan(folder, g) for g, _ in CHIPS if os.path.isdir(os.path.join(RAW, folder, g))}; by = {g: collections.defaultdict(list) for g in got}
    for g in got:
        for r in got[g][0].values(): by[g][name(r)].append(r)
    rows = [dict(kernel=k, module=m, cells={g: cell(by[g][k, m]) if by[g].get((k, m)) else None for g in got}, errors={g: error(by[g][k, m]) for g in got if any(map(bad, by[g].get((k, m), ())))}) for k, m in sorted(set().union(*by.values()), key=str)]
    total = []
    for g, c in CHIPS:
        if g not in got: continue
        launches, tests, stop = got[g]; s = lambda k: sum(f[k] for f in tests.values()); lost = [k for k, v in by[g].items() if any(map(bad, v))]
        total.append(dict(gpu=g, card=c, limit=max((r["limit"] for r in launches.values() if r["limit"]), default=0), files=s("打开"), imported=sum(f["打开"] and not f["导入失败"] for f in tests.values()), with_launches=sum(f["启动"] > 0 for f in tests.values()), cases=s("用例"), finished=s("跑完"), skipped_cases=s("跳过"), rejected=s("启动被拒"), stopped=s("中断"), why=dict(stop.most_common()),
                          kernels=len(by[g]), launches=len(launches), bad_kernels=len(lost), bad_served=sum(serves(*k, g) for k in lost), memory=sum(not r["skip"] and r["verdict"] == MEM for r in launches.values()), compile=sum(not r["skip"] and r["verdict"] == COMP for r in launches.values()), unknown=sum(r["verdict"] == NONE for r in launches.values()), candidates=sum(r["skip"] for r in launches.values())))
    return got, rows, total


def table(head, body): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in body)])


def failing(rows):
    "启动失败的内核，按类别排好；MI350X 专用的几组各合并成一项。[(说明, [行])]"
    order, out = [MEMORY, FP8, BUG, API, None], {}
    for r in rows:
        if r["errors"]: out.setdefault(about(r["kernel"], r["module"]), []).append(r)
    return sorted(out.items(), key=lambda x: (order.index(x[0][1]), x[0][3] == NEVER, -sum(c is not None for c in x[1][0]["cells"].values()), x[0][0]))


def tables(data, new, cross, ahead):
    many = lambda k, v: k[0] + (f"，{len(v)} 个内核" if len(v) > 1 else ""); T, todo = {}, "**未整理**"; todo_if = lambda x: todo if x is None else x
    chips = [f"{g}<br>{c}" for g, c in CHIPS]; lost = {t: failing(rows) for t, (_, rows, _) in data.items()}
    T["表 1"] = table(["Triton", "芯片", "代表产品", "截取到的内核", "截取到的启动", "启动失败的内核", "其中服务会执行的", "共享内存超限的启动", "编译失败的启动", "无法判断的启动"],
                     [[SCANS[t][0], x["gpu"], x["card"], x["kernels"], f"{x['launches']:,}", f"**{x['bad_kernels']}**", f"**{x['bad_served']}**", x["memory"], x["compile"], x["unknown"]] for t, (_, _, total) in data.items() for x in total])
    for n, t in (("表 2", IMAGE), ("表 3", PUBLIC)):
        T[n] = table(["内核", "类别", *chips], [[many(k, v), todo_if(k[1]), *(show([r["cells"].get(g) for r in v]) for g, _ in CHIPS)] for k, v in lost.get(t, ())])
    union = dict.fromkeys(k for _, rows, _ in data.values() for k, _ in failing(rows))
    T["表 4"] = table(["内核", "直接原因", "哪些服务会执行", "处理办法"], [[k[0], todo_if(k[2]), todo_if(k[4]), todo_if(k[5])] for k in sorted(union, key=lambda k: ([MEMORY, FP8, BUG, API, None].index(k[1]), k[3] == NEVER, k[0]))])

    def again(v, t):
        p, n = (sum(new.get((r["kernel"], r["module"]), {}).get(t, (0, 0))[i] for r in v) for i in (0, 1)); return f"**{p} / {n}**" if n and p == n else f"{p} / {n}"
    T["表 5"] = table(["内核", "类别", *(SCANS[t][0] if t == IMAGE else f"公开发布的 {t}" for t in LATER)], [[many(k, v), todo_if(k[1]), *(again(v, t) for t in LATER)] for k, v in lost.get(PUBLIC, ())])
    T["表 6"] = table(["芯片", "代表产品", "公开发布的 Triton", "运行的测试文件", "截取到的启动", "启动失败的内核", "与 3.6.0 两边都有结论的同一次启动", "由失败变为能启动", "由能启动变为失败"],
                     [[g, c, t, n, f"{m:,}" + (f"（{u} 次无法判断）" if u else ""), f"**{len(lost)}**", f"{both:,}", up, f"**{len(down)}**"] for g, c, t, n, m, u, lost, both, up, down, _ in ahead])
    T["表 7"] = table(["核对对象", "对方的启动数", "两边都有结论的同一次启动", "有一边无法判断", "只是编号不同", "结论不一致"], [[n, f"{a:,}", f"{b:,}", u, c, len(d)] for n, a, b, u, c, d in cross])
    T["表 8"] = table(["Triton", "芯片", "打开的测试文件", "成功导入", "有启动的文件", "用例", "执行完", "因启动失败而中止", "因其他原因中断", "跳过"],
                     [[SCANS[t][0], x["gpu"], x["files"], x["imported"], x["with_launches"], f"{x['cases']:,}", f"{x['finished']:,}", x["rejected"], f"{x['stopped']:,}（" + "，".join(f"{k} {v}" for k, v in x["why"].items()) + "）", f"{x['skipped_cases']:,}"] for t, (_, _, total) in data.items() for x in total])
    return T, [k for k in union if k[1] is None]


def claims(data, cross, got, ahead=()):
    """本页和仓库主说明中引用的数：(说的是什么, 原句, 记录中的数, 在不在本页)。原句中的 □ 是一个数"""
    x = {(t, c["gpu"]): c for t, (_, _, total) in data.items() for c in total}; served = lambda t, *gs: [x[t, g]["bad_served"] if (t, g) in x else None for g in gs]; rdna = ("gfx1100", "gfx1151", "gfx1201")
    only950 = sum(len(v) for k, v in failing(data[PUBLIC][1]) if k[1] == API) if PUBLIC in data else None; real = sum(c[2] for c in cross if "实机，SGLang 自带测试" in c[0])
    body = {r["kernel"]: r for r in data[IMAGE][1]} if IMAGE in data else {}; count = lambda k, *ks, gs=None: sum(sum((body.get(k, {}).get("cells", {}).get(g) or {}).get(q, 0) for q in ks) for g in (gs or [g for g, _ in CHIPS]))
    both, up, down, cand = moved(got); slow = [r for v in got.values() for g in v.values() for r in g[0].values() if r.get("again") or r["verdict"] == NONE and "超时" in (r["error"] or "")]
    page = [("官方镜像，64 KB 的三种芯片各有几个", "服务会执行的内核分别有 □、□ 和 □ 个启动失败", served(IMAGE, *rdna)),
            ("3.6.0，MI300X 和三种 RDNA 芯片各有几个", "失败的内核增加到 □、□、□ 和 □ 个", served(PUBLIC, "gfx942", *rdna)),
            ("3.6.0，MI350X 有几个，其中只为它编写的有几个", "MI350X 上有 □ 个，其中 □ 个只为该芯片编写", served(PUBLIC, "gfx950") + [only950]),
            ("两份 Triton 上同一次启动的变化", "两份 Triton 上都有结论的同一次启动共 □ 次，由启动失败变为能启动的有 □ 次，由能启动变为启动失败的有 □ 次", [f"{both:,}", up, len(down)]),
            ("换用镜像的 Triton 以后变成超限候选的", "`_gqa_share_sparse_decode_kernel_impl` 的 □ 次启动由能够启动变为超出上限（RX 9070 XT □ 次，MI350X □ 次）", [sum(k == "_gqa_share_sparse_decode_kernel_impl" and g in x for g, k in cand) for x in (("gfx1201", "gfx950"), ("gfx1201",), ("gfx950",))]),
            ("与 W7900 实机核对的启动数", "自带测试中两边相同的 □ 次启动结论全部一致", [f"{real:,}"]),
            ("编译超时后重新编译的", "用满时限的启动共有 □ 次，放宽时限重新编译，□ 次得到结论；其余 □ 次使用", [len(slow), sum(bool(r.get("again")) for r in slow), sum(r["verdict"] == NONE for r in slow)]),
            ("停用 Lean 之后所用的两个内核，五种芯片共截取几次、失败几次", "`_fwd_kernel_stage2`，五种芯片共截取到 □ 次启动，失败 □ 次", [sum(count(k, *q) for k in ("_fwd_grouped_kernel_stage1", "_fwd_kernel_stage2")) for q in (("launches",), ("memory", "compile"))]),
            ("改用 bf16 之后所用的内核，五种芯片共截取几次、失败几次", "`set_mla_kv_buffer_kernel`，五种芯片共截取到 □ 次启动，失败 □ 次", [count("set_mla_kv_buffer_kernel", "launches"), count("set_mla_kv_buffer_kernel", "memory", "compile")])]
    part = {g: round(100 * both / len(got[PUBLIC][g][0])) for g, _, _, _, _, _, _, both, *_ in ahead if g in rdna}; share = [part.get("gfx1201"), part.get("gfx1100") if part.get("gfx1100") == part.get("gfx1151") else None]
    now = {g: (n, sorted(k for k, _ in lost)) for g, _, _, n, _, _, lost, *_ in ahead if g in rdna}; two = ["_lean_attention_decode_kernel", "bmm_kernel_persistent"]; same = lambda i: next(iter({str(v[i]) for v in now.values()}), None) if len(now) == 3 and len({str(v[i]) for v in now.values()}) == 1 else None
    page += [("公开发布的 3.9.0，三种 RDNA 芯片各剩几个", "三种 RDNA 芯片上启动失败的内核都只剩 □ 个，均为共享内存超限", [2 if same(1) == str(two) else same(1)]), ("公开发布的 3.9.0，三种 RDNA 芯片运行的测试文件", "三种 RDNA 芯片运行了同一组共 □ 个测试文件", [same(0)]),
             ("公开发布的 3.9.0，三种 RDNA 芯片各覆盖 3.6.0 扫描中几成的启动", "只覆盖 3.6.0 扫描中约 □% 的启动，另外两种芯片约为 □%", share)]
    home = [("主说明，公开发布的 3.9.0，两种没有官方镜像的芯片各剩几个", "改用公开发布的 3.9.0 后各剩 □ 个", [2 if same(1) == str(two) else same(1)]), ("主说明，官方镜像，四种芯片各有几个", "在 MI300X、W7900、Strix Halo 和 RX 9070 XT 上分别有 □、□、□ 和 □ 个启动失败", served(IMAGE, "gfx942", *rdna)),
            ("主说明，3.6.0，五种芯片各有几个", "RX 9070 XT）上分别有 □、□、□、□ 和 □ 个启动失败", served(PUBLIC, "gfx942", "gfx950", *rdna)),
            ("主说明，与 W7900 实机核对的启动数", "自带测试中两边相同的 □ 次启动结论全部一致", [f"{real:,}"])]
    on942 = [k for k, r in body.items() if any((r["cells"].get("gfx942") or {}).get(q) for q in ("memory", "compile")) and serves(k, r["module"], "gfx942")]
    wrong = [] if served(IMAGE, "gfx950") == [0] and on942 == ["bmm_kernel_persistent"] else [f"开头一段写官方镜像上 MI350X 没有、MI300X 只有 bmm_kernel_persistent，记录中是 {served(IMAGE, 'gfx950')} 个和 {on942}"]
    wrong += [f"第 5 节说变成超限候选的只有一个内核，记录中还有 {sorted({k for _, k in cand})}"] if {k for _, k in cand} - {"_gqa_share_sparse_decode_kernel_impl"} else []
    stuck = [(t, g, k) for t, v in got.items() for g in v for k, r in v[g][0].items() if r["verdict"] == NONE]  # 正文写：没有编译完成的都在三种 RDNA 芯片的 3.6.0 上，换用镜像的 Triton 都能启动
    left = [(t, g, k) for t, g, k in stuck if t != PUBLIC or g not in rdna or got.get(IMAGE, {}).get(g, ({},))[0].get(k, {}).get("verdict") not in (OK, EDGE)]; wrong += [f"没有编译完成的启动中有 {len(left)} 次与第 6 节的说法不符，例如 {left[0]}"] if left else []
    return [(*c, True) for c in page] + [(*c, False) for c in home], wrong


def pattern(q): return re.compile(r"\s*".join(r"(\d[\d,]*)" if c == "□" else re.escape(c) for c in q if c != " "))  # 不管空格


def says(text, data, cross, got, ahead):
    """正文中的数，逐句与记录核对。返回对不上的"""
    todo, out = claims(data, cross, got, ahead); main = os.path.join(HERE, "..", "..", "README.md"); main = open(main, encoding="utf-8").read() if os.path.exists(main) else None
    for n, q, want, here in todo:
        if not here and main is None: continue
        m = pattern(q).search(text if here else main)
        if not m: out.append(f"没有找到这句话：{n}")
        elif list(m.groups()) != [str(w) for w in want]: out.append(f"{n}：记录是 {'、'.join(map(str, want))}，正文写的是 {'、'.join(m.groups())}")
    return out


MARK = lambda k: re.compile(rf"(<!-- {k} 由 compat\.py 生成 -->\n).*?(\n<!-- {k} 结束 -->)", re.S)


def main():
    data = {t: build(d) for t, (_, d) in SCANS.items()}; data = {t: v for t, v in data.items() if v[0]}; got = {t: v[0] for t, v in data.items()}
    new, short = later(got.get(PUBLIC, {})); cross = checks(got); ahead = recent(got.get(PUBLIC, {})); T, todo = tables(data, new, cross, ahead); page = os.path.join(HERE, "README.md"); wrong = []
    out = dict(made_by="results/compat/compat.py", sglang="1.0.1", scans=[dict(triton=t, raw=SCANS[t][1], chips=total, kernels=rows) for t, (_, rows, total) in data.items()], newer=[dict(kernel=k, module=m, **{t: dict(starts=p, launches=n) for t, (p, n) in v.items()}) for (k, m), v in sorted(new.items())], recent=[dict(gpu=g, triton=t, files=n, launches=m, unknown=u, bad_kernels=[k for k, _ in lost], same_launch=both, fixed=up, broken=down, became_candidates=w) for g, _, t, n, m, u, lost, both, up, down, w in ahead], checks=[dict(name=n, records=a, same_launch=b, one_unknown=u, same_except_id=c, different=len(d)) for n, a, b, u, c, d in cross])
    text = open(page, encoding="utf-8").read() if os.path.exists(page) else "\n\n".join(f"**{k}**\n\n<!-- {k} 由 compat.py 生成 -->\n\n<!-- {k} 结束 -->" for k in T)
    made = text
    for k, v in T.items():
        if not MARK(k).search(made): wrong.append(f"README.md 中没有 {k}")
        made = MARK(k).sub(lambda m: m[1] + v + m[2], made)
    if "--check" in sys.argv:
        if made != text: wrong.append("README.md 中的表与记录不一致，重新运行 compat.py")
        if json.load(open(os.path.join(HERE, "compat.json"), encoding="utf-8")) != json.loads(json.dumps(out)): wrong.append("compat.json 与记录不一致")
    else:
        open(page, "w", encoding="utf-8").write(made); json.dump(out, open(os.path.join(HERE, "compat.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wrong += says(made, data, cross, got, ahead) + [f"{g}，{t}：有 {len(down)} 次由能启动变为失败，例如 {down[0]}；第 5 节写的是 0 次" for g, _, t, *_, down, _ in ahead if down]
    wrong += [f"{SCANS[t][0]}：只有 {len(got.get(t, {}))} 种芯片的记录" for t in SCANS if len(got.get(t, {})) != len(CHIPS)] + [f"没有整理原因：{k[0]}" for k in todo] + [f"{n}：{len(d)} 次结论不一致" for n, *_, d in cross if d]
    if short: wrong.append(f"换版本重新编译的记录缺 {short} 次，或者没有结论")
    for t, (_, _, total) in data.items():
        for x in total: print(f"{SCANS[t][0]}  {x['gpu']:8} 内核 {x['kernels']}，启动 {x['launches']:,}，启动失败的内核 {x['bad_kernels']}，其中服务会执行的 {x['bad_served']}（共享内存超限 {x['memory']} 次，编译失败 {x['compile']} 次，无法判断 {x['unknown']} 次）")
    n, up, down, cand = moved(got); print(f"两份 Triton 上都有结论的同一次启动 {n:,}，由失败变为能启动 {up}，由能启动变为失败 {len(down)} {dict(collections.Counter(down)) or ''}；变成会被跳过的候选 {dict(collections.Counter(cand))}")
    for g, _, t, n, m, u, lost, both, up, down, w in ahead: print(f"公开发布的 {t}  {g:8} 测试文件 {n}，启动 {m:,}（无法判断 {u} 次），启动失败的内核 {len(lost)} {[k for k, _ in lost]}；与 3.6.0 两边都有结论的同一次启动 {both:,}，由失败变为能启动 {up}，由能启动变为失败 {len(down)}，变成会被跳过的候选 {w}")
    for n, a, b, u, c, d in cross: print(f"{n}：两边都有结论的同一次启动 {b:,} / {a:,}，一边无法判断 {u}，只是编号不同 {c}，不一致 {len(d)}")
    print("\n".join("不一致  " + w for w in wrong) or "全部一致"); return bool(wrong)


if __name__ == "__main__": sys.exit(main())
