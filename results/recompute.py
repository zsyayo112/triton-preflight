#!/usr/bin/env python3
"""从封存的原始记录重新计算各份说明里的评测数字，任何一个不一致就报错，退出码非零。只需要 Python，不需要显卡，不使用本仓库的其他代码。

  python results/recompute.py

判定以真实显卡为准：实际提交启动，被 Triton 拒绝即为启动失败，没有报错即为能启动；预检一侧只用「共享内存用量」和上限比较。
同一次启动的认定：内核名、参数类型、编译期常量、对齐属性、启动选项五项全部相同。
原始记录沿用旧称，对照表见 results/raw/README.md：体检 = 预检，起得来 / 起不来 = 能启动 / 启动失败，对错 = 数值正确性检查。"""
import collections, csv, glob, hashlib, json, math, os, random, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__)); RAW, TRUTH, FAULTS = os.path.join(HERE, "raw"), os.path.join(HERE, "truth"), os.path.join(HERE, "..", "faults")
J = lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False)
bad = 0


def lines(*pats):
    for p in pats:
        for f in sorted(glob.glob(os.path.join(RAW, p))):
            if ".log." in f: continue
            for l in open(f, encoding="utf-8"):
                try: yield json.loads(l)
                except ValueError: pass  # 被杀掉的进程会留下半行


def key(r, loose=False):
    """loose：跨 Triton 版本对照时用。新版本会多贴一些自己的标记，只留对齐这一类"""
    c = r["case"]; at = c["attrs"]
    if loose: at = [x for x in ([i, [y for y in v if y[0] == "tt.divisibility"]] for i, v in at) if x[1]]
    return c["name"], J(c["signature"]), J(sorted(map(J, c["constexprs"]))), J(sorted(map(J, at))), J(c["opts"])


def load(*pats, loose=False):
    """不同的启动 → 一条记录。同一次启动有几条时，留有结论的"""
    out = {}
    for r in lines(*pats):
        if not r.get("case") or "verdict" not in r: continue
        k = key(r, loose)
        if k not in out or "没结论" in out[k]["verdict"]: out[k] = r
    return out


def need(r):
    """真卡报错原文里的「要多少、上限多少」；不是内存的错就是 None"""
    m = re.search(r"Required: (\d+), Hardware limit: (\d+)", r.get("error") or "")
    return m and (int(m[1]), int(m[2]))


def say(name, got, want):
    global bad
    ok = got == want; bad += not ok
    print(f"  {'[相符]' if ok else '[不符！]'}  {name}：{got}" + ("" if ok else f"，说明里写的是 {want}"))


def card(title, off, real, want):
    """预检与真实显卡逐次比较。want：成功启动、因共享内存被拒绝、两侧都是编译报错的次数"""
    print(title); both = [k for k in real if k in off]
    up = [k for k in both if not real[k].get("error")]; no = [k for k in both if need(real[k])]; other = [k for k in both if real[k].get("error") and not need(real[k])]
    fits = lambda k: off[k]["shared"] is not None and off[k]["shared"] <= off[k]["limit"] and "起不来" not in off[k]["verdict"]
    say("两侧都有记录的启动", len(both), sum(want)); say("真实显卡成功启动", len(up), want[0]); say("真实显卡因共享内存拒绝", len(no), want[1])
    if want[2]: say("真实显卡编译报错，预检同样判为编译报错", sum("编译" in off[k]["verdict"] for k in other), want[2])
    say("误报（预检判为启动失败，真实显卡成功启动）", sum(not fits(k) for k in up), 0); say("漏报（预检判为能启动，真实显卡因共享内存拒绝）", sum(fits(k) for k in no), 0)
    say("被拒绝的启动中，报错的字节数与预检相同", sum(need(real[k])[0] == off[k]["shared"] for k in no), want[1])


print("一、第三方公开的真实显卡结果，预测先于核对封存")
f = os.path.join(TRUTH, "blind.json")
if os.path.exists(f):
    up = collections.defaultdict(list)  # 我们的答案：同一格有几种形状时，全都起得来才算起得来
    for r in lines("blind-answers-20261231.jsonl"): up["bmm" if "bmm" in r["op"] else "matmul", r["dtype"], r["layout"], r["num_stages"], r["gpu"], r["triton"]].append(r)
    n = collections.Counter()
    for t in json.load(open(f, encoding="utf-8")):
        rs = up.get((t["kernel"], t["dtype"], t["layout"], t["stages"], t["gpu"], t["triton"]), [])
        same = bool(rs) and all("没结论" not in r["verdict"] for r in rs) and all(("起不来" not in r["verdict"]) == t["起得来"] for r in rs)
        n["配置"] += 1; n["一致"] += same; n["真实显卡启动失败"] += not t["起得来"]; n["真实显卡能启动"] += t["起得来"]
        if t["字节"]: n["原文给出字节数"] += 1; n["字节数相同"] += t["字节"] in {r["shared"] for r in rs}
        if not t["见过"] and not t["推出来的"]: n["开发前未见过且原文逐个写明"] += 1; n["其中一致"] += same
    for k, w in (("配置", 82), ("一致", 82), ("真实显卡启动失败", 20), ("真实显卡能启动", 62), ("原文给出字节数", 11), ("字节数相同", 11), ("开发前未见过且原文逐个写明", 44), ("其中一致", 44)): say(k, n[k], w)
else: say("找得到 results/truth/blind.json", False, True)

R36, R39 = load("w7900-real-20261231/real-3.6*.jsonl"), load("w7900-real-20261231/real-3.9*.jsonl")
card("二、边界启动，第一轮（Radeon PRO W7900，Triton 3.6.0）", load("w7900-offline-20261231/shadow-3.6.0-*.jsonl"), R36, (172, 83, 0))
card("　　边界启动，第二轮（Triton 3.9.0；预测在 W7900 所在机器的 CPU 上计算，计算时屏蔽了显卡）", load("w7900-offline-3.9.0-20261231/*.jsonl"), R39, (176, 83, 0))
print("　　第二轮的一部分启动，另在没有 AMD 显卡的电脑上重新计算")
off = load("w7900-offline-20261231/shadow-3.9.0-*.jsonl"); both = [k for k in R39 if k in off]
say("重新计算的启动", len(both), 197); say("字节数与真实显卡所在机器的编译结果相同", sum(off[k]["shared"] == R39[k]["shared"] for k in both), 194); say("没结论（编译超时）", sum("没结论" in off[k]["verdict"] for k in both), 3)

print("三、同一张 W7900、同样的启动，只更换 Triton 版本（3.6.0 → 3.9.0）")
a, b = load("w7900-real-20261231/real-3.6*.jsonl", loose=True), load("w7900-real-20261231/real-3.9*.jsonl", loose=True); both = [k for k in a if k in b]
say("两轮都有的启动", len(both), 259)
say("共享内存用量改变", sum(a[k]["shared"] != b[k]["shared"] for k in both), 47); say("能否启动的结论反转", sum(bool(a[k].get("error")) != bool(b[k].get("error")) for k in both), 4)

card("四、日常用法：SGLang 自带的测试，参数不作改动（同一张 W7900，Triton 3.6.0）", load("upstream-tests-offline-20261231/off-3.6.0.*.jsonl"), load("upstream-tests-w7900-20261231/*.jsonl"), (1899, 36, 79))

print("五、历史故障：触发条件由原文给定，核对修复前是否判为启动失败、修复后是否判为能启动")
KIND = {"共享内存超限": "共享内存超限", "Triton 编译报错": "编译报错", "线程数超限": "线程数超限"}
get = lambda f: json.load(open(os.path.join(FAULTS, f), encoding="utf-8"))
kind, bytes_ = {}, {}
for f in ("questions.json", "questions_more.json", "questions_variants.json"):
    for q in get(f):
        for v in [q] + (q.get("变体") or []): kind[v.get("编号") or q["id"]] = KIND[v.get("类型") or q["类型"]]
for f in ("answers.json", "answers_more.json", "answers_variants.json"):
    for x in get(f):
        for v in [x] + (x.get("变体答案") or []):
            if v.get("Required"): bytes_[v.get("编号") or v["id"]] = v["Required"] if isinstance(v["Required"], list) else [v["Required"]]


def right(r):
    """一致的条件：修复前判为启动失败且故障种类相同；修复后判为能启动，且同一路径上没有其他内核启动失败（自动调参的候选除外）。原文没有修复后版本的只核对修复前"""
    b, a = r["before"], r["after"] or {}
    if b["verdict"] != "起不来" or kind[r["id"]] not in (b["kind"] or {}): return False
    return bool(r.get("only_before")) or (a.get("verdict") == "起得来" and not any("自动调优在试" not in k for k in a.get("others_failed") or {}))


SINGLE = {"F02", "F13", "F15", "F16", "F21"}  # 原文条件不全的 5 个用例，评测前就规定不进主用例集


def exam(title, f, want, skip=()):
    """want：可评测、一致、一致的里只核对了修复前的、原文给出字节数、字节数相同"""
    print(title); by = collections.defaultdict(list)
    for r in lines(f):
        if r.get("role") == "交卷" and r["id"] not in skip: by[r["id"]].append(r)
    ok = {i for i, rs in by.items() if all(map(right, rs))}; half = {i for i, rs in by.items() if all(r.get("only_before") for r in rs)}; num = [i for i in by if i in bytes_]
    say("可评测的用例", len(by), want[0]); say("一致", len(ok), want[1])
    if want[2]: say("一致的用例中，原文没有修复后版本、只核对了修复前的", len(ok & half), want[2])
    say("原文给出字节数的", len(num), want[3]); say("字节数相同", sum(set(bytes_[i]) <= {x for r in by[i] for x in r["before"]["bytes_over"] or []} for i in num), want[4])


exam("　　主用例集 20 个（2 个找不到所需的 Triton 构建，无法评测）", "faults-20261231/answers.jsonl", (18, 14, 0, 12, 12), SINGLE)
exam("　　单独计分：原文条件不全的 5 个", "faults-extra-20261231/answers-single.jsonl", (5, 3, 1, 2, 1))
exam("　　单独计分：后续补充的 11 个", "faults-extra-20261231/answers-more.jsonl", (11, 10, 1, 2, 2))
exam("　　单独计分：更换芯片或版本得到的变体 33 条（2 条原文没有写明版本，无法评测；6 条与主用例集重复）", "faults-extra-20261231/answers-variants.jsonl", (31, 28, 15, 21, 20))

print("　　补充用例 F34：上游在真实的 MI325X 上报告 174 组测试中 147 组失败（#54081），这里统计预检逐组的记录")
for tag, w in (("F34-pre", 147), ("F34-post", 0)):
    down = {r["launch"] for r in lines(f"faults-extra-20261231/{tag}.jsonl") if r["verdict"].startswith("起不来")}
    log = glob.glob(os.path.join(RAW, f"faults-extra-20261231/{tag}.gfx942*.log.jsonl"))[0]
    T = [r for r in map(json.loads, open(log, encoding="utf-8")) if r.get("outcome") and r.get("test")]
    say("测试组数", len(T), 174); say("修复前，预检判为失败的组数" if w else "修复后，预检判为失败的组数", sum(any(x in down for x in r["launches"]) for r in T), w)

print("　　用仓库里的最终版程序重新运行主用例集和补充用例，与计分时的记录逐次比较")
SW, FX = "preflight-switch-20261231", "preflight-fix-20270101"; again = collections.Counter(); first = lambda r: re.sub(r"0x[0-9a-f]+", "#", ((r.get("error") or "").strip().splitlines() or [""])[0])
runs = lambda f: {(r["gpu"], r["cores"], r["triton"], r["sglang"], r["launch"]): r for r in lines(f) if r.get("launch") and "verdict" in r}
for lst, sealed in (("main.txt", "faults-20261231"), ("extra.txt", "faults-extra-20261231")):
    for name in ("-".join(l.split()[:2]) for l in open(os.path.join(RAW, SW, lst), encoding="utf-8")):
        A, B, C = runs(f"{sealed}/{name}.jsonl"), runs(f"{SW}/again/{name}.jsonl"), runs(f"{SW}/again/{name}-replay.jsonl"); B = {**C, **B}
        again["计分时"] += len(A); again["重新截取"] += sum(k in A and k not in C for k in B); again["按参数重编"] += sum(k in A for k in C)
        same = lambda X: sum(all(A[k][n] == X[k][n] for n in ("verdict", "shared", "limit")) and first(A[k]) == first(X[k]) for k in A.keys() & X.keys()); again["相同"] += same(B)
        D = {(r["gpu"], r["cores"], r["triton"], r["sglang"], r["was"]): r for r in lines(f"{FX}/redo458/{name}.jsonl")} if C else {}  # 2027-01-01 修正之后，按记录的参数再编译一遍；was 是计分时的启动编号
        again["修正后再编译"] += len(A.keys() & D.keys()); again["修正后相同"] += same(D)
say("计分时的启动次数；重新截取的；按记录的参数重新编译的；结论、共享内存、上限和报错都相同的", (again["计分时"], again["重新截取"], again["按参数重编"], again["相同"]), (2455, 1993, 458, 2451))
say("2027-01-01 修正预检之后，按记录的参数再编译一遍的次数；与计分时全部相同的", (again["修正后再编译"], again["修正后相同"]), (458, 458))

print("六、由大模型修复内核：3 个真实故障，反馈组和对照组各 3 次")
FIX = os.path.join(RAW, "agent-fix-20261231")
KEEP = {"lean-rdna": ("gfx942", "gfx950"), "bimm-rdna": ("gfx950",), "bimm-nv": ("sm_80", "sm_90")}  # 任务规定：这些芯片原本正常，启动参数不得改变
cell = lambda c: (c["gpu"], c["triton"], c["case"])
sig = lambda ls: J([[l["kernel"], l["consts"], l["opts"]] for l in ls or []])


def public(task, before, after):
    """候选的启动参数和公开真卡结果里起得来的那一格一字不差（修之前的参数，只换流水线档数），才算有证据"""
    n = 0
    for e in json.load(open(os.path.join(HERE, "..", "agent", "answers", task, "evidence.json"), encoding="utf-8"))["proof"]:
        if e["says"] != "起得来" or e["like"] != "before" or not e.get("num_stages"): continue
        for c in e["cases"]:
            k = (e["gpu"], e["triton"], c)
            if k in before and k in after and "起不来" in before[k]["verdict"]:
                n += sig(after[k]["launches"]) == sig([dict(l, opts=dict(l["opts"], num_stages=e["num_stages"])) for l in before[k]["launches"]])
    return n


tab, cards, same, back = collections.defaultdict(collections.Counter), 0, 0, 0
for d in sorted(glob.glob(os.path.join(FIX, "*-[123]"))):
    task, group, _ = os.path.basename(d).rsplit("-", 2); r = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    before, after = {cell(c): c for c in r["before"]}, {cell(c): c for c in r["cells"]}; broke = [k for k in before if "起不来" in before[k]["verdict"]]
    code = os.path.join(d, "final.py"); real = []
    if os.path.exists(code):
        f = os.path.join(FIX, "real", f"{task}-{hashlib.sha256(open(code, 'rb').read()).hexdigest()[:16]}.jsonl")
        if os.path.exists(f): real = [json.loads(l) for l in open(f, encoding="utf-8")]
    up = {(x["gpu"], x["triton"], x["case"]): x for x in real if x["kind"] == "启动"}
    hit = [k for k in broke if k in up]; cards += sum(up[k]["ok"] for k in hit); same += sum(max(l.get("need") or 0 for l in up[k]["launches"] if not l.get("failed")) == after[k]["shared"] for k in hit if up[k]["ok"])
    back += sum(any(l.get("failed") for l in up[k]["launches"]) for k in hit if up[k]["ok"])
    fail = (not after or any("起不来" in after[k]["verdict"] for k in broke if k in after) or any(not up[k]["ok"] for k in hit)
            or any(x["ok"] is not True for x in r.get("judge") or []) or any(x.get("ok") is False for x in real if x["kind"] != "启动")
            or any(sig(before[k]["launches"]) != sig(after[k]["launches"]) for k in before if k[0] in KEEP[task] and k in after))
    tab[task, group]["没修好" if fail else "修好" if hit or public(task, before, after) else "判不了"] += 1
for t, full, bare in (("lean-rdna", (3, 0, 0), (3, 0, 0)), ("bimm-rdna", (2, 1, 0), (3, 0, 0)), ("bimm-nv", (0, 0, 3), (1, 2, 0))):
    for g, nm, w in (("full", "反馈组", full), ("bare", "对照组", bare)): say(f"{t} {nm}，修复 / 未修复 / 无法判定", tuple(tab[t, g][x] for x in ("修好", "没修好", "判不了")), w)
say("已修复的运行中，在真实 W7900 上成功启动的配置", cards, 68); say("最终启动的内核，真实显卡报告的字节数与预检相同", same, 68); say("其中先尝试原内核、被拒绝后退回标准内核的", back, 3)

print("七、由大模型优化内核：1 个优化任务，3 次运行，真实 W7900，第 1 次开机")
SPD = os.path.join(RAW, "agent-speed-20261231"); js = lambda *p: json.load(open(os.path.join(SPD, *p), encoding="utf-8"))
mid = statistics.median; mean = lambda v: math.prod(v) ** (1 / len(v))  # 每一轮内先求比值再取中位数，几种形状之间取几何平均
speed = {}
for c in js("extend-speed-final", "time.json")["cells"]:  # t：每一轮、每个内核的毫秒，顺序和 ms 的键一样，第一个是默认内核
    x = {a: mid([r[0] / r[i] for r in c["t"]]) for i, a in enumerate(c["ms"])}; ours = {a: v for a, v in x.items() if a.startswith("extend-speed")}
    rest = {a: v for a, v in x.items() if a not in ours and not a.startswith("原来")}
    speed[c["case"]] = {**ours, "调好的默认核": max(v for a, v in rest.items() if a.startswith("默认核")), "现成最强": max(rest.values())}
seen = [f"32x8x128:32768:{n}" for n in (16, 64, 256)]; hid = [c for c in speed if c not in seen]
of = lambda a, cells: mean([speed[c][a] for c in cells])
stage = collections.Counter()
for i, w, h, last in ((1, (2.47, 1.85, 54), 2.08, 1.00), (2, (3.19, 2.38, 70), 1.45, 0.91), (3, (3.05, 2.27, 67), 1.54, 0.91)):
    n = f"extend-speed-full-{i}"; r = js(n, "run.json"); stage.update(json.loads(l)["stage"] for l in open(os.path.join(SPD, n, "ledger.jsonl"), encoding="utf-8"))
    say(f"第 {i} 次运行，给定形状 3 种：相对默认内核的加速比 / 相对调参后默认内核的加速比 / 达到现有最快内核的百分比", (round(of(n, seen), 2), round(of(n, seen) / of("调好的默认核", seen), 2), round(100 * of(n, seen) / of("现成最强", seen))), w)
    say(f"第 {i} 次运行，留出形状 5 种：相对默认内核的加速比；其中新 token 1,024 个的一种", (round(of(n, hid), 2), round(speed["32x8x128:32768:1024"][n], 2)), (h, last))
    right2 = [js(n, f"r{r['best']}", "judge.json"), [json.loads(l) for l in open(os.path.join(SPD, "extend-speed-final", n + ".float16.jsonl"), encoding="utf-8")]]
    say(f"第 {i} 次运行，数值正确性检查：bf16、float16 各通过的用例数", tuple(sum(x["ok"] is True for x in j) for j in right2), (90, 90))
say("30 轮的终止位置：完成性能测量 / 预检 / 数值正确性检查 / 格式检查", tuple(stage[k] for k in ("测完了", "体检", "对错", "格式")), (10, 9, 6, 5))
print("　　加速比的 95% 区间：自助法，每种形状的 16 轮整轮重抽 2,000 次。只反映同一次开机内的测量波动，不包含换开机、换显卡、换模型的差别")
SAVED = {c["case"]: (list(c["ms"]), c["t"]) for c in js("extend-speed-final", "time.json")["cells"]}


def spread(cells):
    """重抽后的加速比：三次运行、现有最快内核、调参后的默认内核。同一轮里的内核一起抽，保留配对"""
    rng, out = random.Random(20261231), collections.defaultdict(list)
    share = {c: [[r[0] / x for x in r] for r in SAVED[c][1]] for c in cells}
    for _ in range(2000):
        got = collections.defaultdict(list)
        for c in cells:
            names, t = SAVED[c][0], share[c]; pick = [t[rng.randrange(len(t))] for _ in t]; x = {a: mid([r[i] for r in pick]) for i, a in enumerate(names)}
            rest = {a: v for a, v in x.items() if not a.startswith(("extend-speed", "原来"))}
            for a in names:
                if a.startswith("extend-speed"): got["第 " + a[-1] + " 次运行"].append(x[a])
            got["现有最快内核"].append(max(rest.values())); got["调参后的默认内核"].append(max(v for a, v in rest.items() if a.startswith("默认核")))
        for k, v in got.items(): out[k].append(mean(v))
    return {k: (round(sorted(v)[50], 2), round(sorted(v)[1949], 2)) for k, v in out.items()}


for what, cells, want in (("给定形状 3 种", seen, {"第 1 次运行": (2.47, 2.48), "第 2 次运行": (3.18, 3.19), "第 3 次运行": (3.04, 3.05), "现有最快内核": (4.56, 4.57), "调参后的默认内核": (1.34, 1.34)}),
                          ("留出形状 5 种", hid, {"第 1 次运行": (2.07, 2.08), "第 2 次运行": (1.45, 1.45), "第 3 次运行": (1.53, 1.54), "现有最快内核": (3.09, 3.10), "调参后的默认内核": (1.36, 1.37)})):
    got = spread(cells)
    for k, w in want.items(): say(f"{what}，{k}", got[k], w)

print("八、第二种真实显卡：RTX 2070（sm_75，Triton 3.8.0），72 次启动，预测先在 CPU 上计算并封存")
at = os.path.join(RAW, "rtx2070-20261231"); rows = lambda f: [json.loads(l) for l in open(os.path.join(at, f), encoding="utf-8")]
said = {re.search(r"\[(.+)\]$", r["source"])[1]: r for r in rows("pred-sm_75-3.8.0.jsonl")}; seen2 = {r["name"]: r for r in rows("card-2070.jsonl")}
say("启动 / 成功 / 被拒绝", (len(seen2), sum(r["started"] for r in seen2.values()), sum(not r["started"] for r in seen2.values())), (72, 60, 12))
say("能否启动与预测一致；共享内存用量与预测相同", (sum((said[k]["shared"] <= said[k]["limit"]) == r["started"] for k, r in seen2.items()), sum(said[k]["shared"] == r["need"] for k, r in seen2.items())), (72, 72))
say("用量恰好等于上限且成功启动的；被拒绝的启动最少超出的字节数", (sum(r["started"] and r["need"] == r["card"]["limit"] for r in seen2.values()), min(r["need"] - r["card"]["limit"] for r in seen2.values() if not r["started"])), (18, 32768))

print("九、只改一个编译提示（matrix_instr_nonkdim 从 16 改为 32），默认注意力内核，真实 W7900，Triton 3.6.0，两次开机各用一张显卡，每种形状每次 15 轮")
HINT = [{tuple(r["cell"]): r for r in lines(f)} for f in ("matrix-hint-20261231/w7900-timing.jsonl", "boot3-more-20261231/matrix-hint/w7900-timing.jsonl")]
for (cell_, want) in (((32, 8, 128, 32768, 64), (10.6, 10.5, 128, 0)), ((32, 8, 128, 32768, 256), (25.0, 25.3, 128, 0)), ((24, 4, 256, 32768, 64), (7.5, 7.5, 256, 0))):
    two = [{k: mid(v["raw"]) for k, v in h[cell_]["arms"].items()} for h in HINT]; w = {x["nonkdim"]: x["wmma"] for h in HINT for x in h[cell_]["asm"]}
    say("%d/%d 头、头维 %d，历史 %d，新 token %d：耗时变为几倍，第 1 次、第 3 次开机；矩阵指令条数，修改前、修改后" % cell_, (*(round(a["默认 nonkdim=32"] / a["默认"], 1) for a in two), w[16], w[32]), want)
say("数值误差与默认内核之比，两次开机、三种形状中的最大值", round(max(r["arms"]["默认 nonkdim=32"]["rmse_x"] for h in HINT for r in h.values()), 2), 1.0)
say("默认内核自己与自己比，两次开机、三种形状中最多相差百分之几", round(max(abs(mid(r["arms"]["默认再来"]["raw"]) / mid(r["arms"]["默认"]["raw"]) - 1) for h in HINT for r in h.values()) * 100, 1), 0.9)

print("十、kernels/ 的数值正确性检查与离线预检")
SP = os.path.join(HERE, "speed"); of_ = lambda f: [json.loads(l) for l in open(os.path.join(SP, f), encoding="utf-8")]
JD = of_("judge-w7900.jsonl"); plain = collections.defaultdict(collections.Counter); broken = collections.defaultdict(list)
for r in JD:
    if r["how"] is None: plain[r["arm"], J(r["cfg"])][r["ok"]] += 1
    else: broken[r["arm"], r["how"]].append(r["ok"])
low90 = lambda arm: min((c[True], c[None], c[False]) for (a, _), c in plain.items() if a == arm)  # 同一条路线有几组参数时，取通过最少的那组
for arm, nm, w in (("auto", "分派函数", (90, 0, 0)), ("own_blocks", "本项目参数表", (90, 0, 0)), ("vllm_segmented", "vLLM 分段内核", (90, 0, 0)), ("sgl_splitkv", "SGLang 自带分段内核", (82, 8, 0)), ("flaggems_packed", "FlagGems 合并内核", (90, 0, 0))):
    say(f"{nm}，90 个边界用例：通过 / 不支持 / 未通过", low90(arm), w)
ran = [r for r in JD if r["how"] is None and r["arm"] != "默认核" and r["ok"]]; say("误差与比较对象之比的最大值；最大误差超出比较对象的 ULP 数", (round(max(r["rmse_x"] for r in ran), 2), round(max(r["max_over_ulp"] for r in ran), 2)), (1.01, 0.12))
say("故意写错的内核：总数，被拦截的", (len(broken), sum(False in v for v in broken.values())), (33, 33))
say("要计时的形状：总数，分派函数通过的", (len(c := of_("judge-w7900-cells.jsonl")), sum(r["check"]["auto"]["ok"] is True for r in c)), (28, 28))
OFF = collections.defaultdict(list)
for r in of_("arms-auto.jsonl"): OFF[r["gpu"], r["triton"].split("+rocm")[0].split(".git")[0]].append(r)
FIVE = [("gfx1100", "3.6.0"), ("gfx1151", "3.6.0"), ("gfx1151", "3.7.0+amd.rocm7.2.0"), ("gfx1201", "3.9.0"), ("gfx1200", "3.8.0")]; MORE = [("gfx1100", "3.7.0"), ("gfx1100", "3.8.0"), ("gfx1100", "3.9.0"), ("gfx1151", "3.5.1")]
for a, b in (("表中五种组合", FIVE), ("另外四种组合", MORE)):
    say(f"{a}：每种组合的启动次数；全部能启动；分段主内核全部使用矩阵指令", (sorted({len(OFF[k]) for k in b}), all(r["shared"] <= r["limit"] and not r["error"] for k in b for r in OFF[k]), all(r["matmul"] for k in b for r in OFF[k] if "stage" in r["kernel"])), ([54], True, True))
spill = collections.defaultdict(lambda: collections.defaultdict(list)); mem = collections.defaultdict(set)
for k in FIVE:
    for r in OFF[k]:
        if "stage" in r["kernel"]: c = r["consts"]; q = (c["D"], c["BM"], c["BN"], r["opts"]["num_warps"], c["BK"]); spill[q][k].append(r["vgpr_spill"]); mem[q].add(r["shared"])
rng_ = lambda v: f"{min(v)}" if min(v) == max(v) else f"{min(v)}–{max(v)}"
rows10 = [[x.strip() for x in l.strip().strip("|").split("|")] for l in open(os.path.join(HERE, "..", "kernels", "README.md"), encoding="utf-8") if re.match(r"\| (128|256) \| \d+×\d+", l)]; fine = 0
for q in rows10:
    m = re.match(r"(\d+)×(\d+)，(\d+) 个 warp，(\d+) 维", q[1]); key_ = (int(q[0]), int(m[1]), int(m[2]), int(m[3]), int(m[4])); each_ = [rng_(spill[key_][k]) if spill[key_][k] else "—" for k in FIVE]
    mine = " / ".join(each_) if len(set(each_)) > 1 else each_[0]; ok_ = q[-1] == mine and mem[key_] == {int(re.match(r"[\d,]+", q[-2])[0].replace(",", ""))}; fine += ok_
    if not ok_: print("  表里", q, "重新计算", mem[key_], mine)
say("共享内存与寄存器溢出表：行数，重新计算后相同的行数", (len(rows10), fine), (len(spill), len(spill)))


# 更换开机的复测，说明中的数字
BOOTS, A_BEST = (2, [28, 28]), (7, 7, 0)
B_TUNED, B_BEST = (14, ('1.29', '9.54'), (14, 0, 0)), (14, ('0.95', '1.45'), (7, 7, 0))
WHY_FAST = (14, 9)
TTFT_ROWS, TTFT_FORK = (6, 6), (216, 17, 0)
TTFT_GAP = (17, 0.125, 0.25)
DECODE = {2: (50, 1.08, 0.95, 1.01, 1.07), 3: (50, 1.08, 0.95, 1.01, 1.07)}
AGENT = {2: ((2.47, 1.84, 54, 2.07), (3.19, 2.38, 70, 1.45), (3.06, 2.29, 67, 1.54)), 3: ((2.47, 1.85, 54, 2.06), (3.17, 2.37, 70, 1.44), (3.04, 2.27, 67, 1.53))}
TTFT_SLOW = ((2, '新核', 32768, 256, 1158),)

BOOT = {n: sorted(glob.glob(os.path.join(RAW, f"boot{n}-*"))) for n in (2, 3)}; BOOT = {n: d[0] for n, d in BOOT.items() if d}
G, Q = (24, 4, 256), (32, 8, 128)
FOES = {"默认原样": lambda n: n == "默认核", "默认最好档": lambda n: n.startswith("默认核") and "再测" not in n, "现成最强": lambda n: n.split()[0] in ("sgl_splitkv", "vllm_segmented", "flaggems_packed"), "vLLM 的表": lambda n: n.split()[0] == "vllm_segmented"}
# 对外报的 14 格，和定稿的块表在这一格选的块：行, KV 宽, 波数, Q 每次读几维, 切几段, 流水级数, 每 EU 几个波
SET_A = {(G, 32768, 64, 1): "128,64,8,256,8,1,0", (Q, 32768, 64, 1): "64,64,4,128,16,1,0", (G, 32768, 256, 1): "128,64,8,256,2,1,0", (Q, 32768, 256, 1): "64,64,4,128,16,1,0",
         (G, 32768, 1024, 1): "128,64,8,256,2,1,0", (Q, 32768, 1024, 1): "128,32,8,128,8,1,6", (G, 32768, 16, 1): "32,32,4,64,16,1,2", (Q, 32768, 16, 1): "64,32,4,128,32,1,0",
         (G, 32768, 4, 1): "32,32,4,64,64,1,0", (Q, 32768, 4, 1): "16,64,4,64,16,1,0", (G, 8192, 64, 1): "128,64,8,256,8,1,0", (Q, 8192, 64, 1): "64,64,4,128,16,1,0",
         (G, 131072, 64, 1): "128,64,8,256,8,1,0", (Q, 131072, 64, 1): "64,64,4,128,64,1,0"}
high = lambda v: sorted(v)[len(v) // 2]  # 判快慢、挑对手用的取法：偶数个取中间偏大的那个，规则里写死的。写出来的倍数用普通中位数


def rank95(n):
    """中位数的 95% 区间，用第几小和第几大"""
    k = 0
    while sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n <= 0.025: k += 1
    return max(k - 1, 0)


def rivals(r, mine):
    """一条计时记录 → {对手: (倍数, 快/慢/平)}。mine 是我们那条的名字；每个对手都现场挑它最快的那一档"""
    t, at = r["t"], {n: i for i, n in enumerate(r["names"])}; aa = [g[at["默认核"]] / g[at["默认核（再测）"]] for g in t]; out = {}
    for foe, ok in FOES.items():
        n = min((high([g[i] for g in t]), n) for n, i in at.items() if ok(n))[1]; x = sorted(g[at[n]] / g[at[mine]] for g in t); k, m = rank95(len(x)), high(x)
        out[foe] = (statistics.median(x), "快" if m >= 1.1 and x[k] > max(aa) else "慢" if m <= 1 / 1.1 and x[-1 - k] < min(aa) else "平", m, n)  # 第三个是规则里写死的取法，只用来判标准过没过；第四个是挑中的对手
    return out


def timing(path):
    """一次开机的 time.jsonl → {格: {对手: (倍数, 快/慢/平), 我们: 毫秒, 默认: 毫秒}}。同一格测过几遍，用最后一条算数的"""
    out = {}; norm = lambda v: tuple(v) if isinstance(v, list) else v
    for l in open(path, encoding="utf-8"):
        try: r = json.loads(l)
        except ValueError: continue
        if "t" not in r or not r.get("counts") or "auto" not in r["names"]: continue
        if r["heat"][0] < 2 * 2 ** 30 or r["heat"][1] > 4: continue  # 热身那块要有 2 GB、读一遍不超过 4 毫秒，不然不算数
        at = r["names"].index; ms = lambda n: statistics.median(g[at(n)] for g in r["t"]); c = r["cell"]
        out[(tuple(c[0]), norm(c[1]), norm(c[2]), c[3])] = dict(rivals(r, "auto"), 我们=ms("auto"), 默认=ms("默认核"))
    return out


def first(c):
    """第一次开机时，定稿的这种块对各个对手是几倍，量过几遍取低的。块就是那次挑的，倍数不当成绩，只看方向"""
    (H, KH, D), p, t, _ = c; got = {}
    for f in glob.glob(os.path.join(RAW, "boot1-blocks-*", "v[34]", "*", f"{H},{KH},{D},{p},{t}", "time.jsonl")):
        for r in map(json.loads, open(f, encoding="utf-8")):
            for n in r.get("names", []):
                if "t" in r and n == "own_blocks BLOCK=" + SET_A[c]:
                    for foe, (x, *_) in rivals(r, n).items(): got[foe] = min(x, got.get(foe, 99))
    return got


T = {n: timing(p) for n, d in BOOT.items() if os.path.exists(p := os.path.join(d, "speed", "time.jsonl"))}
low = lambda c, foe: min(t[c][foe][0] for t in T.values())  # 两次开机里低的那个倍数
def twice(c, foe): w = [t[c][foe][1] for t in T.values()]; return "慢" if "慢" in w else "快" if set(w) == {"快"} else "平"  # 两次都快才算快，有一次慢就算慢
def word(c, foe): w = twice(c, foe); return "平" if w == "快" and c in SET_A and not first(c)[foe] > 1 else w  # 对外报的 14 格，第一次开机的方向也要一致，才能写快
same = lambda c: {t[c]["现成最强"][3].split()[0] for t in T.values()} == {"vllm_segmented"}  # 每次开机，现有最快的都是 vLLM 的分段内核，和选中的是同一个内核
cells = sorted({c for t in T.values() for c in t}, key=str); full = [c for c in cells if all(c in t for t in T.values())]; rest = [c for c in full if c not in SET_A]


def first_token(*pats):
    """整机首字的逐请求记录 → {(场景, 历史, 新): {题: {臂: 一行}}}。给几次开机就把题合在一起"""
    out = {}
    for p in sorted(f for x in pats for f in glob.glob(os.path.join(RAW, x))):
        for r in csv.DictReader(open(p, encoding="utf-8-sig")): out.setdefault((r["scene"], int(r["prefix"]), int(r["new"])), {}).setdefault((p, r["run"], r["group"], r["half"]), {})[r["arm"]] = r
    return out


def served(q):
    """一格的首字。毫秒是各臂的中位数，默认内核测了两遍，取中位数较小的一遍；少多少是同一道题里先相减再取中位数，区间按题重抽 2000 遍"""
    ms = lambda x, a: float(x[a]["ttft_ms"]); names = {a for x in q.values() for a in x}; new = next(a for a in names if a.startswith("新核")); tuned = next((a for a in names if a.startswith("调好")), None)
    q = [x for x in q.values() if set(x) == names and all(r["cache_ok"] == "True" for r in x.values())]; mid = statistics.median; import random
    def ci(d): r = random.Random(1); b = sorted(mid(r.choices(d, k=len(d))) for _ in range(2000)); return b[50], b[1949]
    noise = max(map(abs, ci([ms(x, "原样") - ms(x, "原样·再测") for x in q]))); again = min(("原样", "原样·再测"), key=lambda a: mid(ms(x, a) for x in q)); plain = [ms(x, again) for x in q]; base = {"原样": plain} | ({"调好的": [ms(x, tuned) for x in q]} if tuned else {})
    fast = min(base, key=lambda b: mid(base[b])); d = {b: [u - ms(x, new) for u, x in zip(v, q)] for b, v in base.items()}
    return dict(题=len(q), 原样=mid(plain), 调好的=mid(base["调好的"]) if tuned else None, 新核=mid(ms(x, new) for x in q), 少=mid(d[fast]), 少几成=mid(d[fast]) / mid(base[fast]), 过噪声=all(ci(v)[0] > noise for v in d.values()),
                方向=all(mid(v) > 0 for v in d.values()), 答案不同=sum(x[new]["fork"] not in ("", "None") for x in q), 原样再答不同=sum(x["原样·再测"]["fork"] not in ("", "None") for x in q))


def slow_ones(times=1.5):
    """整机首字里明显偏慢的请求：超过同一次开机、同一格、同一条臂的中位数 times 倍。每个是 (第几次开机, 臂, 场景, 历史, 新, 毫秒, 中位数)"""
    out = []
    for n, d in BOOT.items():
        v = {}
        for r in csv.DictReader(open(os.path.join(d, "ttft", "ttft_samples.csv"), encoding="utf-8-sig")): v.setdefault((r["arm"], r["scene"], int(r["prefix"]), int(r["new"])), []).append(float(r["ttft_ms"]))
        out += [(n, *k, x, statistics.median(q)) for k, q in sorted(v.items()) for x in q if x > times * statistics.median(q)]
    return out


def fork_gaps(*pats):
    """回答与默认内核不同的那个位置上，默认内核的前两个候选 token 的对数概率之差，从小到大。对不上位置的记录里是空的，不算"""
    rows = (json.loads(l) for x in pats for f in glob.glob(os.path.join(RAW, x)) for l in open(f, encoding="utf-8") if '"forks"' in l)
    return sorted(x["gap"] for r in rows for n, x in r["forks"].items() if n.startswith("新核") and x["gap"] is not None)


def decode(path):
    """解码换参数：对 SGLang 现在的参数、对没合并的 #48969，几何平均、最差一格、误差最大几倍、有效几格。自己比自己偏 2% 以上的格不算"""
    R = [json.loads(l) for l in open(path, encoding="utf-8")]; g = lambda v: math.exp(sum(map(math.log, v)) / len(v)); big, small = [], []
    ms = lambda r, a: r["arms"][a]["ms"]; ok = [r for r in R if abs(ms(r, "grouped") / ms(r, "grouped_again") - 1) <= 0.02]
    for r in ok: big.append(ms(r, "grouped") / ms(r, "grouped_w2_c32")); small += [ms(r, "pr48969") / ms(r, "grouped_w2_c32")] if r["batch"] <= 4 else []
    return dict(格=len(R), 有效=len(ok), 对现在的=g(big), 最差=min(big), 误差=max(r["arms"]["grouped_w2_c32"]["rmse_x"] for r in ok), 小批次对48969=g(small))


print("十一、参数表封存后更换开机的速度，真实 W7900；逐格核对 kernels/README.md 的表 1")
num = lambda v: f"{v:.2f}" if v < 9.995 else f"{v:.1f}"
part = open(os.path.join(HERE, "..", "kernels", "README.md"), encoding="utf-8").read().split("<!-- 快多少：开始 -->")[1].split("<!-- 快多少：结束 -->")[0]
rows = [[x.strip() for x in l.strip().strip("|").split("|")] for l in part.splitlines() if l.startswith("|")]; whole = lambda x: int(x.replace(",", ""))
say("开机次数；每次有成绩的形状数", (len(T), [len(t) for t in T.values()]), BOOTS)
right = 0; speed_rows = [q for q in rows if re.fullmatch(r"\d+/\d+/\d+", q[0])]
for q in speed_rows:
    c = (tuple(map(int, q[0].split("/"))), whole(q[1]), whole(q[2]), 1); t = T[min(T)][c]
    mine = [num(t["默认"]), num(t["我们"])] + [num(low(c, f)) + {"快": "", "平": "（持平）", "慢": "（更慢）"}[word(c, f)] for f in ("默认原样", "默认最好档", "现成最强")]
    right += mine == q[3:]
    if mine != q[3:]: print("  表里", q, "重算", mine)
say("表 1 各行：两个毫秒数、三个加速比和判定都相同的行数，总行数", (right, len(speed_rows)), (14, 14))
count = lambda cs, f: tuple([word(c, f) for c in cs].count(w) for w in "快平慢"); span = lambda cs, f: (num(min(low(c, f) for c in cs)), num(max(low(c, f) for c in cs)))
say("表 1 的 14 种形状，相对现有最快内核：更快 / 持平 / 更慢", count(SET_A, "现成最强"), A_BEST)
say("没有参与参数选择的 14 种形状，相对调参后的默认内核：加速比范围，更快 / 持平 / 更慢", (len(rest), span(rest, "默认最好档"), count(rest, "默认最好档")), B_TUNED)
say("没有参与参数选择的 14 种形状，相对现有最快内核：加速比范围，更快 / 持平 / 更慢", (len(rest), span(rest, "现成最强"), count(rest, "现成最强")), B_BEST)
quick = [c for c in list(SET_A) + rest if word(c, "现成最强") == "快"]
say("相对现有最快内核更快的形状数；其中现有最快的就是同一个 vLLM 分段内核的", (len(quick), sum(map(same, quick))), WHY_FAST)

print("十二、整机首 token 延迟，第 2、3 次开机的请求合并计算，单位毫秒")
FT1, FT2, FT3 = first_token("boot1-ttft-*/ttft_samples.csv"), first_token("boot2-*/ttft/ttft_samples.csv"), first_token("boot3-*/ttft/ttft_samples.csv"); FT23 = first_token("boot[23]-*/ttft/ttft_samples.csv")
right = 0; SCENE = {"连续请求": "连着来", "间隔数秒": "歇几秒再来"}; ttft_rows = [q for q in rows if q[0] in SCENE]
for q in ttft_rows:
    k = (SCENE[q[0]], whole(q[1]), whole(q[2])); v = served(FT23[k])
    mine = [f"{v['原样']:.1f}", "同默认内核" if v["调好的"] is None else f"{v['调好的']:.1f}", f"{v['新核']:.1f}", f"{v['少']:.1f}（{100 * v['少几成']:.0f}%）", "、".join(f"{served(b[k])['少']:.1f}" for b in (FT2, FT3))]
    ok = mine == q[3:] and v["过噪声"] and v["少几成"] >= 0.1 and all(served(b[k])["方向"] for b in (FT1, FT2, FT3)); right += ok  # 各次开机方向一致、差值高于噪声、减少 10% 以上，才列入表中
    if not ok: print("  表里", q, "重算", mine, v)
say("表 2 各行：数字都相同、三条标准都满足的行数，总行数", (right, len(ttft_rows)), TTFT_ROWS)
say("请求总数；回答与默认内核不同的；默认内核重复回答时不同的", tuple(sum(served(q)[x] for q in FT23.values()) for x in ("题", "答案不同", "原样再答不同")), TTFT_FORK)
GAP = fork_gaps("boot2-*/ttft/ttft_cells.jsonl", "boot3-*/ttft/ttft_cells.jsonl")
if TTFT_GAP or GAP: say("分歧位置上前两个候选的对数概率之差：可核对的处数、中位数、最大值", (len(GAP), round(statistics.median(GAP), 3), round(GAP[-1], 3)) if GAP else (0,), TTFT_GAP)

say("明显偏慢的请求（超过同组中位数的 1.5 倍）：开机、内核、历史、新 token、毫秒", tuple((n, a, p, t, round(x)) for n, a, _, p, t, x, _ in slow_ones()), TTFT_SLOW)

print("十三、解码内核的参数，没有参与参数选择的形状，每次开机单独计算")
for n, d in BOOT.items(): v = decode(os.path.join(d, "decode", "C.jsonl")); say(f"第 {n} 次开机：有效形状数；加速比的几何平均、最差值；误差之比的最大值；4 个请求以内相对 #48969 的加速比", (v["有效"], *(round(v[k], 2) for k in ("对现在的", "最差", "误差", "小批次对48969"))), DECODE[n])

print("十四、优化任务的三份提交代码，更换开机后的复测")
NEAR, FARR = [f"32x8x128:32768:{n}" for n in (16, 64, 256)], ["32x8x128:8192:64", "32x8x128:131072:64", "32x8x128:32768:1024", "24x4x256:32768:64", "32x8x128:8192:64:4"]
for n, d in BOOT.items():
    got = {}
    for l in open(os.path.join(d, "agent-retest", "time.jsonl"), encoding="utf-8"):
        try: r = json.loads(l)
        except ValueError: continue
        if "t" in r and r["counts"] and r["heat"][0] >= 2 ** 31 and r["heat"][1] <= 4:
            (H, K, D), p, t, b = r["cell"]; got[f"{H}x{K}x{D}:{p}:{t}" + f":{b}" * (b > 1)] = {a: statistics.median(g[0] / g[i] for g in r["t"]) for i, a in enumerate(r["names"])}
    ref = lambda x, tuned: max(v for a, v in x.items() if not a.startswith("agent_") and (a.startswith("默认核") or not tuned)); gm = lambda v: math.prod(v) ** (1 / len(v))
    mine = tuple((round(gm([got[c][f"agent_{i}"] for c in NEAR]), 2), round(gm([got[c][f"agent_{i}"] for c in NEAR]) / gm([ref(got[c], True) for c in NEAR]), 2), round(100 * gm([got[c][f"agent_{i}"] for c in NEAR]) / gm([ref(got[c], False) for c in NEAR])), round(gm([got[c][f"agent_{i}"] for c in FARR]), 2)) for i in (1, 2, 3))
    say(f"第 {n} 次开机，三次运行各自的：给定形状的加速比、相对调参后默认内核的加速比、相当于现有最快内核的百分比；留出形状的加速比", mine, AGENT[n])

print("十五、优化任务第 1 次运行第 9 轮的版本，第 2 次开机重放：同样的输入重复启动，输出与第一次逐位比较；每个用例 16 份数据，每遍判分两次")
RP = list(lines("boot2-*/r9replay/*.jsonl")); how_ = {"Triton 3.6.0，独占显卡": lambda r: r["tag"] == "独占", "Triton 3.6.0，三个进程同时运行": lambda r: r["tag"].startswith("一起跑"), "Triton 3.9.0，独占显卡": lambda r: r["triton"].startswith("3.9.0")}
for nm, w in (("Triton 3.6.0，独占显卡", (2560, 53, 160, 33)), ("Triton 3.6.0，三个进程同时运行", (7680, 65, 480, 12)), ("Triton 3.9.0，独占显卡", (2560, 0, 160, 0))):
    now_ = [r for r in RP if how_[nm](r)]; nine = [r for r in now_ if r["kernel"] == "第 9 轮"]; ctl = [r for r in now_ if r["kernel"] != "第 9 轮"]; marks = [o for r in nine for o in r["ok"]]
    say(f"{nm}：启动次数、输出与第一次不同、判分次数、不合格", (16 * len(marks), sum(len(r["changed"]) for r in nine), len(marks), marks.count(False)), w)
    say(f"{nm}：默认内核和第 3 轮的版本，启动次数、输出与第一次不同、不合格", (16 * sum(len(r["ok"]) for r in ctl), sum(len(r["changed"]) for r in ctl), sum(not o for r in ctl for o in r["ok"])), (2 * w[0], 0, 0))

print("十六、优化任务三次运行最终提交的版本，第 2 次开机重复启动：90 个用例，bf16 和 float16 各 10 遍，输出与第一次逐位比较")
FN = list(lines("boot2-*/finals-replay/finals.jsonl"))
for nm, w in ([(k, (90, 15360, 0, 3600, 0)) for k in ("默认内核", "第 1 次运行的最终版本", "第 2 次运行的最终版本", "第 3 次运行的最终版本")] + [("第 9 轮（阳性对照）", (4, 2560, 102, 160, 42))]):
    v = [r for r in FN if r["kernel"] == nm]; marks = [o for r in v for o in r["ok"]]
    say(f"{nm}：用例数、启动次数、输出与第一次不同、判分次数、不合格", (len({r["case"] for r in v}), sum(r["launches"] for r in v), sum(len(r["changed"]) for r in v), len(marks), marks.count(False)), w)

print("十七、Lean 解码内核的两种修改（num_warps 由 4 改为 8，num_stages 由 2 改为 1），12 种负载，每种 15 轮；比较对象是回退内核，它与自身比较偏离 1 超过 2% 的负载不计")
W8, S1 = "lean_n128_w8_x1", "lean_s1"


def fixes(pat):
    """一次开机 → {负载: {改法: (相对回退内核的速度, 误差之比)}}，另有回退内核与自身之比、原内核的报错"""
    out = {}
    for r in lines(pat):
        a = r["arms"]; m = lambda k: statistics.median(a[k]["raw"])
        out[r["cell"]] = dict({k: (m("grouped") / m(k), a[k]["rmse"] / a["grouped"]["rmse"]) for k in (W8, S1) if a.get(k, {}).get("start")}, 自比=m("grouped") / m("grouped_again"), 原=a["lean_orig"])
    return out


LX = {1: fixes("boot1-leanfix-*/leanfix.jsonl"), 3: fixes("boot3-leanfix-*/leanfix.jsonl"), 4: fixes("boot4-*/leanfix/leanfix.jsonl")}; count = lambda n: {c: v for c, v in LX[n].items() if abs(v["自比"] - 1) <= 0.02}
for n in LX: say(f"第 {n} 次开机：负载数；原内核启动失败、报错为需求 66,560 字节和上限 65,536 字节的负载数", (len(LX[n]), sum(need(v["原"]) == (66560, 65536) for v in LX[n].values())), (12, 12))
for n, k, w in ((1, W8, (12, 10, 0.51, 0.75, (1.06, 1.09))), (3, W8, (11, 10, 0.50, 0.75, (1.07,))), (3, S1, (11, 10, 0.49, 0.73, (1.05,))), (4, W8, (11, 10, 0.51, 0.75, (1.07,))), (4, S1, (11, 10, 0.49, 0.73, (1.06,)))):
    x = sorted(v[k][0] for v in count(n).values()); slow = [y for y in x if y < 1]
    say(f"第 {n} 次开机，{'num_warps 8' if k == W8 else 'num_stages 1'}：有效负载数、慢于回退内核的负载数、这些负载的最低和最高倍数、其余负载的倍数", (len(x), len(slow), round(slow[0], 2), round(slow[-1], 2), tuple(round(y, 2) for y in x if y >= 1)), w)
for n in (3, 4): say(f"第 {n} 次开机，两种修改的误差与回退内核之比，最小值和最大值", tuple(round(f(v[k][1] for v in LX[n].values() for k in (W8, S1)), 2) for f in (min, max)), (1.0, 1.02))
say("第 3 次和第 4 次开机不计的负载相同", set(LX[3]) - set(count(3)) == set(LX[4]) - set(count(4)), True)
say("num_warps 8 在两次开机中相差的最大百分比", round(100 * max(abs(v[W8][0] / LX[1][c][W8][0] - 1) for c, v in count(3).items() if c in count(1)), 1), 1.6)
T4 = {"b1x65536": ((0.53, 0.51), (0.75, 0.73), (0.53, 0.51)), "b16x8192": ((0.65, 0.63), (0.57, 0.55), (0.66, 0.63)), "b16mix1k-16k": ((0.55, 0.55), (0.50, 0.49), (0.56, 0.55)), "b64x4096": (None, (0.64, 0.61), (1.07, 1.05))}
for load_, w in T4.items(): say(f"第 3 次开机，负载 {load_}，16/8、28/4、32/8 头：num_warps 8 和 num_stages 1 的倍数，不计的写 None", tuple(tuple(round(v[k][0], 2) for k in (W8, S1)) if (v := count(3).get(f"{h}-{load_}")) else None for h in ("16x8", "28x4", "32x8")), w)

print("\n" + (f"有 {bad} 个数字与说明不一致" if bad else "以上数字全部与说明一致")); sys.exit(bool(bad))
