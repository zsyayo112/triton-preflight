#!/usr/bin/env python3
"""从封存的原始记录重新计算 README.md 里的每个数，与正文、表格逐格核对；任何一个不一致就报错，退出码非零。只需要 Python，不需要显卡，不使用产生记录的程序。

  python kernels/linear/recount.py            在仓库里运行，读 results/raw/boot2-* 和 boot3-*
  python recount.py --raw 目录 [目录 ...]       另外指定几次开机的记录；目录名要含 boot2、boot3 或 boot3-more（第 3 次开机最后补做的几项）

原始记录里的名称：原样 = 默认路径，垫行 = 行填充，切 N = 按 N 分块，Lt = 指定 hipBLASLt，新核 = 本目录的内核。
口径：每轮测量里先把一层四个线性层的耗时相加，再在同一轮内相除，取各轮的中位数；95% 区间用自助法，按测量轮次重抽 2,000 次。"""
import argparse, collections, glob, json, math, os, random, re, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__)); med = statistics.median
SHAPE = {"qkv": (6144, 4096), "o": (4096, 4096), "gate_up": (24576, 4096), "down": (4096, 12288), "lm_head": (151936, 4096)}
LAYER, LAYERS, KEY, NAMES, HOLE = "qkv+o+gate_up+down", 36, (1, 8, 64), {2: "第 2 次", 3: "第 3 次"}, "（待填）"
MISS, MAIN = "没有测到", "### 解码时的线性层"
f0, f1, f2 = (lambda x: f"{x:.1f}"), (lambda x: f"{x:,.1f}"), (lambda x: f"{x:.2f}")
fp = lambda p: f"{p:.3f}" if p >= 0.001 else f"{p:.{-math.floor(math.log10(p))}f}"  # p 值：很小时留一位有效数字
bad, text, seen = 0, "", []  # 不一致的个数；README 全文；核对过的每一项（名称、算出的数、说明里写的）


class Bit(str):
    """说明里的一小段文字，记得自己的起止位置"""
    at = None


def bit(a, b): x = Bit(text[a:b]); x.at = (a, b); return x


def say(name, got, want):
    global bad
    ok = got == want; bad += not ok; seen.append((name, got, want)); at = getattr(want, "at", None)
    print(f"  {'[相符]' if ok else '[不符！]'}  {name}：{got}" + ("" if ok else f"，说明里写的是 {want}" + (f"（第 {text.count(chr(10), 0, at[0]) + 1} 行）" if at else "")))


def pair(name, got, want):
    """got 是 None 表示没有这项记录，说明里就应当写（待填）、「没有测到」或「—」"""
    if got is None and want in (HOLE, MISS, "—"): seen.append((name, None, want))
    else: say(name, "没有记录" if got is None else got, want)


def cells(name, row, got):
    for i, (c, g) in enumerate(zip(row, got)): pair(f"{name}，第 {i + 1} 个数", g, c)


def find(q):
    """在说明里找一句话。□ 是一个数，… 是略过的文字，不管空格"""
    return re.search(r"\s*".join(rf"({HOLE}|{MISS}|\d[\d,]*(?:\.\d+)?)" if c == "□" else ".*?" if c == "…" else re.escape(c) for c in q if c != " "), text)


def prose(name, pattern, *got, gone=None):
    """核对正文里的一句话。没有记录时，说明里可以改成写明「没有测到」的另一句 gone"""
    m = find(pattern)
    if not m and gone and all(g is None for g in got): return say(name + "，没有记录，说明里已写明", bool(find(gone)), True)
    if not m: return say(name, "、".join(map(str, got)), "（没有找到这句话）")
    for i, g in enumerate(got): pair(name + (f"，第 {i + 1} 个数" if len(got) > 1 else ""), g, bit(*m.span(i + 1)))


TITLES = ("单层：", "整机解码", "对照登记", "一层耗时的一半", "没有用过的形状", "完整请求", "答题结果", "确定性推理", "图捕获", "换成 Llama", "三种调度方式", "几个请求同时到达", "重新开机后的复测")  # 各张表的表题里独有的一个词；前九个是最初的编号，后四个是后来加的


def tables():
    """{哪一张: [每行 [每格的文字]]}。按表题里的词认：某一项没有测到时少一张表，后面的表号会往前移"""
    out, printed = {}, []
    for m in re.finditer(r"\*\*表 (\d+)　(.*?)\*\*.*?\n\n((?:\|.*\n)+)", text):
        lines = [(m.start(3) + l.start(), l[0]) for l in re.finditer(r".+\n", m[3])][2:]; printed.append(int(m[1]))
        out[next(i + 1 for i, w in enumerate(TITLES) if w in m[2])] = [[bit(a + c.start(), a + c.end()) for c in re.finditer(r"(?<=\| )[^|\n]+?(?= \|)", l)] for a, l in lines]
    say("表号从 1 开始连续", printed, list(range(1, len(printed) + 1))); say("正文提到的表都在", all(int(x) in printed for x in re.findall(r"表 (\d+)", text)), True)
    return out


# ---------------------------------------------------------------- 读记录
def read(*paths):
    for f in paths:
        if os.path.exists(f):
            for l in open(f, encoding="utf-8"):
                try: yield json.loads(l)
                except ValueError: pass  # 中断时可能留下半行


def last(rows): k = max((r.get("run", 0) for r in rows), default=0); return [r for r in rows if r.get("run", 0) == k]  # 只用最后一次运行


class Boot:
    """一次开机的全部记录。第 2 次的线性层在 linear/，计时文件叫 final.jsonl；第 3 次只确认，在 linear-confirm/，叫 confirm.jsonl。"""
    def __init__(self, root):
        at = lambda *n: list(read(*(os.path.join(root, d, x) for d in ("linear", "linear-confirm") for x in n)))
        cell = lambda rows: {(r["set"], r["t"]): r for r in rows if r["us"]}
        self.one, self.held, self.det = cell(at("final.jsonl", "confirm.jsonl")), cell(at("other.jsonl")), cell(read(os.path.join(root, "linear-det", "det.jsonl")))
        self.switch, self.judge, self.serve = at("switch.jsonl"), at("judge.jsonl"), [r for r in last(at("serve/serve.jsonl", "serve.jsonl")) if r["what"] == "解码"]
        self.both, self.acc, self.graph = (last(list(read(os.path.join(root, d, d + ".jsonl")))) for d in ("both", "acc", "graph"))
        t = os.path.join(root, "linear", "table.json"); self.table = json.load(open(t)) if os.path.exists(t) else None


def extra_steps(root):
    """第 3 次开机最后补做的几项：Llama 的完整请求、全部 1,319 道题、再试一次图捕获，以及另外两种调度方式下的完整请求"""
    return {k: last(list(read(os.path.join(root, *f)))) if root else [] for k, f in (("llama", ("both-llama", "both.jsonl")), ("acc", ("acc-full", "acc.jsonl")), ("graph", ("graph", "graph.jsonl")), ("off", ("both-no-overlap", "both.jsonl")), ("first", ("both-after-prefill", "both.jsonl")))}


def retest(dirs):
    """第 3 次和第 4 次开机都测过的几项，各算出一个数：{项目: 数或 None}。dirs 是一次开机的几个目录，同一项有几份时取排在前面的"""
    load = lambda *p: next((x for d in dirs if (x := last(list(read(os.path.join(d, *p)))))), [])
    less, faster = (lambda k: (lambda xs: 100 * (1 - med(x["两项都换"][k] / x["只改设置"][k] for x in xs)))), {}
    for who, d, n in (("Qwen3-8B", "both", LAYERS), ("Llama-3.1-8B", "both-llama", 32)):
        for h in (32768, 8192):
            x = whole(load(d, "both.jsonl"), h, n); faster[f"{who}，历史 {h:,}"] = x and 100 * (1 - med(p / q for p, q in zip(x["两项都换"]["total_ms"], x["只改设置"]["total_ms"])))
    for n in (1, 4, 8): x = together(load("conc", "conc.jsonl"), n); faster[f"同时到达 {n} 个请求"] = x and less("wall_ms")(x)
    g = load("graph", "graph.jsonl"); v = lambda k, n: med(z) if (z := [r["tok_s"] for r in g if r["what"] == "解码" and r["arm"] == k and r["n"] == n and r["tok_s"]]) else None
    graph = {f"{n} 路": v("新核", n) and v("只改设置", n) and v("新核", n) / v("只改设置", n) for n in (1, 8)}
    d = {(r["set"], r["t"]): r for r in load("linear-det", "det.jsonl") if r["us"] and r["counts"]}
    plus = {f"T = {t}": (r := d.get((LAYER, t))) and ratio(total(r, lambda l: setting(l) or det(l)), total(r, new))[0] for t in KEY}
    first = {k: (x := whole(load(p, "both.jsonl"), 8192)) and med(x["两项都换"]["ttft_ms"]) for k, p in (("默认（重叠调度）", "both"), ("关闭重叠调度", "both-no-overlap"), ("预填充之后先返回", "both-after-prefill"))}
    rec = {k: {r["i"]: r for r in load("acc", "acc.jsonl") if "i" in r and r["arm"] == k} for k in ("原样", "两项都换", "原样（再测）")}; ids = set.intersection(*map(set, rec.values()))
    w = {(d, h): whole(load(d, "both.jsonl"), h) for d in ("both", "both-no-overlap", "both-after-prefill") for h in (32768, 8192)}; q = lambda d, h, arm, key: med(w[d, h][arm][key])  # 三种调度方式的代价
    sched = all(w.values()) and {(d, key): [100 * (q(d, h, arm, key) / q("both", h, arm, key) - 1) for h in (32768, 8192) for arm in w[d, h]] for d in ("both-no-overlap", "both-after-prefill") for key in ("step_ms", "total_ms")}  # 六种走法、两种历史，与默认调度相比变化的百分比
    went = {r["arm"]: r["went"]["注意力"]["一共"] for r in load("acc", "acc.jsonl") if r.get("what") == "这一遍"}; lost = lambda p, q: sum(right(rec[p][i]) and not right(rec[q][i]) for i in ids)
    return dict(faster=faster, graph=graph, plus=plus, first=first, sched=sched, acc=ids and [str(sum(right(q[i]) for i in ids)) for q in rec.values()], n=len(ids), pair=ids and (lost("原样", "两项都换"), lost("两项都换", "原样")), text={k: {i: q[i]["text"] for i in ids} for k, q in rec.items()}, batches={k: v / LAYERS for k, v in went.items()})  # 每一批预填充，每层各调用一次注意力内核


# ---------------------------------------------------------------- 单层
new, wv, det = (lambda l: l.startswith("新核")), (lambda l: l.startswith("wvSplitK")), (lambda l: l == "确定性推理")
plain, setting = (lambda l: l == "原样"), (lambda l: not (new(l) or wv(l) or det(l) or l == "原样（再测）"))


def best(r, s, keep):
    """一种形状里，名称满足 keep 的候选中位数最小的一个：(中位数, 每轮的耗时)"""
    xs = [(med(g[i] for g in r["us"]), i) for i, (q, l) in enumerate(r["tags"]) if q == s and keep(l)]
    return (min(xs)[0], [g[min(xs)[1]] for g in r["us"]]) if xs else None


def total(r, keep):
    """几种形状各取满足 keep 的最快候选，逐轮相加；缺一种形状就是 None"""
    xs = [best(r, s, keep) for s in r["set"].split("+")]
    return None if None in xs else [sum(g) for g in zip(*(x[1] for x in xs))]


def ratio(a, b):
    """加速比 = 基线耗时 ÷ 被测耗时，逐轮相除：(中位数, 95% 区间下限, 上限)"""
    if not a or not b: return None
    q, rng = [x / y for x, y in zip(a, b)], random.Random(0)
    z = sorted(med(rng.choices(q, k=len(q))) for _ in range(2000)); return med(q), z[50], z[1949]


# ---------------------------------------------------------------- 整机
def speed(rows, n):
    """n 路解码：{候选: 每轮的 token/秒}，只用四个候选齐全的轮次"""
    g = collections.defaultdict(dict)
    for r in rows:
        if r["n"] == n: g[r["round"]][r["arm"]] = r["tok_s"]
    full = [x for x in g.values() if len(x) == 4]; return {k: [x[k] for x in full] for k in full[0]} if full else None


def only(went, arm):
    """插件的计数依次是默认路径、只改设置、本目录内核、退回默认；只应当有 arm 对应的一项不是 0"""
    k = {"只改设置": 1, "新核": 2}.get(arm, 0); return went[k] > 0 and sum(went) == went[k]


def differ(rows, arm, ns=(1, 8)):
    """前 32 个输出 token 与默认路径不完全一致的请求数、请求总数"""
    base = {(r["n"], r["round"]): r["out"] for r in rows if r["arm"] == "原样"}
    xs = [x != y for r in rows if r["arm"] == arm and r["n"] in ns for x, y in zip(r["out"], base[r["n"], r["round"]])]; return sum(xs), len(xs)


def whole(rows, h, layers=LAYERS):
    """两项改动同时启用，历史 h：{走法: {时间: 每轮的毫秒数}}。只用六种走法齐全、缓存全部命中、内核确实换上、答满的轮次；两份默认路径的总时间相差 2% 以上，这一格不计入"""
    way, g, full = {"只改设置": "只改设置", "只换线性层": "新内核", "两项都换": "新内核"}, collections.defaultdict(dict), max((r["n_out"] for r in rows), default=0)
    def fine(r):
        k = way.get(r["arm"], "原样"); swapped = r["arm"] in ("只改设置", "只换注意力", "两项都换")
        return r["cached"] == h and r["n_out"] == full and r["linear"][k] > 0 and sum(r["linear"].values()) == r["linear"][k] and not r["attn"]["不支持"] and not r["attn"]["报错"] and (r["attn"]["换上了"] >= layers if swapped else r["attn"]["换上了"] == 0)
    for r in rows:
        if r["history"] == h: g[r["round"]][r["arm"]] = r
    good = [x for x in g.values() if len(x) == 6 and all(map(fine, x.values()))]
    out = {a: {k: [x[a][k] for x in good] for k in ("ttft_ms", "step_ms", "total_ms")} for a in good[0]} if good else None
    return out if out and abs(med(p / q for p, q in zip(out["原样（再测）"]["total_ms"], out["原样"]["total_ms"])) - 1) <= 0.02 else None


def together(rows, n, layers=LAYERS):
    """n 个请求同时到达：每一轮四种走法的记录。只用四种走法齐全、每个请求都答满、内核确实换上的轮次；两份默认路径的总时间相差 2% 以上，这一格不计入"""
    way, g = {"只改设置": "只改设置", "两项都换": "新内核"}, collections.defaultdict(dict)
    def fine(r):
        k = way.get(r["arm"], "原样"); swapped = r["arm"] in way
        return not r["bad"] and r["n_out"] == n * 96 and len(r["ttft_ms"]) == len(r["step_ms"]) == n and r["linear"][k] > 0 and sum(r["linear"].values()) == r["linear"][k] and not r["attn"]["不支持"] and not r["attn"]["报错"] and (r["attn"]["换上了"] == r["attn"]["一共"] >= layers if swapped else r["attn"]["换上了"] == 0)
    for r in rows:
        if r["n"] == n: g[r["round"]][r["arm"]] = r
    good = [x for x in g.values() if len(x) == 4 and all(map(fine, x.values()))]
    return good if good and abs(med(x["原样（再测）"]["wall_ms"] / x["原样"]["wall_ms"] for x in good) - 1) <= 0.02 else None


def right(r):
    """从回答的文字里取数：「####」后面紧跟的数（中间只隔空格和 $），没有就取全文最后一个数；与标准答案相等算对"""
    m = re.search(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", r["text"]); xs = [m[1]] if m else re.findall(r"-?\d[\d,]*(?:\.\d+)?", r["text"])
    return bool(xs) and abs(float(xs[-1].replace(",", "")) - r["gold"]) < 1e-6


def redraw(n, a, b):
    """按题重抽的 95% 区间：n 道题里有 a 道各减 1、b 道各加 1，有放回地重抽 n 道，合计值的精确分布取 2.5% 和 97.5% 分位，再除以 n"""
    f, top, z = math.lgamma, a + b + int(12 * math.sqrt(a + b)) + 20, collections.defaultdict(float)
    for x in range(top):
        for y in range(top): z[x - y] += math.exp(f(n + 1) - f(x + 1) - f(y + 1) - f(n - x - y + 1) + x * math.log(b / n) + y * math.log(a / n) + (n - x - y) * math.log(1 - (a + b) / n))
    out, c = [], 0
    for k in sorted(z):
        c += z[k]
        if c >= (0.025, 0.975)[len(out)]: out.append(k / n)
        if len(out) == 2: return out


def sign(b, c): return min(1, 2 * sum(math.comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c))  # 精确二项检验，双侧


# ---------------------------------------------------------------- 核对
def one(b, t, x, y): return ratio(total(b.one[LAYER, t], x), total(b.one[LAYER, t], y))
def srv(b, n, x="新核", y="只改设置"): return ratio(speed(b.serve, n)[x], speed(b.serve, n)[y])[0]


def extra(b, t):
    """确定性推理在某种形状上比别的设置都快时，把它算进「只改设置」的候选，用同一组测量重新计算本目录内核的加速比；否则返回 None"""
    r = b.det.get((LAYER, t))
    if not r or not r["counts"] or not total(r, new) or not any(best(r, s, det) and best(r, s, det)[0] < best(r, s, setting)[0] for s in LAYER.split("+")): return None
    return ratio(total(r, lambda l: setting(l) or det(l)), total(r, new))


def core(b, t): return extra(b, t) or one(b, t, setting, new)  # 本目录内核对只改设置


def under(head):
    """lm_head 单独看，哪几档 T 的加速比低于登记的 1.15。用没有舍入的数判断"""
    ts = [str(t) for t, x in head.items() if x < 1.15]; return f"T = {'、'.join(ts[:-1])}{' 和 ' if len(ts) > 1 else ''}{ts[-1]} 时低于登记的 1.15。" if ts else "三档都不低于登记的 1.15。"


def main():
    global text
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", nargs="*"); ap.add_argument("--readme", default=os.path.join(HERE, "README.md"))
    ap.add_argument("--main", default=os.path.join(HERE, "..", "..", "README.md"), help="仓库的主说明，里面有一段引用本目录的数"); a = ap.parse_args(); main_md = a.main
    roots = a.raw or sorted(glob.glob(os.path.join(HERE, "..", "..", "results", "raw", "boot[23]-*")))
    boot = {n: Boot(d) for d in roots for n in (2, 3) if f"boot{n}-2" in os.path.basename(os.path.normpath(d)) and glob.glob(os.path.join(d, "linear*"))}
    if 2 not in boot: sys.exit("没有找到第 2 次开机的记录，用 --raw 指定")
    more = extra_steps(next((d for d in roots if "boot3-more" in os.path.basename(os.path.normpath(d))), None))
    text = open(a.readme, encoding="utf-8").read(); T, b2, b3, bs = tables(), boot[2], boot.get(3), list(boot.values())
    b4 = next((d for d in a.raw or sorted(glob.glob(os.path.join(HERE, "..", "..", "results", "raw", "boot4-*"))) if "boot4" in os.path.basename(os.path.normpath(d))), None)
    redo = [retest(sorted((d for d in roots if "boot3" in os.path.basename(os.path.normpath(d))), key=lambda d: "boot3-more" not in d)), retest([b4])] if b4 else []  # 第 3 次开机的图捕获有两份，用最后补做的那份
    full4 = next((x for d in ([os.path.dirname(os.path.normpath(b4))] if b4 else []) for f in sorted(glob.glob(os.path.join(d, "boot[45]-*", "acc-full", "acc.jsonl*"))) if (x := last(list(read(f.removesuffix(".gz")))))), [])  # 加测的 1,319 道题，没有就是空的
    low4 = {k: min((z["faster"][k] for z in redo if z["faster"][k] is not None), default=None) for k in redo[0]["faster"]} if redo else {}  # 重新开机复测过的，正文引用较低的一次
    low = lambda f: min(f(b) for b in bs)  # 两次开机取较低的一次
    lower = lambda f: min(bs, key=f)       # 较低的是哪一次
    for n, b in boot.items(): say(f"{NAMES[n]}开机，不计入的单层配置数", sum(not r["counts"] for r in b.one.values()), 0)

    print("表 1　单层")
    for row in T[1]:
        t, n = int(row[0]), next(k for k, v in NAMES.items() if v == row[1]); r, got = n in boot and boot[n].one.get((LAYER, t)), [None] * 7
        if r:
            d, s, k, v = (total(r, x) for x in (plain, setting, new, wv))
            got = [f1(med(d)), f1(med(s)), f1(med(k)), v and f1(med(v)), f2(ratio(d, s)[0]), f2(ratio(s, k)[0]), v and f2(ratio(v, k)[0])]
        cells(f"T = {t}，{NAMES[n]}", row[2:], got)
    say("表题：三档 T 都快于只改设置", all(core(b, t)[0] > 1 for b in bs for t in KEY), True)
    gap = [1 / low(lambda b: one(b, t, wv, new)[0]) - 1 for t in (1, 8)]; gap = f"{min(gap) * 100:.0f}", f"{max(gap) * 100:.0f}"
    prose("表题：比 wvSplitK 慢多少", "T = 1 和 8 时，比 wvSplitK 慢 □% 到 □%", *gap)

    print("表 2　整机解码")
    for row in T[2]:
        p, n = int(row[0].split()[0]), next(k for k, v in NAMES.items() if v == row[1]); x, got = n in boot and speed(boot[n].serve, p), [None] * 6
        if x: got = [f0(med(x[k])) for k in ("原样", "只改设置", "新核")] + [f2(srv(boot[n], p, "只改设置", "原样")), f2(srv(boot[n], p)), "、".join("%d/%d" % differ(boot[n].serve, k, (p,)) for k in ("原样（再测）", "只改设置", "新核"))]
        cells(f"{p} 路，{NAMES[n]}", row[2:], got)
    say("每一轮都只走了指定的算法，没有退回", all(only(r["went"], r["arm"]) for b in bs for r in b.serve), True)
    whole1, whole8 = (low(lambda b: srv(b, p)) for p in (1, 8)); few, many = sorted((f0(whole1), f0(whole8)))
    prose("表题：整机的加速比", "每秒输出的 token 数是只改设置时的 □ 倍" if few == many else "每秒输出的 token 数是只改设置时的 □ 到 □ 倍", *dict.fromkeys((few, many)))

    print("表 3　对照登记的标准")
    for i, n in ((2, 2), (3, 3)):
        b = boot.get(n); q = b and all((LAYER, t) in b.one for t in KEY) and [core(b, t)[0] for t in KEY]; z = b and b.serve and [srv(b, p) for p in (1, 8)]
        mark = lambda xs, ok: "、".join(map(f2, xs)) + ("，满足" if ok else "，不满足")
        for row, g in zip(T[3], (q and mark(q, max(q) <= 1 / 0.9), q and mark(q, min(q) >= 1.15), z and mark(z, min(z) >= 1.10))): pair(f"{row[0]}，{NAMES[n]}", g or None, row[i])

    print("表 4　各形状，T = 1")
    for row in T[4]:
        r = b2.one["lm_head" if row[0] == "lm_head" else LAYER, 1]
        cells(row[0], row[1:], ["%s × %s" % tuple(f"{x:,}" for x in SHAPE[row[0]])] + [f1(best(r, row[0], k)[0]) for k in (plain, setting, new, wv)])

    r = b2.one[LAYER, 1]; cost, gain = {s: best(r, s, plain)[0] for s in LAYER.split("+")}, {s: best(r, s, plain)[0] - best(r, s, new)[0] for s in LAYER.split("+")}
    say("表题：默认路径上 gate_up 占一层耗时的几成", round(cost["gate_up"] / sum(cost.values()), 1), 0.5); say("表题：两步合计省时最多的形状", max(gain, key=gain.get), "gate_up")

    head = {t: low(lambda b: ratio(total(b.one["lm_head", t], setting), total(b.one["lm_head", t], new))[0]) for t in KEY}
    prose("lm_head 单独看", "lm_head 不在「一层四个线性层」的合计里。单独看，…本目录内核对只改设置的加速比在 T = 1、8、64 时为 □、□ 和 □；", *(f"{x:.3f}" for x in head.values())); say("lm_head 低于 1.15 的是哪几档 T", under(head) in text, True)

    def table(k, have, gone):
        """第 3 次开机才有的表：有记录才有这张表；没有记录，正文要写明原因"""
        if b3: say(f"{TITLES[k - 1]}：有记录才有这张表", k in T, bool(have)); have or say(f"{TITLES[k - 1]}：没有记录时写明原因", bool(find(gone)), True)

    print("表 5　选参数时没有用过的形状")
    held = {"Llama-3.1-8B：gate_up、down": "l8.gate_up+l8.down", "Llama-3.1-8B：lm_head": "l8.lm_head", "Qwen3-4B：o、gate_up、down": "q4.o+q4.gate_up+q4.down", "Qwen3-14B：qkv、o、gate_up、down": "q14.qkv+q14.o+q14.gate_up+q14.down"}
    odd = {k: ratio(total(r, setting), total(r, new))[0] for k, r in (b3.held if b3 else {}).items() if r["counts"] and total(r, new)}
    for row in T.get(5, []): cells(row[0], row[1:], [f2(odd[held[row[0]], t]) if (held[row[0]], t) in odd else None for t in KEY])
    table(5, odd, "没有用过的形状没有测到，原因是"); slow = sum(x < 1 for x in odd.values()); prose("没有用过的形状，变慢的配置数", "□ 种配置中有 □ 种变慢" if slow or not odd else "□ 种配置都没有变慢", *((str(len(odd)), str(slow)) if slow else (str(len(odd)),) if odd else (None, None)), gone="没有用过的形状没有测到，原因是")

    print("与注意力内核同时启用：Qwen3-8B 一张表，Llama-3.1-8B 一张表")
    alias, up = {"默认": "原样", "默认（再测）": "原样（再测）"}, lambda x, foe="只改设置", k="两项都换": med(p / q for p, q in zip(x[foe]["total_ms"], x[k]["total_ms"]))
    qwen, llama = ({h: whole(rows, h, n) for h in (32768, 8192)} for rows, n in ((b3.both if b3 else [], LAYERS), (more["llama"], 32)))
    for k, who, both, gone in ((6, "Qwen3-8B", qwen, "两项同时启用的完整请求没有测到，原因是"), (10, "Llama-3.1-8B", llama, "Llama-3.1-8B 没有测到，原因是")):
        for row in T.get(k, []):
            x, got = both[int(row[0].replace(",", ""))], [None] * 5
            if x: m = x[alias.get(row[1], row[1])]; got = [f1(med(m["ttft_ms"])), f2(med(m["step_ms"])), f"{med(m['total_ms']):,.0f}", None if row[1] == "默认" else f2(up(x, "原样", alias.get(row[1], row[1]))), f2(up(x, k=row[1])) if row[1] in ("只换注意力", "只换线性层", "两项都换") else None]
            cells(f"{who}，历史 {row[0]}，{row[1]}", row[2:], got)
        table(k, any(both.values()), gone)
        for h, x in both.items():
            if x: prose(f"{who}，历史 {h:,}，两项都换的总时间比只改设置少多少", f"{who}，历史 {h:,} 时少 □%", f"{(1 - med(p / q for p, q in zip(x['两项都换']['total_ms'], x['只改设置']['total_ms']))) * 100:.1f}")
            for w in ("只换注意力", "只换线性层"): x and say(f"{who}，历史 {h:,}，两项都换比{w}快", up(x, w) > 1, True)
        if any(both.values()): say(f"{who}，两份默认路径的总时间最多相差多少", f"{math.ceil(max(abs(up(x, '原样', '原样（再测）') - 1) for x in both.values() if x) * 1000) / 10:.1f}% 以内" in text, True)
    asked = [r for r in (b3.both if b3 else []) + more["llama"]]
    if asked: prose("完整请求", "新输入 □ 个 token，输出 □ 个", *("/".join(map(str, sorted({r[k] for r in asked}))) for k in ("new", "n_out")))
    save = {(w, h): x and (1 - med(p / q for p, q in zip(x["两项都换"]["total_ms"], x["只改设置"]["total_ms"]))) * 100 for w, both in (("Qwen3-8B", qwen), ("Llama-3.1-8B", llama)) for h, x in both.items()}
    if low4: save = {(w, h): low4[f"{w}，历史 {h:,}"] for w, h in save}
    if b3: say("Qwen3-8B 的两格都少 10% 以上，才写进主要结果", "**与注意力内核同时启用。**" in text, all(x is not None and x >= 10 for (w, _), x in save.items() if w == "Qwen3-8B"))
    if "**与注意力内核同时启用。**" in text: prose("主要结果里的同样几个数", "Qwen3-8B 少 □% 和 □%，Llama-3.1-8B 少 □% 和 □%", *(None if x is None else f"{x:.1f}" for x in save.values()))

    print("答题")
    def grade(rows):
        """一次答题：三遍的记录、三遍都答过的题、每遍的三个数、四个方向的不一致"""
        rs = [r for r in rows if "i" in r]; rec = {k: {r["i"]: r for r in rs if r["arm"] == k} for k in ("原样", "两项都换", "原样（再测）")}; ids = sorted(set.intersection(*map(set, rec.values())))
        say("逐题重新判分，与记录不同的题数", sum(right(r) != r["ok"] for r in rs), 0); say("每道题的输入都超过 8,192 个 token，输出都不超过 320 个", all(r["prompt"] > 8192 and r["n_out"] <= 320 for r in rs), True)
        def used(k):  # 这一遍走的内核：默认的两遍都不换；两项都换的那一遍都换上，没有一次退回默认
            z = next((r["went"] for r in rows if r.get("what") == "这一遍" and r["arm"] == k), None); on = k == "两项都换"; way = "新内核" if on else "原样"
            return z and z["线性层"][way] > 0 and sum(z["线性层"].values()) == z["线性层"][way] and not z["注意力"]["不支持"] and not z["注意力"]["报错"] and bool(z["注意力"]["换上了"]) == on
        say("答题的每一遍都只走了指定的内核", all(map(used, rec)), True); say("三遍都答完了全部的题", {len(q) for q in rec.values()}, {len(ids)})
        lost = lambda p, q: sum(right(rec[p][i]) and not right(rec[q][i]) for i in ids)
        return len(ids), {k: [f"{sum(f(q[i]) for i in ids):,}" for f in (right, lambda r: r["why"] == "length", lambda r: "####" not in r["text"])] for k, q in rec.items()}, (lost("原样", "两项都换"), lost("两项都换", "原样")), (lost("原样", "原样（再测）"), lost("原样（再测）", "原样"))
    gone, pq = "答题没有测到，原因是", lambda x: [str(x[0]), str(x[1]), fp(sign(*x))]
    first, full = (grade(rows) if rows else None for rows in (b3.acc if b3 else [], more["acc"])); main_ = full or first; table(7, main_, gone)
    if main_:
        n, sums, x, u = main_; prose("表题里的题数", "□ 道 GSM8K 题的答题结果", f"{n:,}")
        for row in T.get(7, []): cells(row[0], row[1:], sums[alias.get(row[0], row[0])])
        prose("两项都换与默认", "只有默认答对的有 □ 道，只有两项都换答对的有 □ 道，双侧精确二项检验 p = □", *pq(x)); prose("默认自己答两遍", "两个方向分别是 □ 道和 □ 道，p = □", *pq(u))
        p = sign(*x); say("p 小于 0.05 而且答对的少，才写答对率下降，写进主要结果", "**答对率下降。**" in text, p < 0.05 and x[0] > x[1]); say("p 小于 0.05 而且答对的多，才写这个方向的差别", "方向是两项都换答对的更多" in text, p < 0.05 and x[1] > x[0])
        if p >= 0.05: say("没有观察到差别", f"这 {n:,} 道题上没有观察到差别" in text, True)
        elif x[0] > x[1]: prose("主要结果里的答题", "默认答对 □ 道，两项都换答对 □ 道，双侧精确二项检验 p = □", sums["原样"][0], sums["两项都换"][0], fp(p))
        if full:
            a, b, k = full[2][0], full[2][1], full[0]; three = ((b - a) / k, *redraw(k, a, b)); sg = ["−" if z < 0 else "+" for z in three]
            prose("答对率之差的 95% 区间", "两项都换减去默认，答对率相差 %s□ 个百分点，95%% 区间为 %s□ 到 %s□（按题重抽）" % tuple(sg), *(f"{abs(100 * z):.2f}" for z in three))
            prose("主要结果里的题数和对错", "GSM8K 测试集的 □ 道题，两项都换答对 □ 道，默认的两遍答对 □ 道和 □ 道", f"{full[0]:,}", *(full[1][z][0] for z in ("两项都换", "原样", "原样（再测）")))
            same = lambda k: sum(r["text"] == q[r["i"]]["text"] for r in more["acc"] if "i" in r and r["arm"] == k and r["i"] in q); q = {r["i"]: r for r in more["acc"] if "i" in r and r["arm"] == "原样"}
            prose("答案逐字相同的题数", "与默认逐字相同的，两项都换有 □ 道，默认再答一遍有 □ 道", *(f"{same(k):,}" for k in ("两项都换", "原样（再测）")))
            prose("三遍各用多少秒", "三遍分别用时 □、□ 和 □ 秒", *(f"{next(r['sec'] for r in more['acc'] if r.get('what') == '这一遍' and r['arm'] == k):.0f}" for k in ("原样", "两项都换", "原样（再测）")))
    if first and full: n, sums, x, u = first; prose("先做的那一组", "先随机抽取 □ 道，三遍各答对 □ 道，两个方向各 □ 道不同，p = □", str(n), "/".join(dict.fromkeys(v[0] for v in sums.values())), "/".join(map(str, dict.fromkeys(x))), fp(sign(*x)))

    print("表 8　确定性推理")
    dt = {t: r for t in KEY if b3 and (r := b3.det.get((LAYER, t))) and r["counts"] and total(r, det) and total(r, new)}; table(8, dt, "单层没有测到，原因是")
    for row in T.get(8, []): r = dt.get(int(row[0])); cells(f"T = {row[0]}", row[1:], [f1(med(total(r, det))), f2(ratio(total(r, lambda l: setting(l) or det(l)), total(r, new))[0])] if r else [None] * 2)
    if b3:
        say("在有的形状上最快时，才写已经重新计算", "表 3 和主要结果按重新计算的加速比" in text, any(extra(b3, t) for t in KEY))
        say("三档 T 都测到、都不比其他设置快时，才写不变", "都没有比其他设置快，表 3 和主要结果不变" in text, len(dt) == len(KEY) and not any(extra(b3, t) for t in KEY))

    print("表 9　开启图捕获")
    G = more["graph"] or (b3.graph if b3 else [])  # 第一次尝试没有启用图捕获，有第二次的记录就用第二次的
    g = {(k, n): med(z) if (z := [r["tok_s"] for r in G if r["what"] == "解码" and r["arm"] == k and r["n"] == n and r["tok_s"]]) else None for k in ("原样", "原样（再测）", "只改设置", "新核") for n in (1, 8)}
    gone = "开启后的速度没有测到，原因是"; table(9, any(g.values()), gone)
    for row in T.get(9, []): cells(row[0], row[1:], [z and f0(z) for z in (g[{"本目录内核": "新核"}.get(row[0], alias.get(row[0], row[0])), n] for n in (1, 8))])
    two = {n: f"{abs(g['原样（再测）', n] / g['原样', n] - 1) * 100:.1f}" for n in (1, 8) if g["原样（再测）", n] and g["原样", n]}
    if len(two) == 1: n, x = next(iter(two.items())); prose("两次默认相差多少", f"两次默认只有 {n} 路都测到，相差 □%", x)
    else: prose("两次默认相差多少", "两次默认相差 □%（1 路）和 □%（8 路）", *map(two.get, (1, 8)), gone="两次默认没有都测到" if any(g.values()) else gone)
    if b3:
        note = lambda k, what, key: next((r[key] for r in G if (r["arm"], r["what"]) == (k, what)), None); ran = {k for (k, n), z in g.items() if z}
        say("服务日志里的解码全部走了图", all(note(k, "日志", "graph_on") and note(k, "日志", "decode_graph_off") == 0 for k in ran), True); say("捕获时走的全是指定的那种算法", all(only(note(k, "起来了", "went_boot") or [0] * 4, k) for k in ran), True)
        say("四种走法都测全，才写没有卡死", "四次服务都没有卡死" in text, all(g.values()) and not any(r["what"] in ("卡住或出错", "服务没起来") for r in G))
        if more["graph"]: say("第一次尝试没有启用图捕获", any(r.get("graph_on") for r in b3.graph), False)
        if all(g.values()): prose("开启图捕获后，本目录内核对只改设置的加速比", "开启后，本目录内核对只改设置的加速比为 □（1 路）和 □（8 路）", *(f2(g["新核", n] / g["只改设置", n]) for n in (1, 8)))
        for n in (1, 8): say(f"{n} 路没有更快时，说明里写明", f"开启图捕获时，本目录内核 {n} 路没有比只改设置快" in text, bool(g["新核", n] and g["只改设置", n] and g["新核", n] <= g["只改设置", n]))

    print("表 11　三种调度方式")
    base, off, first_ = way3 = ("默认（重叠调度）", "关闭重叠调度", "预填充之后先返回"); z = {(k, h): whole(rows, h) for k, rows in zip(way3, (b3.both if b3 else [], more["off"], more["first"])) for h in (32768, 8192)}
    for row in T.get(11, []):
        x = z[row[1], int(row[0].replace(",", ""))]; m = x and x["两项都换"]; cells(f"历史 {row[0]}，{row[1]}", row[2:], [f1(med(m["ttft_ms"])), f2(med(m["step_ms"])), f"{med(m['total_ms']):,.0f}"] if m else [None] * 3)
    if b3: say("三种调度方式都测到，才有这张表", 11 in T, all(z.values()))
    if all(z.values()):
        t = lambda k, h, arm="两项都换", key="ttft_ms": med(z[k, h][arm][key]); guess = lambda h: t(base, h, "只换注意力") + t(base, h, "只换线性层") - t(base, h, "原样")
        prose("两项都换的首 token，实测和推算", "历史 8,192、两项都换的首 token 是 □ 毫秒；按两项各自省下的时间相加，应为 □ 毫秒", f1(t(base, 8192)), f1(guess(8192))); say("历史 32,768 时实测与推算相差不到 1 毫秒", abs(t(base, 32768) - guess(32768)) < 1, True)
        step = lambda k: [t(k, h, arm, "step_ms") / t(base, h, arm, "step_ms") - 1 for h in (32768, 8192) for arm in z[k, h]]
        prose("关闭重叠调度的代价", "六种走法的每步解码都变慢 □% 到 □%", *(f"{f(step(off)) * 100:.1f}" for f in (min, max))); prose("先返回的代价", "解码仍然重叠，每步解码的变化不超过 □%", f"{math.ceil(max(map(abs, step(first_))) * 1000) / 10:.1f}")
        say("两种做法都没有缩短两项都换的总时间", all(t(k, h, key="total_ms") >= t(base, h, key="total_ms") for k in (off, first_) for h in (32768, 8192)), True)
        c = next((os.path.join(d, "both-after-prefill", "count.bin") for d in roots if os.path.exists(os.path.join(d, "both-after-prefill", "count.bin"))), None); say("先返回的修改在每个计时的请求上都起了作用", bool(c) and int.from_bytes(open(c, "rb").read(8), "little") >= len(more["first"]), True)

    print("表 12　几个请求同时到达")
    rows = last(list(read(*(p for d in roots for p in glob.glob(os.path.join(d, "conc", "conc.jsonl")))))); ns = (1, 4, 8); once = {n: together(rows, n) for n in ns}
    if b3: say("三种请求数都测到，才有这张表", 12 in T, all(once.values()))
    up = lambda n, foe, k="两项都换": med(x[foe]["wall_ms"] / x[k]["wall_ms"] for x in once[n]); get = lambda n, k, f: med(f(x[k]) for x in once[n])
    for row in T.get(12, []):
        n, k = int(row[0].split()[0]), alias.get(row[1], row[1])
        cells(f"同时 {row[0]}，{row[1]}", row[2:], [f1(get(n, k, lambda r: med(r["ttft_ms"]))), f2(get(n, k, lambda r: med(r["step_ms"]))), f"{get(n, k, lambda r: r['wall_ms']):,.0f}", f1(get(n, k, lambda r: r["tok_s"])), None if k == "原样" else f2(up(n, "原样", k)), f2(up(n, "只改设置", k)) if k == "两项都换" else None] if once[n] else [None] * 6)
    if all(once.values()):
        prose("比只改设置少多少", "1、4、8 个请求时比只改设置分别少 □%、□% 和 □%", *(f"{(1 - med(x['两项都换']['wall_ms'] / x['只改设置']['wall_ms'] for x in once[n])) * 100:.1f}" for n in ns))
        say("请求越多，收益越小", up(1, "原样") > up(4, "原样") > up(8, "原样") and up(1, "只改设置") > up(4, "只改设置") > up(8, "只改设置"), True)
        prose("与默认相比，每步解码省下的时间", "分别是 □、□ 和 □ 毫秒，而每步的总耗时随请求数增加", *(f1(get(n, "原样", lambda r: med(r["step_ms"])) - get(n, "两项都换", lambda r: med(r["step_ms"]))) for n in ns))
        say("4 个和 8 个请求都分两批完成预填充，1 个只有一批", {(n, r["prefills"]) for n in ns for x in once[n] for r in x.values()}, {(1, 1), (4, 2), (8, 2)})
        say("最慢的首 token 与中位数相差不到 1 毫秒", max(max(r["ttft_ms"]) - med(r["ttft_ms"]) for n in ns for x in once[n] for r in x.values()) < 1, True)
        say("每个请求的历史和新输入", {(r["history"], r["new"]) for r in rows}, {(8192, 64)})
        alone = whole(b3.both, 8192); say("登记的预测：1 个请求时与完整请求那一格相差 0.02 以内；4 个、8 个时不到默认的 0.80 倍，也比只改设置短；请求越多收益越小", bool(alone) and abs(1 / up(1, "原样") - med(p / q for p, q in zip(alone["两项都换"]["total_ms"], alone["原样"]["total_ms"]))) <= 0.02 and all(up(n, "原样") > 1 / 0.8 and up(n, "只改设置") > 1 for n in (4, 8)) and up(1, "原样") > up(4, "原样") > up(8, "原样"), True)

    if b3: say("第 4 次开机有记录，才有复测的表", 13 in T, bool(b4))
    if b4:
        print("表 13　重新开机后的复测")
        kinds = {"总时间比只改设置少": ("faster", lambda x: f"{x:.1f}%"), "解码加速比，开启图捕获": ("graph", f2), "单层加速比，确定性推理的内核计入候选": ("plus", f2), "首 token，历史 8,192": ("first", lambda x: f"{x:.1f} 毫秒")}; done = collections.Counter()
        for row in T.get(13, []):
            k, _, item = row[0].partition("："); key, show = kinds.get(k, (None, None))
            if key: got = [z[key].get(item) for z in redo]; cells(row[0], row[1:3], [None if x is None else show(x) for x in got]); done[key] += 1
            elif "1,319" in item + k: cells(row[0], row[1:3], ["、".join(q[1][z][0] for z in ("原样", "两项都换", "原样（再测）")) for q in (full, grade(full4))]); done["full"] += 1
            else: cells(row[0], row[1:3], ["、".join(z["acc"]) if z["acc"] else None for z in redo]); done["acc"] += 1
        say("复测的每一项都在表里", dict(done), dict(faster=len(redo[1]["faster"]), graph=2, plus=3, first=3, acc=1, **(dict(full=1) if full4 else {})))
        if full4:
            n, sums, x, u = grade(full4); three = [sums[z][0] for z in ("两项都换", "原样", "原样（再测）")]
            prose("第 5 次开机的 1,319 道题，逐题配对", "第 5 次开机的 □ 道题中，默认答对而两项都换答错的有 □ 道，相反的有 □ 道，双侧精确二项检验 p = □；默认的两遍之间，两个方向是 □ 道和 □ 道", f"{n:,}", *pq(x), str(u[0]), str(u[1]))
            prose("主要结果里第 5 次开机的 1,319 道题", "第 5 次开机重答一轮，两项都换答对 □ 道，默认的两遍答对 □ 道和 □ 道，p = □", *three, fp(sign(*x))); say("第 5 次开机的 1,319 道题没有观察到差别", sign(*x) >= 0.05, True)
            say("两次开机答的是同一批 1,319 道题", {r["i"] for r in full4 if "i" in r}, {r["i"] for r in more["acc"] if "i" in r})
        prose("两次开机中较低的一次，完整请求", "Qwen3-8B 少 □% 和 □%，Llama-3.1-8B 少 □% 和 □%", *(f"{low4[k]:.1f}" for k in list(low4)[:4])); prose("两次开机中较低的一次，几个请求同时到达", "同时到达 1、4、8 个请求时少 □%、□% 和 □%", *(f"{low4[k]:.1f}" for k in list(low4)[4:]))
        if redo[1]["sched"]:
            c = redo[1]["sched"]; off, early = ([c[d, k] for k in ("step_ms", "total_ms")] for d in ("both-no-overlap", "both-after-prefill"))
            prose("第 4 次开机，三种调度方式的代价", "第 4 次开机关闭重叠调度时，每步解码变慢 □% 到 □%，总时间变长 □% 到 □%；只在预填充之后先返回时，每步解码的变化不超过 □%，十二格的总时间都短 □% 到 □%", *(f"{f(x):.1f}" for x in off for f in (min, max)), f"{math.ceil(max(map(abs, early[0])) * 10) / 10:.1f}", f"{-max(early[1]):.1f}", f"{-min(early[1]):.1f}"); say("第 4 次开机，先返回时十二格的总时间都略短", len(early[1]) == 12 and max(early[1]) < 0, True)
        if redo[1]["pair"]:
            x, one_, two = redo[1]["pair"], redo[1]["acc"], redo[1]["text"]; prose("第 4 次开机的 200 道题，逐题配对", "第 4 次开机的 □ 道题中，有 □ 道默认答对而两项都换答错，□ 道相反，双侧精确二项检验 p = □", str(redo[1]["n"]), str(x[0]), str(x[1]), fp(sign(*x)))
            prose("主要结果里第 4 次开机的答题", "第 4 次开机复测其中随机抽取的 □ 道，两项都换答对 □ 道，默认的两遍都答对 □ 道，p = □", str(redo[1]["n"]), one_[1], one_[0], fp(sign(*x))); say("第 4 次开机，默认的两遍答对的一样多，逐字相同", (one_[0] == one_[2], two["原样"] == two["原样（再测）"]), (True, True))
            say("两次开机答的是同一批题", set(redo[0]["text"]["原样"]) == set(two["原样"]), True); same = lambda k: sum(redo[0]["text"][k][i] == t for i, t in two[k].items())
            prose("两次开机逐字相同的题数和分批", "与第 3 次开机相比，默认的答案有 □ 道逐字相同，两项都换有 □ 道；两项都换那一遍的预填充，两次开机分别是 □ 批和 □ 批", str(same("原样")), str(same("两项都换")), *(f"{z['batches']['两项都换']:g}" for z in redo))
        gap4 = [abs(redo[0]["faster"][k] - redo[1]["faster"][k]) for k in low4 if None not in (redo[0]["faster"][k], redo[1]["faster"][k])]; prose("两次开机相差多少个百分点", "两次开机相差不超过 □ 个百分点", f"{math.ceil(max(gap4) * 10) / 10:.1f}")

    print("正文")
    prose("本目录内核的耗时比 wvSplitK 多多少", "T = 1 和 8 时，它们的耗时比 vLLM 的 wvSplitK 多 □% 到 □%", *gap)
    b = lower(lambda b: one(b, 1, plain, setting)[0]); prose("只改设置，单层", "合计耗时从 □ 微秒降到 □ 微秒，加速比 □；", *(f1(med(total(b.one[LAYER, 1], x))) for x in (plain, setting)), f0(one(b, 1, plain, setting)[0]))
    b = lower(lambda b: srv(b, 1, "只改设置", "原样")); prose("只改设置，整机 1 路", "1 路解码从每秒 □ 个 token 提高到 □ 个", *(f0(med(speed(b.serve, 1)[x])) for x in ("原样", "只改设置")))
    prose("换内核，单层", "T = 1、8、64 的单层加速比为 □、□ 和 □，", *(f0(low(lambda b: core(b, t)[0])) for t in KEY))
    prose("换内核，整机", "1 路和 8 路的整机解码加速比都是 □。" if few == many else "1 路和 8 路的整机解码加速比分别是 □ 和 □。", *([few] if few == many else [f0(whole1), f0(whole8)]))
    if b3:
        pairs = [f(b3) / f(b2) - 1 for f in [lambda b, t=t, x=x, y=y: one(b, t, x, y)[0] for t in KEY for x, y in ((plain, setting), (setting, new))] + [lambda b, p=p, x=x: srv(b, p, *x) for p in (1, 8) for x in (("只改设置", "原样"), ("新核", "只改设置"))]]
        prose("两次开机的加速比相差多少", "两次开机的加速比最多相差 □%", f"{max(map(abs, pairs)) * 100:.1f}")
    prose("#62442 合并之后的整机加速比", "应按 □ 倍（1 路）和 □ 倍（8 路）理解", f2(whole1), f2(whole8))
    fill = lambda l: l == "垫行"; b = lower(lambda b: srv(b, 1)); x, r, h = speed(b.serve, 1), b.one[LAYER, 1], b.one["lm_head", 1]
    more = LAYERS * (med(total(r, fill)) - med(total(r, setting))) + best(h, "lm_head", fill)[0] - best(h, "lm_head", setting)[0]; guess = 1e6 / (1e6 / med(x["只改设置"]) - more)  # 36 层加输出头，每步再省多少微秒
    prose("推算：整机的只改设置加上分块", "约为每秒 □ 个 token，本目录内核的加速比会从 □ 降到 □；", f0(guess), f2(srv(b, 1)), f2(med(x["新核"]) / guess))
    r = b2.one[LAYER, 1]; d, k, p = (med(total(r, x)) for x in (plain, new, fill)); size = sum(n * k * 2 for n, k in (SHAPE[s] for s in LAYER.split("+"))); once = size / r["gbps"] / 1e3  # 权重的字节数，读一遍的微秒数
    prose("读一遍权重", "共 □ MB。以下是第 2 次开机的数：实测读带宽 □ GB/s，读一遍需要 □ 微秒；默认路径用时 □ 微秒，只用到读带宽的 □%", f"{size / 1e6:.0f}", f"{r['gbps']:.0f}", f0(once), f1(d), f"{once / d * 100:.0f}")
    prose("只做填充", "四个线性层都填充后，合计降到 □ 微秒", f1(p)); prose("占读带宽的比例", "仍只用到读带宽的 □%，换用本目录的内核后达到 □%", f"{once / p * 100:.0f}", f"{once / k * 100:.0f}")
    odds = [[sum(x) for x in zip(*(differ(b.serve, k) for b in bs))] for k in ("原样（再测）", "只改设置", "新核")]
    size = "/".join(map(str, sorted({len(x) for b in bs for r in b.serve for x in r["out"]})))
    prose("整机输出不一致的请求", "整机的 □ 个请求中，前 □ 个输出 token…默认路径自己重复运行时有 □ 个，只改设置有 □ 个，本目录内核有 □ 个", str(odds[0][1]), size, *(str(x[0]) for x in odds)); say("本目录内核不一致的请求多于默认路径自身的波动", "，多于默认路径自身的波动" in text, odds[2][0] > odds[0][0])
    prose("测量轮数", "单层每种配置至少 □ 轮，整机至少 □ 轮", str(min(len(r["us"]) for b in bs for r in (*b.one.values(), *b.held.values()))), str(min(len(v) for b in bs for n in (1, 8) for v in speed(b.serve, n).values())))
    env = collections.defaultdict(dict)
    for r in b2.switch:
        if r["us"] and r["set"] == LAYER and r["t"] in KEY: env[r["env"]][r["t"]] = sum(best(r, s, setting)[0] for s in LAYER.split("+"))
    g = [statistics.geometric_mean(v.values()) for v in env.values()]; say("ROCBLAS_USE_HIPBLASLT 比较过几种取值", len(g), 3); prose("ROCBLAS_USE_HIPBLASLT 的影响", "`ROCBLAS_USE_HIPBLASLT` 的三种取值，耗时相差在 □% 以内", f"{(max(g) / min(g) - 1) * 100:.1f}")
    wide = max(z[2] - z[1] for b in bs for t in KEY for z in [one(b, t, setting, new)]); prose("单层三档 T 的 95% 区间宽度", "95% 区间宽度都不超过 □", f"{math.ceil(wide * 100) / 100:.2f}")
    prose("填充多占的显存", "填充后的权重多占 □% 到 □% 的显存", f0(64 / 12288 * 100), f0(64 / 4096 * 100))
    say("T = 1 和 2 时，五种形状里选中逐元素相乘内核的种数", [sum(c["kind"] == "mul" for k, c in b2.table.items() if k.endswith(f",{t}")) for t in (1, 2)], [4, 4])
    say("table.json 与第 2 次开机选出的参数一致", json.load(open(os.path.join(HERE, "table.json"))) == b2.table, True)
    if b3:
        mine = lambda b: {(k, q, l) for k in b3.one if k in b.one for q, l in b.one[k]["tags"] if new(l)}; say("两次开机，本目录内核用的参数一致", mine(b3) <= mine(b2), True)

    print("数值正确性")
    for n, b in boot.items():
        cs, w = {r["case"]: r for r in b.judge if "case" in r and r["table"]}, {r["wrong"]: r["caught"] for r in b.judge if "wrong" in r}; say(f"{NAMES[n]}开机，有数值检查的记录", bool(cs and w), True)
        if not cs: continue
        ts, ok = [int(re.search(r"T=(\d+)", c)[1]) for c in cs], sum(r["ok"] for r in cs.values())
        big = sum(int(re.search(r"N=(\d+)", c)[1]) >= SHAPE["gate_up"][0] for c in cs)
        prose(f"{NAMES[n]}开机，通过的用例", "通过全部 □ 个用例，其中边界用例 □ 个、大形状 □ 个，T 从 □ 到 □；", str(ok), str(len(cs) - big), str(big), str(min(ts)), str(max(ts))); say(f"{NAMES[n]}开机，没有通过的用例", len(cs) - ok, 0)
        prose(f"{NAMES[n]}开机，拦截的写错版本", "□ 个故意写错的版本全部被拦截", str(sum(w.values()))); say(f"{NAMES[n]}开机，没有拦截的写错版本", len(w) - sum(w.values()), 0)
    prose("均方根误差是 F.linear 的几倍", "均方根误差不超过 `F.linear` 的 □ 倍", f"{max(r['rmse_x'] for b in bs for r in b.judge if 'case' in r and r['table'] and r['ok']):.4f}")
    whole_text = text; top = open(main_md, encoding="utf-8").read() if os.path.exists(main_md) else ""
    if MAIN in top:
        print("仓库主说明里的一段"); text = top[top.index(MAIN):]; text = text[:text.index("\n## ")]; b = lower(lambda b: one(b, 1, plain, new)[0]); r = b.one[LAYER, 1]
        prose("单层", "合计耗时从 □ 微秒降到 □ 微秒；其中只改设置可以降到 □ 微秒", *(f1(med(total(r, x))) for x in (plain, new, setting)))
        x1, x8 = (speed(lower(lambda b, n=n: srv(b, n, "新核", "原样")).serve, n) for n in (1, 8))
        prose("整机", "1 路解码从每秒 □ 个 token 提高到 □ 个，8 路从 □ 个提高到 □ 个；其中只改设置分别可以达到 □ 个和 □ 个", *(f0(med(v)) for v in (x1["原样"], x1["新核"], x8["原样"], x8["新核"], x1["只改设置"], x8["只改设置"])))
        prose("对 wvSplitK", "wvSplitK 比它快 □% 到 □%", *gap)
        if any(qwen.values()): prose("完整请求", "总时间比只改设置少 □%（历史 32,768）和 □%（历史 8,192）", *(f"{save['Qwen3-8B', h]:.1f}" for h in (32768, 8192)))
        if full: prose("答题", "答完 □ 道 GSM8K 题，两项都换答对 □ 道，默认的两遍答对 □ 道和 □ 道", f"{full[0]:,}", *(full[1][k][0] for k in ("两项都换", "原样", "原样（再测）")))
        text = whole_text
    left = text.count(HOLE); print("\n" + (f"说明里还有 {left} 处待填；" if left else "") + (f"有 {bad} 处与说明不一致" if bad else "已填的数字全部与说明一致" if left else "以上数字全部与说明一致")); sys.exit(bool(bad))


if __name__ == "__main__": main()
