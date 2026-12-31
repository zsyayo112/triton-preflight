"""给单列 5 题、补充 11 题、33 条变体判分。看答案的值之前写好，只照 PROTOCOL 05:38 / 05:43 / 08:25 / 09:36 的规矩：
  python score_extra.py <答卷目录> <题面目录> <答案文件...>
判法：
- 一条算对：每一份「交卷」的答卷，修前都是「起不来」而且种类对，修后都是「起得来」（同一条路上别的核起不来也算错，自动调参在试的候选除外）。
- 题面没有修后版本的，只看修前。这种单独数，不和「两半都考」的混在一起报。
- 同一题交了几份（几张卡、几版 Triton）：全对才算对。几份不一样的，逐份列出来。
- 字节数：答案给了 Required 的，看修前算出的超限字节数里有没有一字节不差的，同时写一共算出了几个不同的数。
- 没考成的单独数，不算对也不算错。「另列」的相近版本只列出来，不进数。"""
import collections, json, os, sys
sub, qdir, ansf = sys.argv[1], sys.argv[2], sys.argv[3:]
load = lambda p: json.load(open(p, encoding="utf-8"))
KIND = {"共享内存超限": "共享内存超限", "Triton 编译报错": "编译报错", "线程数超限": "线程数超限"}
SINGLE = ("F02", "F13", "F15", "F16", "F21")
MAIN_REUSED = ("F07-2", "F07-3", "F07-4", "F07-5", "F07-6", "F14-1")  # 主卷里就跑过的，从主卷记录里摘的
want, NEW = {}, set()
for f in ("questions.json", "questions_more.json"):
    for q in load(f"{qdir}/{f}"):
        want[q["id"]] = KIND[q["类型"]]
        for v in q.get("变体") or []: want[v["编号"]] = KIND[v.get("类型") or q["类型"]]
for v in load(f"{qdir}/questions_variants.json"): want[v["编号"]] = KIND[v["类型"]]; NEW.add(v["编号"])
need = {}
for f in ansf:
    for x in load(f):
        for y in [x] + (x.get("变体答案") or []):
            k = y.get("编号") or y["id"]; n = y.get("Required")
            need.setdefault(k, n if isinstance(n, list) else [n] if n else [])


def judge(r, w):
    b, a, bad = r.get("before") or {}, r.get("after") or {}, []
    if b.get("verdict") != "起不来": bad.append(f"修前判「{b.get('verdict')}」")
    elif w not in (b.get("kind") or {}): bad.append(f"种类判成 {b.get('kind')}")
    if r.get("only_before"): return bad
    if a.get("verdict") != "起得来": bad.append(f"修后判「{a.get('verdict')}」{a.get('kind') or ''} {a.get('failed')}/{a.get('launches')}")
    more = {k: n for k, n in (a.get("others_failed") or {}).items() if "自动调优在试" not in k}
    if more: bad.append(f"修后还有别的核起不来 {more}")
    return bad


out = []
for name, f in (("单列", "answers-single"), ("补充", "answers-more"), ("变体", "answers-variants")):
    by = collections.OrderedDict()
    for l in open(f"{sub}/{f}.jsonl", encoding="utf-8"):
        r = json.loads(l); by.setdefault(r["id"], []).append(r)
    for i, rs in by.items():
        main = [r for r in rs if r.get("role") == "交卷"]
        if not main: out.append(dict(id=i, group=name, result="没考成", why=rs[0].get("reason") or "")); continue
        each = [(r, judge(r, want[i])) for r in main]
        got = sorted({x for r in main for x in (r.get("before") or {}).get("bytes_over") or []}); n = need.get(i) or []
        out.append(dict(id=i, group=name, result="错" if any(b for _, b in each) else "对", half=all(r.get("only_before") for r in main), kind=want[i],
                        each=[dict(tag=r.get("tag"), gpu=r["before"].get("gpu"), triton=r["before"].get("triton"), built=bool(r.get("self_built_triton")), bad=b, auto=bool(r["before"].get("only_autotune"))) for r, b in each],
                        bytes=None if not n else dict(want=n, hit=all(x in got for x in n), got=got), alike=[dict(role=r["role"], triton=(r.get("before") or {}).get("triton"), bad=judge(r, want[i])) for r in rs if r.get("role") != "交卷"]))
for g in ("单列", "补充", "变体"):
    print(f"\n== {g}")
    for o in (o for o in out if o["group"] == g):
        if o["result"] == "没考成": print(o["id"], "没考成 |", o["why"]); continue
        b = o["bytes"]; bt = "答案没给数字" if not b else f"{'一字节不差' if b['hit'] else '没对上'}（答案 {b['want']}，算出 {len(b['got'])} 个不同的数{'' if len(b['got']) > 1 else ' ' + str(b['got'])}）"
        print(o["id"], o["result"], o["kind"], "| 只考修前" if o["half"] else "| 两半都考", "| 新变体" if o["id"] in NEW else "", "| 主卷里跑过" if o["id"] in MAIN_REUSED else "", "|", bt)
        for e in o["each"]:
            if e["bad"] or len(o["each"]) > 1 or e["built"] or e["auto"]: print("    ", e["gpu"], e["triton"], "自己编的" if e["built"] else "", "起不来的全是自动调参的候选" if e["auto"] else "", "对" if not e["bad"] else "；".join(e["bad"])[:300])
        for e in o["alike"]: print("     另列（不进数）", e["triton"], "结论也对" if not e["bad"] else "；".join(e["bad"])[:200], "|", e["role"][:60])
    x = [o for o in out if o["group"] == g]
    for nm, y in (("两半都考", [o for o in x if o["result"] != "没考成" and not o["half"]]), ("只考修前", [o for o in x if o["result"] != "没考成" and o["half"]])):
        b = [o for o in y if o["bytes"]]
        print(f"{g}·{nm}：{len(y)} 条，对 {sum(o['result'] == '对' for o in y)}；给了字节数的 {len(b)} 条里一字节不差 {sum(o['bytes']['hit'] for o in b)}，其中只算出一个数的 {sum(o['bytes']['hit'] and len(o['bytes']['got']) == 1 for o in b)}")
    print(f"{g}·没考成：{sum(o['result'] == '没考成' for o in x)}")
if "--json" in os.environ.get("SCORE_OUT", ""): print(json.dumps(out, ensure_ascii=False))
