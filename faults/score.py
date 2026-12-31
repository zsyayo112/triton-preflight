"""给历史故障考试判分。交卷之前写好的，只照 PROTOCOL 05:38 / 05:43 / 08:25 的规矩：
  python score_faults.py 答卷.jsonl 答案.json 题面.json [--single F02,F13,F15,F16,F21]
判法（开卷之前定死）：
- 一题算对：每一张交卷的卡，修前都是「起不来」而且种类对，修后都是「起得来」。只对一半算错。修后还有任何一次起不来（哪怕和这题的故障无关）也算错，另外写明。
  （第一版代码漏了这一条：只看题面点名的核，没看同一条路上别的核。独立重判时查出来，补上了。第一版判 F24 对，补上以后判错。）
- 字节数：答案给了 Required 的题，修前算出来的超限字节数里有没有一模一样的。同时写出一共算出了几个不同的数：只算出 1 个而且对上，和 10 个里碰上 1 个，不是一回事。
- 没考成：单独计数，不算对也不算错。照题面提交自己编 Triton 的题，分「算上」和「不算」两种报。"""
import collections, json, sys
sub, ans, que = sys.argv[1:4]
single = set((sys.argv[5] if len(sys.argv) > 5 else "F02,F13,F15,F16,F21").split(","))
rows = [json.loads(l) for l in open(sub, encoding="utf-8") if l.strip()]
A = {x["id"]: x for x in json.load(open(ans, encoding="utf-8"))}; Q = {x["id"]: x for x in json.load(open(que, encoding="utf-8"))}
KIND = {"共享内存超限": "共享内存超限", "Triton 编译报错": "编译报错", "线程数超限": "线程数超限"}
by = collections.OrderedDict()
for r in rows: by.setdefault(r["id"], []).append(r)
out = []
for i in Q:
    rs = by.get(i, []); main = [r for r in rs if r["role"] == "交卷"]
    if not main: out.append(dict(id=i, group="单列" if i in single else "主卷", result="没考成" if rs else "没交", why=next((r.get("reason") for r in rs if r.get("reason")), ""), bytes="", self_built=False)); continue
    want, bad = KIND[Q[i]["类型"]], []
    for r in main:
        b, a = r["before"] or {}, r["after"] or {}
        if b.get("verdict") != "起不来": bad.append(f"{b.get('gpu')} 修前判「{b.get('verdict')}」")
        elif want not in (b.get("kind") or {}): bad.append(f"{b.get('gpu')} 种类判成 {b.get('kind')}")
        if a.get("verdict") != "起得来": bad.append(f"{a.get('gpu') or b.get('gpu')} 修后判「{a.get('verdict')}」{a.get('kind') or ''} {a.get('failed')}/{a.get('launches')}")
        more = {k: n for k, n in (a.get("others_failed") or {}).items() if "自动调优在试" not in k}  # 自动调参的候选装不下，真机上会跳过，不算
        if more: bad.append(f"{a.get('gpu') or b.get('gpu')} 修后还有别的核起不来 {more}")
    need = A[i].get("Required"); need = need if isinstance(need, list) else [need] if need else []
    got = sorted({x for r in main for x in (r["before"] or {}).get("bytes_over") or []})
    btxt = "答案没给数字" if not need else ("全中" if all(n in got for n in need) else "没中") + f"（答案 {need}，算出 {len(got)} 个不同的数 {got[:8]}）"
    out.append(dict(id=i, group="单列" if i in single else "主卷", result="错" if bad else "对", why="；".join(bad), bytes=btxt, self_built=any(r.get("self_built_triton") for r in main), only_auto=any((r["before"] or {}).get("only_autotune") for r in main), triton=sorted({(r["before"] or {}).get("triton") or "" for r in main})))
for o in out: print(o["id"], o["group"], o["result"], "| 自己编的 Triton" if o["self_built"] else "", "| 只在自动调参的候选里" if o.get("only_auto") else "", "|", o["why"][:220], "|", o["bytes"], "|", " ".join(o.get("triton", [])))
for g in ("主卷", "单列"):
    x = [o for o in out if o["group"] == g]
    if not x: continue
    for name, y in (("算上自己编的", x), ("不算自己编的", [o for o in x if not o["self_built"]])):
        done = [o for o in y if o["result"] in ("对", "错")]; b = [o for o in done if o["bytes"].startswith(("全中", "没中"))]
        kinds = collections.Counter((Q[o["id"]]["类型"], o["result"]) for o in done)
        print(f"\n{g}（{name}）：考成 {len(done)} 题，对 {sum(o['result'] == '对' for o in done)}；没考成 {sum(o['result'] in ('没考成', '没交') for o in x)}；给了字节数的 {len(b)} 题里一字节不差 {sum(o['bytes'].startswith('全中') for o in b)}，其中只算出一个数的 {sum('算出 1 个' in o['bytes'] and o['bytes'].startswith('全中') for o in b)}；分类 {dict(kinds)}")
