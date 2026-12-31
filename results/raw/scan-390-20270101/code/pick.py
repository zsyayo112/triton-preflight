"扫描里没有结论、别处又没有结论的启动，挑出来放宽时限重编。用法：pick.py <一种芯片的结果目录> <已有结论的编号>"
import sys, json, glob
d, have = sys.argv[1], set(open(sys.argv[2]).read().split()); rec = {}
for f in glob.glob(d + "/*.jsonl"):
    if f.endswith(".log.jsonl"): continue
    for l in open(f, encoding="utf-8"):
        try: r = json.loads(l)
        except ValueError: continue
        m = (r.get("case") or {}).get("module") or ""
        if r.get("kernel") and m.startswith("sglang.") and not m.startswith("sglang.test.") and (r["launch"] not in rec or rec[r["launch"]]["verdict"] == "没结论"): rec[r["launch"]] = r
for r in rec.values():
    if r["verdict"] == "没结论" and r["launch"] not in have: print(json.dumps(r, ensure_ascii=False))
