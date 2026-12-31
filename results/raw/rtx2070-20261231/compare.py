"""逐条对照：真启动的结果和封存的预测。不用 on_card.py 里的比对。用法: python3 compare.py"""
import collections, hashlib, json, os, re
D = os.path.dirname(os.path.abspath(__file__)); rd = lambda f: [json.loads(l) for l in open(os.path.join(D, f), encoding="utf-8")]
sha = hashlib.sha256(open(os.path.join(D, "pred-sm_75-3.8.0.jsonl"), "rb").read()).hexdigest()
assert sha in open(os.path.join(D, "SEALED.txt"), encoding="utf-8").read(), "预测和封存时的指纹不一样"
P = {re.search(r"\[(.+)\]$", r["source"])[1]: r for r in rd("pred-sm_75-3.8.0.jsonl")}; C = {r["name"]: r for r in rd("card-2070.jsonl")}
assert set(P) == set(C) and len(C) == 72
said = lambda p: p["over"] == 0  # 没超过上限，就是说它起得来；正好等于上限的，体检单独标成「压线」，也算起得来
print("结论对不上的", [n for n in C if said(P[n]) != C[n]["started"]]); print("字节数对不上的", [n for n in C if P[n]["shared"] != C[n]["need"]])
no = [r for r in C.values() if not r["started"]]; edge = [r for r in C.values() if r["need"] == r["card"]["limit"]]
print(f"启动 {len(C)} 次，起来 {len(C) - len(no)} 次，拒绝 {len(no)} 次")
print("被拒的，报错里写的字节数和预测一样的", sum(int(re.search(r"Required: (\d+)", r["error"])[1]) == P[r["name"]]["shared"] for r in no), "次；最少超出", min(r["need"] - r["card"]["limit"] for r in no), "字节")
print("正好等于上限的", len(edge), "次，起来", sum(r["started"] for r in edge), "次"); print("各算子", dict(collections.Counter(r["kernel"] for r in C.values())))
