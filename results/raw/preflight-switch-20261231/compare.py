"""回归对照：新版跑出来的，和封存的答案逐条比。用法: diff.py 清单 封存目录 新目录 [--all]
比的是：结论、共享内存字节、上限、最多几个线程、溢出、报错头一行、是不是自动调优在试、没跑完的用例、退出码"""
import collections, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
from preflight.runner import code, marked, load
from preflight.report import skipped
LIST, OLD, NEW = sys.argv[1:4]
old_skip = lambda r: bool(r.get("tuning")) and r["verdict"].startswith("起不来")  # 旧版的标签：候选起不来，一律算会跳过
def old_code(rs):
    v = {r["verdict"] for r in rs if not old_skip(r)}
    return 1 if v & {"起不来·内存", "起不来·编译"} else 2 if "没结论" in v or not v else 0
clean = lambda s: re.sub(r"0x[0-9a-f]+|(?<=内存超过 )\d+", "#", (s or "").strip().splitlines()[0] if (s or "").strip() else "")[:300]
item = lambda r: dict(verdict=r["verdict"], shared=r["shared"], limit=r["limit"], threads=r.get("max_threads"), vgpr_spill=r.get("vgpr_spill"), sgpr_spill=r.get("sgpr_spill"), scratch=r.get("scratch"), error=clean(r["error"]), tuning=bool(r.get("tuning")))
tot = collections.Counter(); rcs = {l.split()[1]: int(l.split()[3]) for l in open(NEW + "/run.log") if " 退出码 " in l}
for line in open(LIST):
    q, side, c, v, g, *_ = line.split(); name = f"{q}-{side}"
    a, b = marked(f"{OLD}/{name}.jsonl"), marked(f"{NEW}/{name}.jsonl") + load(f"{NEW}/{name}-replay.jsonl")  # F34 有一部分是照封存的参数重编的
    if name not in rcs: print(name, "还没跑"); tot["没跑"] += 1; continue
    A, B = ({(r["gpu"], r["cores"], r["triton"], r["sglang"], r["launch"]): r for r in x if r.get("launch")} for x in (a, b))
    tot["段"] += 1; tot["旧启动"] += len(A); tot["新启动"] += len(B); tot["两边都有"] += len(A.keys() & B.keys())
    for k in sorted(A.keys() - B.keys(), key=str): tot["新的少了"] += 1; print(name, "新的少了", A[k]["kernel"], A[k]["verdict"], A[k]["shared"], A[k]["source"][-90:])
    for k in sorted(B.keys() - A.keys(), key=str): tot["新的多了"] += 1; print(name, "新的多了", B[k]["kernel"], B[k]["verdict"], B[k]["shared"], B[k]["source"][-90:])
    for k in A.keys() & B.keys():
        x, y = item(A[k]), item(B[k]); d = {n: (x[n], y[n]) for n in x if x[n] != y[n]}
        tot["字节一样"] += x["shared"] == y["shared"]; tot["结论一样"] += x["verdict"] == y["verdict"]
        if old_skip(A[k]) != skipped(B[k]): tot["标签变了"] += 1; print(name, "标签变了", A[k]["kernel"], A[k]["verdict"], "会跳过" * old_skip(A[k]) or "没标", "→", "会跳过" * skipped(B[k]) or "没标", clean(A[k]["error"])[:80])
        if d: tot["有别的不同"] += 1; print(name, "不同", A[k]["kernel"], d)
    na, nb = (collections.Counter((r["source"], clean(r["error"])) for r in x if not r["kernel"]) for x in (a, b))
    tot["旧没跑完"] += sum(na.values()); tot["新没跑完"] += sum(nb.values())
    for k in na - nb: print(name, "没跑完的，只旧的有", k[0][-80:], "|", k[1][:200])
    for k in nb - na: print(name, "没跑完的，只新的有", k[0][-80:], "|", k[1][:200])
    ra, rb = old_code(a), code(b)
    if ra != rb or rb != rcs[name]: tot["退出码变了"] += 1; print(name, "退出码", ra, "→", rb, rcs[name])
print(dict(tot))
