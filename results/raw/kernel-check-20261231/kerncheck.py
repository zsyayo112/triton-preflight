"""单算子那条路和 run 对不对得上：把 run 截到的每个算子，用 kernel 子命令按同样的参数再查一遍，逐条比结论和字节数。
用法: kerncheck.py 记录目录前缀 输出文件 [只查这些算子,逗号隔开]"""
import collections, glob, json, os, subprocess, sys, tempfile
pre, out, only = sys.argv[1], sys.argv[2], set(sys.argv[3].split(",")) if len(sys.argv) > 3 else None
S = os.environ["SGL"]
by = collections.defaultdict(list)
for p in sorted(glob.glob(pre + "*.jsonl")):
    if ".log." in p: continue
    for l in open(p):
        r = json.loads(l)
        if r.get("case") and r.get("launch") and (not only or r["kernel"] in only): by[r["case"]["module"]].append(r)
done = {json.loads(l)["module"] for l in open(out)} if os.path.exists(out) else set()
for m, rs in sorted(by.items()):
    if m in done: continue
    f = os.path.join(S, *m.split(".")) + ".py"
    if not os.path.exists(f): print("没有源码", m); continue
    rs = list({r["launch"]: r for r in rs}.values())
    with tempfile.TemporaryDirectory() as t:
        c = os.path.join(t, "c.jsonl"); o = os.path.join(t, "o.jsonl")
        open(c, "w").writelines(json.dumps(r) + "\n" for r in rs)
        p = subprocess.run([sys.executable, "-m", "preflight", "kernel", "--file", f, "--case", c, "--gpus", rs[0]["gpu"], "--triton", rs[0]["triton"], "--sgl", S, "--jobs", "1", "--out", o], capture_output=True, text=True)
        got = {r.get("was"): r for r in map(json.loads, open(o))} if os.path.exists(o) else {}
    bad = []
    for r in rs:
        g = got.get(r["launch"])
        if not g or (g["verdict"], g["shared"]) != (r["verdict"], r["shared"]): bad.append(dict(kernel=r["kernel"], launch=r["launch"], run=[r["verdict"], r["shared"]], kernel_=[g and g["verdict"], g and g["shared"]], error=(g and g["error"] or "")[:300], how=g and g.get("how"), why_heavy=g and g.get("why_heavy")))
    with open(out, "a") as h: h.write(json.dumps(dict(module=m, n=len(rs), how=dict(collections.Counter(str(g.get("how")) for g in got.values())), bad=bad), ensure_ascii=False) + "\n")
    print(m, len(rs), "不一致", len(bad), bad[0] if bad else "", flush=True)
