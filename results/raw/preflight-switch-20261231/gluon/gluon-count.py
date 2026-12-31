"""封存过的记录里，有没有哪个数走过「照参数重编」这条路、又恰好是 Gluon 写的内核。
用法: python gluon-count.py <装了 SGLang 1.0.1 的 site-packages>
「照参数重编」的记录会带 was 或 how 这两个字段，run 截到就编的没有。内核是不是 Gluon 写的，看 1.0.1 源码里有没有 @gluon.jit"""
import collections, glob, gzip, json, os, re, sys
S, RAW = sys.argv[1].rstrip("/") + "/", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
text = {f[len(S):-3].replace("/", "."): open(f, encoding="utf-8").read() for f in glob.glob(S + "sglang/**/*.py", recursive=True)}
gluon = {m: set(re.findall(r"@gluon\.jit[^\n]*\n(?:@[^\n]*\n)*def (\w+)", t)) for m, t in text.items() if "gluon.jit" in t}
print(f"SGLang 1.0.1 里 Gluon 写的内核：{len(gluon)} 个文件，{sum(map(len, gluon.values()))} 个")
total = collections.defaultdict(collections.Counter)
for f in sorted(glob.glob(os.path.join(RAW, "**", "*.jsonl*"), recursive=True)):
    top = os.path.relpath(f, RAW).split(os.sep)[0]
    if ".log.jsonl" in f or top.startswith("preflight-switch"): continue
    with (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf-8") as h:
        for l in h:
            try: r = json.loads(l)
            except ValueError: continue
            if not isinstance(r, dict) or not isinstance(r.get("case"), dict) or "module" not in r["case"]: continue
            g, again = r["case"]["name"] in gluon.get(r["case"]["module"], ()), bool(r.get("was") or r.get("how"))
            total[top].update({"带启动参数的记录": 1, "其中 Gluon": g, "照参数重编的": again})
for k, c in total.items(): print(f"{k}: " + "，".join(f"{x} {n}" for x, n in c.items()))
check = [json.loads(l) for l in open(os.path.join(RAW, "kernel-check-20261231", "after.jsonl"), encoding="utf-8")]
print(f"kernel-check-20261231：{len(check)} 个文件，{sum(r['n'] for r in check)} 次启动，都是照参数重编的。源码里有 @gluon.jit 的文件：{[r['module'] for r in check if r['module'] in gluon] or '一个都没有'}")
