"""自己写的一遍，不用别人的 rule.py。照 3.5.1 的 ast_to_ttir 走：按参数顺序往下，常量也按顺序往下，对上号的参数领走一个常量，领完看下一个；对不上就停在那儿不动了。
一个常量都没领到的参数，它的常量全丢。判据：丢的常量里有步长，就编不过。
用法：rule.py old            那 34 次
      rule.py say 记录 出处   给新启动写预测（看不到结论）
      rule.py check 预测 记录  拿真编的结果对"""
import collections, glob, gzip, hashlib, json, os, sys
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scan-20261231", "gfx1151-3.5.1+rocm7.2.4.gita272dfa8", "")


def lost(case):
    names = list(case["signature"]); left = [tuple(p) if isinstance(p, list) else (p,) for p, _ in case["constexprs"]]; got = set()
    has = {names[p[0]] for p in left}
    for i, n in enumerate(names):
        if left and left[0][0] == i: got.add(n); left.pop(0)
    return has - got


def rows(files):
    seen = {}
    for f in files:
        for l in (gzip.open if f.endswith(".gz") else open)(f, "rt", encoding="utf-8"):
            x = json.loads(l)
            if x.get("kernel") == "_small_copy_kernel" and x.get("case"): seen[x["launch"]] = x
    return seen


strides = {"source_strides", "dest_strides"}
if sys.argv[1] == "old":
    c = collections.Counter(); seen = rows(sorted(f for f in glob.glob(R + "*.jsonl.gz") if ".log.jsonl" not in f))
    for x in seen.values():
        m = lost(x["case"]); c["丢了步长" if m & strides else "丢了别的" if m else "没丢", x["verdict"]] += 1
    print(len(seen), "次：", dict(c))
elif sys.argv[1] == "say":
    out = {k: dict(source=x["source"], lost=sorted(lost(x["case"])), say="编不过" if lost(x["case"]) & strides else "编得过") for k, x in rows([sys.argv[2]]).items()}
    s = json.dumps(out, ensure_ascii=False, indent=1); open(sys.argv[3], "w", encoding="utf-8").write(s)
    for v in out.values(): print(v["say"], v["lost"], v["source"].split("::")[-1][:60])
    print("共", len(out), dict(collections.Counter(v["say"] for v in out.values())), "sha256", hashlib.sha256(s.encode()).hexdigest())
else:
    say, seen = json.load(open(sys.argv[2], encoding="utf-8")), rows([sys.argv[3]]); old = rows(sorted(f for f in glob.glob(R + "*.jsonl.gz") if ".log.jsonl" not in f))
    good = 0
    for k, v in say.items():
        x = seen.get(k); real = "没编" if x is None else "编不过" if x["verdict"] == "起不来·编译" else "编得过" if x["verdict"] in ("起得来", "压线") else x["verdict"]
        good += real == v["say"]; print("对" if real == v["say"] else "错", "预测", v["say"], "真编", real, "| 在 34 次里" if k in old else "", (x or {}).get("error", "").strip().splitlines()[-1:] if x and x.get("error") else "", v["source"].split("::")[-1][:50])
    print("对上", good, "/", len(say))
