"""示例 PR 里「可用的改法」在真实显卡上的实测：num_warps 4 → 8，num_stages 2 → 1。内核正文不改，只改这两个启动参数。
做法：读 lean_bench.py 的原文，只多加一条臂（num_stages 改成 1），别的一个字不动，再按原来的方法跑探索集（阶段 A，12 种负载）。
用法和 lean_bench.py 一样: python lean_fix.py <lean_bench.py> <测速包目录> <输出.jsonl> --phase A --arms ..."""
import sys
src = open(sys.argv[1], encoding="utf-8").read()
def once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a); return s.replace(a, b)
src = once(src, '"lean_orig": dict(n=128, w=4, m=1)}', '"lean_orig": dict(n=128, w=4, m=1), "lean_s1": dict(n=128, w=4, m=1, st=1)}')
src = once(src, 'Proxy(LEAN, {"num_warps": s["w"]})', 'Proxy(LEAN, {"num_warps": s["w"], **({"num_stages": s["st"]} if "st" in s else {})})')
sys.argv = ["lean_bench.py", *sys.argv[2:]]
exec(compile(src, "lean_bench.py", "exec"), {"__name__": "__main__", "__file__": "lean_bench.py"})
