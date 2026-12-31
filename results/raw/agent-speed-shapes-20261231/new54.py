"""新的 54 格体检：两份漏过的要拦下；原来的内核和三份交上来的，一格都不许误拦（它们对错 90/90 都过了）"""
import collections, json, os, sys, time
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")); S = R + "/results/raw/agent-speed-20261231/"
sys.path[:0] = [R + "/agent", R + "/agent/tasks"]
import race, loop as L
t = race.task_of()
for n, path in (("full-1 第 4 轮", "extend-speed-full-1/r4/candidate.py"), ("full-2 第 4 轮", "extend-speed-full-2/r4/candidate.py"), ("原来的", None), *((f"full-{i} 交的", f"extend-speed-full-{i}/final.py") for i in (1, 2, 3))):
    t0 = time.time(); cells = L.preflight(t, open(S + path).read() if path else t["before"]); text, bad = L.told(t, cells, {})
    print(f"## {n}：{len(cells)} 格，{dict(collections.Counter(c['verdict'] for c in cells))}，{time.time() - t0:.0f} 秒\n{text[:1500]}\n", flush=True)
