"""体检喂的形状 和 judge.py 自己造的张量，截下来的启动是不是同一次。只截参数，不编译"""
import os, sys, time
T0 = time.time(); say = lambda *x: print(f"[{time.time() - T0:.0f}]", *x, file=sys.stderr, flush=True)
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")); S = R + "/results/raw/agent-speed-20261231/"
sys.path[:0] = [R, R + "/agent", R + "/agent/tasks", R + "/judge"]
from preflight import shadow
class No:
    def submit(self, tag, work): pass
    def drain(self): pass
rec = shadow.Recorder("gfx1100", dict(triton="3.6.0", sglang="-"), No(), {}, lambda r: None)
shadow.install("gfx1100", rec)
import torch, triton, spy, extend, race
J = spy.load(R + "/judge/judge.py", "judge_speed"); say("Triton", triton.__version__)
J.Case.plain = lambda *a, **k: None  # 只要启动，不要参考答案
def hits(f): rec.hits = {}; f(); return list(rec.hits)
mine = {(m, tuple(q), tuple(p)): None for m in J.MODELS for q, p in J.EDGES}
names = {"原来的": R + "/agent/tasks/extend-speed/before.py", **{f"full-{i} 交的": S + f"extend-speed-full-{i}/final.py" for i in (1, 2, 3)}, **{f"{k} 第 4 轮": S + f"extend-speed-{k}/r4/candidate.py" for k in ("full-1", "full-2")}}
for n, path in names.items():
    mod, bad, all_, few = spy.load(path), [], set(), set()
    for m, q, p in mine:
        say(n, m, q, p)
        c = J.Case(m, list(q), list(p), True, torch.bfloat16); a = hits(lambda: c.launch(mod.extend_attention_fwd, c.make()[0], {}))
        name = f"{'x'.join(map(str, m))}:{'_'.join(map(str, p))}:{'_'.join(map(str, q))}"; b = hits(lambda: extend.shape_case(mod, name)); all_ |= set(a)
        if a != b: bad.append((name, a, b))
    for c in race.L.task_of("extend-speed")["cases"]: few |= set(hits(lambda: extend.shape_case(mod, c)))
    full = set()
    for c in race.task_of()["targets"][0]["cases"]: full |= set(hits(lambda: extend.shape_case(mod, c)))
    print(f"{n}：对错 {len(mine)} 种形状，和体检喂的逐条比，不同 {len(bad)} 种{bad[:2] or ''}。对错一共走到 {len(all_)} 次不同的启动；考试那 6 格盖住 {len(all_ & few)} 次，新的 {len(race.task_of()['targets'][0]['cases'])} 格盖住 {len(all_ & full)} 次（自己共 {len(full)} 次）", flush=True)
