"""在真卡上把一份题目（cases_*.py）逐条真的启动一遍，再和事先算好的对。只用 torch、triton，不用体检工具的任何代码。

  python on_card.py --cases cases_a10 --pred pred.jsonl --out card.jsonl [--sec 45]

起不起得来、要几字节，都听 Triton 和驱动的：起来了读编译结果里的 shared，起不来读报错里的 Required。
时间片到了退出码 3，再跑一遍接着来。每一条落一行，跑过的不重跑。"""
import argparse, importlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch, triton
from triton.runtime.driver import driver
from triton.runtime.errors import OutOfResources
from triton.runtime.jit import JITFunction


def launch(cases, name):
    """真的启动一条，返回这次启动的账"""
    log, run0 = [], JITFunction.run

    def spy(fn, *a, grid, warmup=False, **kw):
        row = dict(kernel=fn.__name__, opts={k: v for k, v in kw.items() if isinstance(v, (int, bool)) and (k.startswith("num_") or k.startswith("BLOCK"))}, grid=None if callable(grid) else [int(g) for g in grid]); log.append(row)
        try: k = run0(fn, *a, grid=grid, warmup=warmup, **kw)
        except OutOfResources as e:
            row.update(started=False, what=e.name, need=e.required, limit=e.limit, error=str(e)[:300]); raise
        torch.cuda.synchronize()
        row.update(started=True, need=k.metadata.shared)
        return k
    JITFunction.run = spy
    try: out = cases.go(name)
    except OutOfResources: out = None
    finally: JITFunction.run = run0
    if len(log) != 1: raise RuntimeError(f"{name} 启动了 {len(log)} 次内核，应该正好一次")
    if out is not None: log[0]["zeros"] = bool((out == 0).all())  # 全零进、全零出
    return log[0]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cases", required=True); ap.add_argument("--pred", required=True); ap.add_argument("--out", required=True); ap.add_argument("--sec", type=float, default=1e9)
    a, t0 = ap.parse_args(), time.time(); cases = importlib.import_module(a.cases)
    p, d = torch.cuda.get_device_properties(0), driver.active.utils.get_device_properties(0)
    me = dict(gpu=f"sm_{p.major}{p.minor}", name=p.name, limit=d["max_shared_mem"], triton=triton.__version__, torch=torch.__version__)
    done = {}
    if os.path.exists(a.out):
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l); done[r["name"]] = r
    for name in cases.CASES:
        if name in done: continue
        if time.time() - t0 > a.sec: print(f"时间片用完，{len(done)}/{len(cases.CASES)}"); return 3
        t = time.time(); r = dict(name=name, **launch(cases, name), card=me, sec=round(time.time() - t, 2)); done[name] = r
        with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        torch.cuda.empty_cache()
    pred = {}
    for l in open(a.pred, encoding="utf-8"):
        r = json.loads(l); pred[r["source"].split("[")[1][:-1]] = r
    assert set(pred) == set(done) == set(cases.CASES), "题目、预测、真卡三边的条目不一样"
    assert {r["gpu"] for r in pred.values()} == {me["gpu"]} and {r["triton"] for r in pred.values()} == {me["triton"].split("+")[0]}, "预测的卡或 Triton 版本和这台机器不一样"
    ok = lambda r: r["verdict"].startswith(("起得来", "贴边"))
    both = [(n, pred[n], done[n]) for n in cases.CASES]
    bad = [(n, x["verdict"], y["started"]) for n, x, y in both if ok(x) != y["started"]]
    diff = [(n, x["shared"], y["need"]) for n, x, y in both if x["shared"] != y["need"]]
    print(f"{me['name']}（{me['gpu']}），每个线程块上限 {me['limit']:,} 字节，Triton {me['triton']}")
    print(f"启动 {len(both)} 次。真卡上起不来 {sum(not y['started'] for *_, y in both)} 次；事先算的起不来 {sum(not ok(x) for _, x, _ in both)} 次；结论对不上的 {len(bad)} 条；字节数对不上的 {len(diff)} 条")
    for b in bad: print("  结论对不上", b)
    for x in diff: print("  字节对不上", x)
    return 0


if __name__ == "__main__": sys.exit(main())
