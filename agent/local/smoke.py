"""开跑前的冒烟：答不答得完、改动块套不套得上、改得对不对，顺便记每秒多少 token、占多少显存。

  python smoke.py <llama-server> <放权重的目录> 结果.json

问的是给 Python 自带的三个模块加功能，和修复题无关。问法、采样参数、思考上限、回复上限、上下文、路数都和正式跑一样。
THINK=1500 这样设一下，会把思考上限临时调低，专门看想到一半被收尾以后还答不答得出来。"""
import glob, inspect, json, os, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE, PORT = os.path.dirname(os.path.abspath(__file__)), os.environ.get("PORT", "8080")
sys.path.insert(0, os.path.dirname(HERE)); import guard, loop, model
with open(os.path.join(HERE, "ask.json"), encoding="utf-8") as f: os.environ.update(AGENT_BASE_URL=f"http://127.0.0.1:{PORT}/v1", AGENT_API_KEY="own-server-" + os.urandom(16).hex(), AGENT_MODEL="Qwen4-35B-A3B-UD-Q6_K", AGENT_EXTRA=f.read())
if os.environ.get("THINK"): os.environ["AGENT_EXTRA"] = json.dumps({**json.loads(os.environ["AGENT_EXTRA"]), "reasoning_budget_tokens": int(os.environ["THINK"])})
LAST = model.ask()["reasoning_budget_message"].strip()


def shorten(m):
    f = m["shorten"]; return [f("Hello  wide world!", width=12), f("Hello  wide world!", width=12, side="left"), f("Hello  world!", width=12, side="left")] == ["Hello [...]", "[...] world!", "Hello world!"]


def batches(m):
    T = m["TopologicalSorter"]
    try: list(T({1: [2], 2: [1]}).static_batches()); return False
    except m["CycleError"]: return [sorted(b) for b in T({"d": "bc", "c": "a", "b": "a", "e": ""}).static_batches()] == [["a", "e"], ["b", "c"], ["d"]]


def merge(m):
    f = m["merge"]; return (list(f([1, 2, 2, 5], [2, 3, 5], unique=True)), list(f([5, 2], [5, 3, 2, 2], reverse=True, unique=True)), list(f(["a", "bb"], ["cc", "ddd"], key=len, unique=True)), list(f([1, 1], [1]))) == ([1, 2, 3, 5], [5, 3, 2], ["a", "bb", "ddd"], [1, 1, 1])


TASKS = [("textwrap", shorten, 'shorten 加一个参数 side，默认 "right"；填 "left" 时从开头截，保留结尾的词，占位符放在最前面。'),
         ("graphlib", batches, "TopologicalSorter 加一个方法 static_batches()：一批一批地产出节点，每批是一个元组，里面是这时所有前置都已经产出过的节点。有环要像 static_order 一样抛 CycleError。"),
         ("heapq", merge, "merge 加一个关键字参数 unique，默认 False；填 True 时，合并后的序列里相邻相等的只留第一个，给了 key 就按 key 比。")]


def ask(task):
    name, right, say = task; code = inspect.getsource(__import__(name))
    r = model.live([dict(role="system", content="你是写 Python 的工程师。只交改动，解释最多三句话。"), dict(role="user", content=f"# 任务\n给下面这个文件里的 {say}别的行为不变。\n\n# 怎么回\n{loop.FORMAT}\n\n# 当前文件\n```python\n{code}```\n")], 24000)
    thought = r.pop("thought"); r.update(task=name, think=len(thought), capped=thought.rstrip().endswith(LAST), tail=thought[-300:])
    if r["finish"] == "length": return dict(r, patch="没写完")
    try: m = {"__name__": "x"}; exec(guard.apply(code, r["text"]), m); return dict(r, patch="管用" if right(m) else "套上了，结果不对")
    except guard.Bad as e: return dict(r, patch=f"套不上：{str(e)[:120]}")
    except Exception as e: return dict(r, patch=f"套上了，跑不通：{type(e).__name__}：{str(e)[:120]}")


def vram():
    """显存，GB。直接读内核给的数，不用装工具。/dev/dri 里只有分给我们的卡，/sys 里可能有整台机器的"""
    return round(sum(int(open(f"/sys/class/drm/{os.path.basename(c)}/device/mem_info_vram_used").read()) for c in glob.glob("/dev/dri/card*")) / 1e9, 1)


def main(server, models, out):
    free, t = vram(), time.time()
    with open(out + ".log", "wb") as log: p = subprocess.Popen(["bash", os.path.join(HERE, "serve.sh"), server, models], stdout=log, stderr=log)
    try:
        while True:
            if p.poll() is not None: raise SystemExit(f"服务没起来，退出码 {p.returncode}，看 {out}.log")
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2); break
            except OSError: time.sleep(1)
        r = dict(ask=model.ask(), load_sec=round(time.time() - t, 1), vram_before_gb=free, vram_loaded_gb=vram()); print("起来了", {k: v for k, v in r.items() if k != "ask"}, flush=True)
        t = time.time()
        with ThreadPoolExecutor(len(TASKS)) as pool: r["asked"] = list(pool.map(ask, TASKS))
        r.update(vram_busy_gb=vram(), total_tps=round(sum(x["usage"]["completion_tokens"] for x in r["asked"]) / (time.time() - t), 1))
        with open(out, "w", encoding="utf-8") as f: json.dump(r, f, ensure_ascii=False, indent=1)
        for x in r["asked"]: print(f"{x['task']}：{x['patch']}。回了 {x['usage']['completion_tokens']:,} token，{x['sec']} 秒，思考{'写到上限被收尾' if x['capped'] else '自己写完的'}，结束原因 {x['finish']}", flush=True)
        print(f"合计每秒 {r['total_tps']} token，显存 {r['vram_busy_gb']} GB")
    finally:
        p.terminate()
        try: p.wait(15)
        except subprocess.TimeoutExpired: p.kill()


if __name__ == "__main__": main(*sys.argv[1:4])
