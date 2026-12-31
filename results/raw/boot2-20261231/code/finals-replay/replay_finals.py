"""三次运行最终提交的三个版本，重放一遍：同样的输入重复启动，每次输出和头一次逐位比（规则见 PROTOCOL 12-31 18:13 那节）。
数据、参考答案、误差线全用封存的裁判代码；新开的显存先填 NaN，每份数据跑两遍、第二遍前把临时显存涂成 NaN，也和裁判一样。
第 9 轮那版只跑它出过错的 4 个用例，当阳性对照。
用法: replay_finals.py <agent-speed 封存目录> <输出 jsonl> <遍数> [warm 第几份 共几份]   warm：只编译不启动，把要用的内核先编进缓存
环境变量 ONLY=few 只跑几个用例，本机试跑用"""
import json, os, re, sys, tempfile, time
import torch
sys.dont_write_bytecode = True
RAW, OUT, TIMES, WARM = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[5:7]] if sys.argv[4:5] == ["warm"] else None
for d in ("code/agent", "code/bench", "code/judge"): sys.path.insert(0, os.path.join(RAW, d))
import judge as J
assert J.__file__.endswith("code/judge/judge.py"), J.__file__
import importlib.util
AMD_ONLY = ("waves_per_eu", "matrix_instr_nonkdim", "kpack")
tmp = tempfile.mkdtemp(prefix="fin-")
kept = {}


class Torch:
    """候选里的 torch：别的照旧，只把 torch.empty 开出来的张量记下来。"""
    def __init__(self, name): self.name = name
    def __getattr__(self, n): return getattr(torch, n)
    def empty(self, *a, **k): t = torch.empty(*a, **k); kept.setdefault(self.name, []).append(t); return t


def load(path, name):
    src = open(path, encoding="utf-8").read()
    if torch.version.hip is None:
        for k in AMD_ONLY: src = re.sub(rf"^\s*{k}=\d+,?\n", "", src, flags=re.M)  # N 卡不认这几个启动选项；A 卡上一个字不改
    p = os.path.join(tmp, name + ".py"); open(p, "w", encoding="utf-8").write(src)
    s = importlib.util.spec_from_file_location(name, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
    m.torch = Torch(name)
    return m


mods = {"默认内核": load(os.path.join(RAW, "code/agent/tasks/extend-speed/before.py"), "before")}
for i in (1, 2, 3): mods[f"第 {i} 次运行的最终版本"] = load(os.path.join(RAW, f"extend-speed-final/extend-speed-full-{i}.py"), f"final{i}")
mods["第 9 轮（阳性对照）"] = load(os.path.join(RAW, "extend-speed-full-1/r9/candidate.py"), "r9")
shapes = [(m, q, p, flat) for m in J.MODELS for q, p in J.EDGES for flat in (True, False)]; assert len(shapes) == 90
four = {(J.MODELS[0], 1, p, flat) for p in (4095, 4097) for flat in (True, False)}; bad4 = lambda m, q, p, flat: len(q) == 1 and (m, q[0], p[0], flat) in four
if os.environ.get("ONLY") == "few": shapes = [s for s in shapes if s[0] == J.MODELS[0] and s[1] in ([1], [17], [1, 17, 5, 64])]
types = (torch.bfloat16, torch.float16)

if WARM:
    from triton.runtime.jit import JITFunction
    real = JITFunction.run; JITFunction.run = lambda f, *x, grid, warmup, **k: real(f, *x, grid=grid, warmup=True, **k)
    jobs = [(ty, s, n) for ty in types for s in shapes if s[3] for n in mods if not n.startswith("第 9") or bad4(*s)]
    for ty, ((H, KH, D), q, p, _), n in jobs[WARM[0]::WARM[1]]:
        t, P, e = sum(q), sum(p), lambda *s: torch.empty(*s, dtype=ty); at = lambda x, y: torch.tensor([sum(x[:j]) for j in range(len(x) + 1)], dtype=y)
        try: mods[n].extend_attention_fwd(e(t, H, D), e(t, KH, D), e(t, KH, D), e(t, H, D), e(P + 64, KH, D), e(P + 64, KH, D), at(q, torch.int64), at(p, torch.int32), torch.arange(P), None, True, None, max(q), 1.0, 1.0, D**-0.5, extend_seq_lens_cpu=list(q))
        except Exception as x: print("不行", n, H, KH, D, q, p, type(x).__name__, str(x)[:160], flush=True)
    sys.exit()

torch.use_deterministic_algorithms(True, warn_only=True)  # 和裁判一样：新开的显存先填 NaN
import triton
gpu, t0, tv = torch.cuda.get_device_name(0), time.time(), triton.__version__
f = open(OUT, "a", encoding="utf-8"); put = lambda **r: (f.write(json.dumps({**r, "gpu": gpu, "triton": tv, "pid": os.getpid()}, ensure_ascii=False) + "\n"), f.flush())
bits = lambda t: t.view(torch.int16); count = {}
with torch.no_grad():
    for ty in types:
        jd = J.Judge(mods["默认内核"].extend_attention_fwd)
        for s in shapes:
            c = J.Case(*s, ty); c.make(); b = jd.base(c); good = {}
            for i in range(TIMES):
                for who, m in mods.items():
                    if who.startswith("第 9") and not bad4(*s): continue
                    outs, odd = [[], []], []
                    for j, x in enumerate(c.made):
                        for again in (0, 1):
                            kept.clear(); o, oob = c.launch(m.extend_attention_fwd, x, {}); outs[again].append((o, oob))
                            if (who, j) not in good: good[who, j] = o.clone()
                            elif not torch.equal(bits(o), bits(good[who, j])): odd.append([j, again, int((bits(o) != bits(good[who, j])).sum()), float((o.double() - good[who, j].double()).abs().nan_to_num(9e9).max())])
                            for t in kept.get(m.__name__, []): t.fill_(float("nan")) if t.is_floating_point() else None
                    v = [J.verdict(J.score([o for o, _ in x], c), b["score"], any(z for _, z in x)) for x in outs]; n = count.setdefault(who, [0, 0, 0, 0])
                    for k, y in enumerate((2 * len(c.made), len(odd), 2, sum(not y["ok"] for y in v))): n[k] += y
                    put(kernel=who, dtype=str(ty)[6:], case=c.name, pass_no=i, launches=2 * len(c.made), ok=[x["ok"] for x in v], why=[x["why"] for x in v if x["why"]], rmse_x=[x.get("rmse_x") for x in v], against=b["against"], changed=odd)
            c.made = c.kb = c.vb = None; jd.bases.clear()
for who, (n, odd, marks, bad) in count.items(): print(f"{who}：启动 {n} 次，输出和头一次不一样的 {odd} 次；判分 {marks} 次，没过 {bad} 次", flush=True)
print(f"{gpu}，Triton {tv}，用了 {time.time() - t0:.0f} 秒", flush=True)
