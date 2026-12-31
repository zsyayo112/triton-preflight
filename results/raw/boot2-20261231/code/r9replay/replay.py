"""第 1 次第 9 轮那版在真卡上反复重放。数据、参考答案、误差线全用封存的裁判代码；每份数据跑两遍、第二遍前把临时显存涂成 NaN，也和裁判一样。
多做三件事：
  1. 同一份数据每次的输出逐位比。机器码和输入都没变，输出就该一位不差；差了就是执行不稳，比误差线灵敏得多。
  2. 把这一版切段用的两块临时显存（p_acc、p_ml）留住。输出一变，就和头一次的逐段比，说出是第几段、第几行、哪个数变了。
  3. 原来的内核和最后交的第 3 轮那版一起跑，当对照。
用法: replay.py <agent-speed-20261231 目录> <输出 jsonl> <遍数> [标签]
退出码 0 是跑完了（不管对错），最后一行是小结。"""
import json, os, re, sys, tempfile, time
import torch
sys.dont_write_bytecode = True
RAW, OUT, TIMES, TAG = sys.argv[1], sys.argv[2], int(sys.argv[3]), (sys.argv[4:] or ["-"])[0]
for d in ("code/agent", "code/bench", "code/judge"): sys.path.insert(0, os.path.join(RAW, d))
import judge as J
assert J.__file__.endswith("code/judge/judge.py"), J.__file__
import importlib.util
AMD_ONLY = ("waves_per_eu", "matrix_instr_nonkdim", "kpack")
tmp = tempfile.mkdtemp(prefix="r9-")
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


def where(name, now, first, H, KH):
    """临时显存里哪一段变了。只认第 9 轮那版的排法：[工作组, 段, 行, 头维] 和 [工作组, 两样, 段, 行]。"""
    if name != "r9" or len(now) != 2: return None
    acc, ml = ((a, b) for a, b in zip(now, first)); R = 16; S = ml[0].numel() // (KH * R * 2); D = acc[0].numel() // (KH * S * R); live = [r for r in range(R) if r % 4 == 0]
    bits = lambda t: t.view(torch.int32)
    a = (bits(acc[0]).view(KH, S, R, D) != bits(acc[1]).view(KH, S, R, D))[:, :, live]; m = (bits(ml[0]).view(KH, 2, S, R) != bits(ml[1]).view(KH, 2, S, R))[..., live]
    say = lambda t: t.nonzero().tolist()[:24]
    va, vb = acc[0].view(KH, S, R, D)[:, :, live], acc[1].view(KH, S, R, D)[:, :, live]
    return {"acc 变了的 [KV头,段,行]": say(a.any(-1)), "acc 每处变了几个数": a.sum(-1)[a.any(-1)].tolist()[:24], "acc 最大差": float((va - vb).abs().nan_to_num(9e9).max()), "最大值或分母变了的 [KV头,哪样,段,行]": say(m)}


mods = {"原来的": load(os.path.join(RAW, "code/agent/tasks/extend-speed/before.py"), "before"), "第 9 轮": load(os.path.join(RAW, "extend-speed-full-1/r9/candidate.py"), "r9"), "第 3 轮（最后交的）": load(os.path.join(RAW, "extend-speed-full-1/r3/candidate.py"), "r3")}
torch.use_deterministic_algorithms(True, warn_only=True)  # 和裁判一样：新开的显存先填 NaN
import triton
gpu, t0, tv = torch.cuda.get_device_name(0), time.time(), triton.__version__
f = open(OUT, "a", encoding="utf-8"); put = lambda **r: (f.write(json.dumps({"tag": TAG, **r, "gpu": gpu, "triton": tv, "pid": os.getpid()}, ensure_ascii=False) + "\n"), f.flush())
with torch.no_grad():
    count = {}
    for ty in (torch.bfloat16, torch.float16):
        cases = [J.Case(J.MODELS[0], [1], [p], flat, ty) for p in (4095, 4097) for flat in (True, False)]
        base, good = {}, {}
        for c in cases: c.make(); base[c.name] = J.score([c.launch(mods["原来的"].extend_attention_fwd, s, {})[0] for s in c.made], c)
        for i in range(TIMES):
            for c in cases:
                for who, m in mods.items():
                    outs, off, odd = [[], []], [], []
                    for j, s in enumerate(c.made):
                        for again in (0, 1):
                            kept.clear(); o, oob = c.launch(m.extend_attention_fwd, s, {}); mine = kept.get(m.__name__, [])
                            outs[again].append((o, oob)); key = (who, c.name, j)
                            if key not in good: good[key] = (o.clone(), [t.clone() for t in mine])
                            elif not torch.equal(o.view(torch.int16), good[key][0].view(torch.int16)):
                                d = (o.view(torch.int16) != good[key][0].view(torch.int16))[0]
                                odd.append({"第几份": j, "第几遍": again, "哪几个头": d.any(-1).nonzero().flatten().tolist(), "几个数": int(d.sum()), "最大差": float((o.double() - good[key][0].double()).abs().max()), "临时显存": where(m.__name__, mine, good[key][1], c.H, c.KH)})
                            for t in mine: t.fill_(float("nan"))
                    v = [J.verdict(J.score([o for o, _ in x], c), base[c.name], any(b for _, b in x)) for x in outs]
                    for again in (0, 1):
                        for j, ((o, _), s) in enumerate(zip(outs[again], c.made)):
                            e = float((o.double() - s["ref"]).pow(2).mean().sqrt()) / base[c.name]["rmse"]
                            if not e <= 1.5: off.append([j, again, round(e, 2)])
                    n = count.setdefault(who, [0, 0, 0]); n[0] += 2 * len(c.made); n[1] += len(odd); n[2] += sum(not x["ok"] for x in v)
                    put(kernel=who, dtype=str(ty)[6:], case=c.name, pass_no=i, ok=[x["ok"] for x in v], rmse_x=[x.get("rmse_x") for x in v], over=[x.get("max_over_ulp") for x in v], bad_copies=off, changed=odd)
for who, (n, odd, bad) in count.items(): print(f"{TAG} {who}：启动 {n} 次，输出和头一次不一样的 {odd} 次；按裁判的线，{TIMES * 8 * 2} 次判分里没过 {bad} 次", flush=True)
print(f"{TAG} {gpu}，Triton {tv}，用了 {time.time() - t0:.0f} 秒", flush=True)
