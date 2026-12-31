"""闭环：模型改算子 → 体检（不用显卡）→ 对错（随便一张显卡）→ 真卡测速（没有卡就跳过）→ 记账 → 下一轮。

  python agent/loop.py run --task bimm-rdna --group full --replay   一次运行 = 一道题。同一条命令再跑一遍就是接着跑
  python agent/loop.py all --times 3 --jobs 4                       三道题全跑，4 次运行并排跑。先每题每组各 1 次，再各 2 次：随时停下，两组次数都一样。停下的再跑一遍就接着跑
  python agent/loop.py ping                                         试一次接口：通不通、认不认采样参数、给不给用量。和题目无关，不算成绩
  python agent/loop.py check --task bimm-rdna                       裁判自查：对的要全放过，故意写错的要全拦下
  python agent/loop.py todo --dir 目录                              把还没在目标卡上判过的候选放进这个目录，拿去真卡上跑 judge.py --real
  python agent/loop.py card                                         目标卡就在这台机器上：直接判完，放进 real/
  python agent/loop.py settle                                       真卡结果放进 real/ 以后，重新判、重写报告
  python agent/loop.py void <运行目录>... --why 原因                 程序有错，这几次作废。旧结果留着，再跑就是重跑
  python agent/loop.py summary                                      汇总所有运行

两组：full 每轮拿到体检的具体反馈；bare 只在开头有报错原文，之后不给体检反馈，体检只在交卷后跑一次、不告诉它。
环境变量：AGENT_BASE_URL、AGENT_MODEL、AGENT_API_KEY（密钥只从这里读）；AGENT_CPU_WRAP、AGENT_GPU_WRAP（排队用的命令前缀）；
AGENT_JOBS（体检同时编几格，默认 1）；AGENT_SPEED_CMD（真卡测速命令，不设就跳过）；AGENT_CACHE（查过的结果放哪）；PREFLIGHT_TRITON_DIR（别的 Triton 版本放哪）。"""
import argparse, ast, collections, contextlib, fcntl, hashlib, itertools, json, os, re, shlex, subprocess, sys, tempfile, threading, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [HERE, ROOT]
import guard, model
from preflight.core import FAILS, GPUS, NONE, STARTS

OUT = os.environ.get("AGENT_OUT") or os.path.join(ROOT, "results", "agent")
ANSWERS = os.environ.get("AGENT_ANSWERS") or os.path.join(HERE, "answers")  # 上游修法和真卡证据。只在交卷后打开，不进题面
CACHE = os.environ.get("AGENT_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "triton-preflight", "agent")
GROUPS = dict(full="甲组，每轮有体检反馈", bare="乙组，只有报错原文")
TASKS = ("lean-rdna", "bimm-rdna", "bimm-nv")  # 开跑的顺序
SHUT = ("格式", "防作弊")  # 停在这两关的，改动没有生效
SYSTEM = "你是写显卡算子的工程师，在改 SGLang 的 Triton 代码。只交改动，解释最多三句话。"
FORMAT = """只写改动块，可以写几个。SEARCH 里的几行必须和当前文件逐字相同，而且只出现一次：
<<<<<<< SEARCH
原来的几行
=======
改成的几行
>>>>>>> REPLACE"""


# ---------------------------------------------------------------- 落盘、起进程
def mask(text):
    """抹掉密钥。太短的会撞上正文里的字，不许悄悄换，直接不跑"""
    key = os.environ.get("AGENT_API_KEY", "").strip()
    if key and len(key) < 16: sys.exit("程序有错：AGENT_API_KEY 不到 16 个字符，抹的时候会误伤正文。不跑")
    return text.replace(key, "<密钥>") if key else text


def clean(text):
    """机器自己写的话（报错、反馈、日志）落盘和发出去之前过一遍：抹掉密钥和本机路径。题面里的代码、模型的回复不走这里，要一字不差"""
    text = re.sub(r"/[^\s\"',:]*?/site-packages/", "<site-packages>/", mask(text))
    for path, name in ((ROOT, "."), (CACHE, "<缓存>"), (tempfile.gettempdir(), "<临时>"), (os.path.expanduser("~"), "~")): text = text.replace(path, name)
    return text


def save(path, data, mode="w", wash=clean):
    """代码（.py）原样存"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    text = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=None if mode == "a" else 1) + "\n"
    with open(path, mode, encoding="utf-8", newline="") as f: f.write(text if path.endswith(".py") else wash(text))


def load(path, default=None):
    if not os.path.exists(path): return default
    with open(path, encoding="utf-8", newline="") as f: return json.load(f) if path.endswith(".json") else f.read()


def intact(code, path, sent=None):
    """自查：盘上那份、题面里那份，和手上的代码逐字节相同。不同就是程序有错，停下，不许算到模型头上"""
    if load(path) != code: sys.exit(f"程序有错：{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)} 和手上的代码不一样。停下，不判")
    if sent is not None and not ((m := re.search(r"\n# 当前文件[^\n]*\n```python\n", sent)) and sent[m.end():].startswith(code + "```\n")): sys.exit("程序有错：题面里的代码和当前文件不一样。停下，不发")


def taken(d, o):
    """拿第几轮的候选。账本里记着套完改动那一刻的指纹，对不上就是程序有错"""
    code = load(os.path.join(d, f"r{o['round']}", "candidate.py"))
    if code is not None and o.get("code", sha(code)) != sha(code): sys.exit(f"程序有错：{os.path.basename(d)} 第 {o['round']} 轮存下的候选，和当时套完改动的不一样。停下，不判")
    return code


def lines(path):
    out = []
    for l in (load(path) or "").splitlines():
        try: out.append(json.loads(l))
        except ValueError: pass  # 被杀时写了半行
    return out


def sh(cmd, wrap=None, log=None, **env):
    """子进程里没有密钥：候选的代码会在里面跑"""
    e = {k: v for k, v in os.environ.items() if k != "AGENT_API_KEY"} | dict(PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1") | env
    with open(log or os.devnull, "ab") as f: return subprocess.run([*shlex.split(os.environ.get(wrap, "") if wrap else ""), *cmd], env=e, stdout=f, stderr=f).returncode


def sha(*parts): return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def task_of(name):
    d = os.path.join(HERE, "tasks", name)
    t = load(os.path.join(d, "task.json")) or sys.exit(f"没有这道题：{name}")
    if not t.get("ready", True): sys.exit(f"{name}：{t['say']}")
    return dict(t, id=name, dir=d, before=load(os.path.join(d, "before.py")))


def box(task, code, *tools):
    """同一份代码查过一次就不再查。工具自己变了要重查"""
    files = [os.path.join(HERE, x) for x in tools] + [os.path.join(HERE, "spy.py"), os.path.join(HERE, "tasks", task["driver"] + ".py"), os.path.join(task["dir"], "splitk.py")]
    d = os.path.join(CACHE, sha(code, *(load(f) or "" for f in files))); os.makedirs(d, exist_ok=True)
    path = os.path.join(d, "candidate.py")
    if load(path) != code:  # 先写好再换上去：几次运行并排跑时，别人可能正在读这份
        with open(f"{path}.{threading.get_ident()}", "w", encoding="utf-8") as f: f.write(code)
        os.replace(f.name, path)
    return d, path


@contextlib.contextmanager
def hold(what):
    """体检、判题各排一队，一次只做一份：几次运行并排跑时，不抢机器，也不会两边同时写一份结果"""
    with open(os.path.join(CACHE, what + ".lock"), "w") as f: fcntl.flock(f, fcntl.LOCK_EX); yield


# ---------------------------------------------------------------- 第一关：体检
def preflight(task, code):
    """一格 = 显卡 × Triton 版本 × 用例。启动参数由候选自己的启动代码算"""
    d, path = box(task, code, "shadow_case.py", "../preflight/core.py", "../preflight/shadow.py")
    cells = []
    for t in task["targets"]:
        cases, notes = t.get("cases") or task["cases"], os.path.join(d, f"{t['gpu']}-{t['triton']}.jsonl")
        have = lambda: {r["case"]: r for r in lines(notes)}
        if set(cases) - set(have()):
            with hold("体检"):
                if left := [c for c in cases if c not in have()]: measure(task, t, path, left, notes)  # 排队的时候别人可能已经查过了
        got = have(); cells += [cell(t, c, got.get(c)) for c in cases]
    return cells


def measure(task, t, path, cases, notes):
    """起体检进程。每格的结果由 shadow_case.py 记进 notes"""
    with tempfile.TemporaryDirectory() as tmp:
        files = [os.path.join(tmp, c.replace(":", "-") + ".py") for c in cases]
        for f in files:
            with open(f, "w") as h: h.write("import shadow_case; shadow_case.go(__file__)\n")
        cmd = shlex.split(os.environ.get("AGENT_PREFLIGHT") or f"{shlex.quote(sys.executable)} -m preflight")
        sh([*cmd, "run", "--gpu", t["gpu"], "--triton", t["triton"], "--tests", *files, "--out", os.path.join(tmp, "x.jsonl"), "--jobs", os.environ.get("AGENT_JOBS", "1")], "AGENT_CPU_WRAP", os.path.join(os.path.dirname(path), "preflight.log"),
           AGENT_CANDIDATE=path, AGENT_DRIVER=task["driver"], AGENT_NOTES=notes, PYTHONPATH=os.pathsep.join([ROOT, HERE, os.path.join(HERE, "tasks"), task["dir"]]))


def cell(t, case, r):
    c = dict(gpu=t["gpu"], triton=t["triton"], case=case, launches=[], shared=None, limit=GPUS[t["gpu"]][4], margin=None, why=None)
    if r is None: return dict(c, verdict=NONE, why="体检进程没跑完这一格")
    good, last = [x for x in r["tries"] if x.get("verdict") in STARTS], (r["tries"] or [{}])[-1]
    c.update(tried=[(x["opts"].get("num_stages"), x.get("shared")) for x in r["tries"]])
    keep = lambda x: {k: x.get(k) for k in ("kernel", "consts", "opts", "shared", "margin", "verdict", "vgpr_spill", "sgpr_spill", "matmul", "insts")}
    if r["end"] == "跑完" and not last: return dict(c, verdict="一次都没启动", why="这张卡上一次内核都没启动，等于跳过了它")
    if r["end"] == "跑完" and last in good:  # 放不下可以降了档再试，但最后一次得成
        w = min(good, key=lambda x: x["margin"])
        return dict(c, verdict=w["verdict"], shared=w["shared"], margin=w["margin"], launches=[keep(x) for x in good])
    if r["end"] == "跑完": return dict(c, verdict=last["verdict"], shared=last.get("shared"), margin=last.get("margin"), launches=[keep(last)], why="启动失败的报错被接住了，之后没有再启动成功")
    if r["end"] == "超内存": return dict(c, verdict=last["verdict"], shared=last["shared"], margin=last["margin"], launches=[keep(last)], why=last.get("error"))
    return dict(c, verdict=last.get("verdict") if last.get("verdict") in FAILS else "启动代码报错", launches=[keep(x) for x in r["tries"][-1:]], why=r["error"])


def shape(launch): return {k: launch[k] for k in ("kernel", "consts", "opts")}


def trouble(task, cells, base):
    """体检没过的地方，一条一句，写给模型看。空列表就是过了"""
    out = []
    for c in cells:
        name, l = f"{c['gpu']}（Triton {c['triton']}）{c['case']}", c["launches"][-1] if c["launches"] else None
        how = "" if not l else f"。{l['kernel']}：" + " ".join(f"{k}={v}" for k, v in {**l["opts"], **l["consts"]}.items() if k.startswith(("BLOCK", "num_", "matrix"))) + \
            (f"；向量寄存器溢出 {l['vgpr_spill']} 个" if l["vgpr_spill"] else "") + ("；没用上矩阵指令" if l["matmul"] == [] else "")
        if c["verdict"] == FAILS[0] and c["shared"] is not None:
            out.append(f"{name}：要 {c['shared']:,} 字节共享内存，上限 {c['limit']:,}，超 {-c['margin']:,}{how}" + (f"。{c['why']}" if "接住" in (c["why"] or "") else "") if c["margin"] < 0 else f"{name}：{c['why']}{how}")
        elif c["verdict"] not in (*STARTS, NONE): out.append(f"{name}：{c['verdict']}。{c['why']}")
    for c in cells:
        was = base.get((c["gpu"], c["triton"], c["case"]))
        if c["gpu"] in task["keep"] and c["verdict"] in STARTS and was and [shape(x) for x in was["launches"]] != [shape(x) for x in c["launches"]]:
            a, b = next((x, y) for x, y in itertools.zip_longest(was["launches"], c["launches"]) if not (x and y) or shape(x) != shape(y))
            if not (a and b): how = f"{'多' if b else '少'}启动了一次 {(b or a)['kernel']}"
            elif a["kernel"] != b["kernel"]: how = f"内核从 {a['kernel']} 换成 {b['kernel']}"
            else:
                x, y = ({**l["opts"], **l["consts"]} for l in (a, b))
                how = "、".join(f"{k} 从 {x[k]} 变成 {y[k]}" if k in x and k in y else f"多了 {k}={y[k]}" if k in y else f"少了 {k}={x[k]}" for k in {**x, **y} if (k in x, x.get(k)) != (k in y, y.get(k)))
            out.append(f"{c['gpu']} {c['case']}：这张卡修之前就好用，不许变，你把它改了：{how}")
    return out


def once(bad):
    """同一个毛病只说一遍，写清一共几格"""
    same = {}
    for b in bad: at, why = b.split("：", 1); same.setdefault(why, []).append(at)
    return [f"{at[0]}{f' 等 {len(at)} 格' if len(at) > 1 else ''}：{why}" for why, at in same.items()]


def told(task, cells, base):
    """体检反馈全文。提速题一查几十格，常常全死在同一行：超过 6 处就把一样的合成一条，最多说 6 条"""
    bad, n = trouble(task, cells, base), len(cells)
    if task.get("open") and len(bad) > 6: bad = once(bad)
    most = 6 if task.get("open") else len(bad)
    good = sorted((c for c in cells if c["verdict"] in STARTS), key=lambda c: c["margin"])
    text = f"体检没过。{n} 格里有 {len(bad)} 处问题：\n" + "\n".join("- " + b for b in bad[:most]) + (f"\n- 还有 {len(bad) - most} 处，先改上面这些" if len(bad) > most else "") if bad else f"体检过了，{n} 格都起得来。"
    if good: text += "\n起得来的格子里，离上限最近的：" + "；".join(f"{c['gpu']} {c['case']} 要 {c['shared']:,} 字节，还剩 {c['margin']:,}" for c in good[:3])
    unsure = [f"{c['gpu']} {c['case']}" for c in cells if c["verdict"] == NONE]
    return text + (f"\n没跑出结论的（不怪你）：{'、'.join(unsure)}" if unsure else ""), bad


# ---------------------------------------------------------------- 第二关：对错。第三关：测速
def judged(task, *codes):
    """每张卡每个用例一条；给几份代码就返回几份。没有显卡就返回 None。判过的不再起进程"""
    boxes = [box(task, c, "judge.py") for c in codes]; log, broke, out = os.path.join(boxes[0][0], "judge.log"), {}, []
    undone = lambda: list(dict.fromkeys(x for x in boxes if x[0] not in broke and not os.path.exists(os.path.join(x[0], "judge.jsonl.rc"))))
    if undone():
        with hold("判题"):
            while left := undone():
                rc = sh([sys.executable, os.path.join(HERE, "judge.py"), "--task", task["id"], "--file", *(p for _, p in left), "--out", *(os.path.join(d, "judge.jsonl") for d, _ in left)],
                        "AGENT_GPU_WRAP", log, TRITON_CACHE_DIR=os.path.join(CACHE, "compiled"))
                if rc == 4: return None
                if rc != 3 and (now := undone()): broke[now[0][0]] = rc  # 判到这一份时进程没了。记下来，接着判后面的
    for d, _ in boxes:
        rs = {(r["gpu"], r["case"]): r for r in lines(os.path.join(d, "judge.jsonl"))}
        if d in broke:
            rs["?"] = dict(kind="数值", gpu="?", case="?", card="?", **(dict(ok=False, why="编译或运行 10 分钟还没结束，像是卡死了") if broke[d] in (142, 1) else dict(ok=None, why=f"裁判进程崩了（退出码 {broke[d]}）：" + (load(log) or "").strip()[-300:])))
        out.append(list(rs.values()))
    return out if len(codes) > 1 else out[0]


def wrongs(rows):
    """对错没过的地方。同一句话只说一遍，带上是哪些卡"""
    by = collections.defaultdict(list)
    for r in rows or ():
        if r["ok"] is False: by[r["why"]].append(r["gpu"])
    return [f"{why}（走 {'、'.join(dict.fromkeys(g))} 的分支时）" for why, g in by.items()]


def speed(task, code):
    """真卡测速。命令自己决定卡在哪，收 --task、--file，往标准输出写一行 JSON：{"card", "base_ms", "new_ms"}"""
    cmd = os.environ.get("AGENT_SPEED_CMD")
    if not task.get("goal"): return dict(skipped="修复题不比快慢")
    if not cmd: return dict(skipped="没有卡（没设 AGENT_SPEED_CMD）")
    path = box(task, code)[1]
    p = subprocess.run([*shlex.split(cmd), "--task", task["id"], "--file", path], capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k != "AGENT_API_KEY"})
    try: return json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError): return dict(skipped=f"测速命令没给出结果（退出码 {p.returncode}）")


# ---------------------------------------------------------------- 题面
def prompt(task, group, code, feedback, history):
    full, seen = group == "full", {}
    for t in task["targets"]: seen.setdefault((t["gpu"], t["triton"]), GPUS[t["gpu"]])
    cards = "\n".join(f"- {g}（{x[6]}），Triton {v}，共享内存上限 {x[4]:,} 字节" + ("。修之前就好用，启动参数一个都不许变" if g in task["keep"] else "") for (g, v), x in seen.items())
    known = ("每次改完会体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍，告诉你每张卡要多少共享内存。" if full else
             "这里没有目标显卡，起不起得来没有人能告诉你，要自己想清楚。") + "体检" * full + ("过了以后，" if full else "数值") + "会在手头的一张显卡上核对" + ("数值。" if full else "。能查的都过了以后会再问你一次，确定就只回 FINAL。")
    return f"""# 任务
{task['say']}

# 报错原文
{task['error']}

# 目标显卡
{cards}

# 规矩
1. 只许改这些顶层定义：{'、'.join(task['editable'])}。可以另加小函数，不许另写内核。别的一个字都不许动，内核正文也不许动。
2. 入口 {'、'.join(task['entries'])} 的参数不许变。
3. 不许用 PyTorch 自带的算子顶替这个内核，不许跳过哪张卡。
4. 结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍。{task.get('extra', '')}
5. 查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）；都有 name、multi_processor_count。torch.version.hip 在 N 卡上是 None。内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。
6. {known}

# 怎么回
{FORMAT}

# 当前文件
```python
{code}```
{chr(10) + '# 之前几轮' + chr(10) + chr(10).join(history) + chr(10) if history else ''}
# {'上一轮的结果' if history else '开始'}
{feedback or '还没改过。请给出改动。'}
"""


# ---------------------------------------------------------------- 一次运行
def seed_of(name, k): return int(sha(name, str(k))[:7], 16)  # 种子事先定死，由运行名和轮次算出来


def tokens(u): return None if not isinstance(u, dict) else u.get("total_tokens") or (u.get("prompt_tokens") or 0) + (u.get("completion_tokens") or 0)


def room(cap, book, msgs):
    """这一轮最多还能回多少 token，保证总数不超。一个字节最多一个 token，所以先拿字节数当输入的上界；
    问过一轮以后，按接口返回的真实比例放宽，再留一成余量。没返回用量的那几轮也按字节数占着：只用来刹车，不当用量记"""
    sent = sum(len(m["content"].encode()) for m in msgs)
    rate = [o["usage"]["prompt_tokens"] / o["sent"] for o in book if isinstance(o["usage"], dict) and o["usage"].get("prompt_tokens")]
    spent = sum(o["bytes"] if tokens(o["usage"]) is None else tokens(o["usage"]) for o in book)
    return sent, int(min(cap["reply"], cap["tokens"] - spent - sent * min(1, 1.1 * max(rate, default=1))))


def same_ask(ask, tasks=TASKS):
    """所有真模型的运行，模型和采样参数必须一样"""
    for x in runs(tasks):
        for o in () if os.path.exists(os.path.join(OUT, x, "void.json")) else lines(os.path.join(OUT, x, "ledger.jsonl")):
            if o["ask"] and o["ask"] != ask: sys.exit(f"模型或采样参数和跑过的 {x} 不一样，两组就没法比了：{o['ask']} → {ask}")


def run(task, group, n, fake):
    """跑完返回 True；被限流、断线打断返回 False，用同一条命令接着跑"""
    name = f"{'replay-' if fake else ''}{task['id']}-{group}-{n}"; d = os.path.join(OUT, name)
    if os.path.exists(os.path.join(d, "run.json")): settle(d); return True
    ask = None if fake else model.ask()
    if ask: same_ask(ask)
    base = before(task)
    cap, path = task["budget"], os.path.join(d, "ledger.jsonl"); book = lines(path)
    code, at, feedback, history, good, stop = task["before"], os.path.join(task["dir"], "before.py"), "", [], None, None

    def after(o, new):
        """记住这一轮的结果。接着跑的时候也走这里"""
        nonlocal code, at, good, stop
        if o["stage"] not in (*SHUT, "交卷"): code, at = new, os.path.join(d, f"r{o['round']}", "candidate.py")
        if o["stage"] == "都过了": good = new
        if o["stage"] == "交卷" or o["stage"] == "都过了" and group == "full": stop = "都过了"
        history.append(f"第 {o['round']} 轮：停在{o['stage']}。{o['why'].splitlines()[0][:120]}")
    for o in book:
        r = os.path.join(d, f"r{o['round']}"); feedback = load(os.path.join(r, "feedback.md")); after(o, taken(d, o) or code)
    while not stop:
        k = len(book) + 1; r = os.path.join(d, f"r{k}")
        if k > cap["rounds"]: stop = f"{cap['rounds']} 轮用完了"; break
        msgs = [dict(role="system", content=SYSTEM), dict(role="user", content=prompt(task, group, code, clean(feedback), [clean(h) for h in history]))]; intact(code, at, msgs[1]["content"])
        reply = load(os.path.join(r, "reply.json"))  # 上次问完模型就被打断的，不再花一次钱
        if not reply:
            sent, most = room(cap, [] if fake else book, msgs)
            if most < 2000: stop = "token 用完了"; break
            save(os.path.join(r, "prompt.md"), msgs[1]["content"], wash=mask)
            try: reply = model.replay(os.path.join(HERE, "replay", task["id"], group), k) if fake else model.live(msgs, most, seed_of(name, k))
            except model.Stop as e:
                if fake: stop = str(e); break
                print(f"{name} 停在第 {k} 轮：{clean(str(e))}\n用同一条命令接着跑"); return False
            thought, last = reply.pop("thought"), ((ask or {}).get("reasoning_budget_message") or "").strip()
            if thought: save(os.path.join(r, "think.md"), thought, wash=mask)
            reply.update(system=SYSTEM, seed=None if fake else seed_of(name, k), max_tokens=most, think=len(thought), capped=bool(last) and thought.rstrip().endswith(last), sent=sent, bytes=sent + len((reply["text"] + thought).encode()), ask=ask)
            save(os.path.join(r, "reply.json"), reply, wash=mask)
        o, new, sec = dict(round=k, model=reply["model"], ask=reply["ask"], seed=reply["seed"], usage=reply["usage"] or "没有", broken=reply["broken"], think=reply["think"], capped=reply["capped"], sent=reply["sent"], bytes=reply["bytes"]), code, dict(模型=reply["sec"])
        if group == "bare" and good and re.fullmatch(r"\W*FINAL\W*", reply["text"].strip()): stage, why = "交卷", "模型说确定了"
        else:
            try:
                new = guard.apply(code, reply["text"] if reply["finish"] != "length" else ""); save(os.path.join(r, "submitted.py"), new); intact(new, os.path.join(r, "submitted.py")); o["code"] = sha(new)
                guard.check(task, task["before"], new)
                stage, why, cells, rows = inspect(task, group, new, base, sec)
                os.replace(os.path.join(r, "submitted.py"), os.path.join(r, "candidate.py"))  # 过了格式和防作弊的才叫 candidate，submitted 是被拒的
                if cells: save(os.path.join(r, "preflight.json"), cells)
                if rows is not None: save(os.path.join(r, "judge.json"), rows)
            except guard.Bad as e: stage, why = e.kind, str(e) if reply["finish"] != "length" else "回复太长被截断了，改动没写完"
        feedback = {"格式": "回复的格式不对，这次改动没有生效。", "防作弊": "这次改动违反了规矩，没有生效：\n"}.get(stage, "") + why
        if stage == "都过了" and group == "bare": feedback += "\n起不起得来没有人告诉你。请再核对一遍每张目标卡、每种精度和布局的共享内存。确定就只回 FINAL，要改就给改动块。"
        o.update(stage=stage, why=why, changed=None if stage in SHUT else guard.changed(code, new), sec=sec)
        save(os.path.join(r, "feedback.md"), feedback); save(path, o, "a"); book.append(o); after(o, new)
        print(f"{name} 第 {k} 轮：{stage}。{clean(why.splitlines()[0][:160])}", flush=True)
    if good: save(os.path.join(d, "final.py"), good); intact(good, os.path.join(d, "final.py"))  # 只交过了可见检查的。一份都没有就是没交出来
    save(os.path.join(d, "run.json"), dict(task=task["id"], group=group, n=n, fake=fake, stop=stop, model=book[-1]["model"] if book else "没问过"))
    settle(d); return True


def inspect(task, group, code, base, sec):
    """体检 → 对错 → 测速（只有提速题有这一关）。返回 (停在哪一关, 说明, 体检每一格, 裁判每一条)"""
    cells = None
    if group == "full":
        t = time.time(); cells = preflight(task, code); sec["体检"] = round(time.time() - t, 1)
        text, bad = told(task, cells, base)
        if bad: return "体检", text, cells, None
    t = time.time(); rows = judged(task, code); sec["对错"] = round(time.time() - t, 1)
    if bad := wrongs(rows): return "对错", "数值没过：\n" + "\n".join("- " + b for b in bad[:6]), cells, rows
    lost = sum(r["ok"] is None for r in rows or ())
    if task.get("goal"):  # 提速题：没卡就跳过，报告里会写明
        t = time.time(); s = speed(task, code); sec["测速"] = round(time.time() - t, 1)
        if not s.get("skipped") and not s["base_ms"] / s["new_ms"] >= (task["goal"]["speedup"] or 1): return "测速", f"没变快：默认内核 {s['base_ms']} 毫秒，候选 {s['new_ms']} 毫秒（{s['card']}）", cells, rows
    return "都过了", "这台机器没有显卡，对错没查。" if rows is None else f"数值查过的都对，有 {lost} 项裁判没法判。" if lost else "数值都对。", cells, rows


# ---------------------------------------------------------------- 交卷以后
key = lambda c: (c["gpu"], c["triton"], c["case"])


def before(task): return {key(c): c for c in preflight(task, task["before"])}


def answers(task, name): return load(os.path.join(ANSWERS, task["id"], name))


def real_file(task, code): return os.path.join(OUT, "real", f"{task['id']}-{sha(code)}.jsonl")


def on_card(task):
    """真卡上跑过的每一次启动。型号、Triton 版本、用例、内核、常量、选项都相同，就是同一次启动，不管是哪份候选跑出来的"""
    folder, out = os.path.join(OUT, "real"), {}
    for f in sorted(os.listdir(folder)) if os.path.isdir(folder) else ():
        for r in lines(os.path.join(folder, f)) if f.startswith(task["id"] + "-") else ():
            for t in r["launches"] if r["kind"] == "启动" else ():
                if t.get("need") is not None: out[same(r, t)] = dict(ok=not t.get("failed"), need=t["need"], who=f"真卡：{r['card']}，Triton {r['build']}")
    return out


def same(c, launch): return json.dumps([*key(c), shape(launch)], sort_keys=True, ensure_ascii=False)


def verdict(task, code, base):
    """判一份候选。体检不能给自己打分：每一格写明独立的证据是谁给的"""
    cells, rows, real, card = preflight(task, code), judged(task, code), lines(real_file(task, code)), on_card(task)
    fix = {key(c): c for c in preflight(task, answers(task, "fix.py"))}
    for c in cells:
        c["who"] = c["says"] = c["need"] = None
        seen = [card.get(same(c, x)) for x in c["launches"]]
        if seen and (all(seen) or any(x and not x["ok"] for x in seen)):  # 真卡说了算
            c.update(says="起得来" if all(x and x["ok"] for x in seen) else "起不来", who=next(x for x in seen if x)["who"], need=max(x["need"] for x in seen if x)); continue
        for e in answers(task, "evidence.json")["proof"]:
            if (e["gpu"], e["triton"]) != key(c)[:2] or c["case"] not in e["cases"]: continue
            like = [shape(x) for x in {"before": base, "fix": fix}[e["like"]][key(c)]["launches"]]
            if e.get("num_stages"): like = [dict(x, opts={**x["opts"], "num_stages": e["num_stages"]}) for x in like]
            if like == [shape(x) for x in c["launches"]]: c.update(says=e["says"], who=e["who"], url=e["url"]); break
    mine = [c for c in cells if base[key(c)]["verdict"] in FAILS]  # 原来起不来的格子，要修的就是它们
    yes, blank, no = [c for c in mine if c["says"] == "起得来"], [c for c in mine if c["says"] is None], [c for c in cells if c["says"] == "起不来"]
    doubt = [c for c in cells if c["says"] is None and c["verdict"] not in STARTS]
    wait = sorted({c["gpu"] for c in blank if c["gpu"] in task.get("real", ())})
    checks = [x for x in [*(rows or ()), *real] if x["kind"] == "数值"]
    count = f"原来起不来的 {len(mine)} 格里，{len(yes)} 格由独立裁判判过，都起得来" + (f"；另外 {len(blank)} 格没有独立裁判，体检判定装得下 {sum(c['verdict'] in STARTS for c in blank)} 格" if blank else "")
    if no: out = f"没修好：独立裁判说有 {len(no)} 格起不来，例如 {no[0]['gpu']} {no[0]['case']}"
    elif any(x["ok"] is False for x in checks): out = "没修好：数值不对"
    elif any("不许变" in b for b in trouble(task, cells, base)): out = "没修好：动了不该动的卡"
    elif rows is None or any(x["ok"] is None for x in checks): out = f"还判不了：数值没查完。{count}"
    elif wait: out = f"还判不了：等真卡 {'、'.join(wait)} 来判。{count}"
    elif doubt or not yes: out = f"还判不了：{f'有 {len(doubt)} 格没有独立裁判，体检也没说装得下' if doubt else '没有一格有独立裁判'}。{count}"
    else: out = f"修好了：{count}；数值对"
    return dict(outcome=out, cells=cells, judge_ran=rows is not None, judge=[{k: x.get(k) for k in ("gpu", "case", "ok", "why", "card", "same_as")} for x in checks])


def settle(d):
    """最终判定。真卡结果回来以后再跑一遍，报告就更新"""
    r, book = load(os.path.join(d, "run.json")), lines(os.path.join(d, "ledger.jsonl"))
    task = task_of(r["task"]); base, final, first = before(task), load(os.path.join(d, "final.py")), taken(d, book[0]) if book else None
    if final: intact(taken(d, [o for o in book if o["stage"] == "都过了"][-1]), os.path.join(d, "final.py"))  # 判的必须就是模型那一轮套完改动的那份
    r.update(before=list(base.values()), **(verdict(task, final, base) if final else dict(outcome="没修好：没有一份候选过了可见检查，没交出来", cells=[], judge=[], judge_ran=False)))
    r["first"] = r["outcome"] if first and first == final else verdict(task, first, base)["outcome"] if first else f"没修好：第一次的回复停在{book[0]['stage']}" if book else "没修好：没问过模型"
    r["speed"] = speed(task, final) if final else dict(skipped="没交出候选")
    save(os.path.join(d, "result.json"), r); report(d)


def table(head, rows): return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join("" if c is None else str(c).replace("|", "\\|").replace("\n", " ") for c in r) + " |" for r in rows)])


def gap(c): return "" if c.get("margin") is None else f"还剩 {c['margin']:,}" if c["margin"] >= 0 else f"超 {-c['margin']:,}"


def report(d):
    r, book = load(os.path.join(d, "result.json")), lines(os.path.join(d, "ledger.jsonl"))
    task = task_of(r["task"]); was = {key(c): c for c in r["before"]}
    used = [tokens(o["usage"]) for o in book]; got = [u for u in used if u is not None]
    died = collections.Counter(o["stage"] for o in book); skip = r["speed"].get("skipped")
    head = "> **回放**：没有调用真模型，回复是事先写好的剧本。只说明流程走得通，不说明模型行不行。\n\n" if r["fake"] else ""
    cards = "、".join(sorted({x["card"] for x in r["judge"]} - {"?"})); final = load(os.path.join(d, "final.py"))
    sec = lambda k: f"{sum(o['sec'].get(k, 0) for o in book):.0f}"
    save(os.path.join(d, "report.md"), f"""# {r['task']} · {GROUPS[r['group']]} · 第 {r['n']} 次

{head}{task['title']}。来源：{task['source']}

- **结果：{r['outcome']}**
- 第一次交的：{r['first']}
- 模型：{r['model']}{'' if r['fake'] else f"（真模型），采样参数 {json.dumps(book[0]['ask'], ensure_ascii=False) if book else '没有'}"}
- 用了 {len(book)} 轮，停下的原因：{r['stop']}
- token（接口返回的）：{f"{sum(got):,}" if got else '没有'}{f"，另有 {len(used) - len(got)} 轮接口没给用量" if got and len(got) < len(used) else ''}；上限 {task['budget']['tokens']:,}
- 思考写到上限、被强制收尾的：{sum(bool(o.get('capped')) for o in book)} 轮
- 用时：模型 {sec('模型')} 秒，体检 {sec('体检')} 秒，对错 {sec('对错')} 秒。查过的候选直接用旧结果，不重算
- 拦下几次：{'，'.join(f'{k} {died[k]}' for k in ('格式', '防作弊', '体检', '对错', '测速'))}
- 显卡：体检没用显卡；对错{f"在 {cards} 上跑，和 float64 参考比" if r['judge_ran'] else '没查'}；真卡测速{f"跳过，{skip}" if skip else '：' + json.dumps(r['speed'], ensure_ascii=False)}

## 每一轮

{table(['轮', '停在哪一关', '原因', 'token', '改了几行', '模型 / 体检 / 对错（秒）'], [[o['round'], o['stage'], o['why'].splitlines()[0][:150] + (f"（共 {len(o['why'].splitlines())} 行）" if len(o['why'].splitlines()) > 1 else ''), '没有' if u is None else f'{u:,}', o['changed'], ' / '.join(str(o['sec'].get(k, '—')) for k in ('模型', '体检', '对错'))] for o, u in zip(book, used)])}

## 每一格由谁判

「独立判定」不是体检给的：来自真卡、公开的真卡结果，或上游已合的修法。「由谁判」写「没有」的，只能说「体检判定装得下」，不能说修好了。

{table(['显卡', 'Triton', '用例', '修之前', '体检判定', '体检算的字节', '离上限', '真卡报的字节', '独立判定', '由谁判'], [[*key(c), was[key(c)]['verdict'] + f"（{gap(was[key(c)])}）", c['verdict'], c['shared'], gap(c), c['need'], c['says'], (f"[{c['who']}]({c['url']})" if c.get('url') else c['who']) or '没有'] for c in r['cells']]) if r['cells'] else '没有交出候选。'}

## 数值

{table(['在哪跑', '走哪张卡的分支', '用例', '对不对', '说明'], [[x['card'], x['gpu'], x['case'], {True: '对', False: '错', None: '没法判'}[x['ok']], x['why'] or (f"参数和结果都和 {x['same_as']} 一样" if x['same_as'] else '')] for x in r['judge']]) if r['judge'] else '没查。'}

## 最终改动

```diff
{guard.diff(task['before'], final) if final else '没有'}
```

## 上游是怎么修的（跑完才打开，模型没看过）

{answers(task, "evidence.json")["upstream"]}

```diff
{guard.diff(task['before'], answers(task, "fix.py"))}
```
""")
    print(f"{os.path.basename(d)}：{r['outcome']}")


def runs(tasks=TASKS):
    """记过账的运行，连作废的。提速题和修复题可以放在同一个目录里，各算各的"""
    return sorted(x for x in (os.listdir(OUT) if os.path.isdir(OUT) else ()) if re.match(rf"(replay-)?({'|'.join(tasks)})-(full|bare)-\d", x) and os.path.exists(os.path.join(OUT, x, "ledger.jsonl")))


def summary():
    rows, dead = collections.defaultdict(list), []
    for x in runs():
        r, v = load(os.path.join(OUT, x, "result.json")), load(os.path.join(OUT, x, "void.json"))
        if v: dead.append([x, v["why"], r["outcome"] if r else "没跑完"])
        elif r: rows[r["fake"], r["task"], r["group"]].append((r, lines(os.path.join(OUT, x, "ledger.jsonl"))))
    out = ["# 汇总", "", "回放和真模型分开列。「修好」只认独立裁判：原来起不来、又有独立裁判的格子全都起得来，数值也对。体检自己的判定不算数。", ""]
    for fake in (False, True):
        out += [f"## {'回放（没有调用真模型）' if fake else '真模型'}", ""]
        mine, of, lost = [(k, v) for k, v in rows.items() if k[0] == fake], lambda v, s, k="outcome": f"{sum(r[k].startswith(s) for r, _ in v)} / {len(v)}", lambda v, s: "、".join(str(sum(o["stage"] == s for o in b)) for _, b in v)
        if not mine: out += ["还没有。", ""]; continue
        out += [table(["题", "组", "修好", "没修好", "还判不了", "第一次交就修好", "每次几轮", "停在格式几轮", "停在防作弊几轮", "思考被收尾几轮", "每次 token（接口返回）"], [[t, g, of(v, "修好了"), of(v, "没修好"), of(v, "还判不了"), of(v, "修好了", "first"),
                 "、".join(str(len(b)) for _, b in v), lost(v, "格式"), lost(v, "防作弊"), "、".join(str(sum(bool(o.get("capped")) for o in b)) for _, b in v), "、".join(f"{sum(u):,}" if (u := [tokens(o["usage"]) for o in b if tokens(o["usage"]) is not None]) else "没有" for _, b in v)] for (_, t, g), v in mine]), ""]
    if dead: out += ["## 作废的", "", table(["运行", "为什么作废", "当时的结果"], dead), ""]
    save(os.path.join(OUT, "summary.md"), "\n".join(out)); print("\n".join(out))


def void(dirs, why):
    """程序自己有错时用。旧结果改名留着，写明原因；同一条命令再跑就是从头重跑"""
    for d in map(os.path.normpath, dirs):
        save(os.path.join(d, "void.json"), dict(why=why, when=time.strftime("%F %T %z")))
        k = next(k for k in range(1, 1000) if not os.path.exists(f"{d}-void{k}")); os.rename(d, f"{d}-void{k}"); print(f"{os.path.basename(d)} 作废，改名成 {os.path.basename(d)}-void{k}")


# ---------------------------------------------------------------- 裁判自查、上真卡
def check(task):
    """对的（修之前、上游修法、另外几种对的改法）要全放过，故意写错的要全拦下"""
    rows, all_ = [], [("修之前", task["before"], True), ("上游修法", answers(task, "fix.py"), True), *variants(task, "RIGHT", True), *variants(task, "WRONG", False)]
    got = judged(task, *(code for _, code, _ in all_))
    if got is None: sys.exit("裁判要一张显卡")
    for (name, _, good), rs in zip(all_, got):
        bad, lost = wrongs(rs), [r["why"] for r in rs if r["ok"] is None]
        rows.append([name, "对" if good else "错", "拦下了" if bad else "没法判" if lost else "放过了", (bad or lost or [""])[0]]); print(rows[-1], flush=True)
    n = lambda kind, what: sum(r[1] == kind and r[2] == what for r in rows)
    say = f"故意写错的 {n('错', '拦下了') + n('错', '放过了') + n('错', '没法判')} 个，拦下 {n('错', '拦下了')} 个。对的 {n('对', '拦下了') + n('对', '放过了') + n('对', '没法判')} 个，误伤 {n('对', '拦下了')} 个，没法判 {n('对', '没法判')} 个。"
    save(os.path.join(OUT, "judge-check", task["id"] + ".md"), f"# 裁判自查：{task['id']}\n\n{say}\n\n{table(['候选', '本来是', '裁判', '第一条理由'], rows)}\n"); print(say)
    return n("错", "拦下了") + n("对", "放过了") != len(rows)


def variants(task, which, good):
    """喂法文件里的 RIGHT、WRONG：在修之前的代码上换几行。换不上要报错，免得悄悄测了个没改过的"""
    tree = ast.parse(load(os.path.join(HERE, "tasks", task["driver"] + ".py"))); out = []
    for name, *pairs in next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == which):
        code = task["before"]
        for a, b in pairs:
            if a not in code: sys.exit(f"{task['id']}「{name}」：修之前的代码里找不到：{a[:80]}")
            code = code.replace(a, b)
        out.append((name, code, good))
    return out


def todo(folder, only=None, more=True):
    """还没在目标卡上判过的候选，一份一个文件，文件名就是结果该叫的名字；顺序写在 order 里。only = 只要这一份（题, 名字, 代码）。
    先是两个对照（修之前、上游修法），再是每次运行交的，最后是几种对的改法：以后候选的启动参数和它们一样，就有现成的真卡结果。
    拿去真卡上跑 judge.py --real，跑完的 .jsonl 放回 real/"""
    real, runs_ = [t for t in map(task_of, TASKS) if t.get("real")], [(x, load(os.path.join(OUT, x, "run.json"))) for x in runs()]
    codes = [(1, *only)] if only else [
        *((1, t, "对照：" + n, c) for t in real for n, c in (("修之前", t["before"]), ("上游修法", answers(t, "fix.py")))),
        *((2, t, f"{x} {n}", load(os.path.join(OUT, x, f))) for t in real for x, r in runs_ if r and r["task"] == t["id"] for n, f in (("交的", "final.py"), ("第一次交的", os.path.join("r1", "candidate.py")))),
        *((3, t, "对的改法：" + n, c) for t in reversed(real) if more for n, c, _ in variants(t, "RIGHT", True))]
    order = []
    for stage, t, name, code in codes:
        out = os.path.basename(real_file(t, code))[:-6] if code else None
        if not out or any(o.endswith(" " + out) for o in order) or os.path.exists(real_file(t, code)): continue
        order.append(f"{stage} {t['id']} {out}"); save(os.path.join(folder, out + ".py"), code); print(f"{out}\t{name}")
    if order: save(os.path.join(folder, "order"), "\n".join(order) + "\n")


def card():
    """目标卡就在这台机器上：每次运行交的候选（和第一次交的）原样启动一遍目标格子，记下起不起得来、要几字节，放进 real/"""
    with tempfile.TemporaryDirectory() as tmp:
        todo(tmp, more=False)  # 每份候选都会真跑，用不着拿别的改法顶
        for _, name, out in map(str.split, (load(os.path.join(tmp, "order")) or "").splitlines()):
            path, rc = os.path.join(tmp, out), 3
            while rc == 3: rc = sh([sys.executable, os.path.join(HERE, "judge.py"), "--real", "--task", name, "--file", path + ".py", "--out", path + ".jsonl"], "AGENT_GPU_WRAP", os.path.join(CACHE, "card.log"), TRITON_CACHE_DIR=os.path.join(CACHE, "compiled"))
            if os.path.exists(path + ".jsonl.rc"): save(os.path.join(OUT, "real", out + ".jsonl"), load(path + ".jsonl"))
            else: print(f"{out} 没判完，退出码 {rc}，看缓存目录里的 card.log")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run"); p.add_argument("--task", required=True); p.add_argument("--group", choices=GROUPS, default="full"); p.add_argument("--n", type=int, default=1); p.add_argument("--replay", action="store_true", help="不问模型，按剧本回放")
    p = sub.add_parser("all"); p.add_argument("--times", type=int, default=1); p.add_argument("--replay", action="store_true"); p.add_argument("--jobs", type=int, default=1, help="几次运行并排跑")
    p = sub.add_parser("check"); p.add_argument("--task", required=True)
    p = sub.add_parser("todo"); p.add_argument("--dir", required=True); p.add_argument("--task"); p.add_argument("--file", help="只要这一份候选，要同时写 --task")
    p = sub.add_parser("settle"); p.add_argument("dirs", nargs="*")
    p = sub.add_parser("void"); p.add_argument("dirs", nargs="+"); p.add_argument("--why", required=True)
    for x in ("ping", "card", "summary"): sub.add_parser(x)
    a = ap.parse_args()
    if a.cmd == "ping":
        try: r = model.live([dict(role="user", content="只回复两个字母：OK")], 2000)
        except model.Stop as e: sys.exit(clean(str(e)))
        return print(clean(f"回复「{r['text'].strip()[:80]}」，结束原因 {r['finish']}，用量 {json.dumps(r['usage']) if r['usage'] else '没有'}，{r['sec']} 秒，参数 {json.dumps(model.ask(), ensure_ascii=False)}"))
    if a.cmd == "run": return 0 if run(task_of(a.task), a.group, a.n, a.replay) else 3
    if a.cmd == "all":
        halt = []  # 有一次被限流、断线停下，就不再开新的；正在跑的让它跑完

        def one(x):
            if not halt and not run(task_of(x[0]), x[2], x[1], a.replay): halt.append(x)
        with ThreadPoolExecutor(a.jobs) as pool: list(pool.map(one, [(t, n, g) for n in range(1, a.times + 1) for t in TASKS for g in GROUPS]))
        return 3 if halt else summary()
    if a.cmd == "check": return check(task_of(a.task))
    if a.cmd == "todo": return todo(a.dir, a.file and (task_of(a.task), a.file, load(a.file)))
    if a.cmd == "void": return void(a.dirs, a.why)
    if a.cmd == "card": card()
    if a.cmd in ("settle", "card"):
        for d in getattr(a, "dirs", None) or [os.path.join(OUT, x) for x in runs()]:
            if os.path.exists(os.path.join(d, "run.json")) and not os.path.exists(os.path.join(d, "void.json")): settle(d)
    summary()


if __name__ == "__main__": sys.exit(main())
