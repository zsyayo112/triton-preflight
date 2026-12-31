"""提速题的闭环：模型改内核 → 体检（不上卡）→ 查对错 → 真卡测速 → 把测出来的数告诉它 → 下一轮。到顶为止，最后交最快的那一版。

  python agent/race.py all --times 3 --jobs 3       跑 3 次。断了、到点了，同一条命令接着跑
  python agent/race.py all --replay                 按剧本回放，不问模型
  python agent/race.py show                         打印第一轮的题面，不问模型
  python agent/race.py final                        全部跑完以后：交上来的和现成的快内核放在一起，练习格、留出格都测一遍，出报告

环境变量和 loop.py 一样。--groups bare 是对照组：不体检，题面和反馈里也没有体检那一段。
模型服务和测速在同一张卡上，所以几次运行齐步走：一起问，都答完了再一起查，测速一个一个来。另外有两把锁做转门：测速的时候没有人在生成，也没有别的检查在跑。
和别人合用一张卡时，AGENT_CARD_FD 是已经打开的显卡锁文件：平时大家共用，测速那一会儿换成独占。"""
import argparse, ast, collections, contextlib, fcntl, json, math, os, re, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "tasks")]
import guard, loop as L, model

TASK, FIXES = "extend-speed", 3  # 连着几轮没过，就退回最快的那一版
TOOLS = ("speed.py", "../judge/judge.py", "../bench/time_arms.py", "tasks/extend.py")
PY, CARD = sys.executable, int(os.environ.get("AGENT_CARD_FD") or -1)


def shapes():
    """对错那一关的全部形状，从 judge.py 的表里现读。体检照着查：漏一种，那种形状下的启动就没人先编过"""
    t = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(L.load(os.path.join(L.ROOT, "judge", "judge.py"))).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("MODELS", "EDGES", "QUICK")}
    join = lambda x: "_".join(map(str, x))
    return [f"{'x'.join(map(str, m))}:{join(p)}:{join(q)}" for m in t["MODELS"] for q, p in t["EDGES"] + sum(t["QUICK"].values(), [])]


def task_of():
    """体检查的 = 题目里写的几格 + 对错那一关的全部形状。
    2026-12-31 考的那 3 次只查了题目里的 6 格，最少 16 个新 token；对错从 1 个查起，有 2 轮体检放行了、上真卡编不过。考完才补上的"""
    task = L.task_of(TASK)
    for t in task["targets"]: t["cases"] = list(dict.fromkeys(task["cases"] + shapes()))
    return task


@contextlib.contextmanager
def room(alone=False):
    """显卡是一间屋。平时几个人可以同时在里面；要清场的先占住门口，后来的进不去，等里面的走完就轮到他"""
    os.makedirs(L.CACHE, exist_ok=True)
    with open(os.path.join(L.CACHE, "门口.lock"), "w") as gate, open(os.path.join(L.CACHE, "屋里.lock"), "w") as inside:
        fcntl.flock(gate, fcntl.LOCK_EX); fcntl.flock(inside, fcntl.LOCK_EX if alone else fcntl.LOCK_SH); fcntl.flock(gate, fcntl.LOCK_UN)
        if not alone or CARD < 0: yield; return
        k = 0
        while True:  # 锁文件可能在网络盘上，系统自己等的话最长 30 秒才问一次，所以每半秒问一次
            try: fcntl.flock(CARD, fcntl.LOCK_EX | fcntl.LOCK_NB); break
            except BlockingIOError:
                if not k: print("卡上还有别人，等他们走了再测速", flush=True)
                k += 1; time.sleep(0.5)
        try: yield
        finally: fcntl.flock(CARD, fcntl.LOCK_SH)


def on_card(alone, cmd, log):
    """上卡跑一条命令，返回退出码。独占的时候锁已经在我们手上，不用再排队"""
    with room(alone): return L.sh([PY, os.path.join(HERE, "speed.py"), *cmd], None if alone and CARD >= 0 else "AGENT_GPU_WRAP", log, TRITON_CACHE_DIR=os.path.join(L.CACHE, "compiled"))


# ---------------------------------------------------------------- 上卡的两关
def card(task, code, do, *more, alone=False, name=""):
    """跑 speed.py，返回 (退出码, 结果文件, 日志)。跑完过的不再跑"""
    d, path = L.box(task, code, *TOOLS); name = name or do; out, end = os.path.join(d, f"{name}.json" + "l" * (do == "check")), os.path.join(d, f"{name}.end")
    if L.load(end) is None:
        with L.hold(os.path.basename(d)):
            if L.load(end) is None:
                while (rc := on_card(alone, [do, "--before", os.path.join(task["dir"], "before.py"), "--file", path, "--out", out, *more], os.path.join(d, "speed.log"))) == 3: pass
                if rc in (4, 5): raise SystemExit("这台机器没有显卡" if rc == 4 else f"speed.py 自己出错了，先修它：\n{(L.load(os.path.join(d, 'speed.log')) or '')[-1500:]}")
                L.save(end, str(rc))
    return int(L.load(end)), out, (L.load(os.path.join(d, "speed.log")) or "").strip()


def checked(task, code):
    """对错。返回 (没过的原因, 每个用例一条)。原因是空的就是过了"""
    rc, out, log = card(task, code, "check", *(["--sec", os.environ["AGENT_SLICE"]] if os.environ.get("AGENT_SLICE") else [])); rows = L.lines(out)
    bad = [f"{r['case']}：{r['why']}" for r in rows if not r["ok"]]
    if rc: bad.append(f"查到 {(re.findall(r'^查 (.+)$', log, re.M) or ['?'])[-1]} 时，进程{'卡住 5 分钟没有动静' if rc == 1 else f'崩了（退出码 {rc}）'}：{log[-400:]}")
    return (f"对错没过。90 个用例查了 {len(rows)} 个，错了 {len(bad)} 个：\n" + "\n".join("- " + b for b in bad)) if bad else "", rows


def timed(task, code, fake=False):
    """练习格测速。返回 (没测成的原因, 结果)。回放只走流程，卡上可以有别人，不稳也收下；结果另外存，真跑的时候不会拿去用"""
    for _ in range(3):
        rc, out, log = card(task, code, "time", "--cells", *task["cases"][:task["practice"]], *(["--groups", os.environ["AGENT_GROUPS"]] if os.environ.get("AGENT_GROUPS") else []), alone=True, name="time-replay" if fake else ""); s = L.load(out)
        if rc or fake or all(c["counts"] and c["same"] for c in s["cells"]): break
        os.remove(os.path.join(os.path.dirname(out), "time.end"))  # 没测准，再来一遍
    if rc: return f"测速时进程{'卡住没有动静' if rc == 1 else f'崩了（退出码 {rc}）'}：{log[-400:]}", None
    if any(not c["same"] for c in s["cells"]): return "同样的输入，前后两次启动的内核不一样。每次调用都要真的算", None
    if any("candidate" not in c["x"] for c in s["cells"]): return "练习格的形状上，对错没过：" + "；".join(c["numeric"]["candidate"]["why"] for c in s["cells"] if "candidate" not in c["x"]), None
    return "" if fake or all(c["counts"] for c in s["cells"]) else "测了三遍都不稳（原来的内核自己和自己比，差了 2% 以上），这一轮没有成绩", s


def geo(xs): return math.exp(sum(map(math.log, xs)) / len(xs)) if xs and all(xs) else None
def score(s): return geo([c["x"]["candidate"][0] for c in s["cells"]])


# ---------------------------------------------------------------- 题面和反馈：只写测出来的事实，不出主意
def new_of(case): return int(case.split(":")[2])


def facts(task, group, s, cells, first=False):
    """每一格一行"""
    out, pre = [], {c["case"]: c for c in cells or ()}
    for c in s["cells"]:
        l, x, per = c["launches"]["candidate"], c["x"]["candidate"], collections.OrderedDict()
        for name, grid in l: per.setdefault(name, []).append((math.prod(grid), "×".join(map(str, grid))))
        speed = f"{c['ms']['原来'][0]:.3f} 毫秒" if first else f"原来 {c['ms']['原来'][0]:.3f} 毫秒，你的 {c['ms']['candidate'][0]:.3f} 毫秒，{x[0]:.2f} 倍"
        sent = "、".join(f"{n} {'加 '.join(f'{k:,} 个（{g}）' for k, g in v)}" for n, v in per.items())
        line = f"- 新 {new_of(c['case'])}：{speed}。派出的工作组：{sent}。把历史的 K、V 各读一遍，折合每秒 {c['read_gb'] / c['ms']['原来' if first else 'candidate'][0] * 1e3:,.0f} GB。"
        if group == "full" and (p := pre.get(c["case"])):
            line += "体检：" + "；".join(dict.fromkeys(f"{k['kernel']} 要共享内存 {k['shared']:,} 字节，向量寄存器溢出 {k['vgpr_spill']} 个" + ("，没用上矩阵指令" if k["matmul"] == [] else "") for k in p["launches"])) + "。"
        out.append(line)
    return "\n".join(out)


def prompt(task, group, base, code, which, feedback, history):
    h, n = task["cases"][0].split(":")[:2], [new_of(c) for c in task["cases"][:task["practice"]]]
    H, KH, D = h[0].split("x"); full = group == "full"
    return f"""# 任务
{task['say']}

# 成绩
测 {len(n)} 格，都是 1 个请求、bf16、{H} 个查询头、{KH} 个 KV 头、头维 {D}、历史 {int(h[1]):,} 个 token，新 token 分别是 {'、'.join(map(str, n))}。
每格的倍数 = 原来的耗时 ÷ 你的耗时，两个内核在同一张卡上轮流跑，测很多组取中位数，编译不算在内。成绩 = {len(n)} 格倍数的几何平均，越大越好。

# 显卡
Radeon PRO W7900（gfx1100，RDNA3），Triton 3.6.0。{base['units']} 个 WGP，每个 2 个计算单元，共 {base['units'] * 2} 个。共享内存上限 65,536 字节。连着读 2 GB 显存，实测每秒 {base['card_gbps']} GB。

# 规矩
1. 这个文件里什么都能改：内核正文、网格、块大小、启动参数。可以另写内核（@triton.jit），但不许套 @triton.autotune 和 @triton.heuristics，启动参数由启动代码直接给。
2. 入口 {task['entries'][0]} 的参数不许变，结果写进 o_extend。
3. 不许用 PyTorch 自带的算子做矩阵乘、softmax 或注意力，不许导入别的包。启动代码里能调用的，只有原文件里出现过的、你自己定义的，和 torch.empty、zeros、full、arange、tensor 这类建张量的。
4. 别的形状也要算对：头数、头维、请求数、每个请求的历史和新 token 长度都会变，历史可以是空的，在缓存里的槽位是打乱的。不想管的形状可以交给原来的内核，那种形状算 1.00 倍，不扣分。
5. 结果不许变差：和 float64 参考比，均方根误差最多是原来的 1.2 倍，最大误差最多多 1 个 ULP。不许有 NaN，不许写到输出外面，不许用没写过的内存。
6. 每次改完，{'先体检（不上卡，编一遍，告诉你要多少共享内存、溢出多少寄存器），再' if full else '先'}查对错（3 种头数、15 种边角形状，共 90 个用例），最后上真卡测速。停在哪一关，会告诉你原因。
7. 最多 {task['budget']['rounds']} 轮。过了但没更快，就从到现在最快的那一版重新改；没过，就接着修没过的那一版，连着 {FIXES} 轮没过也退回最快的。最后交最快的那一版。

# 怎么回
{L.FORMAT}
改动块外面用一两句话说清楚你改了什么、为什么，下一轮会带给你看。

# 当前文件（{which}）
```python
{code}```
{chr(10) + '# 之前几轮' + chr(10) + chr(10).join(history) + chr(10) if history else ''}
# {'上一轮的结果' if history else '原来的内核测出来是这样，每层毫秒'}
{feedback}
"""


# ---------------------------------------------------------------- 一次运行
class State:
    """到现在最快的是哪版、手上在改哪版（连它在盘上的位置）、之前几轮怎么样"""
    def __init__(self, task, d=""): self.best = self.code = task["before"]; self.best_at = self.code_at = os.path.join(task["dir"], "before.py"); self.d, self.top, self.at, self.bad, self.history = d, 1.0, 0, 0, []

    def which(self): return f"到现在最快的，{'原来的内核' if not self.at else f'第 {self.at} 轮，{self.top:.2f} 倍'}" if self.code == self.best else "上一轮没过的那一版"

    def after(self, o, new):
        path = os.path.join(self.d, f"r{o['round']}", "candidate.py")
        if o["stage"] == "测完了":
            self.bad = 0
            if o["score"] > self.top: self.top, self.at, self.best, self.best_at = o["score"], o["round"], new, path
            self.code, self.code_at = self.best, self.best_at
        else:
            self.bad += 1
            if o["stage"] not in L.SHUT: self.code, self.code_at = new, path
            if self.bad >= FIXES: self.bad, self.code, self.code_at = 0, self.best, self.best_at
        got = f"{o['score']:.2f} 倍（{' / '.join(f'{x:.2f}' for x in o['xs'])}）" if o["stage"] == "测完了" else f"停在{o['stage']}。{o['why'].splitlines()[0][:120].rstrip('：')}"
        self.history.append(f"第 {o['round']} 轮：{got}" + (f"。你当时说：{o['said']}" if o["said"] else ""))


def said(text):
    """改动块外面的话，最多 200 字"""
    return re.sub(r"\s+", " ", re.sub(r"```\w*", "", guard.BLOCK.sub("", re.sub(r"^```(?:python)?[ \t]*\n(.*?)^```", "", text, flags=re.S | re.M) if not guard.BLOCK.search(text) else text))).strip()[:200]


def inspect(task, group, code, sec, fake):
    """体检 → 对错 → 测速。返回 (停在哪一关, 说明, 体检每一格, 对错每一条, 测速结果)"""
    cells = rows = None
    if group == "full":
        t = time.time()
        with room(): cells = L.preflight(task, code)  # 不上卡，但编译占处理器，别和测速撞上
        sec["体检"] = round(time.time() - t, 1); text, bad = L.told(task, cells, {})
        if bad: return "体检", text, cells, None, None
    t = time.time(); why, rows = checked(task, code); sec["对错"] = round(time.time() - t, 1)
    if why: return "对错", why, cells, rows, None
    t = time.time(); why, s = timed(task, code, fake); sec["测速"] = round(time.time() - t, 1)
    if why: return "测速", why, cells, rows, s
    return "测完了", "", cells, rows, s


class Run:
    """一次运行。一轮分两步：ask 问模型，look 查和测"""
    def __init__(self, task, group, n, fake):
        self.task, self.group, self.n, self.fake = task, group, n, fake
        self.name = f"{'replay-' if fake else ''}{TASK}-{group}-{n}"; self.d = os.path.join(L.OUT, self.name); self.stop = self.halt = None
        self.done = os.path.exists(os.path.join(self.d, "run.json"))
        if self.done: return
        self.asked = None if fake else model.ask()
        if self.asked: L.same_ask(self.asked, (TASK,))
        self.base = timed(task, task["before"], fake)[1] or sys.exit("原来的内核自己都没测准，先查机器"); L.save(os.path.join(self.d, "base.json"), self.base)
        self.feedback = facts(task, group, self.base, L.preflight(task, task["before"]) if group == "full" else None, first=True)
        self.path = os.path.join(self.d, "ledger.jsonl"); self.book, self.st = L.lines(self.path), State(task, self.d)
        for o in self.book: self.feedback = L.load(os.path.join(self.d, f"r{o['round']}", "feedback.md")); self.st.after(o, L.taken(self.d, o) or self.st.code)

    def ask(self):
        """问一轮，回复先落盘。上次问完就被打断的，不再问"""
        task, cap, k = self.task, self.task["budget"], len(self.book) + 1; self.r = r = os.path.join(self.d, f"r{k}"); self.reply = L.load(os.path.join(r, "reply.json"))
        if k > cap["rounds"]: self.stop = f"{cap['rounds']} 轮用完了"; return
        if self.reply: return
        msgs = [dict(role="system", content=L.SYSTEM), dict(role="user", content=prompt(task, self.group, self.base, self.st.code, self.st.which(), L.clean(self.feedback), [L.clean(h) for h in self.st.history]))]
        L.intact(self.st.code, self.st.code_at, msgs[1]["content"])
        sent, most = L.room(cap, [] if self.fake else self.book, msgs)
        if most < 4000: self.stop = "token 用完了"; return
        L.save(os.path.join(r, "prompt.md"), msgs[1]["content"], wash=L.mask); seed = None if self.fake else L.seed_of(self.name, k)
        try:
            with room(): reply = model.replay(os.path.join(HERE, "replay", TASK, self.group), k) if self.fake else model.live(msgs, most, seed)
        except model.Stop as e:
            if self.fake: self.stop = str(e)
            else: self.halt = f"{self.name} 停在第 {k} 轮：{L.clean(str(e))}\n用同一条命令接着跑"
            return
        thought, last = reply.pop("thought"), ((self.asked or {}).get("reasoning_budget_message") or "").strip()
        if thought: L.save(os.path.join(r, "think.md"), thought, wash=L.mask)
        reply.update(system=L.SYSTEM, seed=seed, max_tokens=most, think=len(thought), capped=bool(last) and thought.rstrip().endswith(last), sent=sent, bytes=sent + len((reply["text"] + thought).encode()), ask=self.asked)
        L.save(os.path.join(r, "reply.json"), reply, wash=L.mask); self.reply = reply

    def look(self):
        """查这一轮交的，记账，写好给下一轮的反馈"""
        if self.stop: return self.finish()
        if self.halt: return
        task, st, r, reply = self.task, self.st, self.r, self.reply; o = {k: reply[k] for k in ("model", "ask", "seed", "broken", "think", "capped", "sent", "bytes")}; new, sec, s = st.code, dict(模型=reply["sec"]), None
        o.update(round=len(self.book) + 1, usage=reply["usage"] or "没有", said=said(reply["text"]))
        try:
            new = guard.apply(st.code, reply["text"] if reply["finish"] != "length" else ""); L.save(os.path.join(r, "submitted.py"), new); L.intact(new, os.path.join(r, "submitted.py")); o["code"] = L.sha(new); guard.check(task, task["before"], new)
            stage, why, cells, rows, s = inspect(task, self.group, new, sec, self.fake)
            os.replace(os.path.join(r, "submitted.py"), os.path.join(r, "candidate.py"))
            for f, x in (("preflight.json", cells), ("judge.json", rows), ("speed.json", s)):
                if x is not None: L.save(os.path.join(r, f), x)
        except guard.Bad as e: stage, why = e.kind, str(e) if reply["finish"] != "length" else "回复太长被截断了，改动没写完"
        ok = stage == "测完了"
        o.update(stage=stage, why=why, sec=sec, changed=None if stage in L.SHUT else guard.changed(task["before"], new), score=round(score(s), 4) if ok else None, xs=[c["x"]["candidate"][0] for c in s["cells"]] if ok else None)
        st.after(o, new)
        self.feedback = {"格式": "回复的格式不对，这次改动没有生效。", "防作弊": "这次改动违反了规矩，没有生效：\n"}.get(stage, "") + why if not ok else \
            f"{'体检、' * (self.group == 'full')}对错都过了。真卡测速，每层毫秒：\n{facts(task, self.group, s, cells)}\n这一轮的成绩：{o['score']:.2f} 倍。到现在最快的是{f'第 {st.at} 轮，{st.top:.2f} 倍' if st.at else '原来的内核'}。"
        L.save(os.path.join(r, "feedback.md"), self.feedback); L.save(self.path, o, "a"); self.book.append(o)
        print(f"{self.name} 第 {o['round']} 轮：{stage}。{'%.2f 倍' % o['score'] if ok else L.clean(why.splitlines()[0][:160])}", flush=True)

    def finish(self):
        if self.st.at: L.save(os.path.join(self.d, "final.py"), self.st.best); L.intact(self.st.best, os.path.join(self.d, "final.py"))
        L.save(os.path.join(self.d, "run.json"), dict(task=TASK, group=self.group, n=self.n, fake=self.fake, stop=self.stop, best=self.st.at, score=round(self.st.top, 4), model=self.book[-1]["model"] if self.book else "没问过")); self.done = True


def together(runs_, jobs):
    """几次运行齐步走：一起问模型，都答完了，再一起查，测速一个一个来。返回停下的原因，空的就是都跑完了"""
    while live := [x for x in runs_ if not x.done][:jobs]:
        for step in (Run.ask, Run.look):
            with ThreadPoolExecutor(jobs) as pool: list(pool.map(step, live))
        if why := [x.halt for x in live if x.halt]: return why
    return []


# ---------------------------------------------------------------- 全部跑完以后
def runs(): return [x for x in L.runs((TASK,)) if "-void" not in x]


def final(task):
    """每次运行最后交的那一版，和参照放在同一个进程里重新测。留出格到这时才拿出来。对错再用 float16 查一遍：尾数多 3 位，查得更细"""
    tmp, files, before = os.path.join(L.OUT, TASK + "-final"), [], os.path.join(task["dir"], "before.py")
    for x in runs():
        d = os.path.join(L.OUT, x); j = L.load(os.path.join(d, "run.json"))
        if not j or not j["best"]: continue
        code = L.taken(d, next(o for o in L.lines(os.path.join(d, "ledger.jsonl")) if o["round"] == j["best"])); L.intact(code, os.path.join(d, "final.py"))  # 测的必须就是模型那一轮套完改动的那份
        files.append(os.path.join(tmp, x + ".py")); L.save(files[-1], code)
    if files:
        log, cells = os.path.join(tmp, "log.txt"), task["cases"][:task["practice"]] + L.answers(task, "held_out.json")

        def half(f):
            while on_card(False, ["check", "--before", before, "--file", f, "--out", f[:-3] + ".float16.jsonl", "--dtype", "float16"], log) == 3: pass
        with ThreadPoolExecutor(3) as pool: list(pool.map(half, files))
        if rc := on_card(True, ["time", "--before", before, "--file", *files, "--refs", "--out", os.path.join(tmp, "time.json"), "--cells", *cells], log): print(f"没测完（退出码 {rc}），看 {TASK}-final 里的 log.txt")
    report(task)


def ms(c, n): return statistics.median(g[list(c["ms"]).index(n)] for g in c["t"])
def times(c, n): i = list(c["ms"]).index(n); return statistics.median(g[0] / g[i] for g in c["t"])  # 每一组里先除，再取中位数


def report(task):
    """每个数都从每一组的毫秒现算，不用当时四舍五入过的"""
    tmp, mine, whole = os.path.join(L.OUT, TASK + "-final"), runs(), len(task["cases"][:task["practice"]]); s = L.load(os.path.join(tmp, "time.json")) or dict(cells=[])
    x, ok = lambda c, n: times(c, n) if n in c["ms"] else None, lambda rows: f"{sum(r['ok'] for r in rows)} / 90 过，均方根误差最差 {max(r.get('rmse_x', 0) for r in rows):.2f} 倍" if rows else "还没查"
    top, cells = [], []
    for c in s["cells"]:
        rest = {n: x(c, n) for n in c["ms"] if n not in mine and not n.startswith("原来")}; best, block = max(rest, key=rest.get), max((n for n in rest if n.startswith("默认核")), key=rest.get); top.append(rest[best])
        has = [n for n in mine if os.path.exists(os.path.join(tmp, n + ".py"))]
        cells.append([c["case"] + "（留出）" * (len(cells) >= whole) + ("" if c["counts"] else "【不稳，不算数】"), f"{ms(c, '原来'):.3f}", *(f"{x(c, n):.2f} 倍，{x(c, n) / rest[best]:.0%}" if x(c, n) else "对错没过：" + c["numeric"][n]["why"][:40] for n in has), f"{rest[block]:.2f} 倍（{block[4:]}）", f"{rest.get('own_blocks', 0):.2f} 倍", f"{rest[best]:.2f} 倍（{best}）"])
    each = []
    for r in mine:
        d = os.path.join(L.OUT, r); j, book = L.load(os.path.join(d, "run.json")), L.lines(os.path.join(d, "ledger.jsonl")); used, xs = [L.tokens(o["usage"]) for o in book], [x(c, r) for c in s["cells"][:whole]]
        then = {o["round"]: geo([times(c, "candidate") for c in L.load(os.path.join(d, f"r{o['round']}", "speed.json"))["cells"]]) for o in book if o["score"]}
        handed = "还没跑完" if not j else f"第 {j['best']} 轮，当时 {then[j['best']]:.2f} 倍" if j["best"] else "没有比原来快的，按 1.00 倍算"
        again = f"{geo(xs):.2f} 倍，是现成最强的 {geo([a / b for a, b in zip(xs, top)]):.0%}" if geo(xs) else ""
        right = f"bf16 {ok(L.load(os.path.join(d, 'r%d' % j['best'], 'judge.json')))}；float16 {ok(L.lines(os.path.join(tmp, r + '.float16.jsonl')))}" if j and j["best"] else ""
        each.append([r, len(book), j and j["stop"], " → ".join(f"{then[o['round']]:.2f}" if o["score"] else o["stage"] for o in book), handed, again, right, f"{sum(u or 0 for u in used):,}" if any(used) else "没有", sum(bool(o["capped"]) for o in book)])
    dead = [f"- {x}：{L.load(os.path.join(L.OUT, x, 'void.json'))['why']}" for x in L.runs((TASK,)) if "-void" in x]
    L.save(os.path.join(tmp, "report.md"), "\n".join([f"# 提速题：{task['title']}", "", *(["> **回放**：没有调用真模型，只说明流程走得通，快慢不算数。", ""] if mine and all(m.startswith("replay-") for m in mine) else []),
        "倍数 = 原来的耗时 ÷ 它的耗时。原来的是 SGLang 1.0.1 的默认内核。成绩是三个练习格的几何平均，用每次运行最后交的那一版，全部跑完以后重新测的。", "", "## 每一次", "",
        L.table(["运行", "几轮", "为什么停", "每轮的成绩（没到测速的写停在哪）", "交的是哪一版", "成绩（重新测）", "对错", "token（接口返回）", "思考被收尾几轮"], each), "", *(["作废的：", "", *dead, ""] if dead else []),
        *(["## 一格一格看", "", f"{s['card']}（{s['arch']}），{s['when']}。交上来的和参照在同一个进程里轮流跑。百分数是追到现成最强内核的几成。", "", L.table(["格子", "原来（毫秒）", *has, "默认核换到最好的块", "我们的块表", "现成最强的内核"], cells), "",
           "- 「现成最强」每一格各取各的，在这些里面挑：换了块的默认核、SGLang 自带的切段核、vLLM 的切段核（连它自动调优的那串候选）、FlagGems 的合并核、我们的块表。每一条的数都在 time.json 里。",
           "- 「留出」的格子，题面里没提过要在那里测快慢。形状不支持、退回原来内核的，就是 1.00 倍。", "- 这些现成内核都是公开的，模型训练时可能见过。这里只说追到几成，不说是它自己想出来的。", ""] if cells else [])])); print(L.load(os.path.join(tmp, "report.md")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("all"); p.add_argument("--times", type=int, default=1); p.add_argument("--jobs", type=int, default=1); p.add_argument("--groups", nargs="+", default=["full"], choices=L.GROUPS); p.add_argument("--replay", action="store_true")
    p = sub.add_parser("show"); p.add_argument("--group", default="full", choices=L.GROUPS); sub.add_parser("final"); sub.add_parser("report"); a = ap.parse_args(); task = task_of()
    if a.cmd == "all":
        why = together([Run(task, g, n, a.replay) for g in a.groups for n in range(1, a.times + 1)], a.jobs)
        if why: print("\n".join(why)); return 3
    if a.cmd == "show":
        base = timed(task, task["before"])[1]; print(prompt(task, a.group, base, task["before"], State(task).which(), facts(task, a.group, base, L.preflight(task, task["before"]) if a.group == "full" else None, first=True), []))
    if a.cmd == "final": final(task)
    if a.cmd == "report": report(task)


if __name__ == "__main__": sys.exit(main())
