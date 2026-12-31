#!/usr/bin/env python3
"""真实 SGLang 服务里，换掉预填充注意力内核，首字快多少。规则见 PROTOCOL.md「整机首字延迟」，先定后跑。

同一个服务进程里切换内核，不起两个服务比。服务由本脚本启动、只监听 127.0.0.1、测完关掉。

  run     起服务（triton 后端）→ 每种历史长度：种历史 → 连着来 → 间隔对照 → 拆账 → 歇几秒再来 → 关服务
  aiter   另起 aiter 后端加统一注意力开关：起不起得来、答得对不对；只试一次，起不来就存报错
  report  只汇总，出 ttft.json、ttft.md、ttft_samples.csv
  find    只看机器上有哪些模型、会选哪个

一道题一道题落盘；断了再跑同一条命令，测完的格子不重测。
"""
import argparse
import hashlib
import http.client
import json
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import common as C

HERE = C.HERE
sys.path.insert(1, os.path.join(HERE, "plugin"))
import ttft_switch as T  # noqa: E402  开关文件长什么样，只在插件里写一遍

DEF, AGAIN, TUNED, NEW = "原样", "原样·再测", "调好块的默认核", "新核"
BUSY, IDLE, SPLIT, GAPS = "连着来", "歇几秒再来", "拆账", "间隔对照"
# 头维 → 默认要比的几条臂。写法见 parse_arm。「调好块的」照单算子扫参定：64 个新 token 以内 (32,64)/4 最快，256 个时原样最快
ARMS = {128: [TUNED + "@64:32,64/4;*:" + DEF, NEW + "@*:dispatch"]}
GOOD = ("Qwen3ForCausalLM", "Qwen2ForCausalLM", "LlamaForCausalLM", "MistralForCausalLM", "Qwen3MoeForCausalLM")  # 普通全注意力
NO_GRAPH = ["--disable-prefill-cuda-graph", "--disable-decode-cuda-graph"]
LONG, SHORT = 32, 4  # 答几个 token
GAP = 1.3  # 连着来：答完隔几步解码再发下一个。SGLang 会多算一步，紧跟着发要等它算完
QUESTIONS = [
    "上面的代码里，哪个函数最长？只说函数名和理由，两句话以内。", "Write a one-line docstring for the last function shown above.", "Which modules are imported at the top of the first file? List them.",
    "上面有没有地方会吞掉异常？指出函数名。", "Is there any function above that reads environment variables? Name one.", "Give a short summary of what the first class does.",
    "把上面第一个类的公开方法列出来，每行一个。", "Suggest one unit test for the first function above. Just the test name and what it checks.", "上面的代码在 Windows 和 Linux 上行为有什么不同？举一处。",
    "Find one place above where a generator is used and explain it in one sentence.", "Which function above has the most parameters?", "上面哪段代码最值得加注释？一句话说明。",
    "What does the first regular expression above match, if any?", "Point out one potential performance problem in the code above.", "上面的代码里有没有递归？在哪个函数？",
    "Name one constant defined above and its value.", "Rewrite the shortest function above in one line, if possible.", "上面用到了哪些内置异常？列三个。",
    "Which function above would you test first, and why? One sentence.", "Is there any deprecated API in the code above?", "上面第一处 with 语句管理的是什么资源？",
    "Explain the return value of the first function that returns a tuple.", "What happens if the input to the first function is None?", "用一句话总结上面这些文件的共同主题。",
]
QUICK = ["longest function?", "first import?", "main class?", "any recursion?", "largest constant?", "last function?", "any bug here?", "what is raised?", "default encoding?", "file purpose?", "who calls this?", "return type?"]


def label(cfg):
    """一个内核叫什么。None 是原样。"""
    if cfg is None:
        return DEF
    if "arm" in cfg:
        own = {k: v for k, v in cfg.items() if k != "arm"}
        return cfg["arm"] + ("[" + ",".join(f"{k}={v}" for k, v in own.items()) + "]" if own else "")
    return "dispatch" if "dispatch" in cfg else f"默认核 ({cfg['BLOCK_M']},{cfg['BLOCK_N']})/{cfg['num_warps']}"


def parse_kernel(text):
    """一个内核怎么写：原样、dispatch（每次问 dispatch.py）、32,32/4（默认核换块）、sgl_splitkv、sgl_splitkv[SPLITS=8]。"""
    t = text.strip()
    if t in (DEF, "dispatch"):
        return None if t == DEF else {"dispatch": 1}
    if m := re.fullmatch(r"\(?(\d+),(\d+)\)?/(\d+)", t):
        return dict(zip(("BLOCK_M", "BLOCK_N", "num_warps"), map(int, m.groups())))
    if m := re.fullmatch(r"(\w+)(?:\[(.*)\])?", t):
        return {"arm": m[1], **{k.strip(): int(v) for k, v in (x.split("=") for x in (m[2] or "").split(",") if x)}}
    raise SystemExit(f"看不懂的内核：{text}")


def parse_arm(text):
    """一条臂怎么写：一个内核；或者「名字@规则;规则」，规则是「新 token 不超过几个:内核」，* 管其余的。返回 (名字, [[上限, 内核], …])。"""
    name, at, rules = text.rpartition("@")
    if not at:
        return text.strip(), [[None, parse_kernel(text)]]
    return name.strip(), [[None if top.strip() == "*" else int(top), parse_kernel(k)] for top, _, k in (r.partition(":") for r in rules.split(";") if r.strip())]


fork = lambda x, y: next((i for i, (a, b) in enumerate(zip(x, y), 1) if a != b), None)  # 从第几个 token 开始不一样


class Dead(Exception):
    """服务死了或者不回话了。"""


# ---------------------------------------------------------------- 机器上有什么
def models(roots):
    """[(目录, config)]。只往下看几层，不满世界找。"""
    out = []
    for r in map(os.path.expanduser, roots):
        for d, sub, fs in os.walk(r, followlinks=True):
            if d[len(r):].count(os.sep) >= 5:
                sub[:] = []
            if "config.json" in fs and any(f.endswith((".safetensors", ".bin")) for f in fs):
                sub[:] = []
                try:
                    out.append((d, json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))))
                except (OSError, ValueError):
                    pass
    return out


def shape_of(c):
    t = c.get("text_config") or c
    h = t.get("num_attention_heads") or 0
    return {"heads": h, "kv_heads": t.get("num_key_value_heads") or h, "dim": t.get("head_dim") or (t.get("hidden_size", 0) // h if h else 0), "layers": t.get("num_hidden_layers") or 0, "ctx": t.get("max_position_embeddings") or 0}


def arch_of(c):
    return (c.get("architectures") or ["?"])[0]


def pick_model(a):
    read = lambda d: json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    if a.model:
        return a.model, read(a.model)
    found = models(a.models.split(","))
    print("找到的模型：" + ("；".join(f"{os.path.basename(d.rstrip('/'))}（{arch_of(c)}，{shape_of(c)}）" for d, c in found) or "没有"), flush=True)

    def rank(x):  # 普通全注意力、没量化的优先；其次 32/8/128（Qwen3-8B 的形状）；再次层数多的
        s = shape_of(x[1])
        return (arch_of(x[1]) not in GOOD, bool(x[1].get("quantization_config")), (s["heads"], s["kv_heads"], s["dim"]) != (32, 8, 128), s["dim"] not in (128, 256), -s["layers"])

    ok = sorted((x for x in found if shape_of(x[1])["heads"] and shape_of(x[1])["ctx"] >= 8192), key=rank)
    if ok:
        return ok[0]
    if a.download:  # 明确给了 DOWNLOAD=名字 才联网下
        print(f"机器上没有能用的模型，下载 {a.download}", flush=True)
        d = os.path.join(HERE, "models", os.path.basename(a.download))
        for tool in (["modelscope", "download", "--model", a.download, "--local_dir", d], ["hf", "download", a.download, "--local-dir", d], ["huggingface-cli", "download", a.download, "--local-dir", d]):
            try:
                if subprocess.call(tool) == 0 and os.path.exists(os.path.join(d, "config.json")):
                    return d, read(d)
            except OSError:
                pass
    raise SystemExit("没找到能用的模型。用 MODEL=/路径 指定，或者 DOWNLOAD=Qwen/Qwen3-8B 现场下载")


PEEK = """
import json, sys, hashlib, importlib.metadata as md
sys.path.insert(0, sys.argv[1])
import common
out = {"arms": {}, "versions": {}}
for n in ("sglang", "torch", "triton", "amd-aiter", "aiter", "transformers"):
    try: out["versions"][n] = md.version(n)
    except md.PackageNotFoundError: pass
import torch
out["versions"].update(torch=torch.__version__, rocm=torch.version.hip, cuda=torch.version.cuda)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    out["vram"] = dict(zip(("free", "total", "driver_free"), common.vram()))
    out["versions"].update(gpu=p.name, arch=getattr(p, "gcnArchName", None) or f"sm_{p.major}{p.minor}", memory_gb=round(p.total_memory / 1e9, 1))
    if torch.version.hip:
        out["card"] = common.amd_card()[0]
import arms
sha = lambda f: hashlib.sha256(open(f, "rb").read()).hexdigest()
try:
    import dispatch
    out["arms"]["dispatch"] = {"label": "分派表", "source": (dispatch.__doc__ or "").strip().splitlines()[0], "sha256": sha(dispatch.__file__), "table": {str(k): v for k, v in dispatch.TABLE.items()}}
except Exception as e: out["arms"]["dispatch"] = {"error": f"{type(e).__name__}: {e}"[:300]}
for n in arms.names():
    try:
        m = arms.load(n)
        out["arms"][n] = {"configs": getattr(m, "CONFIGS", [{}]) or [{}], "label": getattr(m, "LABEL", None), "source": getattr(m, "SOURCE", None), "sha256": sha(m.__file__)}
    except Exception as e: out["arms"][n] = {"error": f"{type(e).__name__}: {e}"[:300]}
print("PEEK" + json.dumps(out))
"""


def peek():
    """版本、显卡名、是哪张卡、有哪些臂。另开一个进程看，本进程不占显卡。"""
    r = subprocess.run([sys.executable, "-c", PEEK, HERE], capture_output=True, text=True)
    line = next((l for l in r.stdout.splitlines() if l.startswith("PEEK")), None)
    if not line:
        raise SystemExit("看不了版本和臂：\n" + r.stderr[-2000:])
    see = json.loads(line[4:])
    if see.get("card"):
        os.environ["KBENCH_CARD"] = see["card"]  # 本进程读频率用，服务里的插件算空闲显存也用
    return see


def with_plugin(a, **env):
    """服务进程要带的环境：能找到插件，插件的记录写到哪。"""
    return {"PYTHONPATH": os.pathsep.join([os.path.join(HERE, "plugin")] + [x for x in os.environ.get("PYTHONPATH", "").split(os.pathsep) if x]), "TTFT_PROBE": os.path.abspath(P(a, "ttft_probe")), **env}


def tokenizer(model):
    """只要能把字变成 token 号。有 tokenizer.json 就用轻的那个库。"""
    f = os.path.join(model, "tokenizer.json")
    if os.path.exists(f):
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(f)
        return lambda s: t.encode(s, add_special_tokens=False).ids, t.get_vocab_size()
    from transformers import AutoTokenizer

    t = AutoTokenizer.from_pretrained(model)
    return lambda s: t.encode(s, add_special_tokens=False), len(t)


# ---------------------------------------------------------------- 服务
class Server:
    def __init__(self, a, name, model, extra, env):
        self.a, self.keep, self.note = a, os.path.join(a.out, f"server_{name}.log"), os.path.join(a.out, "server.json")
        self.log = os.path.join(tempfile.gettempdir(), f"ttft_{os.getpid()}_{name}.log")  # 每个请求都要写日志，先写本地盘，关服务时再搬过去
        self.sweep()
        self.port = self.free(a.port)
        cmd = [sys.executable, "-m", "sglang.launch_server", "--model-path", model, "--host", "127.0.0.1", "--port", str(self.port), *extra, *a.server_args.split()]
        self.cmd = " ".join(cmd[1:]).replace(model, os.path.basename(model.rstrip("/")))
        print("起服务：" + self.cmd, flush=True)
        self.t0 = time.time()
        self.p = subprocess.Popen(cmd, stdout=open(self.log, "wb"), stderr=subprocess.STDOUT, env={**os.environ, **env}, start_new_session=True)
        C.save(self.note, json.dumps({"pid": self.p.pid, "port": self.port}))

    @staticmethod
    def free(port):
        """想要的端口被占了就让系统给一个。"""
        for p in (port, 0):
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1", p))
                    return s.getsockname()[1]
                except OSError:
                    continue
        raise SystemExit("没有空闲端口")

    def sweep(self):
        """上次被强杀时留下的服务还占着显存，先收掉。只认自己起的那一个。"""
        try:
            d = json.load(open(self.note))
            cmd = open(f"/proc/{d['pid']}/cmdline", "rb").read().split(b"\0")
        except (OSError, ValueError, KeyError):
            return
        if b"sglang.launch_server" in cmd and str(d["port"]).encode() in cmd:
            print("收掉上次留下的服务", flush=True)
            os.killpg(d["pid"], signal.SIGKILL)
            time.sleep(5)

    def alive(self):
        return self.p.poll() is None

    def wait(self, limit):
        """等到能答话。limit 秒还没好就算没起来。"""
        end = min(time.time() + limit, self.a.until)
        while time.time() < end and self.alive():
            c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
            try:
                c.request("GET", "/health_generate")
                if c.getresponse().status == 200:
                    self.up_s = round(time.time() - self.t0, 1)
                    return True
            except OSError:
                pass
            finally:
                c.close()
            time.sleep(2)
        return False

    def odds(self, ids, n_out, key=None, timeout=300):
        """同一个问题再答一遍，这次要概率。返回输出 token，和每个位置上第一名比第二名高多少（对数概率）。"""
        body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True}, "return_logprob": True, "top_logprobs_num": 2, **({"extra_key": key} if key else {})}
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.request("POST", "/generate", json.dumps(body).encode(), {"Content-Type": "application/json"})
            d = json.loads(c.getresponse().read())
        except (OSError, ValueError, http.client.HTTPException) as e:
            raise Dead(f"{type(e).__name__}: {e}") from e
        finally:
            c.close()
        return d["output_ids"], [round(x[0][0] - x[1][0], 4) for x in d["meta_info"]["output_top_logprobs"]]

    def ask(self, ids, n_out, key=None, timeout=300):
        """发一个请求。返回首字时间、总时间、输出 token、命中的缓存数。"""
        body = {"input_ids": ids, "sampling_params": {"temperature": 0, "max_new_tokens": n_out, "ignore_eos": True}, "stream": True, **({"extra_key": key} if key else {})}
        data, first, last = json.dumps(body).encode(), None, None
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        try:
            c.connect()
            t = time.perf_counter()
            c.request("POST", "/generate", data, {"Content-Type": "application/json"})
            r = c.getresponse()
            if r.status != 200:
                raise Dead(f"返回 {r.status}：{r.read()[:300]!r}")
            while line := r.readline():
                if line.startswith(b"data:") and b"[DONE]" not in line:
                    first = first or time.perf_counter() - t
                    last = line
            total = time.perf_counter() - t
        except (OSError, http.client.HTTPException) as e:
            raise Dead(f"{type(e).__name__}: {e}") from e
        finally:
            c.close()
        d = json.loads(last[5:]) if last else {}
        if "meta_info" not in d:
            raise Dead(f"没有正常的回答：{str(d)[:300]}")
        m = d["meta_info"]
        return {"span": (t, t + first, t + total), "ttft_ms": round(first * 1e3, 3), "total_ms": round(total * 1e3, 3), "out": d.get("output_ids") or [], "text": d.get("text"), "cached": m.get("cached_tokens"), "prompt": m.get("prompt_tokens")}

    def lines(self):
        try:
            return [re.sub(r"\x1b\[[0-9;]*m", "", l.rstrip())[:300] for l in open(self.log, encoding="utf-8", errors="replace")]
        except OSError:
            return []

    def errors(self):
        """日志里像报错的行，去重，最多 40 行。"""
        return list(dict.fromkeys(l.strip() for l in self.lines() if re.search(r"Error|error:|Exception|HSA_STATUS|Aborted|Segmentation|not supported|No module|Traceback|assert|Killed", l)))[-40:]

    def stop(self):
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.p.pid, sig)
            except ProcessLookupError:
                pass
            for _ in range(20):
                if not self.alive():
                    break
                time.sleep(0.5)
        if os.path.exists(self.note):
            os.remove(self.note)
        with open(self.log, "rb") as f, open(self.keep, "ab") as g:
            shutil.copyfileobj(f, g)
        os.remove(self.log)
        time.sleep(3)


# ---------------------------------------------------------------- 测
class Watch:
    """请求在路上时，每 5 毫秒读一次显卡频率和功耗。歇着的时候不读，免得把卡吵醒。"""

    def __init__(self, gpu):
        self.gpu, self.go, self.got = gpu, threading.Event(), []
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.go.wait():
            s = self.gpu.snap()
            self.got.append((time.perf_counter(), s["mem_mhz"], s["sm_mhz"], s["power_w"]))
            time.sleep(0.005)

    def on(self):
        self.got = []
        self.go.set()

    def off(self, a, b):
        """收工。返回 a 到 b 之间的中位数，和显存频率最低到过多少。"""
        self.go.clear()
        rs = [r for r in list(self.got) if a <= r[0] <= b]
        out = {k: C.pct(v, 50) if (v := [r[i] for r in rs if r[i] is not None]) else None for i, k in ((1, "mem"), (2, "sm"), (3, "power"))}
        return {**out, "mem_min": min((r[1] for r in rs if r[1] is not None), default=None)}


class Run:
    def __init__(self, a, srv, sw, arms, gpu):
        self.a, self.s, self.sw, self.gpu, self.watch, self.n, self.shift = a, srv, sw, gpu, Watch(gpu), 0, 0
        self.arms = [(DEF, None), *arms]  # 开关拨到 k 就是第 k 条
        self.copies, self.top = len(self.arms) + 1, gpu.max_mem_mhz()  # 原样占两份历史
        self.id, self.path, self.disk = a.run, P(a, "ttft_cells"), ThreadPoolExecutor(1)  # 落盘另开一个线程：网络盘慢，不能让显卡在请求之间空等
        self.rng, self.where, self.last, self.step = random.Random(self.id), {}, None, 0.06  # last：上一个答完的时刻；step：最近一次解码一步多少秒
        sw[3] = self.id
        self.dead = {(r["arm"], r.get("new")) for r in C.rows(P(a, "ttft_crash")) if r["arm"] != DEF}
        text = a.encode(history_text())
        self.hist, self.rest_of = text[: a.prefixes_max], text[a.prefixes_max + 1:]
        if len(self.rest_of) < 4 * max(a.news):
            raise SystemExit(f"历史素材只有 {len(text)} 个 token，不够用")
        self.heads = {p: set(self.hist[p: p + 1]) for p in a.prefixes}  # 每种历史后面用过的头一个 token
        wrap = {True: "\n\n# 问题：{}\n# 回答：", False: "\n# Q: {}\n# A:"}
        self.asks = {t: [q for q in (a.encode(wrap[t >= 48].format(x)) for x in (QUESTIONS if t >= 48 else QUICK)) if len(q) < t] for t in a.news}
        if bad := [t for t, q in self.asks.items() if not q]:
            raise SystemExit(f"新 token {bad} 个装不下一个问题")
        self.asked = dict.fromkeys(a.news, 0)

    def save(self, *rows):
        self.disk.submit(C.append, self.path, *rows)

    def turn(self, p, t):
        """新的一段，正好 t 个 token：接着历史抄几行代码，最后提一个问题。头一个 token 不重样，缓存正好命中到历史结尾。"""
        q = self.asks[t][self.asked[t] % len(self.asks[t])]
        self.asked[t] += 1
        while True:
            i = self.rng.randrange(len(self.rest_of) - t)
            if self.rest_of[i] not in self.heads[p]:
                self.heads[p].add(self.rest_of[i])
                return self.rest_of[i: i + t - len(q)] + q

    def rest(self):
        """歇几秒；读得到频率就再等显存掉下来，最多 8 秒。返回歇了几秒。"""
        t = time.time()
        time.sleep(self.a.rest)
        while self.top and time.time() - t < 8 and (self.gpu.snap()["mem_mhz"] or 0) > self.top / 4:
            time.sleep(0.5)
        return round(time.time() - t, 2)

    def took(self, sent, got):
        """插件记下的这次前向，换成毫秒：发出请求到进前向、CPU 发完命令、显卡从头到尾、CPU 发完到收到第一个 token。"""
        i = T.HEAD + self.n % T.ROWS * T.WIDE
        for _ in range(20):  # 答得短的，最后一步还没走完，稍等
            if self.sw[i] == self.n:
                r = dict(zip(T.FIELDS, (int(x) for x in self.sw[i: i + T.WIDE])))
                at, cpu = r["at"] / 1e3 - sent * 1e3, r["cpu"] / 1e3
                return {"in_ms": round(at, 2), "cpu_ms": round(cpu, 2), "gpu_ms": round(r["gpu"] / 1e3, 2), "out_ms": round((got - sent) * 1e3 - at - cpu, 2), "attn_ms": round(r["attn"] / 1e3, 2), "queued_ms": round(r["queued"] / 1e3, 2), **{k: r[k] for k in ("busy", "ahead", "layers")}, "forwards": r["calls"]}
            time.sleep(0.002)
        return {}

    def send(self, k, ids, n_out, copy=None, probe=False, rest=False, gap=GAP):
        """拨好开关，发一个请求，路上盯着频率。服务死了就记下当时在跑哪条臂。"""
        idle = self.rest() if rest else None
        if not rest and self.last:
            time.sleep(max(0, self.last + gap * self.step - time.perf_counter()))
        self.n += 1
        self.sw[0], self.sw[1], self.sw[2] = k, int(probe), self.n
        c0, before, held = [int(x) for x in self.sw[8:13]], self.gpu.snap()["mem_mhz"] if rest else None, C.throttled()
        self.watch.on()
        try:
            r = self.s.ask(ids, n_out, None if copy is None else f"copy{copy}")
        except Dead as e:
            C.append(P(self.a, "ttft_crash"), {"arm": self.arms[k][0], **self.where, "why": str(e)[:300], "alive": self.s.alive(), "errors": self.s.errors()[-15:]})
            raise
        t0, t1, t2 = r.pop("span")
        r.update(self.watch.off(t0, t1), gap_ms=round((t0 - self.last) * 1e3, 1) if self.last else None, idle_s=idle, mem0=before, **self.took(t0, t1))
        r["held"] = None if held is None else C.throttled() - held  # 路上容器被限了几次 CPU
        self.last, self.step = t2, (t2 - t1) / (n_out - 1) if n_out > 1 else self.step
        r["calls"] = dict(zip(("all", "swapped", "unsupported", "failed", "asis"), (int(y) - x for x, y in zip(c0, self.sw[8:13]))))
        return r

    def late(self):
        return time.time() > self.a.until

    def seed(self, c, p):
        """把第 c 份历史种进缓存（默认核算）。已经在缓存里就很快。"""
        for _ in range(3):
            r = self.send(0, self.hist[:p] + self.turn(p, min(self.a.news)), 1, c)
            if not r["cached"]:
                self.save({"run": self.id, "scene": "冷的", "prefix": p, "copy": c, "ttft_ms": r["ttft_ms"], "calls": r["calls"]})
            if r["cached"] == p:
                return
        raise SystemExit(f"第 {c} 份历史（{p} 个 token）种不住，只命中 {r['cached']}。缓存放不下 {self.copies} 份，把历史减短再试")

    def slots(self, p, t, tell=True):
        """预热，顺便看哪几条臂在这一格真的换上了。返回 [(名字, 开关)]，原样放两份。"""
        out = [(DEF, 0), (AGAIN, 0)]
        for k, (name, _) in enumerate(self.arms):
            if (name, t) in self.dead:
                continue
            for i in range(2):
                r = self.send(k, self.hist[:p] + self.turn(p, t), 2, i)
            if k and r["calls"]["swapped"]:
                out.append((name, k))
            elif k and tell:
                self.save({"run": self.id, **self.where, "arm": name, "skipped": "原样" if r["calls"]["asis"] else "不支持", "calls": r["calls"]})
        return out

    def question(self, slots, order, p, t, n_out, rest, **tag):
        """同一道题，每条臂答一遍，各用一份历史；哪条臂用哪一份，每题轮换。"""
        new, got, names = self.turn(p, t), [], [n for n, _ in slots]
        self.shift += 1
        for pos, (name, k) in enumerate(order):
            c = (names.index(name) + self.shift) % self.copies
            r = self.send(k, self.hist[:p] + new, n_out, c, rest=rest)
            r.pop("text")
            got.append({"run": self.id, **self.where, **tag, "pos": pos, "arm": name, "copy": c, "n_out": n_out, "cache_ok": r["cached"] == p, **r})
            if r["cached"] != p:  # 历史被挤出缓存了，重新种
                self.seed(c, p)
        self.save(*got)
        base = next((r["out"] for r in got if r["arm"] == DEF), [])
        if at := {r["arm"]: i for r in got if (i := fork(base, r["out"]))}:
            self.forked.append((new, base, at, n_out, tag))

    def margins(self, p):
        """答案分叉的题，用原样再答一遍，看分叉那个位置上第一名和第二名的概率差多少。差得很小，就是末位舍入不同造成的，不是算错。"""
        for new, base, at, n_out, tag in self.forked[:16]:
            if self.late():
                return
            self.sw[0] = self.sw[1] = 0
            try:
                out, gap = self.s.odds(self.hist[:p] + new, n_out, "copy0")
            except (Dead, KeyError, IndexError, TypeError) as e:
                self.save({"run": self.id, **self.where, "fork_error": f"{type(e).__name__}: {e}"[:300]})
                return
            self.save({"run": self.id, **self.where, **tag, "forks": {n: {"at": i, "gap": gap[i - 1] if out[: i - 1] == base[: i - 1] and i <= len(gap) else None} for n, i in at.items()}})
        self.last = time.perf_counter()

    def cell(self, scene, p, t):
        self.forked = []
        ok = self.trials(scene, p, t)
        self.margins(p)
        return ok

    def trials(self, scene, p, t):
        slots, rest = self.slots(p, t, tell=scene == BUSY), scene == IDLE
        shuffled = lambda: self.rng.sample(slots, len(slots))
        for g in range(self.a.idles if rest else self.a.groups):
            self.gpu.cool()
            one = shuffled()
            for half, order in enumerate([one] if rest else [one, one[::-1]]):
                if self.late():
                    return False
                self.question(slots, order, p, t, SHORT if rest or g % 2 else self.a.long, rest, group=g, half=half)
        return True

    def gaps(self, p, t):
        """原样，一半紧跟着发，一半隔一步多再发。看首字散开是不是在等上一个请求多算的那步解码。"""
        for i in range(3 if self.a.smoke else 10):
            for gap in self.rng.sample((0, GAP), 2):
                if self.late():
                    return False
                self.shift += 1
                r = self.send(0, self.hist[:p] + self.turn(p, t), SHORT, self.shift % self.copies, gap=gap)
                self.save({"run": self.id, **self.where, "arm": "紧跟着发" if not gap else f"隔 {GAP} 步", "group": i, "n_out": SHORT, **{k: v for k, v in r.items() if k not in ("text", "out")}})
        return True

    def split(self, p, t):
        """拆账：每次先给显卡垫一段活，看注意力和整个前向净要多少显卡时间。"""
        slots = [x for x in self.slots(p, t, tell=False) if x[0] != AGAIN]
        for i in range(2 if self.a.smoke else 6):
            for name, k in self.rng.sample(slots, len(slots)):
                if self.late():
                    return False
                r = self.send(k, self.hist[:p] + self.turn(p, t), SHORT, i % self.copies, probe=True)
                self.save({"run": self.id, **self.where, "arm": name, "group": i, **{x: y for x, y in r.items() if x not in ("text", "out")}})
        return True

    def all(self):
        for p in self.a.prefixes:
            jobs = todo(self.a, p)
            if not jobs or self.late():
                continue
            self.where = {"scene": "种历史", "prefix": p, "new": None}
            t0 = time.time()
            for c in range(self.copies):
                self.seed(c, p)
            print(f"历史 {p}：{self.copies} 份种好，用了 {time.time() - t0:.0f} 秒", flush=True)
            for scene, p, t in jobs:
                if self.late():
                    break
                self.where, t0 = {"scene": scene, "prefix": p, "new": t}, time.time()
                if {SPLIT: self.split, GAPS: self.gaps}.get(scene, lambda p, t: self.cell(scene, p, t))(p, t):
                    self.save({"run": self.id, **self.where, "done": True})
                self.disk.submit(int).result()  # 等前面的都落了盘
                by = {n: [] for n in (DEF, AGAIN, *(n for n, _ in self.arms[1:]))}
                for r in C.rows(self.path):
                    if r["run"] == self.id and (r["scene"], r["prefix"], r.get("new")) == (scene, p, t) and "ttft_ms" in r:
                        by.setdefault(r["arm"], []).append(r["ttft_ms"])
                if any(by.values()):
                    print(f"  {scene}，历史 {p}、新 {t}，首字毫秒：" + "；".join(f"{k} {C.pct(v, 50):.1f}" for k, v in by.items() if v) + f"（{time.time() - t0:.0f} 秒）", flush=True)
        if self.late():
            print("到时限了，剩下的不测", flush=True)


def P(a, name):
    return os.path.join(a.out, name + ".jsonl")


def todo(a, p):
    """这种历史长度还有哪些没测：(场景, 历史, 新 token)。测完的、原样自己都测崩过两次的不再测。"""
    done = {(r["scene"], r["prefix"], r["new"]) for r in C.rows(P(a, "ttft_cells")) if r.get("done")}
    stuck = [(r.get("scene"), r.get("prefix"), r.get("new")) for r in C.rows(P(a, "ttft_crash")) if r["arm"] == DEF]
    jobs = [(scene, p, t) for q, t in a.cells if q == p for scene in (BUSY, GAPS, SPLIT, IDLE) if scene != GAPS or (p, t) == a.cells[0]]
    return [j for j in jobs if j not in done and stuck.count(j) < 2]


def which_boot():
    """第几次开机靠它分。云主机重新创建一次算一次开机：新主机可能还落在同一台机器上，内核的启动编号不变，所以把容器名和 1 号进程的启动时刻也算进去。另返回内核启动编号，看是不是同一台机器。"""
    read = lambda f: open(f).read().strip() if os.access(f, os.R_OK) else ""
    host, one = read("/proc/sys/kernel/random/boot_id"), read("/proc/1/stat").rpartition(")")[2].split()
    return hashlib.sha256(f"{host} {socket.gethostname()} {one[19] if len(one) > 19 else ''}".encode()).hexdigest()[:8], host[:8]


def history_text():
    """一段真实的长历史：本机 Python 标准库的源码拼起来，不随包分发。"""
    import ast
    import inspect
    import tarfile
    import textwrap
    import zipfile

    return "\n\n".join(f"# 文件 {m.__name__}.py\n" + inspect.getsource(m) for m in (textwrap, ast, argparse, zipfile, tarfile))


def do_run(a, model, conf):
    import numpy as np

    if not any(todo(a, p) for p in a.prefixes):
        print("这些格子都测完了，不用起服务", flush=True)
        return 0
    see, dim = peek(), shape_of(conf)["dim"]
    texts = a.arm or (json.load(open(a.arms_file)) if a.arms_file else ARMS.get(dim))
    if not texts:
        raise SystemExit(f"头维 {dim} 没有现成的分派表，用 --arm 说要比哪几条臂")
    arms = [parse_arm(x) for x in texts]
    want = {c.get("arm") or next(iter(c)) for _, rules in arms for _, c in rules if c and "BLOCK_M" not in c}
    if bad := {n: see["arms"].get(n, {"error": "没有这个臂"})["error"] for n in want if "error" in see["arms"].get(n, {"error": 1})}:
        raise SystemExit(f"用不了：{bad}。现有：{'、'.join(n for n, x in see['arms'].items() if 'error' not in x) or '一个都没有'}")
    print("要比的：" + "；".join(f"{n}（" + "，".join(f"{'其余' if t is None else f'≤{t}'} 用 {label(c)}" for t, c in rules) + "）" for n, rules in arms), flush=True)
    gpu = C.Gpu(hip=bool(see["versions"].get("rocm")))
    print(f"读频率用 {gpu.src}" + (f"（{'；'.join(gpu.err)}）" if gpu.err else ""), flush=True)
    sw_path = os.path.join("/dev/shm" if os.access("/dev/shm", os.W_OK) else os.path.abspath(a.out), f"ttft_switch_{os.getpid()}.bin")  # 不放网络盘
    np.zeros(T.SIZE, dtype=np.int64).tofile(sw_path)
    sw = np.memmap(sw_path, dtype=np.int64, mode="r+", shape=(T.SIZE,))
    sw[3] = a.run  # 服务起来的时候插件就要记东西
    env = with_plugin(a, TTFT_SWITCH=sw_path, TTFT_ARMS=json.dumps([rules for _, rules in arms]), TTFT_ARMS_DIR=os.path.join(HERE, "arms"), **({"TTFT_MIN_PREFIX": "8192"} if a.smoke else {}))
    s = Server(a, "triton", model, ["--attention-backend", "triton", *NO_GRAPH], env)
    rec = {"model": os.path.basename(model.rstrip("/")), "arch": arch_of(conf), "shape": shape_of(conf), "cmd": s.cmd, "arms": texts, "kernels": see["arms"], "versions": see["versions"], "telemetry": gpu.src, "mem_top": gpu.max_mem_mhz(),
           "run": a.run, "smoke": a.smoke, "draft": a.draft, "say": a.say, "groups": a.groups, "idles": a.idles, "rest_s": a.rest, "long": a.long, "cells": a.cells, "prefixes": a.prefixes, "time": time.strftime("%F %T")}
    rec["boot"], rec["host_boot"] = which_boot()
    try:
        up = s.wait(a.boot)
        pool = next((int(m[1]) for l in s.lines() if (m := re.search(r"max_total_num_tokens=(\d+)", l))), None)
        rec["vram"] = {**see.get("vram", {}), "asked": [{**r["memory"], "pid": r["pid"], "who": r["who"]} if r["memory"] else {"why": r["why"]} for r in C.rows(P(a, "ttft_probe")) if r["run"] == a.run and "memory" in r]}
        C.append(P(a, "ttft_sessions"), {**rec, "up": up, "up_s": getattr(s, "up_s", None), "pool_tokens": pool, **({} if up else {"errors": s.errors(), "tail": s.lines()[-60:]})})
        if not up:
            print("服务没起来，最后几行：\n" + "\n".join(s.lines()[-25:]), flush=True)
            return 1
        print(f"服务起来了，用了 {s.up_s} 秒；缓存放得下 {pool} 个 token", flush=True)
        if a.minutes:
            a.until = min(a.until, time.time() + a.minutes * 60)
        r = Run(a, s, sw, arms, gpu)
        if small := [p for p in a.prefixes if pool and p * r.copies + 4 * max(a.news) > pool]:
            print(f"缓存放不下 {r.copies} 份 {small} 个 token 的历史，这几格不测", flush=True)
            a.prefixes = [p for p in a.prefixes if p not in small]
        if r.dead:
            print("以前把服务弄死过的，不再测：" + "、".join(f"{n}（新 {t}）" for n, t in sorted(r.dead, key=str)), flush=True)
        if not r.send(0, r.rest_of[:64], 2)["calls"]["all"]:
            print("开关没接上：预填充一次都没经过插件。看 server_triton.log 里有没有 ttft_switch", flush=True)
            return 1
        r.all()
        return 0
    except Dead as e:
        print(f"服务出事了（{e}），记下来，重启接着测。日志最后几行：\n" + "\n".join(s.lines()[-15:]), flush=True)
        return 1
    finally:
        s.stop()
        os.remove(sw_path)


def do_aiter(a, model, conf):
    """试一次 aiter 后端加统一注意力开关。起得来就顺手测几格（另一个进程，只能看个大概），起不来就存报错。"""
    import numpy as np

    path, env = P(a, "ttft_aiter"), {"SGLANG_USE_AITER": "1", "SGLANG_USE_AITER_UNIFIED_ATTN": "1"}
    if C.rows(path):
        return 0
    peek()
    s = Server(a, "aiter", model, ["--attention-backend", "aiter", *NO_GRAPH], with_plugin(a, **env))
    row = {"try": "aiter 后端，开统一注意力", "cmd": s.cmd, "env": env}
    try:
        row["up"] = s.wait(min(a.boot, a.aiter_boot))
        if row["up"]:
            row["up_s"] = s.up_s
            try:
                row["answer"] = s.ask(a.encode("The capital of France is"), 16)["text"]
                r, row["cells"] = Run(a, s, np.zeros(T.SIZE, dtype=np.int64), [], C.Gpu(hip=True)), []
                for p in a.prefixes:
                    r.seed(0, p)
                    for t in (y for x, y in a.cells if x == p):
                        xs = [r.send(0, r.hist[:p] + r.turn(p, t), SHORT, 0) for _ in range(4 if a.smoke else 10)][2:]
                        row["cells"].append({"prefix": p, "new": t, "ttft_ms": [x["ttft_ms"] for x in xs], "cached": xs[-1]["cached"]})
            except Dead as e:
                row["broke"] = str(e)[:300]
        else:
            row["why"] = f"等了 {time.time() - s.t0:.0f} 秒没起来，杀掉了" if s.alive() else f"进程自己退出了（{time.time() - s.t0:.0f} 秒）"
        if not row["up"] or "broke" in row:
            row.update(errors=s.errors(), tail=s.lines()[-60:])
    finally:
        s.stop()
    C.append(path, row)
    print(f"{row['try']}：" + (f"起来了。续写「The capital of France is」：{row.get('answer')!r}" if row["up"] else f"没起来，{row['why']}。{(row['errors'] or [''])[-1][:200]}") + (f"；用着用着坏了：{row['broke']}" if "broke" in row else ""), flush=True)
    return 0


# ---------------------------------------------------------------- 汇总
med = lambda xs: C.pct(xs, 50) if xs else None


def versus(qs, ref, arm):
    """按题成对：ref 比 arm 多几毫秒。ref 是原样时，取两份原样的平均。"""
    base = lambda x: (x[DEF]["ttft_ms"] + x[AGAIN]["ttft_ms"]) / 2 if ref == DEF else x[ref]["ttft_ms"]
    xs = [x for x in qs if arm in x and ref in x]
    if not xs:
        return None
    d = [base(x) - x[arm]["ttft_ms"] for x in xs]
    return {"saved_ms": med(d), "ci95": C.boot_ci(d), "share": med(d) / med([base(x) for x in xs]), "n": len(d), "worse": sum(y < 0 for y in d)}


def per_boot(rows, boot_of, scene, p, t, arm, ref, boot):
    """某一次开机里，每道题 ref 比 arm 多几毫秒。"""
    qs = {}
    for r in rows:
        if (r["scene"], r["prefix"], r["new"], boot_of.get(r["run"])) == (scene, p, t, boot) and r["cache_ok"] and not r["calls"]["unsupported"] + r["calls"]["failed"]:
            qs.setdefault((r["run"], r["group"], r["half"]), {})[r["arm"]] = r["ttft_ms"]
    base = lambda q: (q[DEF] + q[AGAIN]) / 2 if ref == DEF else q[ref]
    return [base(q) - q[arm] for q in qs.values() if arm in q and ref in q and (ref != DEF or AGAIN in q)]


def less(y):
    """少了多少毫秒、百分之几；反而慢了就写多。"""
    lo, hi = y["ci95"] if y["saved_ms"] >= 0 else (-y["ci95"][1], -y["ci95"][0])
    return f"{'少' if y['saved_ms'] >= 0 else '多'} {abs(y['saved_ms']):.1f} ms [{lo:.1f}, {hi:.1f}]，{abs(y['share']) * 100:.0f}%"


def do_report(a):
    ses, tt, pr, ai, cr = ([r for d in (a.out, *a.merge) for r in C.rows(os.path.join(d, f"ttft_{x}.jsonl"))] for x in ("sessions", "cells", "probe", "aiter", "crash"))
    up = [s for s in ses if s["up"]]
    v = (up or ses or [{}])[-1]
    smoke, floor = any(s["smoke"] for s in ses), 0.89 * v["mem_top"] if v.get("mem_top") else None
    boot_of = {s["run"]: s.get("boot") or s["run"] for s in up if "run" in s}
    boots, draft = list(dict.fromkeys(boot_of.values())), {s["run"] for s in up if s.get("draft")}
    final = {b for r, b in boot_of.items() if r not in draft}
    tables = {tuple((s.get("kernels") or {}).get(n, {}).get("sha256") for n in ("dispatch", "own_blocks", "vllm_segmented")) for s in up if s.get("run") not in draft}  # 定稿以后几次，用的是不是同一份表
    whole = lambda *key: [b for b in boots if any(r.get("done") and (r["scene"], r["prefix"], r["new"]) == key and boot_of.get(r["run"]) == b for r in raw)]  # 这一格在哪几次开机里测完了
    everything = [r for r in tt if r["scene"] in (BUSY, IDLE) and "ttft_ms" in r]
    raw = tt
    if final:  # 有定稿以后的数据，倍数和毫秒就只用它们
        tt = [r for r in tt if r["run"] not in draft]
    timed = [r for r in tt if r["scene"] in (BUSY, IDLE) and "ttft_ms" in r]
    cells, out = {}, {"session": v, "smoke": smoke, "cells": []}
    for r in timed:  # 一道题里的几条臂必须来自同一次开服务
        cells.setdefault((r["scene"], r["prefix"], r["new"]), {}).setdefault((r["run"], r["group"], r["half"]), {})[r["arm"]] = r
    for q in (q for c in cells.values() for q in c.values()):
        for r in q.values():
            r["fork"] = fork(q[DEF]["out"], r["out"]) if DEF in q else None
    body, stop, ms = {BUSY: [], IDLE: []}, [], lambda x: f"{x['median']:.1f} ms（{x['p10']:.1f}–{x['p90']:.1f}）"
    for (scene, p, t), qs in cells.items():
        good = [{n: r for n, r in q.items() if r["cache_ok"] and not r["calls"]["unsupported"] + r["calls"]["failed"]} for q in qs.values()]
        full = [q for q in good if DEF in q and AGAIN in q]
        if not full:
            continue
        ci = C.boot_ci([q[DEF]["ttft_ms"] - q[AGAIN]["ttft_ms"] for q in full])
        names = [n for n in dict.fromkeys(n for q in full for n in q) if n not in (DEF, AGAIN)]
        c = {"scene": scene, "prefix": p, "new": t, "n": len(full), "noise_ms": max(map(abs, ci)), "aa": {"diff_ms": med([q[DEF]["ttft_ms"] - q[AGAIN]["ttft_ms"] for q in full]), "ci95": ci}, "dropped": sum(len(q) for q in qs.values()) - sum(map(len, good)), "arms": {DEF: C.summ([q[n]["ttft_ms"] for q in full for n in (DEF, AGAIN)])},
             "finished": any(r.get("done") and (r["scene"], r["prefix"], r["new"]) == (scene, p, t) for r in tt),
             "boots": whole(scene, p, t), "not_run": {r["arm"]: r["skipped"] for r in tt if r.get("skipped") and (r["prefix"], r["new"]) == (p, t)}}
        c["enough"] = len(c["boots"]) >= 3 and sum(b in final for b in c["boots"]) >= 2 and len(tables) == 1
        for n in names:
            c["arms"][n] = C.summ([q[n]["ttft_ms"] for q in full if n in q])
        best = min((n for n in (DEF, TUNED) if n in c["arms"]), key=lambda n: c["arms"][n]["median"])  # 两份默认里快的那份
        for n in names:
            x = c["arms"][n]
            x["vs"] = {r: versus(full, r, n) for r in (DEF, TUNED) if r in c["arms"] and r != n}
            if n != TUNED:
                x["share"] = x["vs"][best]["share"]
                x["by_boot"] = {b: med([v2 for v2 in per_boot(everything, boot_of, scene, p, t, n, best, b)]) for b in boots}
                x["by_boot"] = {b: y for b, y in x["by_boot"].items() if y is not None}
                x["counts"] = all(y["ci95"][0] > c["noise_ms"] for y in x["vs"].values()) and x["share"] >= 0.1 and all(y > 0 for y in x["by_boot"].values())
        long = [[r for q in full for r in q.values() if r["arm"] == n and r["n_out"] > SHORT] for n in c["arms"]]
        c["same"] = {n: [sum(q[n]["fork"] is None for q in full if n in q), sum(n in q for q in full)] for n in names}  # 输出和原样一字不差的有几道
        c["total_ms"] = {n: med([r["total_ms"] for r in rs]) for n, rs in zip(c["arms"], long) if rs}
        c["forward"] = {n: {k: med([q[m][k] for q in full for m in ((DEF, AGAIN) if n == DEF else (n,)) if m in q and q[m].get(k) is not None]) for k in ("in_ms", "cpu_ms", "gpu_ms", "out_ms", "queued_ms")} for n in c["arms"]}
        c["clock"] = {n: {k: med([q[n][k] for q in full if n in q and q[n].get(k) is not None]) for k in ("mem", "sm", "power", "mem0", "gap_ms", "idle_s")} for n in c["arms"]}
        seen = [r["mem"] for q in full for r in q.values() if r.get("mem") is not None]
        c["slow_mem"] = [sum(m < floor for m in seen), len(seen)] if floor and seen else None
        out["cells"].append(c)
        L = body[scene]
        L.append(f"- 历史 {p}、新 {t}（{c['n']} 道题；原样自己比自己差 {c['aa']['diff_ms']:.1f} ms [{ci[0]:.1f}, {ci[1]:.1f}]" + (f"，作废 {c['dropped']} 个请求" if c["dropped"] else "") + ("" if c["finished"] else "，没测完") + "）")
        for n, x in c["arms"].items():
            fw = c["forward"][n]
            line = f"  - {n}：{ms(x)}" + (f"，其中前向 CPU 发完 {fw['cpu_ms']:.1f}、显卡走完 {fw['gpu_ms']:.1f}" if fw["cpu_ms"] is not None else "") + "".join(f"；比{r}" + less(y) for r, y in x.get("vs", {}).items() if y)
            line += f"；答案 {c['same'][n][0]}/{c['same'][n][1]} 道和原样一字不差" if n in c["same"] else ""
            L.append(line + ("" if "counts" not in x else "。没过线" if not x["counts"] else "。**过线**" if c["enough"] else "。过线，但没凑够次数，不算结论") + (f"。各次开机：{'；'.join(('少' if y > 0 else '多') + f' {abs(y):.1f} ms' + ('（表没定稿，只看方向）' if b not in final else '') for b, y in x['by_boot'].items())}" if len(x.get("by_boot", {})) > 1 else ""))
        for n, why in c["not_run"].items():
            L.append(f"  - {n}：" + ("这个长度它就是原样，没有另测" if why == "原样" else "不支持这一格"))
        if scene == BUSY and len(c["total_ms"]) > 1:
            L.append(f"  - 答完 {v.get('long', LONG)} 个 token 的总时间：" + "，".join(f"{n} {x:.0f} ms" for n, x in c["total_ms"].items()))
    top = lambda scene, p, t: next((c for c in out["cells"] if (c["scene"], c["prefix"], c["new"]) == (scene, p, t)), None)
    for p, t in dict.fromkeys((c["prefix"], c["new"]) for c in out["cells"]):
        say, ok = [], True
        for scene in (BUSY, IDLE):
            c = top(scene, p, t)
            ok = ok and bool(c) and c["enough"]
            new = {n: x for n, x in (c or {"arms": {}})["arms"].items() if "counts" in x}
            if new:
                n = max(new, key=lambda k: new[k]["share"])
                ref = min(c["arms"][k]["median"] for k in (DEF, TUNED) if k in c["arms"])
                say.append(f"{scene} {ref:.0f} → {new[n]['median']:.0f} ms，{'快' if new[n]['share'] >= 0 else '慢'} {abs(new[n]['share']) * 100:.0f}%" + ("" if new[n]["counts"] else "（没过线）") + ("" if n == NEW else f"（{n}）"))
        if say:
            stop.append((ok, f"历史 {p}、新 {t}：" + "；".join(say)))
    enough = [ok for ok, _ in stop]
    out["stop_lines"], out["not_enough"] = [] if smoke else [x for ok, x in stop if ok], [x for ok, x in stop if not ok]
    ver, L = v.get("versions") or {}, []
    L.append(f"# 整机首字延迟：{ver.get('gpu')}，{v.get('model')}\n")
    L += [f"- **{x.strip()}**" for x in dict.fromkeys(y for s in ses if not (final and s.get("draft")) for y in (s.get("say") or "").split("|")) if x.strip()]  # 有了定稿以后的数据，没定稿那次的声明就不挂在最上面了
    L.append("- **图捕获是关着的，预填充和解码都关。**CPU 要一条一条给显卡下命令。开着时这段时间会短很多，首字会是另一个样子，这里没有测。")
    if smoke:
        L.append("- 这是冒烟运行：只说明流程能跑，所有速度数字都不能用。")
    elif up:
        L.append(f"- 机器开机 {len(boots)} 次，其中分派表定稿以后 {len(final)} 次；一共起了 {len(up)} 次服务。" + ("" if enough and all(enough) else "**有几格没凑够次数，那几格不写结论。**" if any(enough) else "**量过，没凑够次数，不写首字结论。**") + "要三次开机方向一致，倍数和毫秒只用定稿以后的那两次。")
        if len(tables) > 1:
            L.append("- **定稿以后的几次，用的不是同一份分派表，不能合起来算。**")
    if v.get("shape"):
        L.append(f"- 模型 {v['model']}（{v['arch']}）：{v['shape']['heads']} 个查询头、{v['shape']['kv_heads']} 个 KV 头、头维 {v['shape']['dim']}、{v['shape']['layers']} 层")
    if ver:
        L.append("- 版本：" + "，".join(f"{k} {x}" for k, x in ver.items() if x))
    if v.get("cmd"):
        L.append(f"- 服务：`{v['cmd']}`")
        L.append("- 要比的臂：" + "；".join(f"`{x}`" for x in v["arms"]))
    gb = lambda xs: "–".join(dict.fromkeys(f"{x / 2**30:.1f}" for x in (min(xs), max(xs))))
    for boot in boots:  # 空闲显存是按谁的数算的
        ss = [s["vram"] for s in up if boot_of.get(s.get("run")) == boot and s.get("vram", {}).get("free") is not None]
        asked = [x for s in ss for x in s["asked"] if "own_free" in x]
        if ss:
            L.append(f"- 空闲显存（第 {boots.index(boot) + 1} 次开机）：起服务前驱动报 {gb([s['driver_free'] for s in ss])} GB，这张卡自己算（总量减已用）{gb([s['free'] for s in ss])} GB。" + (f"服务里已经换成自己算的，问了 {len(asked)} 次：驱动报 {gb([x['driver_free'] for x in asked])}，换成 {gb([x['own_free'] for x in asked])}" if asked else "服务里没换，用的是驱动报的"))
        else:
            L.append(f"- 空闲显存（第 {boots.index(boot) + 1} 次开机）：用的是驱动报的，没有另算")
    if ses and not up:
        L += ["- **triton 后端的服务没起来。** 报错：", "", "```", *(v.get("errors") or v.get("tail") or [])[-12:], "```"]
    for r in cr:
        L.append(f"- **{r['arm']} 在 {({k: x for k, x in r.items() if k in ('scene', 'prefix', 'new')})} 时服务{'不正常' if r['alive'] else '死掉了'}**：{r['why'][:160]}")
    for ok, head in ((True, "## 结论\n"), (False, "## 各格一句话（没凑够次数，不是结论）\n")):
        if xs := [f"- {x}" for y, x in stop if y == ok]:
            L += ["", "## 各格一句话（冒烟，数字作废）\n" if smoke else head, "都和两份默认里快的那份比。\n", *xs]
    for scene, tip in ((BUSY, f"一个请求答完，隔 {GAP} 步解码再发下一个。"), (IDLE, f"答完后歇 {v.get('rest_s')} 秒以上，等显存频率掉下来再发。")):
        if body[scene]:
            L += ["", f"## {scene}\n", tip + "每行：首字毫秒的中位数（p10–p90）；CPU 把整个前向的命令发完用了几毫秒，显卡从前向的头一个命令走到最后一个用了几毫秒（等命令的空档也在里面）；成对比少多少毫秒 [95% 区间]、少百分之几。两份默认都赢、区间下限都高过噪声、比快的那份还快 10% 以上，才算过线。\n", *body[scene]]
    if out["cells"] and v.get("mem_top"):
        L += ["", "## 请求在路上时的频率\n"]
        for scene in (BUSY, IDLE):
            cs = [c for c in out["cells"] if c["scene"] == scene]
            rs = [r for r in timed if r["scene"] == scene]
            pick = lambda k, n=None: [r[k] for r in rs if r.get(k) is not None and (n is None or r["arm"] == n)]
            if not cs or not pick("mem"):
                continue
            slow = [sum(c["slow_mem"][i] for c in cs if c["slow_mem"]) for i in (0, 1)]
            L.append(f"- {scene}：显存 {med(pick('mem')):.0f} MHz（最高档 {v['mem_top']:.0f}），核心 {med(pick('sm')):.0f} MHz，功耗 {med(pick('power')):.0f} W；{slow[1]} 个请求里 {slow[0]} 个显存中位数低于 {floor:.0f} MHz。" + (f"发出前显存 {med(pick('mem0')):.0f} MHz，歇了 {med(pick('idle_s')):.1f} 秒" if scene == IDLE else f"两个请求之间空 {med(pick('gap_ms')):.0f} ms"))
            for n in dict.fromkeys(r["arm"] for r in rs):
                if pick("mem", n):
                    L.append(f"  - {n}：显存 {med(pick('mem', n)):.0f}，核心 {med(pick('sm', n)):.0f} MHz")
    if q := [r["queued_ms"] for r in timed if r.get("queued_ms") is not None]:
        held = [r["held"] for r in timed if r.get("held") is not None]
        out["cpu"] = {"queued_ms": C.summ(q), "held": [sum(x > 0 for x in held), len(held)]}
        L += ["", "## CPU 有没有被抢\n", f"- 每次前向里，调度线程想跑却没排上 CPU 的时间：中位数 {med(q):.2f} ms，最多 {max(q):.2f} ms" + (f"\n- {len(held)} 个请求里 {out['cpu']['held'][0]} 个在路上时，整个容器被限过 CPU" if held else "")]
    if timed:
        L += ["", "## 答案逐个比\n", "温度 0，同一道题，每条臂的输出和原样逐个 token 比。\n"]
        out["answers"] = {}
        for n in dict.fromkeys(r["arm"] for r in timed if r["arm"] != DEF):
            out["answers"][n] = {}
            for k in sorted({r["n_out"] for r in timed}, reverse=True):
                rs = [q for c in cells.values() for q in c.values() if DEF in q and n in q and q[n]["n_out"] == k]
                bad = [(q[n]["fork"], q[n]["prefix"], q[n]["new"]) for q in rs if q[n]["fork"]]
                out["answers"][n][k] = {"n": len(rs), "forks": bad}
                if rs:
                    L.append(f"- {n}，答 {k} 个 token 的 {len(rs)} 道题：{len(rs) - len(bad)} 道一个不差；头一个 token 不同的 {sum(x[0] == 1 for x in bad)} 道" + ("" if not bad else "。分叉的：" + "，".join(f"第 {x[0]} 个（历史 {x[1]}、新 {x[2]}）" for x in sorted(bad)[:12]) + ("……" if len(bad) > 12 else "")))
    by, spl = {}, [r for r in tt if r["scene"] == SPLIT and r.get("layers")]
    for r in spl:
        if r["ahead"] and r["forwards"] == 1:
            by.setdefault((r["prefix"], r["new"], r["arm"]), []).append(r)
    if by:
        net = {k: {**{x: med([r[x] for r in rs]) for x in ("attn_ms", "gpu_ms", "cpu_ms")}, "layers": rs[0]["layers"], "n": len(rs)} for k, rs in by.items()}
        out["split"] = [dict(zip(("prefix", "new", "arm"), k), **x) for k, x in net.items()]
        L += ["", "## 显卡净要干多久\n", "单独测的：先给显卡垫一段活，CPU 趁这时把整个前向发完，显卡再一口气算，中间没有等命令的空档。每格每条臂几个请求取中位数。" + (f"有 {len(spl) - sum(map(len, by.values()))} 个 CPU 没赶在前面发完，没算进来。" if len(spl) > sum(map(len, by.values())) else "") + "\n"]
        L += [f"- 历史 {p}、新 {t}，{n}：整个前向 {x['gpu_ms']:.1f} ms，其中注意力 {x['attn_ms']:.1f} ms（{x['layers']} 次，每次 {x['attn_ms'] / x['layers']:.3f}），占 {x['attn_ms'] / x['gpu_ms'] * 100:.0f}%。{x['n']} 个请求" for (p, t, n), x in net.items()]
        lines = []
        for t in dict.fromkeys(k[1] for k in net):
            ps, cpu, meet = sorted({k[0] for k in net if k[1] == t}), {}, {}
            for n in (DEF, NEW):
                for p in ps:
                    x, c = net.get((p, t, n)), top(IDLE, p, t) or top(BUSY, p, t)
                    if x and c and n in c["forward"] and c["forward"][n]["cpu_ms"]:
                        cpu.setdefault(n, []).append(c["forward"][n]["cpu_ms"])
                        meet.setdefault(n, []).append(p * max(0, cpu[n][-1] - x["gpu_ms"] + x["attn_ms"]) / x["attn_ms"])
            if DEF not in meet:
                continue
            out.setdefault("meet", {})[t] = {n: {"cpu_ms": med(cpu[n]), "prefix": med(xs), "each": xs} for n, xs in meet.items()}
            per = med([net[p, t, DEF]["attn_ms"] / p * 1000 for p in ps if (p, t, DEF) in net])
            other = med([net[p, t, DEF]["gpu_ms"] - net[p, t, DEF]["attn_ms"] for p in ps if (p, t, DEF) in net])
            if other >= med(cpu[DEF]):
                lines.append(f"- 新 {t}：没有门槛，省多少露多少。光是注意力以外的活，显卡就要 {other:.0f} ms，比 CPU 发命令的 {med(cpu[DEF]):.0f} ms 长，首字一直由显卡决定。历史每多 1000 个 token，原样多花约 {per:.1f} ms。")
            else:
                lines.append(f"- 新 {t}：原样的显卡净活，历史到约 {med(meet[DEF]):.0f} 个 token 才追上 CPU 发命令的时间（{med(cpu[DEF]):.0f} ms）。比这短，换核省的时间露不出来；比这长，历史每多 1000 个 token，原样多花约 {per:.1f} ms。" + (f"换上新核以后，到约 {med(meet[NEW]):.0f} 个 token 又轮到显卡拖后腿，在那之前首字由 CPU 决定。" if NEW in meet else ""))
            for p in ps:
                if (p, t, DEF) in net and (p, t, NEW) in net:
                    seen = [f"{sc}{'少' if y['saved_ms'] >= 0 else '多'} {abs(y['saved_ms']):.1f}" for sc in (BUSY, IDLE) if (c := top(sc, p, t)) and NEW in c["arms"] and (y := c["arms"][NEW]["vs"].get(DEF))]
                    lines.append(f"  - 历史 {p}：注意力省 {net[p, t, DEF]['attn_ms'] - net[p, t, NEW]['attn_ms']:.1f} ms" + (f"，首字{'、'.join(seen)} ms" if seen else ""))
        if lines:
            L += ["", "## 省下的时间，多长历史以后才露得出来\n", "首字大约等于「CPU 发完命令」和「显卡净干活」里长的那个，再加一截固定的。注意力的时间按历史长度成比例算；每种历史各推一个交点，取中位数。\n", *lines]
    if near := [r for r in tt if r["scene"] == GAPS and "ttft_ms" in r]:
        out["gaps"] = []
        L += ["", "## 请求挨得太近，首字会变长\n", f"都用原样。紧跟着上一个答案发，和隔 {GAP} 步解码再发，随机轮流。SGLang 会多算一步解码，紧跟着来的要等它算完。\n"]
        for p, t, n in dict.fromkeys((r["prefix"], r["new"], r["arm"]) for r in sorted(near, key=lambda r: (-r["prefix"], r["arm"]))):
            rs = [r for r in near if (r["prefix"], r["new"], r["arm"]) == (p, t, n)]
            x, wait = C.summ([r["ttft_ms"] for r in rs]), [r["in_ms"] for r in rs if r.get("in_ms") is not None]
            out["gaps"].append({"prefix": p, "new": t, "kind": n, **x, "cpu_ms": med([r["cpu_ms"] for r in rs if r.get("cpu_ms") is not None]), "gpu_ms": med([r["gpu_ms"] for r in rs if r.get("gpu_ms") is not None]), "step_ms": med([(r["total_ms"] - r["ttft_ms"]) / (r["n_out"] - 1) for r in rs if r.get("n_out", 0) > 1]), "in_ms": med(wait), "gap_ms": med([r["gap_ms"] for r in rs])})
            L.append(f"- 历史 {p}、新 {t}，{n}（空 {out['gaps'][-1]['gap_ms']:.0f} ms）：首字 {ms(x)}，{len(rs)} 个请求。其中从发出到开始算，等了 {med(wait):.0f} ms")
    if gone := [(n, x) for r in tt if "forks" in r for n, x in r["forks"].items() if x["gap"] is not None]:
        gaps = sorted(x["gap"] for _, x in gone)
        out["fork_gap"] = gaps
        L += ["", "## 答案分叉是不是算错了\n", f"分叉的题用原样再答一遍，看分叉那个位置上，第一名的概率比第二名高多少（对数）。差得越小，越是末位舍入不同就会翻过来的平手。\n", f"- {len(gaps)} 处分叉：差距中位数 {med(gaps):.3f}，最大 {gaps[-1]:.3f}；不到 0.25 的 {sum(x < 0.25 for x in gaps)} 处"]
        L += [f"- {n}：{len(x)} 处，中位数 {med(x):.3f}，最大 {max(x):.3f}" for n in dict.fromkeys(n for n, _ in gone) if (x := [y["gap"] for m, y in gone if m == n])]
    if cold := [r for r in tt if r["scene"] == "冷的"]:
        out["cold"] = {p: med([r["ttft_ms"] for r in cold if r["prefix"] == p]) for p in dict.fromkeys(r["prefix"] for r in cold)}
        L += ["", "## 顺带：历史不在缓存里时的首字（原样）\n"] + [f"- 历史 {p}：{x / 1e3:.2f} 秒" for p, x in out["cold"].items()]
    if ai:
        out["aiter"] = ai
        L += ["", "## aiter 后端\n"]
        for r in ai:
            if r["up"]:
                L.append(f"- {r['try']}：能起来（{r['up_s']} 秒）。续写「The capital of France is」：{r.get('answer')!r}" + (f"。**用着用着坏了**：{r['broke']}" if "broke" in r else ""))
                L += [f"  - 历史 {c['prefix']}、新 {c['new']}：首字 {med(c['ttft_ms']):.1f} ms（另一个进程测的，只能看个大概）" for c in r.get("cells") or []]
            else:
                L.append(f"- {r['try']}：**起不来**，{r['why']}")
            if "errors" in r:
                L += ["", "```", *(r["errors"] or r["tail"])[-10:], "```", ""]
    names = [x.split("@")[0] for x in v.get("arms") or []]
    who = lambda r: names[r["mode"] - 1] if r["mode"] <= len(names) else f"第 {r['mode']} 条"
    chosen = [r for r in pr if "chosen" in r and r["prefix"] in {p for s in ses for p in s.get("prefixes") or []}]
    if chosen:
        L += ["", "## 每种长度实际用了哪个内核\n"] + list(dict.fromkeys(f"- {who(r)}，历史 {r['prefix']}、新 {r['new']}：{label(r['chosen'])}" for r in sorted(chosen, key=lambda r: (r["mode"], -r["prefix"], r["new"]))))
    if fell := [r for r in pr if "fell_back" in r]:
        L += ["", "## 哪些没换上、为什么\n"] + list(dict.fromkeys(f"- {who(r)}（{label(r['cfg'])}）：{r['fell_back']}" for r in fell))
    used = {r["chosen"]["arm"] for r in chosen if r["chosen"] and "arm" in r["chosen"]} | {"dispatch"}
    if src := [(n, x) for n, x in (v.get("kernels") or {}).items() if n in used and x.get("source")]:
        L += ["", "## 出处\n"] + [f"- {n}：{(x.get('label') or n).rstrip('。')}。{x['source'].rstrip('。')}。文件 SHA-256 {x['sha256'][:16]}" for n, x in src]
    C.save(os.path.join(a.out, "ttft.md"), "\n".join(L) + "\n")
    cols = ("scene", "prefix", "new", "run", "group", "half", "pos", "arm", "copy", "n_out", "ttft_ms", "total_ms", "cached", "cache_ok", "fork", "in_ms", "cpu_ms", "gpu_ms", "out_ms", "queued_ms", "busy", "ahead", "held", "gap_ms", "idle_s", "mem0", "mem", "mem_min", "sm", "power")
    C.save(os.path.join(a.out, "ttft_samples.csv"), "\n".join([",".join(cols)] + [",".join("" if r.get(k) is None else str(r[k]) for k in cols) for r in timed]) + "\n")
    C.save(os.path.join(a.out, "ttft.json"), json.dumps({**out, "raw": {"sessions": ses, "cells": raw, "probe": pr, "aiter": ai, "crash": cr}}, ensure_ascii=False))
    if not a.quiet:
        print("\n".join(L))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["run", "aiter", "report", "find"])
    ap.add_argument("--out", default="results/ttft")
    ap.add_argument("--model", default=os.environ.get("MODEL", ""), help="模型目录；不给就在 --models 里挑一个最合适的")
    ap.add_argument("--models", default=os.environ.get("MODELS") or "/workspace/models,/models,~/.cache/huggingface/hub,~/.cache/modelscope/hub," + os.path.join(HERE, "models"))
    ap.add_argument("--download", default=os.environ.get("DOWNLOAD", ""), help="机器上没有模型时下载哪个；不给就不联网")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 30017)))
    ap.add_argument("--server-args", default=os.environ.get("SERVER_ARGS", ""), help="另外传给 SGLang 的参数")
    ap.add_argument("--arm", action="append", default=[], help="要比哪条臂，可以给几次：sgl_splitkv、32,32/4，或者「名字@新 token 上限:内核;*:内核」。不给就用内置的两条：调好块的默认核、按 dispatch.py 分派的新核")
    ap.add_argument("--arms-file", default="", help="同上，写在 JSON 文件里，一个字符串列表")
    ap.add_argument("--cells", default=os.environ.get("CELLS") or "32768:64,32768:256,8192:64", help="测哪几格、按什么先后，历史:新 token")
    ap.add_argument("--groups", type=int, default=12, help="连着来：每格几组，一组两道题，先后相反")
    ap.add_argument("--idles", type=int, default=12, help="歇几秒再来：每格几道题")
    ap.add_argument("--rest", type=float, default=3, help="歇几秒")
    ap.add_argument("--boot", type=int, default=900, help="等服务起来最多多少秒")
    ap.add_argument("--aiter-boot", type=int, default=300, help="aiter 起多少秒还没好就杀掉")
    ap.add_argument("--until", type=float, default=0, help="Unix 时间，到点就收尾")
    ap.add_argument("--minutes", type=float, default=float(os.environ.get("MEASURE_MIN") or 0), help="服务起来以后最多测几分钟，0 是不限")
    ap.add_argument("--say", default=os.environ.get("SAY", ""), help="写在报告最上面的话，几句用 | 隔开")
    ap.add_argument("--draft", action="store_true", default=bool(os.environ.get("DRAFT")), help="分派表还没定稿：这次开机只看方向，倍数和毫秒不用它的")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--merge", nargs="*", default=[], help="report：把这几个目录里的结果合到一起出数（几次开机的）")
    a = ap.parse_args()
    if a.what == "find":
        print("会选：" + pick_model(a)[0])
        return 0
    os.makedirs(a.out, exist_ok=True)
    if a.what == "report":
        return do_report(a)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # 被掐掉时也要把服务关掉
    a.until, a.run = a.until or time.time() + 10**7, int(time.time())
    model, conf = pick_model(a)
    s = shape_of(conf)
    a.cells = [tuple(int(y) for y in x.split(":")) for x in a.cells.split(",")]
    if a.smoke:  # 没指定格子就用短历史
        a.cells = a.cells if os.environ.get("CELLS") else list(dict.fromkeys((2048, t) for _, t in a.cells))
        a.groups, a.idles, a.rest = 1, 1, 0.5
    a.long = 8 if a.smoke else LONG
    a.cells = list(dict.fromkeys((min(p, (s["ctx"] - t - 200) // 1024 * 1024), t) for p, t in a.cells))  # 模型上下文不够长就减历史
    a.prefixes, a.news = (list(dict.fromkeys(x)) for x in zip(*a.cells))
    a.prefixes_max = max(a.prefixes)
    a.encode, size = tokenizer(model)
    a.vocab = min(size, 100000) - 1000
    print(f"用模型 {os.path.basename(model.rstrip('/'))}，{s}；格子（历史:新 token）" + "、".join(f"{p}:{t}" for p, t in a.cells), flush=True)
    return do_run(a, model, conf) if a.what == "run" else do_aiter(a, model, conf)


if __name__ == "__main__":
    sys.exit(main())
