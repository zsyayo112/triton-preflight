"""录一次真实服务：在能跑的卡上照常起服务、照常发请求，用到的每个 Triton 算子记一行，格式和 run 的记录一样。
录完拿到没有卡的电脑上，换卡、换 Triton 重编：python -m preflight run --from 记录.jsonl --gpu … --triton …

只看，不改：编译、启动照原样走，报错照原样往外抛。每个算子只在头一次编译时多花几毫秒。
录下来的参数是 SGLang 按这张卡选的。换一张卡，它可能选别的块大小、别的算子，那些录不到。"""
import fcntl, inspect, itertools, json, os, sys, threading, time

from .core import COMP, EDGE, EDGE_BYTES, MEM, NONE, OK, describe, launch_id, named, read, record, tell


def start(out, cmd):
    """python -m preflight record --out x.jsonl -- 命令…：设好环境变量，换成那条命令"""
    from .runner import die
    out = os.path.abspath(out); os.makedirs(os.path.dirname(out), exist_ok=True)
    env = dict(os.environ, PREFLIGHT_RECORD=out, PYTHONPATH=os.pathsep.join(p for p in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "hook"), os.environ.get("PYTHONPATH")) if p))
    print(f"录到 {out}。服务起来以后照常发请求，停掉服务就录完了", file=sys.stderr, flush=True)
    try: os.execvpe(cmd[0], cmd, env)
    except OSError as e: die(f"起不来 {cmd[0]}：{e.strerror}")


def hook():
    """在用 Triton 的进程里：包住编译和第一次装进驱动这两步"""
    out = os.environ["PREFLIGHT_RECORD"]
    from triton.runtime.jit import JITFunction
    if list(inspect.signature(getattr(JITFunction, "_do_compile", hook)).parameters) != ["self", "key", "signature", "device", "constexprs", "options", "attrs", "warmup"]:
        return print("preflight：这一版 Triton 录不了，要 3.5 以上。服务照常跑", file=sys.stderr, flush=True)
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.autotuner import Autotuner
    from triton.runtime.errors import OutOfResources
    run0, compile0, init0, tune0, bench0 = JITFunction.run, JITFunction._do_compile, CompiledKernel._init_handles, Autotuner.run, Autotuner._bench
    now, group, cards, seen = threading.local(), itertools.count(1), {}, set()

    def card(device):
        """这张卡是什么、装的什么版本。头一次用到时读一遍"""
        if device not in cards:
            from .real import probe
            p, sgl = probe(device), sys.modules.get("sglang")
            cards[device] = dict(gpu=p["gpu"], triton=p["triton"], sglang=getattr(sgl, "__version__", None), cores=p["cores"], cores_from="真卡读的", real=True), p["limit"]
        return cards[device]

    def caller():
        """是谁启动的：从里往外数，头一个不在 Triton 里、也不在这个文件里的"""
        f = sys._getframe(2)
        while f and (f.f_globals.get("__name__") or "").split(".")[0] in ("triton", "preflight"): f = f.f_back
        return f"录的：{f.f_globals.get('__name__')}:{f.f_lineno} {f.f_code.co_name}" if f else "录的"

    def write(tag, result):
        """几个进程写同一个文件：排队，一次写一整行。每个进程里同一次启动只写一次"""
        if tag["launch"] in seen: return
        seen.add(tag["launch"])
        line = json.dumps(record(**{**tag, **result}), ensure_ascii=False, default=str) + "\n"
        with open(out, "a", encoding="utf-8") as f: fcntl.flock(f, fcntl.LOCK_EX); f.write(line)

    def quietly(what, *a):
        """录的时候自己出了错，说一声，别连累服务"""
        try: return what(*a)
        except Exception as e: print(f"preflight：有一次启动没录上。{type(e).__name__}: {e}", file=sys.stderr, flush=True)

    def note(fn, signature, constexprs, attrs, device):
        case = describe(fn, signature, constexprs, attrs, {k: v for k, v in now.kw.items() if k not in {p.name for p in fn.params}})
        tuning = getattr(now, "tuning", None)
        return dict(kernel=fn.__name__, **card(device)[0], consts=named(fn, case), opts=case["opts"], source=caller(), case=case, launch=launch_id(fn, case), when=time.strftime("%F %T UTC", time.gmtime()),
                    **({"tuning": tuning} if tuning else {})), card(device)[1]

    def outcome(k, gpu, limit, err):
        try: r = read(k, gpu, limit)
        except Exception as e: return dict(verdict=NONE, error=f"编译结果读不全。{type(e).__name__}: {e}")
        r["card"] = dict(started=err is None, limit=limit, max_threads=getattr(k, "n_max_threads", None))
        r["verdict"] = MEM if isinstance(err, OutOfResources) else NONE if err else EDGE if r["margin"] < EDGE_BYTES else OK  # 听真卡的
        return dict(r, error=f"{type(err).__name__}: {err}"[:2000] if err else None)

    def run(self, *args, grid, warmup=False, **kw):
        now.kw = kw
        return run0(self, *args, grid=grid, warmup=warmup, **kw)

    def do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        got, t = quietly(note, self, signature, constexprs, attrs, device), time.process_time()
        try: k = compile0(self, key, signature, device, constexprs, options, attrs, warmup)
        except Exception as e:
            if got: quietly(write, got[0], dict(verdict=COMP, error=tell(e)))
            raise
        if got: k.preflight = dict(got[0], sec=round(time.process_time() - t, 2)), got[1]
        return k

    def init(self):
        """Triton 头一次启动这个算子之前走这里：查上限，把二进制装进驱动"""
        got, err = self.__dict__.pop("preflight", None), None
        try: return init0(self)
        except Exception as e: err = e; raise
        finally:
            if got: quietly(lambda: write(got[0], outcome(self, got[0]["gpu"], got[1], err)))

    def tune(self, *a, **k):
        keep, now.group = getattr(now, "group", None), f"{os.getpid()}-{next(group)}"
        try: return tune0(self, *a, **k)
        finally: now.group = keep

    def bench(self, *a, **k):
        """自动调优在挨个试候选。同一轮的记同一个组号：重编时一组里有一个起得来就行"""
        now.tuning = getattr(now, "group", None)
        try: return bench0(self, *a, **k)
        finally: now.tuning = None
    JITFunction.run, JITFunction._do_compile, CompiledKernel._init_handles, Autotuner.run, Autotuner._bench = run, do_compile, init, tune, bench
