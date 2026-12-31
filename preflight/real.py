"""真卡模式：什么都不冒充，让 SGLang 真的启动，只在旁边记账。

每次启动记两样：编译结果要多少共享内存（和离线用同一个函数读），以及这张卡认不认（上限、线程上限、报错原文）。
放不下的那次记完就跳过，装作启动过，这样同一个用例里后面的启动也轮得到。"""
import inspect, json, os, time

from .core import COMP, EDGE, EDGE_BYTES, MEM, NONE, OK, launch_id, no_dump, read, tell, triton_version


def probe(device=0):
    """现场读：什么卡、几个核心、上限多少、装的什么版本"""
    import torch, triton
    from triton.runtime.driver import driver
    p, d = torch.cuda.get_device_properties(device), driver.active.utils.get_device_properties(device)
    return dict(gpu=p.gcnArchName.split(":")[0] if torch.version.hip else f"sm_{p.major}{p.minor}", name=p.name, cores=p.multi_processor_count,
                limit=d["max_shared_mem"], memory_mb=p.total_memory >> 20, warp=driver.active.get_current_target().warp_size, triton=triton_version() or triton.__version__,
                torch=torch.__version__, rocm=torch.version.hip, cuda=torch.version.cuda, driver={k: v for k, v in d.items() if isinstance(v, (int, str))})


def share_card():
    """和别人同用一张卡时（PREFLIGHT_CARD_MB=最多占多少 MB 显存）：显存封顶，超了自己报显存不够，不去挤别人。
    图捕获换成当场直接跑：镜像的说明提示，消费卡上开启图捕获可能卡死整张卡，同一张卡上还有别的任务时不冒这个险。算子照样真的启动"""
    mb = int(os.environ.get("PREFLIGHT_CARD_MB") or 0)
    if not mb: return
    import torch
    from .shadow import Dummy
    torch.cuda.set_per_process_memory_fraction(min(1.0, (mb << 20) / torch.cuda.get_device_properties(0).total_memory))
    torch.cuda.CUDAGraph = torch.cuda.graph = Dummy


class Refused(Exception):
    """编译不过。已经记过账"""
    def __init__(self, launch): self.launch = launch


def install(gpu, R):
    from triton.compiler.compiler import CompiledKernel
    from triton.runtime.driver import driver
    from triton.runtime.errors import OutOfResources
    from triton.runtime.jit import JITFunction
    share_card()
    limit = driver.active.utils.get_device_properties(0)["max_shared_mem"]
    run0, compile0, init0 = JITFunction.run, JITFunction._do_compile, CompiledKernel._init_handles
    ran = set()  # 真的在卡上跑完、返回了的启动。设了 LAUNCH_BLOCKING，启动是等它跑完才返回的
    want = ["self", "key", "signature", "device", "constexprs", "options", "attrs", "warmup"]
    if list(inspect.signature(compile0).parameters) != want: raise RuntimeError("这一版 Triton 的 _do_compile 参数变了，拦不住，别往下跑")

    def once(tag, result):
        if tag["launch"] not in R.seen:
            R.seen[tag["launch"]] = None; R.new += 1
            R.finish(tag, result)

    def do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        case = R.case(self, signature, constexprs, attrs)
        tag, t = dict(R.base(self, case), launch=launch_id(self, case)), time.process_time()
        if tag["launch"] not in R.seen: R.mark("编译", tag)
        try: k = compile0(self, key, signature, device, constexprs, options, attrs, warmup)
        except Exception as e:
            once(tag, dict(verdict=COMP, error=tell(e), sec=round(time.process_time() - t, 2)))
            raise Refused(tag["launch"]) from e
        k.tag = dict(tag, sec=round(time.process_time() - t, 2))
        return k

    def outcome(k, err):
        try: r = read(k, gpu, limit)
        except Exception as e: return dict(verdict=NONE, error=f"编译结果读不全。{type(e).__name__}: {e}")
        r["card"] = dict(started=err is None, limit=limit, max_threads=getattr(k, "n_max_threads", None), regs=getattr(k, "n_regs", None), spills=getattr(k, "n_spills", None))
        # 结论听真卡的，不听规则的
        r["verdict"] = MEM if isinstance(err, OutOfResources) else NONE if err else EDGE if r["margin"] < EDGE_BYTES else OK
        return dict(r, error=f"{type(err).__name__}: {err}"[:2000] if err else None)

    def init(self):
        """Triton 第一次启动这个核之前走这里：查上限、把二进制装进驱动"""
        tag, err = getattr(self, "tag", None), None
        if self.module is not None or tag is None: return init0(self)
        if tag["launch"] not in R.seen: R.mark("装进驱动", tag)
        try: init0(self)
        except Exception as e: err = e
        once(tag, outcome(self, err))
        if err: raise err

    def run(self, *args, grid, warmup=False, **kw):
        out = None
        for kw in R.variants(kw):
            R.calls += 1
            R.describe(self, args, grid, kw)
            try: out = run0(self, *args, grid=grid, warmup=True, **kw)  # 先只编译，认出是哪一次启动
            except Refused as e:
                R.hit(e.launch)
                if R.tuning: raise e.__cause__  # 原样抛：哪些换下一档、哪些往外抛，由 Triton 定
                continue
            except Exception as e:
                R.new += 1; R.raised = e
                R.finish(R.base(self, None), dict(verdict=NONE if "compatible backends" in str(e) else COMP, error=f"启动参数没被接受。{type(e).__name__}: {e}"[:2000]))
                raise
            R.hit(out.tag["launch"])
            if warmup: continue
            try: run0(self, *args, grid=grid, warmup=False, **kw)
            except OutOfResources:
                if R.tuning: raise  # 自动调优要靠这个报错换下一档
            except Exception as e:  # 过了 Triton 的检查，驱动又不肯
                R.raised = e
                R.finish(dict(out.tag, launch=None), dict(verdict=NONE, error=f"真卡启动时出错。{type(e).__name__}: {e}"[:2000], was=out.tag["launch"]))
                raise
            else:
                if out.tag["launch"] not in ran: ran.add(out.tag["launch"]); R.mark("跑完返回", out.tag)
        return out
    JITFunction._do_compile, JITFunction.run, CompiledKernel._init_handles = do_compile, run, init


if __name__ == "__main__":
    no_dump()
    print(json.dumps(probe(), ensure_ascii=False))
