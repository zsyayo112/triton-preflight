"""裁判：在本机显卡上真跑候选，和 float64 参考比。只查对错，不看快慢。

  python judge.py --task bimm-rdna --file x.py --out j.jsonl            在随便一张卡上（N 卡、A 卡都行），挨个假装成目标卡
  python judge.py --task bimm-rdna --file x.py --out j.jsonl --real     在目标卡上，什么都不假装：按真实形状真的启动，记下要几字节；再查数值

假装成目标卡 = 只换型号和共享内存上限，让候选走它给那张卡准备的分支；核数用真的，不然常驻网格会死锁。
假装时 num_stages 一律按 1 跑：它只管提前几步取数，不改算什么，统一成 1 省内存也省编译。候选原来写的几档照样记下来。
所以这一关不会漏出「要多少内存」。起不起得来由体检或真卡回答，不由它回答。

可以一次给几份候选，挨个判。数值查到第一个有错的用例就停，省时间。退出码：0 全对，1 有错或没法判，3 时间片用完、再跑一遍接着查，4 这台机器没有显卡，5 裁判自己出错；没判完就退出 142 或 1 是卡死了。
只要 torch、triton 和本目录，真卡上不用装 SGLang。"""
import argparse, contextlib, faulthandler, hashlib, importlib, json, os, signal, subprocess, sys, time, traceback
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "tasks"), os.path.dirname(HERE)]
import torch
import spy
from spy import CantTell, Wrong

RATIO = 1.2  # 误差最多是默认内核的几倍，和总规则一致
STUCK = 600  # 一项跑这么多秒还没完，就当卡死了，整个进程退出。编译慢的机器也用不了这么久
AMD_ONLY = ("matrix_instr_nonkdim", "waves_per_eu", "kpack")  # N 卡的编译器不认识，去掉不影响算什么


@contextlib.contextmanager
def pretend(gpu):
    if gpu is None: yield; return
    from preflight.core import GPUS
    backend, arch, _, _, limit, mem, title = GPUS[gpu][:7]
    hip, real = backend == "hip", torch.cuda.get_device_properties(0)
    major, minor = (int(arch[3:-2]), int(arch[-2], 16)) if hip else divmod(arch, 10)
    p = SimpleNamespace(**{k: getattr(real, k) for k in dir(real) if not k.startswith("_") and k not in ("gcnArchName", "shared_memory_per_block_optin")})
    vars(p).update(name=title, major=major, minor=minor, total_memory=mem << 30, shared_memory_per_block=limit if hip else 49152, **({"gcnArchName": arch} if hip else {"shared_memory_per_block_optin": limit}))
    old = torch.cuda.get_device_properties, torch.cuda.get_device_capability, torch.version.hip, torch.version.cuda
    torch.cuda.get_device_properties, torch.cuda.get_device_capability = lambda *a, **k: p, lambda *a, **k: (major, minor)
    if hip != bool(torch.version.hip): torch.version.hip, torch.version.cuda = ("7.2.4", None) if hip else (None, "13.0")
    try: yield
    finally: torch.cuda.get_device_properties, torch.cuda.get_device_capability, torch.version.hip, torch.version.cuda = old


class Judge:
    """喂法文件里的 quick()、check() 拿它来跑、来比"""
    def __init__(self, real): self.real, self.asis, self.tries, self.sig, self.drop = real, real, [], None, () if torch.version.hip else AMD_ONLY

    def launch(self, run0, fn, args, grid, kw):
        from triton.runtime.errors import OutOfResources
        t = spy.describe(fn, args, kw); self.tries.append(t)
        if self.asis:
            try: kernel = run0(fn, *args, grid=grid, warmup=False, **kw)
            except OutOfResources as e: t.update(failed=True, **({"need": e.required} if e.name == "shared memory" else {})); raise
            t.update(need=kernel.metadata.shared); return kernel
        try: return run0(fn, *args, grid=grid, warmup=False, **{**{k: v for k, v in kw.items() if k not in self.drop}, "num_stages": 1})
        except OutOfResources: raise CantTell(f"{fn.__name__} 的块太大，裁判用的这张卡装不下，对错没法查")

    def run(self, f, ref=False):
        """返回 (输出, 这次的启动)。没初始化的内存先填 NaN，漏写的地方就藏不住。
        真卡上，候选原样启动；当参考的默认内核（ref=True）还是按 1 档跑，不然它自己就起不来"""
        self.tries, self.asis, old = [], self.real and not ref, torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True, warn_only=True)
        try:
            with spy.wrap(self.launch): out = f()
        finally: torch.use_deterministic_algorithms(old)
        torch.cuda.synchronize()
        if not self.tries: raise Wrong("一次内核都没启动。要修的是这个内核，不能绕开它")
        if ref and not torch.isfinite(out).all(): raise CantTell("当参考的默认内核自己就有没写到的数。这是喂法的错，不怪候选")
        return out, self.tries

    @staticmethod
    def rmse(x, ref): return (x.double() - ref).square().mean().sqrt().item()

    def close(self, what, out, base, ref):
        """误差不超过默认内核的 1.2 倍"""
        if not isinstance(out, torch.Tensor) or out.shape != ref.shape or out.dtype != base.dtype: raise Wrong(f"{what}：输出的形状或类型不对")
        if bad := int((~torch.isfinite(out)).sum()): raise Wrong(f"{what}：有 {bad} 个数没写到，或者不是有限值")
        e, e0 = self.rmse(out, ref), self.rmse(base, ref)
        if not e <= RATIO * e0: raise Wrong(f"{what}：和 float64 参考比，误差 {e:.3g}，是默认内核（{e0:.3g}）的 {e / e0 if e0 else float('inf'):.1f} 倍，上限 {RATIO} 倍")
        return dict(what=what, rmse=e, base_rmse=e0)

    @staticmethod
    def same(what, x, y):
        if x.shape != y.shape: raise Wrong(f"{what}：形状不同")
        if n := int((x != y).sum()): raise Wrong(f"{what}：应该逐位相同，有 {n} 个数不同")


def load(path):
    """读进候选。内核的行号统一成 1：Triton 的编译缓存认行号，候选在内核上面多写一行，不改内核也要全部重编，一个要一分钟"""
    mod = spy.load(path)
    for x in vars(mod).values():
        if hasattr(x, "starting_line_number"): x.starting_line_number = 1
    return mod


def digest(xs, more):
    h = hashlib.sha256(json.dumps(more, sort_keys=True).encode())
    for x in xs: h.update(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def limit(sec):
    """给一项计时，0 是取消。卡在编译里：先收掉编译的子进程再退。卡在显卡上：Python 的信号处理轮不到跑，一分钟后硬退"""
    signal.signal(signal.SIGALRM, lambda *_: (subprocess.run(["pkill", "-9", "-P", str(os.getpid())]), os._exit(142)))
    signal.alarm(sec)
    if sec: faulthandler.dump_traceback_later(sec + 60, exit=True)
    else: faulthandler.cancel_dump_traceback_later()


def kept(path):
    """上次查到哪了。被杀时可能写了半行，扔掉重写"""
    rows = []
    if not os.path.exists(path): return rows
    with open(path, encoding="utf-8") as f:
        for l in f:
            try: rows.append(json.loads(l))
            except ValueError: pass
    with open(path, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task", required=True); ap.add_argument("--file", required=True, nargs="+"); ap.add_argument("--out", required=True, nargs="+", help="和 --file 一一对应")
    ap.add_argument("--real", action="store_true"); ap.add_argument("--sec", type=float, default=50)
    a, t0 = ap.parse_args(), time.time()
    if not torch.cuda.is_available(): return 4
    for fd in map(int, os.listdir("/proc/self/fd")):  # 排队用的锁不传给编译子进程：万一它成了孤儿，不会一直占着锁
        with contextlib.suppress(OSError): os.set_inheritable(fd, False)
    from triton import __version__ as version
    from triton.runtime import driver
    from triton.runtime.errors import OutOfResources
    here = os.path.join(HERE, "tasks", a.task); sys.path.insert(0, here)
    with open(os.path.join(here, "task.json"), encoding="utf-8") as f: task = json.load(f)
    drive, card, cap = importlib.import_module(task["driver"]), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)
    me = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] if torch.version.hip else "sm_%d%d" % cap
    if not a.real: driver.active.get_device_capability = lambda *_: cap  # 编译要按真卡来，先定死再去假装

    def one(file, out):
        """判一份候选"""
        done = {(r["kind"], r["gpu"], r["case"]): r for r in kept(out)}

        def item(kind, gpu, case, work):
            """查一项，落一行。查过的跳过；时间片用完返回 True"""
            if (kind, gpu, case) in done: return
            if time.time() - t0 > a.sec: return True
            t, J = time.time(), Judge(a.real); limit(STUCK)
            try: r = dict(ok=True, **work(J))
            except Wrong as e: r = dict(ok=False, why=str(e))
            except CantTell as e: r = dict(ok=None, why=str(e))
            except OutOfResources as e: r = dict(ok=False, why=str(e))
            except torch.cuda.OutOfMemoryError: r = dict(ok=None, why="显存不够，没查成。不怪候选")
            except Exception as e: r = dict(ok=False, why="跑的时候报错。" + spy.brief(e))
            limit(0); r = dict(kind=kind, gpu=gpu, case=case, **r, **({"sig": J.sig} if J.sig else {}), launches=J.tries, card=card, triton=version.split("+")[0], build=version, sec=round(time.time() - t, 1))
            if kind == "启动":  # 起不来：报错的那次要多少；起得来：成功的几次里最多的
                r.update(need=max((t["need"] for t in (J.tries if r["ok"] else J.tries[-1:]) if t.get("need") is not None and bool(t.get("failed")) != r["ok"]), default=None), limit=driver.active.utils.get_device_properties(0)["max_shared_mem"])
                print(f"{gpu} Triton {r['triton']} {case}：{'起得来' if r['ok'] else '起不来'}，要 {r['need']} 字节，上限 {r['limit']}" + ("" if r["ok"] else f"。{r['why'].splitlines()[0][:200]}"), flush=True)
            elif a.real: print(f"{gpu} {case} 数值：{ {True: '对', False: '错', None: '没法判'}[r['ok']]} {(r.get('why') or '')[:200]}", flush=True)
            with open(out, "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
            done[kind, gpu, case] = r; torch.cuda.empty_cache()

        def numbers(gpu, case, J):
            with pretend(None if a.real else gpu):
                mod, base = load(file), load(os.path.join(here, "before.py"))
                J.sig = digest(*drive.quick(mod, J, case))
                twin = next((r for r in done.values() if r["case"] == case and r.get("sig") == J.sig and r["ok"] is not None), None)
                if not twin: return dict(checks=drive.check(mod, base, J, case))
                if not twin["ok"]: raise Wrong(twin["why"])
                return dict(same_as=twin["gpu"])  # 参数和结果都和查过的那张卡一样，结论也一样，不重查

        if a.real:  # 按真实形状真的启动一遍，这就是「起不起得来」的独立判定
            for case in dict.fromkeys(c for t in task["targets"] if t["gpu"] == me for c in t.get("cases") or task["cases"]):
                if item("启动", me, case, lambda J: J.run(lambda: drive.shape_case(load(file), case)) and {}): return 3
            if any(r["ok"] is False for r in done.values()): return 1  # 起不来就不用查数值了，也免得把没验过的内核硬跑起来、卡住显卡
        for case in task["judge_cases"]:
            for gpu in [me] if a.real else dict.fromkeys(t["gpu"] for t in task["targets"]):
                if item("数值", gpu, case, lambda J: numbers(gpu, case, J)): return 3
            if any(r["ok"] is False for r in done.values() if r["kind"] == "数值"): break
        return 0 if all(r["ok"] for r in done.values()) else 1

    worst = 0
    for file, out in zip(a.file, a.out, strict=True):
        if a.real: print(f"== {os.path.basename(file)}", flush=True)
        if (rc := one(file, out)) == 3: return 3
        with open(out + ".rc", "w") as f: f.write(str(rc))  # 判完了的记号
        worst = max(worst, rc)
    return worst


if __name__ == "__main__":
    try: rc = main()
    except Exception: traceback.print_exc(); rc = 5  # 裁判自己的错，不能算到候选头上
    sys.exit(rc)
