"""像 SGLang 那样：主进程不碰卡，另起（spawn）一个调度进程去启动算子"""
import multiprocessing as mp, sys


def scheduler():
    import torch, triton, triton.language as tl
    from preflight import cases  # 只借它准备张量的几行
    from sglang.kernels.ops.memory.small_copy import try_small_copy
    a = [torch.arange(n, device="cuda") for n in (4, 7, 300)]; b = [torch.zeros_like(x) for x in a]
    assert try_small_copy(b, a); assert all((x == y).all() for x, y in zip(a, b)); assert try_small_copy(b, a)
    cases.launch("case:extend:bf16"); print("预填充 过了", flush=True)
    cases.launch("case:decode"); print("解码 过了", flush=True)
    try: cases.launch("case:lean:int64"); print("Lean 过了")
    except Exception as e: print("Lean 断了", type(e).__name__, str(e)[:120], flush=True)

    @triton.autotune(configs=[triton.Config({"B": b}, num_warps=4, num_stages=s) for b, s in ((128, 1), (512, 4), (64, 1))], key=[])
    @triton.jit
    def tuned(x, y, z, n, B: tl.constexpr):
        p = tl.program_id(0)
        i = p * B + tl.arange(0, B)
        out = tl.zeros((B, B), dtype=tl.float32)
        for k in range(0, 4):
            u = tl.load(x + (i[:, None] * B + tl.arange(0, B)[None, :] + k) % n); v = tl.load(y + (i[:, None] * B + tl.arange(0, B)[None, :] + k) % n)
            out += tl.dot(u, v)
        tl.store(z + i % n, tl.sum(out, axis=1))
    x, y, z = (torch.ones(1 << 20, device="cuda") for _ in range(3))
    tuned[(4,)](x, y, z, 1 << 20); print("自动调优 过了，挑中", tuned.best_config, flush=True)


if __name__ == "__main__":
    c = mp.get_context("spawn"); p = c.Process(target=scheduler); p.start(); p.join(); sys.exit(p.exitcode)
