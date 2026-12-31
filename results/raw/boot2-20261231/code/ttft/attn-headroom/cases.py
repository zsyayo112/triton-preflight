"""把一条录下的形状还原成显卡上的张量；用默认方式或指定参数启动算子；算 float64 参考结果。

换参数的办法：在内存里临时替换「选分块」的函数和内核对象，启动完立刻换回。内核代码一个字不改。
默认方式按 sglang 1.0.1 服务里的规则来：切分数按本机核心数重算；AMD 上解码批大小到了门槛会走 lean 内核。
"""
import functools
import math
import os
import time

import torch
import triton
import triton.language as tl

import arms
import common as C
import judge
import kernels
from kernels import HIP

DEV = torch.device("cuda")
# 精度跟着服务走：Qwen3 的权重是 bf16，AMD 和 sm_80 以上直接用；更老的卡 SGLang 会退成 fp16
DTYPE = getattr(torch, os.environ.get("KBENCH_DTYPE") or ("bfloat16" if HIP or torch.cuda.get_device_capability(0)[0] >= 8 else "float16"))
LAYERS = 28  # Qwen3-0.6B 的层数：真实推理里每层各有一份 KV，测的时候轮着用，避免同一份 KV 总在缓存里造成假快
SMOKE = False  # 冒烟时显存不够可以少放几份 KV；正式计时不行，放不下就停


class Proxy:
    """顶替内核对象：启动时改掉几个启动参数。给了 spy 就只记下参数，不启动。"""

    def __init__(self, orig, over=None, spy=None):
        self.orig, self.over, self.spy = orig, over or {}, spy

    def __getitem__(self, grid):
        def launch(*a, **k):
            k.update(self.over)
            if self.spy is not None:
                self.spy.append({"grid": tuple(int(x) for x in grid), **{x: y for x, y in k.items() if isinstance(y, (int, float, bool))}})
                return None
            return self.orig[grid](*a, **k)

        return launch


class Ops:
    """两个算子的统一入口。cfg=None 就是原样调用库函数，什么都不替换。"""

    def __init__(self):
        self.ext, self.dec, self.meta, self.origin = kernels.load()
        arms.default = self.ext.extend_attention_fwd  # 臂里想退回原路，就调 arms.default
        self.sizes, self.fwd, self.block_h = self.ext._get_block_sizes_for_extend_attention, self.ext._fwd_kernel, self.dec._GROUPED_BLOCK_H
        self.s1 = {n: getattr(self.dec, n) for n in ("_fwd_grouped_kernel_stage1", "_fwd_kernel_stage1")}
        self.s2 = self.dec._fwd_kernel_stage2
        self.pdl = not HIP and torch.cuda.get_device_capability(0)[0] >= 9

    def extend(self, c, j, cfg, spy):
        e = self.ext
        if cfg and "arm" in cfg:  # 别人的内核：参数和 extend_attention_fwd 一样，再加它自己的
            return arms.load(cfg["arm"]).fwd(c.q, c.k, c.v, c.o, c.kb[j], c.vb[j], c.qo, c.kv, c.idx, None, True, None, max(c.s["q_lens"]), 1.0, 1.0, c.scale, extend_seq_lens_cpu=c.s["q_lens"],
                                             **{x: y for x, y in cfg.items() if x != "arm"})
        if cfg is not None:
            def sizes(Lq, Lv):
                dm, dpe, dv, *_ = self.sizes(Lq, Lv)
                return dm, dpe, dv, cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["num_warps"]

            e._get_block_sizes_for_extend_attention = sizes
        if cfg is not None or spy is not None:
            e._fwd_kernel = Proxy(self.fwd, None if cfg is None else {"num_stages": cfg["num_stages"]}, spy)
        try:
            e.extend_attention_fwd(c.q, c.k, c.v, c.o, c.kb[j], c.vb[j], c.qo, c.kv, c.idx, None, True, None, max(c.s["q_lens"]), 1.0, 1.0, c.scale, extend_seq_lens_cpu=c.s["q_lens"])
        finally:
            e._get_block_sizes_for_extend_attention, e._fwd_kernel = self.sizes, self.fwd

    def decode(self, c, j, cfg, spy):
        d = self.dec
        name = "_fwd_kernel_stage1" if c.group == 1 else "_fwd_grouped_kernel_stage1"
        splits, uneven, logits, lse, cap = c.splits_for(kernels.MAX_SPLITS if cfg is None else cfg["cap"], self)
        kw = {"uneven_batch": uneven, "use_pdl": self.pdl}
        if cfg is not None:
            d._GROUPED_BLOCK_H = cfg["BLOCK_H"]
            setattr(d, name, Proxy(self.s1[name], {x: cfg[x] for x in ("BLOCK_N", "num_warps", "num_stages")}, spy))
        elif spy is not None:
            setattr(d, name, Proxy(self.s1[name], None, spy))
        elif c.lean:
            kw.update(c.lean_buffers(self), enable_lean=True)
        if spy is not None:
            d._fwd_kernel_stage2 = Proxy(self.s2, None, [])
        try:
            d.decode_attention_fwd(c.q, c.kb[j], c.vb[j], c.o, c.kv, c.idx, logits, lse, splits, cap, c.scale, 1.0, 1.0, **kw)
        finally:
            d._GROUPED_BLOCK_H, d._fwd_kernel_stage2 = self.block_h, self.s2
            setattr(d, name, self.s1[name])

    def run(self, c, j=0, cfg=None, spy=None):
        (self.extend if c.op == "extend" else self.decode)(c, j % c.copies, cfg, spy)

    def launch_args(self, c):
        """默认方式会用什么启动参数和网格：截下来，不启动。"""
        got = []
        self.run(c, 0, None, got)
        return got[0]

    def default_cfg(self, c):
        """标准内核的默认参数：让库自己选一遍。"""
        k = self.launch_args(c)
        d = {x: k[x] for x in ("BLOCK_N", "num_warps", "num_stages")}
        return {"BLOCK_M": k["BLOCK_M"], **d} if c.op == "extend" else {**d, "BLOCK_H": k.get("BLOCK_H", 1), "cap": kernels.MAX_SPLITS}


class Case:
    """一条形状对应的全部张量。shape 里带着真实张量就用真实的，否则按录下的标准差造随机数（self.tensors 里注明）。
    share：前缀完全一样的另一个 Case，直接共用它的 KV。
    dry：只为编译，不会真的启动，张量不填数、KV 只给一行，省时间省显存。
    guard：输出前后各垫多少行哨兵，查越界写用。"""

    def __init__(self, shape, copies=LAYERS, share=None, dry=False, guard=0):
        s = self.s = shape
        self.op, self.id, self.group = s["op"], s["id"], s["heads"] // s["kv_heads"]
        ty, H, KH, D = DTYPE, s["heads"], s["kv_heads"], s["dim"]
        pre = s["prefix_lens"] if self.op == "extend" else s["seq_lens"]
        self.bs, p = len(pre), sum(pre)
        n = sum(s["q_lens"]) if self.op == "extend" else self.bs
        t = s.get("tensors")
        self.tensors = "recorded" if t else "synthetic"
        if dry:
            e = lambda n, h: torch.empty(n, h, D, dtype=ty)
            t = {"q": e(n, H), "k": e(n, KH), "v": e(n, KH), "kb_rows": e(1, KH), "vb_rows": e(1, KH)}
        elif not t:
            g, std = torch.Generator().manual_seed(sum(map(ord, self.id))), s.get("std") or {}
            rnd = lambda name, *shape: (torch.randn(*shape, generator=g) * std.get(name, 1.0)).to(ty)
            t = {"q": rnd("q", n, H, D)}
            if share is None:
                t.update(kb_rows=rnd("kb_rows", p, KH, D), vb_rows=rnd("vb_rows", p, KH, D))
            if self.op == "extend":
                t.update(k=rnd("k", n, KH, D), v=rnd("v", n, KH, D))
        ix = torch.cat([torch.arange(a, a + l) for a, l in s["idx_runs"]]) if p else torch.zeros(0, dtype=torch.long)
        assert ix.numel() == p, (self.id, ix.numel(), p)
        # 只留用到的 KV 行：连续段内部不变，段与段之间的空隙去掉。多个请求共享的前缀仍然是同一份
        u, inv = torch.unique(ix, return_inverse=True)
        rows = 1 if dry else max(1, u.numel())
        self.kv_bytes = rows * KH * D * ty.itemsize * 2
        self.idx = inv.to(DEV, torch.int64)
        if share is not None:
            assert (share.kv_bytes, share.idx.numel()) == (self.kv_bytes, p)
            self.copies, self.kb, self.vb = share.copies, share.kb, share.vb
        else:
            if not SMOKE:
                C.room(copies * self.kv_bytes / 0.6, f"{self.id} 放 {copies} 份 KV，最多占空闲的六成，")
            self.copies = max(1, min(copies, int(0.6 * C.vram()[0] // self.kv_bytes)))
            for nm, src in (("kb", t["kb_rows"]), ("vb", t["vb_rows"])):
                b = torch.zeros(rows, KH, D, dtype=ty, device=DEV)
                if p and not dry:
                    b[self.idx] = src.to(DEV, ty)
                setattr(self, nm, [b] + [b.clone() for _ in range(self.copies - 1)])
        ptr = lambda lens, dt: torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), device=DEV, dtype=dt)
        self.q, self.scale = t["q"].to(DEV, ty), s.get("sm_scale") or D**-0.5
        g = guard if self.op == "extend" else 0  # 输出前后各垫几行哨兵，写出界就能看见
        self.o_all = torch.zeros(n + 2 * g, H, D, dtype=ty, device=DEV)
        self.o, self.guard, self.oob = self.o_all[g: g + n], g, False
        it = s["int_types"]
        self.kv = ptr(pre, getattr(torch, it["kv"]))
        self.idx = self.idx.to(getattr(torch, it["idx"]))
        self.lean = False
        if self.op == "extend":
            self.k, self.v, self.qo = t["k"].to(DEV, ty), t["v"].to(DEV, ty), ptr(s["q_lens"], getattr(torch, it["qo"]))
        else:
            self.lens, self._sp = torch.tensor(pre, device=DEV, dtype=torch.int32), {}
        self.ref = self.rule = None

    def attach(self, ops):
        """按服务里的规则定：这个批大小默认走不走 lean 内核（只有 AMD 会）。"""
        if self.op == "decode" and HIP:
            d = ops.dec
            self.lean = bool(d._lean_head_dim_ok(self.s["dim"], self.s["dim"]) and d.lean_capture_policy(self.s["heads"], self.group, self.bs, False))
        return self

    @functools.lru_cache(maxsize=None)  # noqa: B019  一个用例只算一次
    def lean_buffers(self, ops):
        n, _, _ = ops.dec._lean_decode_launch_params(self.s["kv_heads"], self.group)
        m, D = ops.dec._LEAN_BLOCK_M, triton.next_power_of_2(self.s["dim"])
        f = lambda *sh: torch.zeros(sh, dtype=torch.float32, device=DEV)
        return {"lean_Mp": f(n, m), "lean_Lp": f(n, m), "lean_Op": f(n, m, D), "lean_locks": torch.zeros(n, dtype=torch.int32, device=DEV)}

    def splits_for(self, cap, ops):
        """每个请求切几份：用库里的同一个规则，按本机核心数和给定上限算。"""
        if cap not in self._sp:
            bs, H, D = self.q.shape
            sp, un = torch.ones(bs, device=DEV, dtype=torch.int32), torch.zeros(1, device=DEV, dtype=torch.int32)
            ops.meta.get_num_kv_splits_triton[(1,)](sp, self.lens, bs, 1, H, self.s["kv_heads"], cap, ops.dec._device_core_count(0),
                                                    MAX_NUM_SEQ=256 if bs < 256 else triton.next_power_of_2(bs), uneven_batch_ptr=un)
            self._sp[cap] = (sp, un, torch.zeros(bs, H, cap, D, device=DEV), torch.zeros(bs, H, cap, device=DEV), cap)
        return self._sp[cap]

    def reference(self):
        """参考实现：同样的半精度输入，全程 float64，逐请求、逐 KV 头直接算 softmax 注意力。不用任何快速内核。"""
        if self.ref is not None:
            return self.ref
        G = self.group
        out = torch.zeros(self.q.shape, dtype=torch.float64, device=DEV)
        kv = self.kv.tolist()
        qo = self.qo.tolist() if self.op == "extend" else list(range(self.bs + 1))
        for i in range(self.bs):
            a, b, p = qo[i], qo[i + 1], kv[i + 1] - kv[i]
            ix = self.idx[kv[i]: kv[i + 1]].long()
            for g in range(self.s["kv_heads"]):
                K, V = self.kb[0][ix, g].double(), self.vb[0][ix, g].double()
                if self.op == "extend":
                    K, V = torch.cat([K, self.k[a:b, g].double()]), torch.cat([V, self.v[a:b, g].double()])
                step = max(1, int(192 * 2**20 // (8 * G * max(1, K.shape[0]))))
                for r in range(a, b, step):
                    e = min(b, r + step)
                    w = torch.einsum("nhd,td->nht", self.q[r:e, g * G: (g + 1) * G].double(), K) * self.scale
                    if self.op == "extend":  # 第 r 个新 token 只能看全部前缀和它自己之前（含自己）的新 token
                        col, row = torch.arange(K.shape[0], device=DEV) - p, torch.arange(r - a, e - a, device=DEV)
                        w.masked_fill_((col[None, :] > row[:, None])[:, None, :], float("-inf"))
                    out[r:e, g * G: (g + 1) * G] = torch.einsum("nht,td->nhd", torch.softmax(w, -1), V)
        self.ref = out
        return out

    def output(self, ops, cfg=None):
        self.o_all.fill_(-77.0)
        self.o.fill_(float("nan"))  # 有没写到的位置就会露馅
        ops.run(self, 0, cfg)
        torch.cuda.synchronize()
        g, n = self.guard, self.o.shape[0]
        self.oob = bool(g and ((self.o_all[:g] != -77.0).any() or (self.o_all[g + n:] != -77.0).any()))
        return self.o.clone()

    def ruler(self):
        """尺子：同精度的朴素实现（judge.plain）的输出。"""
        if self.rule is None:
            self.rule = judge.plain(self.q, self.k, self.v, torch.empty_like(self.q), self.kb[0], self.vb[0], self.qo, self.kv, self.idx, self.scale)
        return self.rule

    def work(self):
        """必须做的浮点运算数、必须读写的字节数（每个 KV 只读一次的理想情况）。"""
        s, D = self.s, self.s["dim"]
        if self.op == "extend":
            pairs, n = sum(q * p + q * (q + 1) / 2 for q, p in zip(s["q_lens"], s["prefix_lens"])), sum(s["q_lens"])
            kvt = n * s["kv_heads"] * D * 2 * 2 + self.kv_bytes
        else:
            pairs, n, kvt = sum(s["seq_lens"]), self.bs, self.kv_bytes
        return {"flops": pairs * s["heads"] * D * 2 * 2, "bytes": kvt + n * s["heads"] * D * 2 * 2}


def errors(out, default, ref):
    """新参数的输出和参考、和默认输出各差多少，以及严格档、宽松档过不过。"""
    if not torch.isfinite(out).all():
        return {"finite": False, "strict": False, "loose": False}
    e, e0, top = (out.double() - ref).abs(), (default.double() - ref).abs(), float(ref.abs().max())
    ulp = torch.finfo(out.dtype).eps * 2.0 ** math.floor(math.log2(top)) if top else 0.0  # 输出最大值处的 1 个 ULP
    m, m0 = float(e.max()), float(e0.max())
    return {"finite": True, "max_err_ref": m, "max_err_ref_default": m0, "mean_err_ref": float(e.mean()), "mean_err_ref_default": float(e0.mean()),
            "max_diff_default": float((out.double() - default.double()).abs().max()), "ref_max": top, "ulp_at_max": ulp, "strict": m <= m0, "loose": m <= m0 + ulp}


@triton.jit
def _spin(OUT, n):
    x = tl.load(OUT)
    for _ in tl.range(0, n):
        x = x * 0.999 + 0.001
    tl.store(OUT, x)


@triton.jit
def fma_chain(OUT, seed, BLOCK: tl.constexpr, ITERS: tl.constexpr, HALF: tl.constexpr):
    """不碰显存的乘加链：每个元素每轮 4 个首尾相接的乘加。"""
    pid = tl.program_id(0)
    x = tl.arange(0, BLOCK).to(tl.float32) * 1e-3 + seed
    if HALF:
        x = x.to(tl.float16)
        m, c = tl.full([BLOCK], 0.999, tl.float16), tl.full([BLOCK], 0.001, tl.float16)
    else:
        m, c = tl.full([BLOCK], 0.999, tl.float32), tl.full([BLOCK], 0.001, tl.float32)
    for _ in range(ITERS):
        x = tl.math.fma(x, m, c)
        x = tl.math.fma(x, m, c)
        x = tl.math.fma(x, m, c)
        x = tl.math.fma(x, m, c)
    tl.store(OUT + pid, tl.sum(x.to(tl.float32), 0))


@triton.jit
def read_sum(X, OUT, BLOCK: tl.constexpr, ITERS: tl.constexpr):
    """只读不写：每块流式读 ITERS×BLOCK 个 fp32 求和。"""
    pid = tl.program_id(0)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    base = pid * BLOCK * ITERS
    for i in range(ITERS):
        acc += tl.load(X + base + i * BLOCK + tl.arange(0, BLOCK))
    tl.store(OUT + pid, tl.sum(acc, 0))


class Heat:
    """热身：全卡连续大块读显存，把显存频率顶到最高档。
    W7900 上实测：空闲或只做乘加时显存是 96 MHz；默认注意力核自己读得太慢，驱动只给 456 或 772 MHz，慢 9%–26%。"""

    def __init__(self):
        n = max(2**24, min(2**28, int(C.vram()[1] * 0.05) // 4))  # 最多 1 GiB。按总量定，不按空闲定：块小了会整块留在大缓存里，热不起来
        if not SMOKE:
            C.room(8 * n, "热身要读的那一块")
        self.x, self.g = torch.ones(n, device=DEV), n // (512 * 256)
        self.out = torch.empty(self.g, device=DEV)
        self.once()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(8):
            self.once()
        b.record()
        b.synchronize()
        self.ms = max(1e-3, a.elapsed_time(b) / 8)

    def once(self):
        read_sum[(self.g,)](self.x, self.out, BLOCK=512, ITERS=256, num_warps=4)

    def __call__(self, ms):
        for _ in range(max(1, round(ms / self.ms))):
            self.once()


class Thermo:
    """温度计：固定的一段乘加，全卡满载约 0.5 毫秒。它变慢变快，说明频率变了。读不到频率时全靠它。"""

    def __init__(self):
        self.n = 64 * max(8, torch.cuda.get_device_properties(0).multi_processor_count)
        self.out = torch.empty(self.n * 8, dtype=torch.float32, device=DEV)
        self()
        torch.cuda.synchronize()
        for _ in range(3):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            self()
            b.record()
            b.synchronize()
            self.ms = a.elapsed_time(b)
            self.n = min(self.out.numel(), max(self.out.numel() // 512, int(self.n * 0.5 / max(self.ms, 1e-3))))
        self.ms = 0.5

    def __call__(self, times=1):
        for _ in range(times):
            fma_chain[(self.n,)](self.out, 0.5, BLOCK=1024, ITERS=512, HALF=False, num_warps=8)


class Gate:
    """先让显卡空转几毫秒，把后面要测的启动命令都排进队列，这样量到的是显卡时间，不混进 CPU 下命令的时间。
    频率会变，空转多少圈算 1 毫秒要跟着变：每次用完拿实际时长回来校准（fix）。"""

    def __init__(self):
        self.x, self.per_ms = torch.ones(1, device=DEV), 20_000.0
        t = time.time()
        while time.time() - t < 0.3:  # 顺便把频率拉起来
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            self(10)
            b.record()
            b.synchronize()
            self.fix(10, a.elapsed_time(b))

    def __call__(self, ms):
        _spin[(1,)](self.x, max(1, int(self.per_ms * ms)))

    def fix(self, asked, real):
        self.per_ms *= min(4.0, max(0.25, asked / max(real, 1e-3)))
