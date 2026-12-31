"""Triton 小核：y[T, N] = x[T, K] 乘 w[N, K] 的转置。半精度进、半精度出，中间用 fp32 累加。w 的行可以隔开放（stride(0) 比 K 大）。

搬来的：_dot、_sum 来自 SGLang 1.0.1 的 kernels/ops/gemm/bf16_tiled_small_m_gemm.py（_rowmajor_partial、_sum_partials）；
        _mul 的写法来自 SGLang #61232 的 _gemv（1–4 行，不走矩阵乘单元，逐元素乘，K 方向最后才合）。都是 Apache-2.0。
改过的：行跨度 LDW 单独给，垫过行的权重直接读（原来只认连续的）；N、K、切几份从编译时常量改成启动时给，一份编译结果各种形状都能用；
        BM 可以比 T 小（行多时把行也切开）；_mul 也能切 K、错开起点，相邻几个乘积先合再存。
启动参数是我们自己在真 W7900 上扫的，在 table.json（环境变量 LINEAR_TABLE 可以换一份）；表里没有的形状看 pick()。"""
import itertools
import json
import math
import os

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

ONCE = ["M", "KT", "ROT"]  # 这几个数不拿来做特化，不然 T=1、T 是 16 的倍数时会各编一份


@triton.jit(do_not_specialize=ONCE)
def _dot(X, W, P, M, N, K, LDW, KT, ROT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # 一个工作组管 BM 行、BN 列、K 方向的一段（KT 块，每块 BK 个）
    pn, pk, pm = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    start = (pn * ROT) % KT  # 各组从不同的 K 起步，免得一起抢同一条通道
    acc = tl.zeros((BM, BN), tl.float32)
    for i in range(KT):
        k0 = (pk * KT + (start + i) % KT) * BK
        a = tl.load(X + m[:, None] * K + (k0 + kk)[None, :], mask=m[:, None] < M, other=0.0)
        b = tl.load(W + n[None, :].to(tl.int64) * LDW + (k0 + kk)[:, None], cache_modifier=".cg")
        acc = tl.dot(a, b, acc)
    tl.store(P + pk * M * N + m[:, None] * N + n[None, :], acc.to(P.dtype.element_ty), mask=m[:, None] < M)


@triton.jit(do_not_specialize=ONCE)
def _mul(X, W, P, M, N, K, LDW, KT, ROT, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, U: tl.constexpr):
    # 相邻 U 个乘积先在线程里加起来，少占寄存器；U=1 就是 #61232 的写法
    pn, pk, pm = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    m = pm * BM + tl.arange(0, BM)
    n = pn * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    start = (pn * ROT) % KT
    acc = tl.zeros((BM, BN, BK // U), tl.float32)
    for i in range(KT):
        k0 = (pk * KT + (start + i) % KT) * BK
        b = tl.load(W + n[:, None].to(tl.int64) * LDW + (k0 + kk)[None, :], cache_modifier=".cg")
        a = tl.load(X + m[:, None] * K + (k0 + kk)[None, :], mask=m[:, None] < M, other=0.0)
        ab = a[:, None, :].to(tl.float32) * b[None, :, :].to(tl.float32)
        if U > 1: acc += tl.sum(ab.reshape(BM, BN, BK // U, U), 3)
        else: acc += ab
    tl.store(P + pk * M * N + m[:, None] * N + n[None, :], tl.sum(acc, 2).to(P.dtype.element_ty), mask=m[:, None] < M)


@triton.jit
def _sum(P, Y, MN, SK: tl.constexpr, B: tl.constexpr):
    # 把 K 方向的几份加起来
    i = tl.program_id(0) * B + tl.arange(0, B)
    acc = tl.load(P + i, mask=i < MN, other=0.0)
    for s in tl.static_range(1, SK):
        acc += tl.load(P + s * MN + i, mask=i < MN, other=0.0)
    tl.store(Y + i, acc.to(Y.dtype.element_ty), mask=i < MN)


HINT = {"matrix_instr_nonkdim": 16} if torch.version.hip else {}  # A 卡的矩阵乘单元一次算 16×16；N 卡不认这个词
KERNELS = {"dot": lambda c: (_dot, HINT), "mul": lambda c: (_mul, {"U": c.get("U", 1)})}
up2 = lambda t: 1 << (t - 1).bit_length()  # 往上取到 2 的幂


def fits(n, k, c):
    return n % c["BN"] == 0 and k % (c["BK"] * c.get("SK", 1)) == 0


def run(x, w, c):
    """按启动参数 c 跑一次。"""
    (t, k), n, sk = x.shape, w.shape[0], c.get("SK", 1)
    y = torch.empty((t, n), dtype=x.dtype, device=x.device)
    p = y if sk == 1 else torch.empty((sk, t, n), dtype=torch.float32, device=x.device)
    f, kw = KERNELS[c["kind"]](c)
    f[(n // c["BN"], sk, triton.cdiv(t, c["BM"]))](x, w, p, t, n, k, w.stride(0), k // c["BK"] // sk, c.get("ROT", 1), BM=c["BM"], BN=c["BN"], BK=c["BK"], num_warps=c["num_warps"], num_stages=c["num_stages"], **kw)
    if sk > 1:
        b, waves = (1024, 4) if t * n >= 1 << 16 else (256, 1)
        _sum[(triton.cdiv(t * n, b),)](p, y, t * n, SK=sk, B=b, num_warps=waves)
    return y


GUESS = [{"kind": "mul", "BM": 4, "BN": 4, "BK": 512, "num_warps": 4, "num_stages": 1}] + [{"kind": "dot", "BM": bm, "BN": bn, "BK": bk, "num_warps": 4, "num_stages": 2} for bm, bn, bk in ((16, 64, 128), (32, 64, 128), (64, 64, 128), (128, 64, 128), (256, 32, 64))]  # 还没扫参时先用这几组
try: TABLE = {tuple(map(int, k.split(","))): c for k, c in json.load(open(os.environ.get("LINEAR_TABLE") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "table.json"))).items()}  # "N,K,T 档" -> 启动参数
except OSError: TABLE = {}


def pick(n, k, t):
    """这个形状、这么多行用哪组参数。表里没有这个形状：同一 T 档里找 N 最接近（按倍数算）、参数又除得尽的那一行。都没有就返回 None，走 F.linear。"""
    b = up2(t)
    if (c := TABLE.get((n, k, b))): return c
    near = sorted((abs(math.log2(a / n)), abs(math.log2(d / k)), i) for i, (a, d, e) in enumerate(TABLE) if e == b)
    row = list(TABLE.values())
    todo = [row[i] for *_, i in near] or [c for c in GUESS if c["BM"] >= t][:2]
    return next((c for c in todo if fits(n, k, c)), None)


def linear(x, w):
    c = pick(*w.shape, x.shape[0])
    return run(x, w, c) if c and x.is_contiguous() else F.linear(x, w)


def space(t):
    """扫参时 t 行要试的编译参数。寄存器和组内共享内存明显放不下的先去掉。起点错开的步子（ROT）启动时给，不用重编。"""
    out, b = [], up2(t)
    if b <= 8:
        for bn, bk, w, s, u in itertools.product((1, 2, 4, 8, 16, 32), (128, 256, 512, 1024), (1, 2, 4, 8), (1, 2), (8, 1)):
            each, row = b * bn * bk // u // (32 * w), bn * bk // (32 * w)  # 每个线程放几个累加数、一次读几个权重
            if not 8 <= row <= 128 or not 1 <= each <= (64 if u > 1 else 128) or (u == 1 and (bn != 4 or s > 1)): continue
            out.append({"kind": "mul", "BM": b, "BN": bn, "BK": bk, "U": u, "SK": 1, "num_warps": w, "num_stages": s})
            if u > 1 and s == 1 and bk == 256 and w in (2, 4): out.append({**out[-1], "SK": 4})
    for bm in {16: (16,), 32: (32,), 64: (64, 32), 128: (128, 64), 256: (256, 128, 64)}[max(16, b)]:
        for bn in (16, 32, 64, 128, 256):
            for bk in (64, 128, 256):
                for w in (1, 2, 4, 8):
                    for s in (2, 3):
                        each = bm * bn // (32 * w)  # 每个线程要放几个累加数
                        if not 4 <= each <= 128 or (bm + bn) * bk * 2 * (s - 1) > 56 * 1024: continue
                        out.append({"kind": "dot", "BM": bm, "BN": bn, "BK": bk, "SK": 1, "num_warps": w, "num_stages": s})
                        if s == 2 and bk >= 128 and bn in (32, 64, 128) and w >= 2: out.append({**out[-1], "SK": 4})
    return out
