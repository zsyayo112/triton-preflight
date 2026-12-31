"""故意写错的 12 个版本：说明、启动参数、在 rowmajor.py 源码上改动的位置。评测程序必须全部拦截，运行报错不算拦截。"""
_D = {"kind": "dot", "BM": 32, "BN": 64, "BK": 128, "SK": 1, "ROT": 1, "num_warps": 4, "num_stages": 2}
_16 = {**_D, "BM": 16}
_S = {**_D, "SK": 4}
_M = {"kind": "mul", "BM": 4, "BN": 4, "BK": 512, "SK": 1, "ROT": 1, "num_warps": 4, "num_stages": 1}
WRONG = [
    ("行跨度当成 K，垫过行的权重读错位", _D, [(".to(tl.int64) * LDW", ".to(tl.int64) * K")]),
    ("K 方向少算最后一块", _D, [("for i in range(KT)", "for i in range(KT - 1)")]),
    ("错开起点以后没绕回来", _D, [("(start + i) % KT", "(start + i)")]),
    ("权重的 K 错开一个", _D, [("LDW + (k0 + kk)", "LDW + (k0 + (kk + 1) % BK)")]),
    ("写结果时忘了遮住多出来的行", _D, [("acc.to(P.dtype.element_ty), mask=m[:, None] < M", "acc.to(P.dtype.element_ty)")]),
    ("行切开以后每组都写头几行", _16, [("m = pm * BM + tl.arange(0, BM)", "m = tl.arange(0, BM)")]),
    ("合并 K 方向的几份时漏一份", _S, [("tl.static_range(1, SK)", "tl.static_range(1, SK - 1)")]),
    ("累加时每一步都舍到半精度", _D, [("acc = tl.dot(a, b, acc)", "acc = tl.dot(a, b, acc).to(X.dtype.element_ty).to(tl.float32)")]),
    ("最后一步直接截断，没有四舍五入", _D, [("acc.to(P.dtype.element_ty), mask", "(acc.to(tl.int32, bitcast=True) & CUT).to(tl.float32, bitcast=True).to(P.dtype.element_ty), mask")]),
    ("只有最后一组少算一块", _D, [("acc = tl.dot(a, b, acc)", "acc = tl.where((pn == N // BN - 1) & (i == KT - 1), acc, tl.dot(a, b, acc))")]),
    ("逐元素那个核：少算最后一块", _M, [("for i in range(KT)", "for i in range(KT - 1)")]),
    ("逐元素那个核：垫过行的权重读错位", _M, [(".to(tl.int64) * LDW", ".to(tl.int64) * K")]),
]
