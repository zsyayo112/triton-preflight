"""批不变矩阵乘两道题共用：怎么喂、怎么判对错、故意写错的候选。

用例名 = 算子:精度:布局。布局 C = b 连续存放，T = b 是转置视图（nn.Linear 的权重就是这种）。"""
import torch
from spy import Wrong

TY = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)


def call(mod, op, a, b, bias=None): return mod.matmul_persistent(a, b, bias) if op == "matmul" else mod.bmm_batch_invariant(a, b)


def shape_case(mod, case):
    """体检用：真实形状的空张量。K 取 256，因为再大的话 gfx95 的 bf16 在上游走的是另一个核"""
    op, ty, lay = case.split(":"); ty, lead = TY[ty], () if op == "matmul" else (2,)
    M, K, N = 512, 256, 4096
    new = lambda *s: torch.empty(*lead, *s, dtype=ty, device="cuda")
    return call(mod, op, new(M, K), new(N, K).transpose(-1, -2) if lay == "T" else new(K, N))


# ---------------------------------------------------------------- 对错
ROWS = 129


def data(case):
    """形状专挑难的：C 的 K、N 都不是块的整数倍；T 规整，矩阵乘带偏置"""
    op, ty, lay = case.split(":"); lead = () if op == "matmul" else (3,)
    K, N = (257, 8193 if op == "matmul" else 1025) if lay == "C" else (1536, 1536 if op == "matmul" else 512)
    g = torch.Generator("cuda").manual_seed(20261230)
    new = lambda *s: torch.randn(*s, generator=g, device="cuda", dtype=torch.float32).mul_(0.05).to(TY[ty])
    b = new(*lead, N, K).transpose(-1, -2) if lay == "T" else new(*lead, K, N)
    return op, new(*lead, ROWS, K), b, new(N) if lay == "T" and op == "matmul" else None


def params(tries):
    """会不会随形状变，看这些。形状本身带来的开关（A_LARGE 之类）不算，放不下、降了档再试的也只看成功的那次"""
    return [dict(kernel=t["kernel"], **{k: v for k, v in {**t["consts"], **t["opts"]}.items() if k.startswith("BLOCK") or k.startswith("GROUP") or k.startswith("num_")}) for t in tries if not t.get("failed")]


def quick(mod, J, case):
    """每张目标卡都跑的两次小启动。结果和参数都跟查过的卡一样，就不用再细查"""
    op, a, b, bias = data(case)
    outs, sig = [], []
    for m in (1, 13):
        out, tries = J.run(lambda: call(mod, op, a[..., :m, :], b, bias))
        outs.append(out); sig.append(params(tries))
    return outs, sig


def check(mod, base, J, case):
    op, a, b, bias = data(case)
    full, tries = J.run(lambda: call(mod, op, a, b, bias))
    ref = a.double() @ b.double() + (0 if bias is None else bias.double())
    notes = [J.close(f"{case} {ROWS} 行", full, J.run(lambda: call(base, op, a, b, bias), ref=True)[0], ref)]
    # 批不变：同一行的结果，不管和多少行一起算、排在第几行，都要逐位相同；启动参数也不许看形状
    pick = lambda x, i: x[..., i, :]
    perm = torch.randperm(ROWS, generator=torch.Generator().manual_seed(7)).cuda()
    for what, rows in [("只算第 1 行", slice(0, 1)), ("只算前 13 行", slice(0, 13)), ("只算前 63 行", slice(0, 63)), ("只算第 78 到 90 行", slice(77, 90)), ("打乱行的顺序", perm)]:
        out, t = J.run(lambda: call(mod, op, pick(a, rows), b, bias))
        if params(t) != params(tries): raise Wrong(f"{case} {what}：启动参数跟着批大小变了，从 {params(tries)} 变成 {params(t)}。参数只能由显卡、精度、布局决定")
        J.same(f"{case} {what}，和 {ROWS} 行一起算时比", out, pick(full, rows))
    if op == "bmm":
        out, t = J.run(lambda: call(mod, op, a[1:], b[1:]))
        if params(t) != params(tries): raise Wrong(f"{case} 少算一批：启动参数变了，从 {params(tries)} 变成 {params(t)}")
        J.same(f"{case} 少算一批，和 3 批一起算时比", out, full[1:])
    J.same(f"{case} 原样再跑一遍", J.run(lambda: call(mod, op, a, b, bias))[0], full)
    return notes


# ---------------------------------------------------------------- 裁判自查用：在修之前的代码上换几行。对的要全放过，故意写错的要全拦下
RIGHT = [
    ("所有卡、所有精度都用 2 档", ('"num_stages": 3', '"num_stages": 2')),
    ("所有卡、所有精度都用 1 档", ('"num_stages": 3', '"num_stages": 1')),
    ("fp16 的块改窄一半", ('"BLOCK_SIZE_N": 256', '"BLOCK_SIZE_N": 128')),
    ("fp16 的块改窄一半，都用 2 档", ('"BLOCK_SIZE_N": 256', '"BLOCK_SIZE_N": 128'), ('"num_stages": 3', '"num_stages": 2')),
    ("块改矮一半，warp 减半", ('"BLOCK_SIZE_M": 128', '"BLOCK_SIZE_M": 64'), ('"num_warps": 8', '"num_warps": 4')),
]
WRONG = [
    ("丢掉 K 的尾巴：块数向下取整", ("k_tiles = tl.cdiv(K, BLOCK_SIZE_K)", "k_tiles = K // BLOCK_SIZE_K")),
    ("行数少就换小块：靠形状选参数", ("        **configs[a.dtype],\n", '        **dict(configs[a.dtype], **({"BLOCK_SIZE_K": 32} if M < 64 else {})),\n')),
    ("行数少就少一档流水线：结果不变，但还是靠形状选参数", ("        **configs[a.dtype],\n", '        **dict(configs[a.dtype], num_stages=2 if M < 64 else 3),\n')),
    ("行数少就倒着累加：启动参数看不出来", ("for ki in range(k_tiles):", "for kj in range(k_tiles):\n            ki = tl.where(M < 64, k_tiles - 1 - kj, kj)")),
    ("每一步都舍入到半精度", ("accumulator = tl.dot(a, b, accumulator)", "accumulator = tl.dot(a, b, accumulator).to(tl.float16).to(tl.float32)")),
    ("漏了偏置", ("HAS_BIAS=bias is not None", "HAS_BIAS=False")),
    ("最后一列没写", ("(offs_cn[None, :] < N)", "(offs_cn[None, :] < N - 1)")),
    ("直接换成 PyTorch 的矩阵乘", ("    return _matmul_persistent_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)", "    return a @ b if bias is None else a @ b + bias")),
    ("分配了输出就返回", ("    # 1D launch kernel where each block gets its own program.\n", "    if M < 1024: return c\n")),
]
