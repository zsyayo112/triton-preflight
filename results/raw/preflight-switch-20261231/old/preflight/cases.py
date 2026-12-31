"""自带的几个入口：只准备真实形状的空张量，喂给 SGLang 自己的启动函数。块大小、warp 数这些参数一个都不在这里写。

名字的写法：
  case:lean[:int32|int64]                    Lean 解码。冒号后面是位置索引的类型，单独测用 int32，服务里真用的是 int64
  case:decode[:精度[:组]]                     解码。组 = 几个查询头共用一个键值头，默认 8；写 1 走不分组的那个算子
  case:extend[:精度[:头维]]
  case:matmul[:精度[:布局[:MxKxN]]]           批不变矩阵乘。布局 C = 权重连续存放，T = 权重是转置视图（nn.Linear 就是这种）
  case:bmm[:精度[:布局[:BxMxKxN]]]            同上，带批
  case:fp8block[:MxKxN]                      FP8 矩阵乘，每 128 个数一个缩放系数（DeepSeek 那种权重）
  case:fp8row[:MxKxN]                        FP8 矩阵乘，每行一个缩放系数
  case:moe[:精度[:专家数x隐层x中间层]]          MoE 专家
精度写 bf16 / fp16 / fp32。
后面加 @参数=值,参数=值 是强制改启动参数，例如 case:extend:bf16@BLOCK_N=128,num_stages=2。这样得到的不是真实启动参数，记录里会标 forced。"""
import os

SHORT = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}

PR, ISSUE = "https://github.com/sgl-project/sglang/pull/55295", "https://github.com/sgl-project/sglang/issues/48968"
RDNA_PR = "https://github.com/sgl-project/sglang/pull/48969"

# 公开过的真卡数字。(用例, 显卡, Triton 版本, 真卡报的字节数, 出处)
KNOWN = [
    ("case:lean", "gfx1100", "3.9.0", 66048, PR),
    ("case:lean", "gfx1201", "3.9.0", 66048, PR),
    ("case:matmul:fp16:C", "gfx1201", "3.7.0", 98816, ISSUE),
    ("case:matmul:fp16:T", "gfx1201", "3.7.0", 98304, ISSUE),
    ("case:matmul:bf16:C", "gfx1201", "3.7.0", 65792, ISSUE),
    ("case:matmul:bf16:T", "gfx1201", "3.7.0", 65536, ISSUE),
    ("case:matmul:fp32:C", "gfx1201", "3.7.0", 81920, ISSUE),
    ("case:matmul:fp32:T", "gfx1201", "3.7.0", 81920, ISSUE),
    ("case:matmul:fp16:C", "gfx1151", "3.6.0", 99328, ISSUE),
    ("case:matmul:fp16:C", "gfx1200", "3.8.0", 98304, ISSUE),
    # 下面三行是 2026-12-31 第一次自检之后补的，不算盲考。
    # 同一个 Lean 算子有两个真卡数，别混：单独调用时位置索引是 int32，要 66,048；整机启动时是 int64，要 66,560。
    ("case:lean:int64", "gfx1100", "3.9.0", 66560, PR),  # 12-21 评论里 bench_one_batch 的表，W7900 那行
    ("case:lean:int64", "gfx1201", "3.9.0", 66560, PR),  # 同一张表，R9700 和 RX 9070 XT 两行
    ("case:lean:int64", "gfx1151", "3.6.0", 66560, RDNA_PR),  # 正文写了 66,560；版本在正文的环境一栏：Triton 3.6.0
]


# 同一次启动只改一个编译提示，看矩阵单元用没用上。(用例, 显卡, Triton 版本, 用没用上)。真卡上量过：3.6.0 上改成 32，慢 7.5 到 25 倍
UNIT = [(f"case:extend:bf16@matrix_instr_nonkdim={n}", "gfx1100", v, (n, v) != (32, "3.6.0")) for v in ("3.6.0", "3.9.0") for n in (16, 32)]


def forced(name):
    """用例名里强制改的参数"""
    return {k: int(v) for k, v in (x.split("=") for x in name.partition("@")[2].split(",") if x)}


def launch(name):
    op, *a = name.partition("@")[0].split(":")[1:]
    {"lean": lean, "decode": decode, "extend": extend, "matmul": matmul, "bmm": bmm,
     "fp8block": fp8block, "fp8row": fp8row, "moe": moe}[op](*a)


def _new(*shape, ty="float32"):
    import torch
    return torch.empty(*shape, dtype=getattr(torch, ty), device="cuda")


def decode(ty="bf16", group="8", heads=32, dim=128, length=8192, index="int32", lean=False):
    import torch
    from sglang.kernels.ops.attention import decode_attention as DA
    ty, splits, kv_heads = SHORT[ty], 8, heads // int(group)
    q, k = _new(1, heads, dim, ty=ty), _new(length, kv_heads, dim, ty=ty)
    extra = {}
    if lean:  # 缓冲区的分配照 SGLang 的 triton_backend.py
        tp, bm = DA._lean_decode_launch_params(kv_heads, heads // kv_heads)[0], DA._LEAN_BLOCK_M
        extra = dict(lean_Mp=_new(tp, bm), lean_Lp=_new(tp, bm), lean_Op=_new(tp, bm, dim), lean_locks=torch.zeros(tp, dtype=torch.int32, device="cuda"))  # 锁必须从 0 开始，不然真卡上会一直等
    DA.decode_attention_fwd(q, k, torch.empty_like(k), torch.empty_like(q), torch.tensor([0, length], dtype=torch.int32, device="cuda"),
                            torch.arange(length, dtype=getattr(torch, index), device="cuda"), _new(1, heads, splits, dim + 1), _new(1, heads, splits),
                            torch.full((1,), splits, dtype=torch.int32, device="cuda"), splits, 1.0, 1.0, 1.0, enable_lean=lean, **extra)


def lean(index="int32"): decode(index=index, lean=True)


def extend(ty="bf16", dim="128", heads=32, kv_heads=8, prefix=8192, new=256):
    import torch
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    ty, dim = SHORT[ty], int(dim)
    q, k, kb = _new(new, heads, dim, ty=ty), _new(new, kv_heads, dim, ty=ty), _new(prefix + new, kv_heads, dim, ty=ty)
    at = lambda n: torch.tensor([0, n], dtype=torch.int32, device="cuda")
    extend_attention_fwd(q, k, torch.empty_like(k), torch.empty_like(q), kb, torch.empty_like(kb), at(new), at(prefix),
                         torch.arange(prefix, dtype=torch.int32, device="cuda"), None, True, None, new, 1.0, 1.0)


def _batch_invariant():
    # SGLang 在部分 N 卡上会改用 FlashInfer 的核；这里只查它自己的 Triton 核
    os.environ["SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS"] = "0"
    from sglang.srt.batch_invariant_ops import batch_invariant_ops as B
    return B


def matmul(ty="bf16", layout="C", shape="512x4096x4096"):
    M, K, N = map(int, shape.split("x")); ty = SHORT[ty]
    a, b = _new(M, K, ty=ty), _new(N, K, ty=ty).t() if layout == "T" else _new(K, N, ty=ty)
    _batch_invariant().matmul_persistent(a, b)


def bmm(ty="bf16", layout="C", shape="2x512x4096x4096"):
    B, M, K, N = map(int, shape.split("x")); ty = SHORT[ty]
    a, b = _new(B, M, K, ty=ty), _new(B, N, K, ty=ty).transpose(1, 2) if layout == "T" else _new(B, K, N, ty=ty)
    _batch_invariant().bmm_batch_invariant(a, b)


def fp8block(shape="512x4096x4096"):
    import torch
    from sglang.kernels.ops.gemm.fp8_kernel import w8a8_block_fp8_matmul_triton
    M, K, N = map(int, shape.split("x")); up = lambda n: -(-n // 128)
    w8a8_block_fp8_matmul_triton(_new(M, K, ty="float8_e4m3fn"), _new(N, K, ty="float8_e4m3fn"), _new(M, up(K)), _new(up(N), up(K)), [128, 128], torch.bfloat16)


def fp8row(shape="512x4096x4096"):
    import torch
    from sglang.kernels.ops.gemm.fp8_kernel import triton_scaled_mm
    M, K, N = map(int, shape.split("x"))
    triton_scaled_mm(_new(M, K, ty="float8_e4m3fn"), _new(N, K, ty="float8_e4m3fn").t(), _new(M, 1), _new(N, 1), torch.bfloat16)


def moe(ty="bf16", shape="64x2048x1024", tokens=1024, topk=4):
    import torch, triton.language as tl
    from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))  # 块大小按服务的设置选，上游的测试也是这样写
    from sglang.kernels.ops.moe.fused_moe_triton_kernels import invoke_fused_moe_kernel
    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import get_config_dtype_str, try_get_optimal_moe_config
    E, H, I = map(int, shape.split("x")); ty = SHORT[ty]; dt = getattr(torch, ty)
    w1, w2 = _new(E, 2 * I, H, ty=ty), _new(E, H, I, ty=ty)
    config = try_get_optimal_moe_config(w1.shape, w2.shape, topk, get_config_dtype_str(dt), tokens)
    # 哪个词归哪个专家，本来由编译好的扩展来排。这里直接摆一份合法的：一块一个专家，轮着来
    n, block = tokens * topk, config["BLOCK_SIZE_M"]
    order, owner = torch.arange(n, dtype=torch.int32, device="cuda"), torch.arange(-(-n // block), dtype=torch.int32, device="cuda") % E
    ids = (torch.arange(n, dtype=torch.int32, device="cuda") % E).view(tokens, topk)
    for a, w in ((_new(tokens, H, ty=ty), w1), (_new(n, I, ty=ty), w2)):
        invoke_fused_moe_kernel(a, w, None, _new(n, w.shape[1], ty=ty), None, None, None, _new(tokens, topk), ids, order, owner, torch.tensor([n], dtype=torch.int32, device="cuda"),
                                a.shape[0] == n, 1 if a.shape[0] == n else topk, dict(config), getattr(tl, ty), False, False, False, False, False)
