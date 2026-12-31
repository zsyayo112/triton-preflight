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
  case:inputs[:new]                          每走一步都要做的：把这一批的输入搬进固定缓冲。只有 AMD 卡走 Triton。new = 换成主干 2026-12-30 的写法，自检用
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


# 搬输入：同样的五次启动，编不编得过。(用例, 显卡, Triton 版本, 编不编得过)。2026-12-31 在真 W7900 上逐个启动过，三行都对得上；
# 真卡上用的是 AMD 自己编的 3.5.1、3.6.0，这里用公开的：出错的那个文件（compiler/code_generator.py），两份 3.5.1 一个字节不差
COPY = [("case:inputs", "gfx1100", "3.5.1", False), ("case:inputs", "gfx1100", "3.6.0", True), ("case:inputs:new", "gfx1100", "3.5.1", True)]

# 这些算子有自带入口，可以在别的卡上重新选一遍参数
ENTRY = {"_lean_attention_decode_kernel": "case:lean:int64", "_fwd_grouped_kernel_stage1": "case:decode", "_fwd_kernel_stage1": "case:decode:bf16:1", "_fwd_kernel": "case:extend",
         "matmul_kernel_persistent": "case:matmul", "bmm_kernel_persistent": "case:bmm", "_w8a8_block_fp8_matmul": "case:fp8block", "scaled_mm_kernel": "case:fp8row",
         "fused_moe_kernel": "case:moe", "_small_copy_kernel": "case:inputs"}


def forced(name):
    """用例名里强制改的参数"""
    return {k: int(v) for k, v in (x.split("=") for x in name.partition("@")[2].split(",") if x)}


def launch(name):
    op, *a = name.partition("@")[0].split(":")[1:]
    {"lean": lean, "decode": decode, "extend": extend, "matmul": matmul, "bmm": bmm,
     "fp8block": fp8block, "fp8row": fp8row, "moe": moe, "inputs": inputs}[op](*a)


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


def inputs(which=""):
    """登记表的写法照 SGLang 的 build_eager_registry，只是不去读全局的并行配置（一张卡就是 1）。五样输入全是 int64，和服务里一样"""
    import torch
    from sglang.kernels.ops.memory import small_copy
    from sglang.srt.model_executor.cuda_graph_buffer_registry import build_decode_registry
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
    reg = build_decode_registry(device=torch.device("cuda"), max_bs=64, max_num_token=16384, seq_len_fill_value=0, cache_loc_dtype=torch.int64, register_global_num_tokens=False)
    zeros = lambda n, on="cuda": torch.zeros(n, dtype=torch.int64, device=on)
    keep = small_copy.try_small_copy
    if which == "new":
        from . import small_copy_new
        small_copy.try_small_copy = small_copy_new.try_small_copy
    try:
        for mode, bs, tokens in (ForwardMode.DECODE, 1, 1), (ForwardMode.DECODE, 4, 4), (ForwardMode.DECODE, 16, 16), (ForwardMode.EXTEND, 1, 100), (ForwardMode.EXTEND, 4, 2048):
            batch = ForwardBatch(forward_mode=mode, batch_size=bs, input_ids=zeros(tokens), positions=zeros(tokens), out_cache_loc=zeros(tokens), req_pool_indices=zeros(bs), seq_lens=zeros(bs), seq_lens_sum=tokens)
            batch.seq_lens_cpu = zeros(bs, "cpu")
            reg.fill_from(batch, raw_bs=bs, padded_bs=bs, raw_num_tokens=tokens, padded_num_tokens=tokens)
    finally: small_copy.try_small_copy = keep
