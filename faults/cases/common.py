"""考题共用的小函数：只造张量、调 SGLang 自己的入口。分块大小、num_stages 这些启动参数一个都不填，全由 SGLang 算。"""
import abc, importlib, importlib.util, inspect, sys, types

import torch

BF16, FP16, FP32 = torch.bfloat16, torch.float16, torch.float32


def find(*places):
    """同一个函数在不同提交里位置不一样，取第一个有的。写法：模块:名字"""
    lost = []
    for p in places:
        module, name = p.split(":")
        try: there = importlib.util.find_spec(module)
        except ModuleNotFoundError as e: there = lost.append(str(e))  # 上一级就没有，或者上一级导入时缺别的包
        if there: return getattr(importlib.import_module(module), name)
    raise ImportError(f"这个提交里找不到 {places}：{lost}")


def call(fn, **kw):
    """不同提交的参数不一样：只传它有的。它要、这里没给的，会照常报错"""
    has = inspect.signature(fn).parameters
    return fn(**{k: v for k, v in kw.items() if k in has})


class Blank(abc.ABCMeta):
    """空壳里的类：取它的什么方法都给一个空函数。register(名字) 当装饰器用的，原样还回去"""
    def register(cls, *a, **k): return lambda c: c

    def __getattr__(cls, n):
        if n.startswith("__"): raise AttributeError(n)
        return lambda *a, **k: None


class Shell:
    """老提交一导入就要 vllm 里的几个配置类，考的算子用不上。没装就放个空壳，让导入过得去。用法：Shell("vllm")"""
    def __init__(self, name):
        self.name = name
        if name in sys.modules and sys.modules[name] is None: del sys.modules[name]  # 工具把 deep_gemm 当成没装；老提交导入时不带判断，也只能放空壳
        sys.meta_path.append(self)  # 排在最后：真装了就用真的

    def find_spec(self, name, path=None, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] == self.name else None

    def create_module(self, spec): return types.ModuleType(spec.name)

    def exec_module(self, m):
        def give(n):
            if n.startswith("__"): raise AttributeError(n)
            return Blank(n, (), {"__init__": lambda self, *a, **k: None})
        m.__getattr__, m.__version__ = give, "0"


def new(*shape, dtype=BF16): return torch.zeros(shape, dtype=dtype, device="cuda")
def ints(*v, dtype=torch.int32): return torch.tensor(v, dtype=dtype, device="cuda")


def extend(Lq, Lv=None, dtype=BF16, heads=(12, 4), prefix=512, extend=256, masks=(False, True), entry="extend_attention_fwd", cache=None):
    """预填注意力。两条序列，每条 prefix 个旧 token、extend 个新 token。和分块有关的只有 Lq、Lv 和精度。masks：不带、带自定义掩码各启动一次，上游的单元测试就是这样。
    cache：KV 缓存的精度，不写就和 dtype 一样。最后几个 b_ 开头的和 mask_offsets 是老签名才要的"""
    fwd = find("sglang.kernels.ops.attention.extend_attention:" + entry, "sglang.srt.layers.attention.triton_ops.extend_attention:" + entry,
               "sglang.srt.layers.extend_attention:" + entry)
    Lv, m, one = Lv or Lq, 2 * extend, prefix + extend
    for mask in masks:
        call(fwd, q_extend=new(m, heads[0], Lq, dtype=dtype), k_extend=new(m, heads[1], Lq, dtype=dtype), v_extend=new(m, heads[1], Lv, dtype=dtype),
             o_extend=new(m, heads[0], Lv, dtype=dtype), k_buffer=new(2 * one, heads[1], Lq, dtype=cache or dtype), v_buffer=new(2 * one, heads[1], Lv, dtype=cache or dtype),
             qo_indptr=ints(0, extend, m), kv_indptr=ints(0, prefix, 2 * prefix),
             kv_indices=torch.cat([torch.arange(i * one, i * one + prefix, dtype=torch.int32, device="cuda") for i in range(2)]),
             custom_mask=new(2 * extend * one, dtype=torch.bool) if mask else None, mask_indptr=ints(0, extend * one, 2 * extend * one, dtype=torch.int64) if mask else None,
             mask_offsets=ints(0, extend * one, dtype=torch.int64) if mask else None,
             is_causal=True, max_len_extend=extend, k_scale=1.0, v_scale=1.0,
             req_to_tokens=new(2, one, dtype=torch.int32), b_req_idx=ints(0, 1), b_start_loc=ints(0, one), b_seq_len=ints(one, one), b_seq_len_prefix=ints(prefix, prefix),
             b_start_loc_extend=ints(0, extend), b_seq_len_extend=ints(extend, extend), max_len_in_batch=one)


def moe(E, N, K, topk, rows, fp8=None, dtype=BF16):
    """MoE 层，从 fused_moe 进。E 个专家，中间维 N，隐藏维 K，rows 个 token。w1 把 gate 和 up 叠在一起，所以是 2N。
    fp8：None 不量化；channel 每个输出通道一个缩放、激活现场按 token 算；tensor 每个专家一个缩放、激活的缩放事先给好；block 128×128 一块"""
    fused_moe = find("sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe:fused_moe", "sglang.srt.layers.moe.fused_moe_triton.fused_moe:fused_moe")
    there, args = sys.modules[fused_moe.__module__], importlib.import_module("sglang.srt.server_args")
    if hasattr(there, "sgl_moe_align_block_size"): there.sgl_moe_align_block_size = lambda *a, **k: None  # C++ 算子，只往现成的张量里填数；老提交的参数和现装的 sgl_kernel 对不上
    if hasattr(args, "set_global_server_args_for_scheduler"): args.set_global_server_args_for_scheduler(args.ServerArgs(model_path="dummy"))  # 和上游自己的测试一样
    FP8 = getattr(sys.modules.get("sglang.srt.layers.quantization.fp8_kernel"), "fp8_type_", torch.float8_e4m3fn)  # AMD 卡加载权重时会换类型，取 SGLang 自己写的
    size = {None: None, "channel": lambda n, k: (E, n), "tensor": lambda n, k: (E,), "block": lambda n, k: (E, -(-n // 128), -(-k // 128))}[fp8]
    w = [new(E, n, k, dtype=FP8 if fp8 else dtype) for n, k in ((2 * N, K), (K, N))]
    scale = [new(*size(n, k), dtype=FP32) if fp8 else None for n, k in ((2 * N, K), (K, N))]
    weights, ids, logits = new(rows, topk, dtype=FP32), new(rows, topk, dtype=torch.int32), new(rows, E, dtype=FP32)
    if "topk_output" in inspect.signature(fused_moe).parameters: route = dict(topk_output=find("sglang.srt.layers.moe.topk:StandardTopKOutput")(topk_weights=weights, topk_ids=ids, router_logits=logits))
    else: route = dict(gating_output=logits, topk=topk, renormalize=True, custom_routing_function=lambda *a, **k: (weights, ids))
    call(fused_moe, hidden_states=new(rows, K, dtype=dtype), w1=w[0], w2=w[1], **route, use_fp8_w8a8=bool(fp8), per_channel_quant=fp8 == "channel", w1_scale=scale[0], w2_scale=scale[1],
         a1_scale=new(1, dtype=FP32) if fp8 == "tensor" else None, a2_scale=new(1, dtype=FP32) if fp8 == "tensor" else None, block_shape=[128, 128] if fp8 == "block" else None)
