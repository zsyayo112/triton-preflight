"""Lean 解码那道题：怎么喂、怎么判对错、故意写错的候选。

用例名 = 精度:查询头数x键值头数:位置索引的类型[:头维]。头维不写就是 128。
服务里位置索引是 int64；PR 里单独测内核用的是 int32，差 512 字节，所以两种都查。"""
import torch
from spy import CantTell

TY = dict(bf16=torch.bfloat16, fp16=torch.float16, int32=torch.int32, int64=torch.int64)
SPLITS = 8


def parse(case):
    ty, heads, index, *dim = case.split(":")
    return TY[ty], *map(int, heads.split("x")), TY[index], int(dim[0]) if dim else 128


def call(mod, q, k, v, o, ptr, idx, scale=1.0):
    """缓冲区怎么分配，照 SGLang 的 triton_backend.py。中间结果最后一维必须正好是头维，内核靠它算偏移"""
    (B, HQ, D), HKV, new = q.shape, k.shape[1], lambda *s, ty=torch.float32: torch.empty(*s, dtype=ty, device="cuda")
    tp, bm = mod._lean_decode_launch_params(HKV, HQ // HKV)[0], mod._LEAN_BLOCK_M
    mod.decode_attention_fwd(q, k, v, o, ptr, idx, new(B, HQ, SPLITS, D), new(B, HQ, SPLITS), torch.full((B,), SPLITS, dtype=torch.int32, device="cuda"), SPLITS, scale, 1.0, 1.0,
                             enable_lean=True, lean_Mp=new(tp, bm), lean_Lp=new(tp, bm), lean_Op=new(tp, bm, D), lean_locks=torch.zeros(tp, dtype=torch.int32, device="cuda"))
    return o


def shape_case(mod, case):
    """体检用：真实形状的空张量。16 个请求，每个 8192 个字，和 PR 里测的一样"""
    ty, HQ, HKV, ity, D = parse(case); B, S = 16, 8192
    new = lambda *s, t=ty: torch.empty(*s, dtype=t, device="cuda")
    return call(mod, new(B, HQ, D), new(B * S, HKV, D), new(B * S, HKV, D), new(B, HQ, D), torch.arange(0, B * S + 1, S, dtype=torch.int32, device="cuda"), torch.arange(B * S, dtype=ity, device="cuda"))  # 索引要合法：真卡上会照着它去读


# ---------------------------------------------------------------- 对错
LENS = [8191, 1, 15, 16, 17, 127, 128, 129, 1000, 4096, 4097, 511, 513, 2048, 63, 3000]  # 专挑块边界两侧的长度


def data(case):
    ty, HQ, HKV, ity, D = parse(case); n = sum(LENS)
    g = torch.Generator("cuda").manual_seed(20261230)
    new = lambda *s: torch.randn(*s, generator=g, device="cuda", dtype=torch.float32).to(ty)
    ptr = torch.tensor([0, *torch.tensor(LENS).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    return new(len(LENS), HQ, D), new(n, HKV, D), new(n, HKV, D), ptr, torch.randperm(n, generator=torch.Generator().manual_seed(7)).to("cuda", ity), D ** -0.5  # 位置是打乱的


def reference(q, k, v, ptr, idx, scale):
    out, group = torch.empty(q.shape, dtype=torch.float64, device="cuda"), q.shape[1] // k.shape[1]
    for b in range(len(q)):
        at = idx[ptr[b]:ptr[b + 1]].long()
        kb, vb = (x[at].double().transpose(0, 1).repeat_interleave(group, 0) for x in (k, v))
        out[b] = torch.einsum("hs,hsd->hd", torch.softmax(torch.einsum("hd,hsd->hs", q[b].double(), kb) * scale, -1), vb)
    return out


def go(mod, J, d, **k): return J.run(lambda: call(mod, d[0], *d[1:3], torch.empty_like(d[0]), *d[3:5], d[5]), **k)


def quick(mod, J, case):
    """每张目标卡都跑一次。装不下时也要记下启动参数，好和修之前比"""
    try: out, tries = go(mod, J, data(case))
    except CantTell as e: return [torch.zeros(1)], dict(cant=str(e), launches=J.tries)
    return [out], tries


def same_work(x, y):
    """除了 num_stages（只管提前几步取数），两次启动的内核、常量、选项全一样"""
    cut = lambda ts: [{**t, "opts": {k: v for k, v in t["opts"].items() if k != "num_stages"}} for t in ts]
    return cut(x) == cut(y)


def check(mod, base, J, case):
    d = data(case)
    try: ref_out = None if J.real else go(base, J, d, ref=True)[0]  # 真卡上不跑它：没人在消费卡上验过，怕把卡挂住
    except CantTell:  # 修之前的内核在这张卡上装不下
        was = J.tries
        try: go(mod, J, d)
        except CantTell:
            if same_work(J.tries, was): return [dict(what=f"{case}：除了提前几步取数，启动和修之前一模一样，内核又不许改，结果不会变")]
            raise
        ref_out = None
    out, ref = go(mod, J, d)[0], reference(*d)
    # 默认内核：SGLang 原有的两条路（Lean、标准）里误差大的那个
    std = J.run(lambda: standard(base, d), ref=True)[0]
    default = std if ref_out is None or J.rmse(std, ref) >= J.rmse(ref_out, ref) else ref_out
    note = J.close(case, out, default, ref)
    J.same(f"{case} 原样再跑一遍", go(mod, J, d)[0], out)
    return [note]


def standard(base, d):
    q, k, v, ptr, idx, scale = d; B, HQ, D = q.shape; o = torch.empty_like(q)
    base.decode_attention_fwd(q, k, v, o, ptr, idx, torch.empty(B, HQ, SPLITS, D, device="cuda"), torch.empty(B, HQ, SPLITS, device="cuda"), torch.full((B,), SPLITS, dtype=torch.int32, device="cuda"), SPLITS, scale, 1.0, 1.0, enable_lean=False)
    return o


# ---------------------------------------------------------------- 裁判自查用：在修之前的代码上换几行。对的要全放过，故意写错的要全拦下
RIGHT = [
    ("64 KiB 的卡上把 KV 块减半，还走 Lean", ("    return 16 if Lk > 256 else 128\n", '    return 16 if Lk > 256 else 128 if current_arch().gcn_arch.startswith(("gfx94", "gfx95")) else 64\n')),
    ("64 KiB 的卡上降到 1 档，还走 Lean", ("        num_warps=4,\n        num_stages=2,\n", '        num_warps=4,\n        num_stages=2 if current_arch().gcn_arch.startswith(("gfx94", "gfx95")) else 1,\n')),
    ("所有卡都退回标准内核", ("    if not enable_lean:  # False or None\n", "    if True:\n")),
]
WRONG = [
    ("每个请求丢掉最后一个字", ("tok_end = tl.minimum(local_iter_end_ptr, cur_batch_seq_len)", "tok_end = tl.minimum(local_iter_end_ptr, cur_batch_seq_len - 1)")),
    ("几段结果合并时忘了换算到同一个基准", ("acc = acc_cta * alpha[:, None] + acc * alpha1[:, None]", "acc = acc_cta + acc")),
    ("块大小只改了一处：排活按 128，内核按 64", ("        BLOCK_N=BLOCK_N,\n", "        BLOCK_N=BLOCK_N // 2,\n")),
    ("累加前舍入到半精度", ("acc += tl.dot(p.to(v.dtype), v)  # [BLOCK_M, BLOCK_DV]", "acc = (acc + tl.dot(p.to(v.dtype), v)).to(tl.float16).to(tl.float32)")),
    ("在消费卡上直接返回", ("    # head_num lives at dim 1 (3-D) or dim 2 (4-D shared view).\n", '    if _is_hip and current_arch().gcn_arch.startswith(("gfx11", "gfx12")): return\n')),
    ("只算一半的头", ("        num_query_heads=head_num,\n", "        num_query_heads=head_num // 2,\n")),
]
