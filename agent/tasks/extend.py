"""提速题：带历史 KV 缓存的注意力预填充。这里只管体检怎么喂；对错和测速在 speed.py。

用例名 = 查询头数x键值头数x头维:历史长度:新 token 数[:几个请求]。不写几个请求就是 1 个。
几个请求长短不一时，各自的长度用下划线连起来：32x8x128:4097_129:200_3。"""
from itertools import accumulate


def parse(case):
    heads, p, t, *b = case.split(":")
    p, t = ([int(x) for x in s.split("_")] if "_" in s else int(s) for s in (p, t))
    return tuple(map(int, heads.split("x"))), p, t, len(t) if isinstance(t, list) else int(b[0]) if b else 1


def shape_case(mod, case):
    """张量的大小、整数类型，和 judge.py 造的一样：缓存里多放 64 行别人的数"""
    import torch
    (H, KH, D), p, t, b = parse(case)
    p, t = (x if isinstance(x, list) else [x] * b for x in (p, t)); P, n = sum(p), sum(t)
    new, at = lambda *s: torch.empty(*s, dtype=torch.bfloat16, device="cuda"), lambda x, ty: torch.tensor([0, *accumulate(x)], device="cuda", dtype=ty)
    mod.extend_attention_fwd(new(n, H, D), new(n, KH, D), new(n, KH, D), new(n, H, D), new(P + 64, KH, D), new(P + 64, KH, D), at(t, torch.int64), at(p, torch.int32),
                             torch.arange(P, device="cuda"), None, True, None, max(t), 1.0, 1.0, D ** -0.5, extend_seq_lens_cpu=t)
