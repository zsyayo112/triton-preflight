"""提速题：带历史 KV 缓存的注意力预填充。这里只管体检怎么喂；对错和测速在 speed.py。

用例名 = 查询头数x键值头数x头维:历史长度:新 token 数[:几个请求]。不写几个请求就是 1 个。"""
import torch


def parse(case):
    heads, p, t, *b = case.split(":")
    return tuple(map(int, heads.split("x"))), int(p), int(t), int(b[0]) if b else 1


def shape_case(mod, case):
    (H, KH, D), p, t, b = parse(case)
    new, at = lambda *s: torch.empty(*s, dtype=torch.bfloat16, device="cuda"), lambda x, ty: torch.arange(b + 1, device="cuda", dtype=ty) * x
    mod.extend_attention_fwd(new(t * b, H, D), new(t * b, KH, D), new(t * b, KH, D), new(t * b, H, D), new(p * b, KH, D), new(p * b, KH, D), at(t, torch.int64), at(p, torch.int32),
                             torch.arange(p * b, device="cuda"), None, True, None, t, 1.0, 1.0, D ** -0.5, extend_seq_lens_cpu=[t] * b)
