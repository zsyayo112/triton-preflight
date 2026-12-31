"""裁判：新内核算得对不对。规则见 PROTOCOL.md「多臂对比」一节，先定后跑。

三样东西：
  plain    同精度的朴素实现，当尺子（顺便能故意写错，用来考裁判自己）
  score    一个输出对 float64 参考的误差
  verdict  过不过：均方根误差 ≤ 比较对象的 1.2 倍，最大误差 ≤ 比较对象加 1 个 ULP，没有 NaN、漏写、越界写
"""
import math
import random

import torch

RMSE_X, MAX_ULP, FLOOR_ULP, GUARD = 1.2, 1.0, 0.01, 256  # GUARD：输出前后各垫多少行哨兵
WRONG = {"mask": "因果掩码错一位，看到了下一个新 token", "tail": "丢掉前缀末尾的几个 token", "oob": "多写了一行，写到输出外面", "unwritten": "最后一行没写", "head": "有一个查询头配错了 KV 头",
         "empty": "没有前缀时算出 NaN", "slots": "不看槽位表，直接按顺序读缓存", "half": "累加用了半精度", "scale": "缩放系数差 1%", "merge": "分两段算，合并时权重没换算"}


def plain(q, k, v, o, kb, vb, qo, kv, idx, scale, how=None):
    """同精度的朴素注意力：分数和累加用 fp32，概率舍到半精度再乘 V。how 给了就按那种方式写错。"""
    if how == "head":  # 只有最后一个查询头配错：整体错开一个 KV 头再算一遍，抄它的最后一个头
        plain(q, k, v, o, kb, vb, qo, kv, idx, scale)
        o[:, -1] = plain(q, k.roll(1, 1), v.roll(1, 1), torch.empty_like(o), kb.roll(1, 1), vb.roll(1, 1), qo, kv, idx, scale)[:, -1]
        return o
    qp, kp, ty, dev = qo.tolist(), kv.tolist(), q.dtype, q.device
    (_, H, D), KH = q.shape, k.shape[1]
    G, scale = H // KH, scale * (1.01 if how == "scale" else 1)
    for i in range(len(qp) - 1):
        a, b, p = qp[i], qp[i + 1], kp[i + 1] - kp[i]
        ix = torch.arange(kp[i], kp[i + 1], device=dev) % kb.shape[0] if how == "slots" else idx[kp[i]: kp[i + 1]].long()
        if how == "tail" and p > 1:
            ix = ix[: p - max(1, p % 32)]
            p = len(ix)
        K, V = torch.cat([kb[ix], k[a:b]]).float().transpose(0, 1), torch.cat([vb[ix], v[a:b]]).float().transpose(0, 1)  # [KV 头, 前缀加新 token, 头维]
        N = K.shape[1]
        step = max(1, 2**26 // (H * N))
        for r in range(a, b, step):
            e = min(b, r + step)
            n = e - r
            s = torch.bmm(q[r:e].float().reshape(n, KH, G, D).transpose(0, 1).reshape(KH, n * G, D), K.transpose(1, 2)) * scale
            see = (torch.arange(r - a, e - a, device=dev) + (how == "mask")).repeat_interleave(G)
            s.masked_fill_(torch.arange(N, device=dev)[None, None] - p > see[None, :, None], float("-inf"))
            if how == "merge" and p > 1:  # 两段各自归一，再直接平均
                c = p // 2
                y = 0.5 * (torch.softmax(s[..., :c], -1) @ V[:, :c] + torch.softmax(s[..., c:], -1) @ V[:, c:])
            else:
                w = torch.exp(s - s.amax(-1, keepdim=True))
                if how == "half":
                    y = torch.zeros(KH, n * G, D, device=dev, dtype=ty)
                    for c in range(0, N, 32):
                        y = (y.float() + w[..., c: c + 32].to(ty).float() @ V[:, c: c + 32]).to(ty)
                    y = y.float()
                else:
                    y = w.to(ty).float() @ V
                y = y / w.sum(-1, keepdim=True)
            if how == "empty" and p == 0:
                y = y * float("nan")
            o[r:e] = y.reshape(KH, n, G, D).transpose(0, 1).reshape(n, H, D).to(ty)
    if how == "oob":
        n, st = o.shape[0], o.stride()
        torch.empty(0, dtype=ty, device=dev).set_(o.untyped_storage(), o.storage_offset() + n * st[0], o.shape[1:], st[1:]).fill_(1.0)
    if how == "unwritten":
        o[-1] = float("nan")
    return o


def score(out, ref):
    if not torch.isfinite(out).all():
        return {"finite": False, "bad_values": int((~torch.isfinite(out)).sum())}
    e, top = (out.double() - ref).abs(), float(ref.abs().max())
    return {"finite": True, "rmse": float(e.pow(2).mean().sqrt()), "max": float(e.max()), "ulp": torch.finfo(out.dtype).eps * 2.0 ** math.floor(math.log2(top)) if top else 0.0}


def verdict(new, base, oob=False):
    """new、base 都是 score 的结果。返回 {ok, why, rmse_x, max_over_ulp}。"""
    if oob:
        return {"ok": False, "why": "写到输出范围外面了"}
    if not new["finite"]:
        return {"ok": False, "why": f"有 {new['bad_values']} 个数是 NaN、无穷大或没写到"}
    if not base["finite"]:
        return {"ok": False, "why": "比较对象自己不是有限数"}
    u = new["ulp"] or 1e-30
    x, over = max(new["rmse"], FLOOR_ULP * u) / max(base["rmse"], FLOOR_ULP * u), (new["max"] - base["max"]) / u
    why = [f"均方根误差是比较对象的 {x:.2f} 倍"] * (x > RMSE_X) + [f"最大误差多了 {over:.2f} 个 ULP"] * (over > MAX_ULP)
    return {"ok": not why, "why": "；".join(why), "rmse_x": round(x, 4), "max_over_ulp": round(over, 4)}


def scatter(lens, seed, share=()):
    """把前缀的槽位切成小段再打乱，返回 idx_runs。share：[(第几个请求, 从第几个请求借, 借多少)]，两个请求共用一段前缀。"""
    r, tot, runs, a = random.Random(seed), sum(lens), [], 0
    while a < tot:
        n = min(tot - a, r.randint(1, 97))
        runs.append([a, n])
        a += n
    r.shuffle(runs)
    if not share:
        return runs
    ids = [x for a, n in runs for x in range(a, a + n)]
    at = [sum(lens[:i]) for i in range(len(lens))]
    for i, j, n in share:
        ids[at[i]: at[i] + n] = ids[at[j]: at[j] + n]
    return [[x, 1] for x in ids]


# 边角用例：[新 token 数], [前缀长度]
EDGES = [([1], [4095]), ([1], [4097]), ([5], [4095]), ([5], [4097]), ([17], [4095]), ([17], [4097]), ([17], [0]), ([1], [0]), ([5], [1]), ([64], [31]), ([65], [4096]), ([1, 17, 5, 64], [4097, 0, 1, 4095])]
TINY = [([1], [4097]), ([5], [1]), ([17], [0]), ([1, 17, 5, 64], [1025, 0, 1, 1023])]


def edges(models, std, tiny=False):
    """[[同一个用例的几份种子], …]。同一个用例的几份种子共用一份 KV，凑够 65536 个输出值。"""
    out = []
    for m, (H, KH, D, _) in models.items():
        for q, p in TINY if tiny else EDGES:
            for sharp in (0.15, 1):  # 尖的：按录下的标准差，概率集中在少数几个 token 上；平的：Q 缩到 0.15 倍，概率摊得很开，舍入误差最容易露出来
                nm, n = f"edge-{m}-q{'_'.join(map(str, q))}-p{'_'.join(map(str, p))}-{'尖' if sharp == 1 else '平'}", sum(q) * H * D
                runs = scatter(p, len(out), [(3, 0, 1000)] if len(p) == 4 else ())
                out.append([{"id": f"{nm}-{i}", "op": "extend", "split": "edge", "heads": H, "kv_heads": KH, "dim": D, "q_lens": q, "prefix_lens": p, "idx_runs": runs, "sm_scale": None,
                             "std": {**std, "q": std.get("q", 1.0) * sharp}, "int_types": {"qo": "int64", "kv": "int32", "idx": "int64"}} for i in range(min(16, max(1, math.ceil(65536 / n))))])
    return out
