"""天花板：hk-dsl 的分页预填充内核。它不是 Triton 写的，缓存布局也不是 SGLang 的，只用来看同一张卡上最快能到多少。

装法（ROCm 7.2.4 的镜像里装得上，14 MB 的轮子，不动自带环境；内核第一次用时由镜像里的 hipcc 现编）：
  pip install --target 某目录 --no-deps hk-dsl==0.9.26
  PYTHONPATH=某目录 python bench/time_arms.py ... hk_dsl

出处：https://github.com/vivienfanghuagood/hk-dsl，v0.9.26，MIT。这里没抄它的代码，只调它的函数。
用哪个内核、切几段，照它自己给 vLLM 接线时的表（hk/integration/vllm_prefill.py 的 KVS_PACKED、KVSPLITS，都是它在 W7900D 上扫出来的）。

读数时要记着，它占了两个便宜：
  1. 它要缓存按 16 个 token 一页连着放，同一页的 K、V 挨着，新 token 也已经写进缓存。SGLang 的缓存不是这样放的，所以现在接不上。
  2. 换布局的时间没算：每份缓存头一次见到时转一次，之后一直用。
"""
import weakref

import torch

LABEL = "hk-dsl（天花板，缓存布局不同）"
SOURCE = "hk-dsl 0.9.26，MIT"
CONFIGS = [{}]
REFERENCE = True  # 均方根误差是默认核的 1.2 到 1.4 倍，过不了我们 1.2 倍的线。照样计时，但只当对照，不当候选
PAGE = 16
_seen = {}  # 转好布局的缓存


def supports(shape):
    try:
        import hk  # noqa: F401
    except ImportError:
        return "没装 hk-dsl，装法见文件头"
    if min(shape["q_lens"]) < 2:
        return "有请求只带 1 个新 token，它另有解码内核，这里没接"
    return None if (shape["heads"], shape["kv_heads"], shape["dim"]) in ((32, 8, 128), (24, 4, 256)) else "只查过 32/8/128 和 24/4/256 两种头数"


def paged(k_buffer, v_buffer, k_extend, v_extend, qo_indptr, kv_indptr, kv_indices):
    """前缀和新 token 的 K、V 按它的布局排好：[页, K 或 V, 16 个 token, KV 头 × 头维]，再给一张页表和每个请求的总长。"""
    src = (k_buffer, v_buffer, k_extend, v_extend)
    key = tuple(map(id, src))
    if key in _seen and all(r() is t for r, t in zip(_seen[key][0], src)): return _seen[key][1]
    qs, ps, ids, n = qo_indptr.tolist(), kv_indptr.tolist(), kv_indices.long(), 0
    kvs, rows, used = [], [], []
    for i in range(len(qs) - 1):
        a, b, p = qs[i], qs[i + 1], ids[ps[i]: ps[i + 1]]
        m = -(-(len(p) + b - a) // PAGE)
        kv = k_buffer.new_zeros(m, 2, PAGE, k_buffer[0].numel())
        for j, (old, new) in enumerate(((k_buffer, k_extend), (v_buffer, v_extend))):
            x = torch.cat([old[p], new[a:b]]).flatten(1)
            kv[:, j] = torch.cat([x, x.new_zeros(m * PAGE - len(x), x.shape[1])]).view(m, PAGE, -1)
        kvs.append(kv)
        rows.append(list(range(n, n + m)))
        used.append(len(p) + b - a)
        n += m
    i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=k_buffer.device)
    out = torch.cat(kvs), i32([r + [0] * (max(map(len, rows)) - len(r)) for r in rows]), i32(used), qo_indptr.to(torch.int32), max(used)
    for k in [k for k, (rs, _) in _seen.items() if any(r() is None for r in rs)]: del _seen[k]
    _seen[key] = [weakref.ref(t) for t in src], out
    return out


def fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr, max_len_extend,
        k_scale, v_scale, sm_scale=None, **other):
    from hk.integration import switches
    from hk.integration import vllm_prefill as vp
    from hk.ops import paged_prefill as pp

    (N, H, D), KH, T = q_extend.shape, k_extend.shape[1], max_len_extend
    G, scale, size = H // KH, None if sm_scale in (None, D**-0.5) else float(sm_scale), 256 if D > 128 else 128
    kv, blocks, used, starts, longest = paged(k_buffer, v_buffer, k_extend, v_extend, qo_indptr, kv_indptr, kv_indices)
    q, o, dev, arch = q_extend.reshape(N, H * D), o_extend.view(N, H * D), q_extend.device, switches.arch()
    plan = next(((s, vp.kvs_pack_warps(D, G), True) for t, n, s in vp.KVS_PACKED.get((arch, size, G), ()) if T <= t and longest >= n), None)
    if plan is None:
        t, n, short, long = vp.KVSPLITS[(arch, size)]
        if T < t and longest >= n: plan = (*(short if T <= vp.SHORT_Q else long)[::-1], False)
    if plan:
        splits, warps, pack = plan
        walk, merge, tile = vp._kvs_ops(D, G, scale, PAGE, "planes", splits, warps, pack)
        tiles = pp.q_tiles(T, dev, tile)
        parts = pp.split_parts(splits, len(used) * tiles.shape[0] * tile, H, D, dev)
        walk(q, kv, kv, blocks, used, starts, tiles, o, *parts)
        merge(used, starts, tiles, *parts, o)
        return
    slots, v_src = len(used) * -(-longest // PAGE), kv
    if slots * PAGE * KH * D * 2 <= vp.VT_CAP_BYTES:
        turn, op, tile = vp._vt_ops(D, G, scale)
        v_src = vp._vt_scratch(dev, slots, KH, D)
        turn(kv, blocks, used, pp.vt_pack_span(longest, dev), v_src)
    else:
        op, tile = vp._flash_op(D, G, scale)
    op(q, kv, v_src, blocks, used, starts, pp.q_tiles(T, dev, tile), o, *([q_extend.unsqueeze(0), o_extend.unsqueeze(0)] if D <= 128 else []))
