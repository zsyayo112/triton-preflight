"""该用哪条内核。没覆盖到的形状一律退回 SGLang 默认核。

  pick(头维, 新 token 数, 历史长度, 请求数)  返回 (臂, 参数)；None 就是用默认核。新 token 数给这一批里最长的，历史长度给平均的
  fwd(...)                                  参数和 SGLang 1.0.1 的 extend_attention_fwd 完全一样，按 pick 分派
  install()                                 用 fwd 顶替 SGLang 的 extend_attention_fwd。要在注意力后端建好之前调
  USED                                      每条内核用了几次，查分派有没有真的生效

选中的只有一份内核，正文是 vLLM 的切段核。大多数形状用我们扫的块表和切段规则（arms/own_blocks.py）；
历史不到 8192、新 token 又很少时，用 vLLM 自己的静态表，只把工作组目标提到 256：第一次开机在历史 2048 上量到它更快。历史不到 2048 的不走，用默认核。
表是在 Radeon PRO W7900（gfx1100）、bf16、Triton 3.6.0 上选的。换一张卡，块要先过体检，快慢要重测。
"""
import collections
import importlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path: sys.path.insert(0, HERE)

MODULE = "sglang.kernels.ops.attention.extend_attention"
# 头维: [(新 token 数到多少为止, 历史至少多长, 臂, 参数), ...]，从上往下找第一行合适的
TABLE = {
    128: [(16, 8192, "own_blocks", {}), (16, 2048, "vllm_segmented", {"GROUPS": 256}), (1024, 2048, "own_blocks", {})],
    256: [(8, 8192, "own_blocks", {}), (8, 2048, "vllm_segmented", {"GROUPS": 256}), (1024, 2048, "own_blocks", {})],
}
USED = collections.Counter()
DEFAULT = None  # 顶替之前的原函数


def pick(dim, new, prefix, batch=1):
    return next(((arm, cfg) for upto, least, arm, cfg in TABLE.get(dim, ()) if new <= upto and prefix >= least), None)


def fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr, max_len_extend,
        k_scale, v_scale, sm_scale=None, **kw):
    args = (q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices, custom_mask, is_causal, mask_indptr, max_len_extend, k_scale, v_scale, sm_scale)
    batch = qo_indptr.shape[0] - 1
    got = pick(q_extend.shape[2], int(max_len_extend), kv_indices.numel() // max(batch, 1), batch) if custom_mask is None and is_causal else None
    if got:
        try:
            importlib.import_module("arms." + got[0]).fwd(*args, **got[1], **kw)
            USED[got[0]] += 1
            return
        except ValueError:  # 臂在启动内核之前就会报：滑窗、缩放、存放方式不同……它没写的功能
            pass
    USED["默认核"] += 1
    (DEFAULT or importlib.import_module(MODULE).extend_attention_fwd)(*args, **kw)


def install():
    global DEFAULT
    m = importlib.import_module(MODULE)
    if m.extend_attention_fwd is not fwd: DEFAULT, m.extend_attention_fwd = m.extend_attention_fwd, fwd
