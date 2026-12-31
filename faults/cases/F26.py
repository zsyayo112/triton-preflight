"""DeepSeek-V2-Lite 分 8 张卡：16 个头每张 2 个，MLA 的缓存 1 份。解码 1 条和 8 条"""
import pytest, torch
from common import FP16, FP32, call, find, ints, new

decode = find("sglang.srt.layers.attention.triton_ops.decode_attention:decode_attention_fwd")


def run(heads, batch, Lq=576, Lv=512, length=1024):
    """中间结果的形状照抄同一个提交里 triton_backend.py 的写法：老的一个 token 一个数（fp16），新的一段一行（fp32，默认分 8 段）"""
    import inspect
    old = "max_len_in_batch" in inspect.signature(decode).parameters
    logits = new(heads, batch * length, dtype=FP16) if old else new(batch, heads, 8, Lv + 1, dtype=FP32)
    call(decode, q=new(batch, heads, Lq), k_buffer=new(batch * length, 1, Lq), v_buffer=new(batch * length, 1, Lv), o=new(batch, heads, Lv),
         req_to_token=new(batch, length, dtype=torch.int32), b_req_idx=torch.arange(batch, device="cuda"), b_start_loc=torch.arange(batch, dtype=torch.int32, device="cuda") * length,
         b_seq_len=ints(*[length] * batch), attn_logits=logits, max_len_in_batch=length, num_kv_splits=8, sm_scale=1.0, logit_cap=0.0)


@pytest.mark.parametrize("batch", [1, 8])
def test_v2_lite(batch): run(2, batch)
