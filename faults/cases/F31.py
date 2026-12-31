"""FP8 的 KV 缓存加投机解码。建一个真的 MHATokenToKVPool（K、V 存 fp8_e4m3fn），一批 4 条、每条 8 个草稿 token，把 bf16 的 K、V 提交进去。
没有缩放（checkpoint 没带）和有缩放各一次"""
import pytest, torch
from types import SimpleNamespace
from common import find, ints, new

Pool = find("sglang.srt.mem_cache.memory_pool:MHATokenToKVPool")


@pytest.mark.parametrize("scale", [None, 1.0], ids=["noscale", "scale"])
def test_commit(scale):
    heads, dim, batch, block = 8, 128, 4, 8
    pool = Pool(size=256, page_size=1, dtype=torch.float8_e4m3fn, head_num=heads, head_dim=dim, layer_num=1, device="cuda", enable_memory_saver=False)
    loc = torch.arange(batch * block, device="cuda").view(batch, block)
    pool.set_kv_buffer_prefix_valid(SimpleNamespace(layer_id=0, k_scale=None, v_scale=None), loc, ints(*[4] * batch), new(batch * block, heads, dim), new(batch * block, heads, dim), scale, scale)
