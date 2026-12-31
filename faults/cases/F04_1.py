"""DeepSeek-Coder-V2 的 FP8 权重，8 张卡：每张 16 个查询头，MLA 的缓存 1 份。KV 缓存是 fp8_e5m2，新来的 K、V 还是 bf16"""
import torch
from common import extend


def test_mla_first_prefill(): extend(576, 512, heads=(16, 1), prefix=0, masks=(False,), cache=torch.float8_e5m2)
