from common import extend


def test_mla_prefix_hit(): extend(576, 512, heads=(16, 1))  # DeepSeek-V2-Lite：16 个查询头，MLA 的缓存只有 1 份
