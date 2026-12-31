from common import extend


def test_mla_prefix_hit(): extend(576, 512, heads=(16, 1))  # 改过的 MiniCPM3：16 个查询头，128+64 是没走吸收时的头维；吸收以后是 512+64，缓存 1 份
