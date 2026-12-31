from common import extend


def test_kimi_k2(): extend(576, 512, heads=(8, 1), prefix=2212, extend=1)  # Kimi K2，64 个头分 8 张卡。题面：命中 2212 个旧 token，新的 1 个
