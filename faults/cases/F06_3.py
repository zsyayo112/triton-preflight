from common import extend


def test_qwen3_next(): extend(256, 256, heads=(16, 2))  # Qwen3-Next-80B，单卡 16 个头、2 个 KV 头，头维 256
