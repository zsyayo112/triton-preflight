from common import FP32, extend


def test_stablelm_3b(): extend(80, 80, dtype=FP32, heads=(32, 32))  # stablelm-3b-4e1t：32 个头，头维 80，float32
