"""给「丢了步长才编不过」这条判据出新题：形状都不在那 34 次里。每次启动都由 SGLang 1.0.1 自己的 try_small_copy 算参数"""
import pytest, torch
from sglang.kernels.ops.memory.small_copy import try_small_copy


def flat(n, step=1, dt=torch.int64): return torch.zeros(max(n * step, 1), dtype=dt, device="cuda")[::step][:n]
def grid(r, c, gap=0, step=1, dt=torch.int64): return torch.zeros((r, c * step + gap), dtype=dt, device="cuda")[:, ::step][:, :c]


CASES = {
    "三个连着的": lambda: ([flat(7), flat(9), flat(11)], [flat(7), flat(9), flat(11)]),
    "三个，来源都隔着放": lambda: ([flat(7), flat(9), flat(11)], [flat(7, 2), flat(9, 2), flat(11, 3)]),
    "三个，去处都隔着放": lambda: ([flat(7, 2), flat(9, 2), flat(11, 3)], [flat(7), flat(9), flat(11)]),
    "三个，两边都隔着放": lambda: ([flat(7, 2), flat(9, 2), flat(11, 3)], [flat(7, 3), flat(9, 2), flat(11, 2)]),
    "三个，来源只有一个连着，去处都连着": lambda: ([flat(7), flat(9), flat(11)], [flat(7, 2), flat(9), flat(11, 3)]),
    "三个，来源只有一个连着，去处都隔着": lambda: ([flat(7, 2), flat(9, 2), flat(11, 3)], [flat(7, 2), flat(9), flat(11, 3)]),
    "两个，一个长度 1，另一个隔着放": lambda: ([flat(1), flat(9, 2)], [flat(1), flat(9, 3)]),
    "两个长度 1，都隔着放": lambda: ([flat(3, 2)[:1], flat(3, 2)[:1]], [flat(3, 3)[:1], flat(3, 2)[:1]]),
    "两个长度 1，来源隔着放，去处连着": lambda: ([flat(1), flat(1)], [flat(3, 3)[:1], flat(3, 2)[:1]]),
    "两个长度 1，来源连着，去处隔着放": lambda: ([flat(3, 2)[:1], flat(3, 2)[:1]], [flat(1), flat(1)]),
    "二维，两个，连着放": lambda: ([grid(3, 5), grid(4, 6)], [grid(3, 5), grid(4, 6)]),
    "二维，两个，列都隔着": lambda: ([grid(3, 5, 0, 2), grid(4, 6, 0, 2)], [grid(3, 5, 0, 3), grid(4, 6, 0, 2)]),
    "二维单列，两个": lambda: ([grid(5, 1), grid(6, 1)], [grid(5, 1), grid(6, 1)]),
    "二维单列，来源隔着，去处隔着": lambda: ([grid(5, 1, 2, 2), grid(6, 1, 2, 2)], [grid(5, 1, 3, 2), grid(6, 1, 1, 2)]),
    "四个，类型不一样，来源一个连着": lambda: ([flat(7, 1, torch.int32), flat(9), flat(8, 1, torch.float32), flat(5, 1, torch.bool)],
                                  [flat(7, 2), flat(9, 2), flat(8, 1, torch.float32), flat(5, 2, torch.bool)]),
    "七个连着的": lambda: ([flat(n) for n in range(5, 12)], [flat(n) for n in range(5, 12)]),
}


@pytest.mark.parametrize("name", CASES)
def test_rule(name):
    d, s = CASES[name]()
    assert try_small_copy(d, s)
