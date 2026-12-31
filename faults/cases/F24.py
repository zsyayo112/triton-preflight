import torch
from common import FP32, find, ints, new

at = "sglang.kernels.ops.attention.linear."
gdn = find(at + "gdn_prefill_gluon_gfx950:launch_gluon_gdn_chunk_prefill_gfx950")
kda = find(at + "kda_prefill_gluon_gfx950:launch_gluon_kda_paged_prefill_gfx950")
LENS, T, D = [300, 1000, 64, 777, 512], 2653, 128  # 序列长度、头数照抄上游的 test_gdn_prefill_gfx950
CU = [0, 300, 1300, 1364, 2141, 2653]


def test_gdn_prefill():
    hq, hv, chunks = 16, 48, [(i, j) for i, n in enumerate(LENS) for j in range(-(-n // 64))]
    gdn(new(1, T, hq, D), new(1, T, hq, D), new(1, T, hv, D), new(1, T, hv, dtype=FP32), new(1, T, hv), scale=1.0, initial_state=new(5, hv, D, D),
        cu_seqlens=ints(*CU), chunk_indices=torch.tensor(chunks, dtype=torch.int32, device="cuda"))


def test_kda_prefill():
    h = 32
    kda(new(1, T, h, D), new(1, T, h, D), new(1, T, h, D), new(1, T, h, D), new(1, T, h), new(h, dtype=FP32), new(h, D, dtype=FP32),
        initial_state=new(5, h, D, D, dtype=FP32), cu_seqlens=ints(*CU), lower_bound=None, cu_seqlens_cpu=torch.tensor(CU, dtype=torch.int32))
