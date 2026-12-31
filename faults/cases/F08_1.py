"""视觉注意力，从 VisionTritonAttention 进：bf16、16 个头、每个 token 都能看到全部（非因果）。题面：头维 256 挂，128 及以下能跑"""
import pytest, torch
from common import Shell, find, new

Shell("flashinfer")
Attention = find("sglang.srt.layers.attention.vision:VisionTritonAttention")


def run(head_dim, lens):
    s = sum(lens); q, k, v = (new(s, 16, head_dim) for _ in range(3))
    ends = torch.tensor([0, *torch.tensor(lens).cumsum(0).tolist()], dtype=torch.int32, device="cuda")
    Attention(use_data_parallel=True).forward(q, k, v, ends, 1, s)  # 不分卡：分卡要先建好进程组，和分块无关


@pytest.mark.parametrize("head_dim", [128, 256])
def test_vision(head_dim): run(head_dim, [4096])
