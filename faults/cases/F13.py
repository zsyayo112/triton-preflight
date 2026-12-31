"""稀疏 MLA。形状照题面：预填 8 行和 192 行、6 头；解码一批 4 条、6 头和 16 头、kv_splits 1 和 8；topk 都是 256。
KV 两种存法都跑：带缩放尾巴的 fp8（一行 656 字节，单元测试用的）和 bf16（题面说两种都会）"""
import pytest, torch
from common import find, new

where = "sglang.kernels.ops.attention.dsa.triton_sparse_mla"
fwd, decode = find(where + ":triton_sparse_mla_fwd"), find(where + "_decode:triton_sparse_mla_decode_splitk")
D_V, D_ROPE, PAGES, TOPK, SCALE = 512, 64, 512, 256, 576 ** -0.5
kinds = pytest.mark.parametrize("kind", ["fp8_ds_mla", "bf16"])


def pool(kind): return new(PAGES, 1, 656, dtype=torch.float8_e4m3fn) if kind == "fp8_ds_mla" else new(PAGES, 1, D_V + D_ROPE)
def pick(rows): return torch.arange(TOPK, dtype=torch.int32, device="cuda").repeat(rows, 1, 1)


@kinds
@pytest.mark.parametrize("rows", [8, 192])
def test_prefill(kind, rows): fwd(new(rows, 6, D_V), new(rows, 6, D_ROPE), pool(kind), pick(rows), SCALE, d_v=D_V)


@kinds
@pytest.mark.parametrize("heads", [6, 16])
@pytest.mark.parametrize("splits", [1, 8])
def test_decode(kind, heads, splits): decode(new(4, heads, D_V), new(4, heads, D_ROPE), pool(kind), pick(4), SCALE, d_v=D_V, kv_splits=splits)
