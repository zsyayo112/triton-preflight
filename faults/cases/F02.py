"""题面没给作者自己新调的那份调优 JSON，只说「有 K 小于 128、stages 较多的档位」。
这里把 SGLang 自己的调优脚本（benchmark/kernels/quantization/tuning_block_wise_kernel.py）会试的 K=64 的档位全写进一份 JSON，放到它平时找 JSON 的地方，
再从入口函数进去逐档取用。每档只有行数 M 不一样，它按 M 找最近的一档。GROUP_SIZE_M 只管分活的次序，和共享内存无关，取 32"""
import atexit, itertools, json, os
import pytest, torch
from common import BF16, FP32, find, new

path = "sglang.srt.layers.quantization.fp8_kernel:"
matmul, name = find(path + "w8a8_block_fp8_matmul_triton"), find(path + "get_device_name")
N, K, B, FIRST = 2048, 7168, 128, 1001
TILES = [dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=64, GROUP_SIZE_M=32, num_warps=w, num_stages=s)
         for s, m, n, w in itertools.product([2, 3, 4, 5], [16, 32, 64, 128, 256], [32, 64, 128, 256], [4, 8])]
import sglang.srt.layers.quantization.fp8_kernel as home
where = os.path.join(os.path.dirname(os.path.realpath(home.__file__)), "configs", f"N={N},K={K},device_name={name().replace(' ', '_')},dtype=fp8_w8a8,block_shape=[{B}, {B}].json")
assert not os.path.exists(where), "这一档形状已经有调好的 JSON 了，换一个 N、K"


@pytest.fixture(scope="module", autouse=True)
def tuned():
    with open(where, "w") as f: json.dump({FIRST + i: t for i, t in enumerate(TILES)}, f)
    atexit.register(lambda: os.path.exists(where) and os.remove(where))
    yield
    os.remove(where)


@pytest.mark.parametrize("i", range(len(TILES)), ids=["m{BLOCK_SIZE_M}-n{BLOCK_SIZE_N}-w{num_warps}-s{num_stages}".format(**t) for t in TILES])
def test_tile(i):
    m, fp8 = FIRST + i, torch.float8_e4m3fn
    matmul(new(m, K, dtype=fp8), new(N, K, dtype=fp8), new(m, K // B, dtype=FP32), new(N // B, K // B, dtype=FP32), [B, B], output_dtype=BF16)
