"""Muse Spark 的 MXFP4 激活量化：bf16，隐藏维 6144。入口函数里要 aiter 的两个数据类型名，没装就放空壳，换成同样大小的 uint8"""
import pytest, sys, torch, types
from common import find, new

try: import aiter.dtypes
except ImportError:
    aiter = types.ModuleType("aiter"); aiter.dtypes = types.SimpleNamespace(fp4x2=torch.uint8, fp8_e8m0=torch.uint8); sys.modules["aiter"] = aiter
quant = find("sglang.kernels.ops.quantization.mxfp4_quant_rows:mxfp4_quant_rows")


@pytest.mark.parametrize("rows", [1, 4096])
def test_quant(rows): quant(new(rows, 6144))
