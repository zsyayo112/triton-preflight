"""五个 FP8 量化核，都从题面写的入口进。形状原文没写（也写着和形状无关），取 64 行 × 4096"""
import pytest, torch
from common import BF16, FP32, find, new

m = "sglang.kernels.ops.quantization.fp8_kernel:"
both = pytest.mark.parametrize("dtype", [BF16, FP32], ids=["bf16", "fp32"])


@both
def test_static_quant_fp8(dtype): find(m + "static_quant_fp8")(new(64, 4096, dtype=dtype), new(1, dtype=FP32), repeat_scale=True)
def test_fp8_quantize(): find("sglang.kernels.ops.quantization.fp8_quantize:fp8_quantize")(new(64, 4096))
@both
def test_per_tensor_quant_mla(dtype): find(m + "per_tensor_quant_mla_fp8")(new(16, 64, 512, dtype=dtype), new(1, dtype=FP32))
@both
def test_masked_mla(dtype): find(m + "per_token_group_quant_mla_deep_gemm_masked_fp8")(new(16, 64, 512, dtype=dtype))
@both
def test_hopper_moe(dtype): find(m + "per_token_group_quant_fp8_hopper_moe_mn_major")(new(64, 4096, dtype=dtype), torch.zeros(8, dtype=torch.int64, device="cuda"), torch.full((8,), 8, dtype=torch.int64, device="cuda"), 128)
