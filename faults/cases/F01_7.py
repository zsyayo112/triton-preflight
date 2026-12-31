"""Qwen3-30B-A3B 的 FP8-dynamic 权重，单卡：128 个专家、中间维 768、隐藏维 2048、每个 token 选 8 个。题面：并发 2、输入 296，一次预填 592 行"""
from common import Shell, moe

Shell("vllm"); Shell("deep_gemm")


def test_qwen3_30b(): moe(128, 768, 2048, 8, 592, fp8="channel")
