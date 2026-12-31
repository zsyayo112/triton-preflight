import torch
torch._C._cpu._is_amx_tile_supported = lambda: False  # 本机 torch 2.15 删了这个名字，考试那台机器是 2.10，还有。只问 CPU 有没有 AMX，和显卡无关
"""调优脚本 tuning_fused_moe_triton.py --tp-size 32：每张卡 256 个专家、中间维 2048/32=64、隐藏维 7168、每个 token 选 8 个，bf16。
只跑题面报错的那一档。和脚本一样用 SGLang 自己的 override_config 换档，从 fused_moe 进"""
from common import Shell, find, moe

Shell("vllm")
override_config = find("sglang.srt.layers.moe.fused_moe_triton:override_config")


def test_one_config():
    with override_config(dict(BLOCK_SIZE_M=256, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64, GROUP_SIZE_M=1, num_warps=4, num_stages=2)): moe(256, 64, 7168, 8, 4096)
