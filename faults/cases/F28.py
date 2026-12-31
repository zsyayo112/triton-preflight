"""DeepSeek-R1 的 FP8 权重分 8 张卡。原文没说是哪个核，照题面三个都跑：分块 FP8 矩阵乘（行数少走 unrolledx4，行数多走普通的）和 MoE。
修复只改了 Dockerfile：把 MI300X 的调优文件按 MI300X_VF 的名字各复制一份。这里照它的 find | sed | cp 做，看的是这个提交自己的 Dockerfile 里有没有那一段"""
import glob, os, pytest, shutil, sglang, torch
from common import FP32, Shell, find, moe, new

Shell("vllm")
root = os.path.dirname(sglang.__file__)
if "MI300X_VF" in open(os.path.join(root, "../../docker/Dockerfile.rocm"), encoding="utf-8").read():
    for d in ("quantization/configs", "moe/fused_moe_triton/configs"):
        for f in glob.glob(os.path.join(root, "srt/layers", d, "**/*MI300X*"), recursive=True):
            if "MI300X_VF" not in f: shutil.copy(f, f.replace("MI300X", "MI300X_VF", 1))
matmul, FP8 = find("sglang.srt.layers.quantization.fp8_kernel:w8a8_block_fp8_matmul"), find("sglang.srt.layers.quantization.fp8_kernel:fp8_type_")


@pytest.mark.parametrize("rows", [1, 4096])
@pytest.mark.parametrize("N,K", [(1536, 7168), (3072, 1536), (4096, 512), (7168, 2048), (512, 7168), (576, 7168)])
def test_linear(N, K, rows): matmul(new(rows, K, dtype=FP8), new(N, K, dtype=FP8), new(rows, K // 128, dtype=FP32), new(N // 128 + (N % 128 > 0), K // 128, dtype=FP32), [128, 128], torch.bfloat16)


@pytest.mark.parametrize("rows", [1, 4096])
def test_moe(rows): moe(256, 256, 7168, 8, rows, fp8="block")
