"""RTX 2070 上要启动的一批。Triton 在这一代卡上不用矩阵指令，流水级数不影响共享内存，所以改的是块大小，好落在 65,536 两边。"""
import cases_a10
CASES = {}
for op, tiles in dict(matmul=((64, 64), (64, 128), (128, 128), (128, 256), (256, 128)), bmm=((64, 128), (128, 128), (256, 128))).items():
    for ty in ("bf16", "fp16", "fp32"):
        for lay in "CT":
            for m, n in tiles: CASES[f"{op}-{ty}-{lay}-{m}x{n}"] = (op, ty, lay, dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n))
for m, n in ((64, 64), (64, 128), (128, 128), (128, 256), (256, 128)):  # 一次多乘几列，要的内存跟着翻倍，有的就超了
    for k in (64, 128):
        for lay in "CT": CASES[f"matmul-fp32-{lay}-{m}x{n}x{k}"] = ("matmul", "fp32", lay, dict(BLOCK_SIZE_M=m, BLOCK_SIZE_N=n, BLOCK_SIZE_K=k))
for m, n in ((32, 64), (64, 64)):  # 注意力在这张卡上编得很慢，只留小块
    for st in (1, 3): CASES[f"extend-bf16-{m}x{n}-s{st}"] = ("extend", "bf16", "", dict(BLOCK_M=m, BLOCK_N=n, num_stages=st))


def go(name):
    cases_a10.CASES[name] = CASES[name]
    return cases_a10.go(name)
