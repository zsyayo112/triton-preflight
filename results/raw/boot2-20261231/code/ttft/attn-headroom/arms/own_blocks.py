"""我们的块表。内核正文是 vLLM 的，就是 vllm_segmented.py 那一份（搬来时改了哪几处，写在那边）；这里不带内核，只换「一块多大、几个波、Q 一次读几维、切几段」。

表是在 W7900（gfx1100，Triton 3.6.0）第一次开机上扫出来的。跟离线编译猜的不一样，两条都记在这里：
  1. Q 整行常驻（一次读满头维）比每次只读 64 维快得多，哪怕寄存器会溢出。24/4/256、历史 32768、新 64：128×64 的块从 2.12 毫秒降到 1.12 毫秒。
     我们原来只收 0 溢出的块，正好把快的都挡在外面。溢出少不等于快。
  2. 切段不只为了铺满全卡。头维 128 时，同一段 K、V 会被几个行块同时读，段切短了，它们就能共用缓存里的那一份；所以工作组够多了，再多切几段还会变快，切过头才变慢。
     vLLM 的静态表和自动调优都不会试更多的段：静态表是在小一号的卡（gfx1201）上定的，自动调优的候选又不许超过静态表的段数。
和 vLLM 一样的地方：头维 128、16 行以内用的就是它静态表里那种块，只去掉了提示；32×32、64×32、128×32 三种块它的自动调优也会试，只是段数少，提示或流水级数不同。

GROUPS 可以改工作组目标，不给就按表。不读显卡报的核心数：RDNA 报的是 WGP 数，只有 CU 的一半。
BLOCK 可以强选一种块，扫参用。写成 "行,KV 宽,波数,Q 每次读几维,段数,流水级数,每 EU 几个波"，最后两个可以不写。
"""
import triton

from arms import vllm_segmented as V

LABEL = "vLLM 切段核 + 我们的块表"
SOURCE = "内核来自 vLLM PR #59132，见 vllm_segmented.py；块表是我们在 W7900 上扫的"
CONFIGS = [{}]
JUDGE = [{"GROUPS": 4096}]
PARTS = ("vllm_segmented",)  # 内核在那个文件里，它变了，查过的对错就要重查
_buf = V._buf
supports = V.supports
# 头维: [(行数到多少为止, 行, KV 宽, 波数, Q 每次读几维, 工作组目标, 一段最多几个 token, 每 EU 几个波), ...]。行数 = 新 token 数 × 共用一个 KV 头的查询头数
TABLE = {
    128: [(16, 16, 64, 4, 64, 128, 1 << 30, 0), (64, 64, 32, 4, 128, 256, 4096, 0), (256, 64, 64, 4, 128, 512, 2048, 0), (1024, 64, 64, 4, 128, 256, 2048, 0), (1 << 30, 128, 32, 8, 128, 512, 4096, 6)],
    256: [(32, 32, 32, 4, 64, 192, 1 << 30, 0), (96, 32, 32, 4, 64, 192, 4096, 2), (192, 64, 64, 4, 256, 192, 16384, 0), (1 << 30, 128, 64, 8, 256, 96, 16384, 0)],
}
SCRATCH = 256 << 20  # 各段的部分结果要放一块临时显存，不许超过这么多字节


def choose(B, T, N, H, KH, D, GROUPS=0):
    """查表。N 是前缀加新 token。段数取两条里多的：工作组够不够、一段是不是太长；再往回收，一段不能太短。返回值的次序和 vllm_segmented.pick 一样。"""
    rows, pow2 = T * (H // KH), triton.next_power_of_2
    _, BM, BN, warps, BK, target, longest, eu = next(x for x in TABLE[D] if rows <= x[0])
    S = min(64, pow2(max(triton.cdiv(GROUPS or target, B * KH * triton.cdiv(rows, BM)), N // longest)))
    while S > 1 and (N < S * (128 if rows <= 128 else 256) or S * B * H * pow2(T) * (D + 1) * 4 > SCRATCH): S //= 2
    return BM, BN, BK, S, warps, 1, eu, False


def fwd(*args, GROUPS=0, BLOCK="", **kw):
    BM, BN, warps, BK, S, stages, eu = (list(map(int, BLOCK.split(","))) + [1, 2])[:7] if BLOCK else [0] * 7
    return V.fwd(*args, GROUPS=GROUPS, PICK=(lambda *_: (BM, BN, BK, S, warps, stages, eu, False)) if BLOCK else choose, **kw)
