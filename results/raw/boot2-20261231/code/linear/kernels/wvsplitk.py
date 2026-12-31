"""对手：vLLM 的 wvSplitK（HIP 写的），用 hipcc 单独编出来同卡比，编法和改动见 kernels/wv/。
1–5 行是 vLLM 主干在 gfx11 上的走法，6–8 行是没合并的 #69879。工作组数 vLLM 取 multi_processor_count（这张卡报 48）；它实际有 96 个计算单元，所以也试 96。"""
import ctypes
import os

import torch

MAX_T = 8
_so = ctypes.CDLL(os.path.join(os.environ.get("WV_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "wv"), "wvsplitk.so"))
_so.wv_splitk.argtypes, _so.wv_splitk.restype = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 6 + [ctypes.c_void_p], ctypes.c_int


def run(x, w, groups):
    (t, k), n = x.shape, w.shape[0]
    y = torch.empty((t, n), dtype=x.dtype, device=x.device)
    rc = _so.wv_splitk(w.data_ptr(), x.data_ptr(), y.data_ptr(), t, k, n, w.stride(0), x.stride(0), groups, torch.cuda.current_stream().cuda_stream)
    if rc: raise RuntimeError(f"wvSplitK 返回 {rc}")
    return y


def linear(x, w): return run(x, w, torch.cuda.get_device_properties(0).multi_processor_count)


if __name__ == "__main__":  # 单开一个进程先试：库要是和 torch 用的不是同一份 HIP，会直接崩
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "judge"))
    import judge as J
    bad = []
    with torch.no_grad():
        for g in (48, 96):
            for n, k, t in ((6144, 4096, 1), (4096, 4096, 3), (4096, 12288, 5), (4096, 12288, 8), (24576, 4096, 4), (24576, 4096, 7), (151936, 4096, 2)):
                ok, why, r, u = J.Case(n, k, t, 1).check(lambda x, w: run(x, w, g))
                print(f"wvSplitK {g} 组 N={n} K={k} T={t} {'过' if ok else '没过：' + why} {r and round(r, 3)}", flush=True)
                bad += [0] if not ok else []
    sys.exit(1 if bad else 0)
