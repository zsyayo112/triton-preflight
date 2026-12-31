"""调用单独编译的 vLLM wvSplitK，只用于在同一张卡上比较。先运行 `bash wv/build.sh wv` 编译（需要 hipcc）；内核来源和改动见 wv/ 里两个文件的开头。

T = 1–5 是 vLLM 主干在 gfx11 上的默认选择；T = 6–8 取自尚未合并的 PR #69879。工作组数 vLLM 用 multi_processor_count（这张卡报告 48）；
实际计算单元是 96 个，因此 96 组也一起测。直接运行本文件是一次数值检查：库与 PyTorch 使用的 HIP 不是同一份时会崩溃，所以放在单独的进程里。"""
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


if __name__ == "__main__":
    import sys

    import judge as J
    bad = []
    with torch.no_grad():
        for g in (48, 96):
            for n, k, t in ((6144, 4096, 1), (4096, 4096, 3), (4096, 12288, 5), (4096, 12288, 8), (24576, 4096, 4), (24576, 4096, 7), (151936, 4096, 2)):
                ok, why, r, u = J.Case(n, k, t, 1).check(lambda x, w: run(x, w, g))
                print(f"wvSplitK {g} 组 N={n} K={k} T={t} {'过' if ok else '没过：' + why} {r and round(r, 3)}", flush=True)
                bad += [0] if not ok else []
    sys.exit(1 if bad else 0)
