"""不写新内核的几种设置：默认路径（记录里叫「原样」）、每行填充 128 字节（「垫行」）、指定 hipBLASLt 后端（「Lt」）、按 N 分块计算（「切16384」「切12288」），以及它们的组合。

规则的出处（均为 Apache-2.0）
  行填充  一行的字节数是 2,048 的倍数时才填充 128 字节。与 SGLang v1.0.1 的 maybe_pad_weight_for_gfx115（srt/layers/quantization/unquant.py，来自 PR #46327，只对 gfx115x 启用）
          和 vLLM 的 cache_aliasing_pad_elems（vllm/model_executor/layers/utils.py，提交 57701430bf09068fec8bba117adce20082d024b3）相同
  分块    N 较大时分成几块，逐块用 torch.mm 写入结果。做法来自 vLLM PR #74790，提交 9da1a79d0bb4be92a0faa4ca6de1eb4dcb9c658a（尚未合并）
这里按同样的规则重新实现，没有复制原文。"""
import torch
import torch.nn.functional as F

BLAS = {"": "default", "Lt": "cublaslt", "CK": "ck"}  # 空的就是 PyTorch 自己选；Lt 是 hipBLASLt；CK 要看这份 PyTorch 编没编进去


def pad_elems(k, size): return 128 // size if k * size % 2048 == 0 else 0


def pad(w):
    n = pad_elems(w.shape[1], w.element_size())
    return F.pad(w, (0, n))[:, :-n] if n else w


def linear(x, w): return F.linear(x, w)


def setting(blas="", chunk=0):
    """做一个 linear(x, w)。blas 是上面的名字，chunk 是切块的行数，0 就是不切。"""
    lib = torch.backends.cuda.preferred_blas_library

    def go(x, w):
        lib(BLAS[blas])
        if not chunk: return F.linear(x, w)
        y = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
        for i in range(0, w.shape[0], chunk): torch.mm(x, w[i:i + chunk].t(), out=y[:, i:i + chunk])
        return y
    return go


def settings(n):
    """N 列的权重要试的全部设置：[(名字, 是否行填充, 函数)]。第一个是原样。"""
    out = []
    for chunk in (0, 16384, 12288) if 16384 < n < 32768 else (0, 16384) if n > 16384 else (0,):
        for blas in BLAS:
            for p in (0, 1):
                name = "+".join((["垫行"] if p else []) + ([blas] if blas else []) + ([f"切{chunk}"] if chunk else [])) or "原样"
                if not (blas == "CK" and chunk): out.append((name, p, setting(blas, chunk)))
    return out
