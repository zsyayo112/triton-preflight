"""不写新核的几种办法：原样、每行垫 128 字节、换 BLAS 后端、按 16384 行切块。

垫行的规矩照 SGLang 的 maybe_pad_weight_for_gfx115 和 vLLM 的 cache_aliasing_pad_elems：一行的字节数是 2048 的倍数才垫。
切块的办法来自 vLLM #74790（torch.mm 直接写进结果的一段）。"""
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
    """N 列的权重要试的全部设置：[(名字, 要不要垫行, 函数)]。第一个是原样。"""
    out = []
    for chunk in (0, 16384, 12288) if 16384 < n < 32768 else (0, 16384) if n > 16384 else (0,):
        for blas in BLAS:
            for p in (0, 1):
                name = "+".join((["垫行"] if p else []) + ([blas] if blas else []) + ([f"切{chunk}"] if chunk else [])) or "原样"
                if not (blas == "CK" and chunk): out.append((name, p, setting(blas, chunk)))
    return out
