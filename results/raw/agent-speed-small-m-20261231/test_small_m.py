"""第 1 次第 5 轮，模型说上一版编不过是因为 tl.dot 的 M 维小于 16。这里用最小的内核只改 M，看是不是这个原因。
带不带 matrix_instr_nonkdim=16 这个提示各来一遍。只编译，不执行"""
import pytest, torch, triton, triton.language as tl


@triton.jit
def _mini_dot(A, B, C, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    a = tl.load(A + tl.arange(0, M)[:, None] * K + tl.arange(0, K)[None, :])
    b = tl.load(B + tl.arange(0, K)[:, None] * N + tl.arange(0, N)[None, :])
    tl.store(C + tl.arange(0, M)[:, None] * N + tl.arange(0, N)[None, :], tl.dot(a, b, out_dtype=tl.float32))


@pytest.mark.parametrize("hint", [16, None])
@pytest.mark.parametrize("M", [4, 8, 16, 32])
def test_m(M, hint):
    N, K = 64, 128; new = lambda *s, t=torch.bfloat16: torch.empty(*s, dtype=t, device="cuda"); kw = {} if hint is None else {"matrix_instr_nonkdim": hint}
    _mini_dot[(1,)](new(M, K), new(K, N), new(M, N, t=torch.float32), M=M, N=N, K=K, num_warps=4, num_stages=1, **kw)
