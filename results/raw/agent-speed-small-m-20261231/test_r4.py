"""体检放行、上真卡编不过的那两份候选（第 1、2 次运行的第 4 轮），新 token 只有 1 个：原样启动一遍；只去掉 matrix_instr_nonkdim 这个提示，再启动一遍。
别的一个字不动。只编译，不执行。候选的代码在旁边的 agent-speed-20261231/ 里"""
import importlib.util, os
import pytest, torch
from triton.runtime.jit import JITFunction

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "agent-speed-20261231")


@pytest.mark.parametrize("hint", ["as-is", "no-hint"])
@pytest.mark.parametrize("n", [1, 2])
def test_r4(n, hint, monkeypatch):
    spec = importlib.util.spec_from_file_location(f"candidate{n}", os.path.join(RAW, f"extend-speed-full-{n}", "r4", "candidate.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); run0 = JITFunction.run
    if hint == "no-hint": monkeypatch.setattr(JITFunction, "run", lambda f, *a, grid, **kw: run0(f, *a, grid=grid, **{k: v for k, v in kw.items() if k != "matrix_instr_nonkdim"}))
    P, n_new, H, KH, D = 4095, 1, 32, 8, 128  # 历史 4,095 个，新 token 1 个，32 个查询头、8 个 KV 头、头维 128
    new, at = lambda *s: torch.empty(*s, dtype=torch.bfloat16, device="cuda"), lambda x, ty: torch.tensor(x, device="cuda", dtype=ty)
    mod.extend_attention_fwd(new(n_new, H, D), new(n_new, KH, D), new(n_new, KH, D), new(n_new, H, D), new(P + 64, KH, D), new(P + 64, KH, D), at([0, n_new], torch.int64), at([0, P], torch.int32),
                             torch.arange(P, device="cuda"), None, True, None, n_new, 1.0, 1.0, D ** -0.5, extend_seq_lens_cpu=[n_new])
