"""直接跑上游自己的单元测试 test_magi2_moe_kernels.py。用例要不要跑由它自己问 magi2_moe_ranked_supported。
另加一条：照模型里的写法先问支不支持，支持就走这个核，不支持就不走。修复改的就是这一问"""
import importlib.util, os, torch
import sglang
from common import find

spec = importlib.util.spec_from_file_location("upstream_test", os.path.join(os.path.dirname(os.path.abspath(sglang.__file__)), "multimodal_gen/test/unit/test_magi2_moe_kernels.py"))
spec.loader.exec_module(m := importlib.util.module_from_spec(spec))
globals().update({n: getattr(m, n) for n in dir(m) if n.startswith("Test")})


def test_gate_then_launch():
    supported, ranked = find("sglang.kernels.ops.diffusion:magi2_moe_ranked_supported"), find("sglang.kernels.ops.diffusion:magi2_moe_bf16_ranked")
    if not supported(torch.device("cuda"), m.HEAD_DIM, m.INTER): return
    x, ids, w, w13, w2 = m._problem(300)
    ranks, counts = m._ranks(ids, w13.shape[0])
    ranked(x, ids.int(), ranks, counts, w, w13, w2, m.SWIGLU7_ALPHA, m.SWIGLU7_LIMIT)
