"""直接跑上游自己的单元测试（题里给的那个文件，入口和当时报错的那条一样）。装着的 aiter 旧，缺的部分给空壳，让导入过得去"""
import importlib.util, os
from common import Shell

Shell("aiter")
import sglang

spec = importlib.util.spec_from_file_location("upstream_test", os.path.join(os.path.dirname(os.path.abspath(sglang.__file__)), "jit_kernel/tests/diffusion/test_qwen_image_modulation.py"))
spec.loader.exec_module(m := importlib.util.module_from_spec(spec))
globals().update({n: getattr(m, n) for n in dir(m) if n.startswith("test")})


def test_loaded(): assert m.fuse_layernorm_scale_shift_gate_select01_kernel  # 有一条写在明面上的用例，这个文件才会交给 pytest 收
