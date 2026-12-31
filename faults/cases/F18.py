"""直接跑上游自己的测试：题里点名的那条（KV 存成 fp8），和题里说能过的对照（KV 是 bf16）。
aiter 是 AMD 的另一个库，装着的版本旧，缺的部分给空壳，让导入过得去"""
import importlib.util, os
from common import Shell

Shell("aiter")
import sglang

top = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(sglang.__file__))))
spec = importlib.util.spec_from_file_location("upstream_test", os.path.join(top, "test/registered/attention/test_verify_shared_kv.py"))
spec.loader.exec_module(m := importlib.util.module_from_spec(spec))


class TestVerifySharedKV(m.TestVerifySharedKV):
    pass


for n in dir(TestVerifySharedKV):  # 只留这两条
    if n.startswith("test") and n not in ("test_qwen3_5_fp8_kv_cache", "test_qwen3_5_tp_shapes"): setattr(TestVerifySharedKV, n, None)
