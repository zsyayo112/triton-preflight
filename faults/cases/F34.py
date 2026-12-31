"""和上游自己的单元测试 test_qsa_fused_kv_prepare.py 一起跑，排在它前面。
装着的 aiter 比这个提交旧，缺 aiter.ops.triton.gemm，有两组用例导入时就断了。考的算子用不上它：缺的模块放个空壳，让导入过得去"""
from common import Shell
Shell("aiter")
