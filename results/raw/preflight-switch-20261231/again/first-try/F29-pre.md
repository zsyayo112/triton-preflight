用的 Triton（完整版本号）：3.5.1。

不同的启动 0 次：起得来 0，压线 0，起不来·内存 0，起不来·编译 0，没结论 0。
一次启动都没截到。
另有 5 个用例没跑完，里面没截到的启动不在上面。
其中 5 个是入口自己报错、没走到启动：可能是这组参数在这张卡上配不出来，也可能是影子里的数据是假的。文件和行号在后面。
核心数按：sm_120 = 188（规格表的 SM 数）。

| 算子 | 显卡 | Triton | SGLang | 启动 | 起得来 | 压线 | 起不来·内存 | 起不来·编译 | 没结论 | 最多要几字节 | 离上限 | 溢出最多 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|

## 没跑完的用例

| 用例 | 显卡 | Triton | 原因 |
|---|---|---|---|
| F29.py::test_gpt_oss[1] | sm_120 | 3.5.1 | 入口自己报错，没走到启动：AssertionError: （deep_ep/__init__.py:50，assert cuda_home is not None） |
| F29.py::test_gpt_oss[64] | sm_120 | 3.5.1 | 入口自己报错，没走到启动：AssertionError: （deep_ep/__init__.py:50，assert cuda_home is not None） |
| F29.py::test_gpt_oss[512] | sm_120 | 3.5.1 | 入口自己报错，没走到启动：AssertionError: （deep_ep/__init__.py:50，assert cuda_home is not None） |
| F29.py::test_gpt_oss[2048] | sm_120 | 3.5.1 | 入口自己报错，没走到启动：AssertionError: （deep_ep/__init__.py:50，assert cuda_home is not None） |
| F29.py::test_gpt_oss[8192] | sm_120 | 3.5.1 | 入口自己报错，没走到启动：AssertionError: （deep_ep/__init__.py:50，assert cuda_home is not None） |

