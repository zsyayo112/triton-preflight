| 用例 | 显卡 | Triton | 真卡报的 | 离线算的 | 结果 | 出处 |
|---|---|---|---|---|---|---|
| case:lean | gfx1100 | 3.9.0 | 66,048 | 66,048 | 对上 | https://github.com/sgl-project/sglang/pull/55295 |
| case:lean | gfx1201 | 3.9.0 | 66,048 | 66,048 | 对上 | https://github.com/sgl-project/sglang/pull/55295 |
| case:matmul:fp16:C | gfx1201 | 3.7.0 | 98,816 | 98,816 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:fp16:T | gfx1201 | 3.7.0 | 98,304 | 98,304 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:bf16:C | gfx1201 | 3.7.0 | 65,792 | 65,792 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:bf16:T | gfx1201 | 3.7.0 | 65,536 | 65,536 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:fp32:C | gfx1201 | 3.7.0 | 81,920 | 81,920 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:fp32:T | gfx1201 | 3.7.0 | 81,920 | 81,920 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:fp16:C | gfx1151 | 3.6.0 | 99,328 | 99,328 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:matmul:fp16:C | gfx1200 | 3.8.0 | 98,304 | 98,304 | 对上 | https://github.com/sgl-project/sglang/issues/48968 |
| case:lean:int64 | gfx1100 | 3.9.0 | 66,560 | 66,560 | 对上 | https://github.com/sgl-project/sglang/pull/55295 |
| case:lean:int64 | gfx1201 | 3.9.0 | 66,560 | 66,560 | 对上 | https://github.com/sgl-project/sglang/pull/55295 |
| case:lean:int64 | gfx1151 | 3.6.0 | 66,560 | 66,560 | 对上 | https://github.com/sgl-project/sglang/pull/48969 |

13 个数，对上 13，不一致 0，没算出来 0

| 只改一个编译提示 | 显卡 | Triton | 矩阵单元应该 | 算出来 |
|---|---|---|---|---|
| case:extend:bf16@matrix_instr_nonkdim=16 | gfx1100 | 3.6.0 | 用上了 | 用上了 |
| case:extend:bf16@matrix_instr_nonkdim=32 | gfx1100 | 3.6.0 | 没用上 | 没用上 |
| case:extend:bf16@matrix_instr_nonkdim=16 | gfx1100 | 3.9.0 | 用上了 | 用上了 |
| case:extend:bf16@matrix_instr_nonkdim=32 | gfx1100 | 3.9.0 | 用上了 | 用上了 |

4 条，不对的 0

| 搬输入，启动五次 | 显卡 | Triton | 真卡上 | 离线算的（一样的启动算一种） | 结果 |
|---|---|---|---|---|---|
| case:inputs | gfx1100 | 3.5.1 | 全编不过 | 0 种过，0 种不过 | 没查，缺 tvm_ffi |
| case:inputs | gfx1100 | 3.6.0 | 全编得过 | 0 种过，0 种不过 | 没查，缺 tvm_ffi |
| case:inputs:new | gfx1100 | 3.5.1 | 全编得过 | 0 种过，0 种不过 | 没查，缺 tvm_ffi |

3 条，不对的 0，没查的 3：缺 tvm_ffi，要装全套 SGLang
