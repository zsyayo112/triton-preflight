"""DeepSeek-V3 的 q_a_proj：7168 进、1536 出，权重 128×128 一块的 FP8。从线性层的 apply_w8a8_block_fp8_linear 进，激活在里面现场量化。
修复改的是加载权重那一步，算子没动。所以先看这个提交自己的 process_weights_after_loading：它给分块权重换类型，这里就照样调 SGLang 的那个函数换；它原样放过，这里也原样"""
import inspect, pytest, torch
from common import FP32, Shell, find, new

Shell("vllm")
fp8, linear = "sglang.srt.layers.quantization.fp8", find("sglang.srt.layers.quantization.fp8_utils:apply_w8a8_block_fp8_linear")
load = inspect.getsource(find(fp8 + ":Fp8LinearMethod").process_weights_after_loading)
swaps = "normalize_e4m3fn_to_e4m3fnuz" in load.split("if self.block_quant:")[1].split("return")[0]


@pytest.mark.parametrize("rows", [1, 512])
def test_block_fp8(rows):
    N, K = 1536, 7168
    weight, scale = new(N, K, dtype=torch.float8_e4m3fn), new(N // 128, K // 128, dtype=FP32)
    if swaps: weight, scale, _ = find(fp8 + ":normalize_e4m3fn_to_e4m3fnuz")(weight=weight, weight_scale=scale, input_scale=None)
    linear(new(rows, K), weight, [128, 128], scale)
