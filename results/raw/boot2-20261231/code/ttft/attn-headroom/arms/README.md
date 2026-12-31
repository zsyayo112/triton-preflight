# 怎么把一个内核放进来比

一个文件一个臂：`arms/<名字>.py`，名字只用小写字母、数字和下划线。放进来就会被自动找到，不用登记。

## 必须有

```python
def fwd(q_extend, k_extend, v_extend, o_extend, k_buffer, v_buffer, qo_indptr, kv_indptr, kv_indices,
        custom_mask, is_causal, mask_indptr, max_len_extend, k_scale, v_scale, sm_scale=None,
        *, extend_seq_lens_cpu=None, 自己的参数=默认值, **_):
```

- 前面的参数和 SGLang 1.0.1 的 `extend_attention_fwd` 一模一样，结果写进 `o_extend`，不返回。
- 形状：`q` 是 [新 token 总数, 查询头, 头维]，`k`、`v` 是 [新 token 总数, KV 头, 头维]，`k_buffer`、`v_buffer` 是 [槽位, KV 头, 头维]。`kv_indices` 是前缀的槽位号，**是打散的，不能当成连续的**；`kv_indptr`、`qo_indptr` 是每个请求的起止位置。
- 数据类型和服务里一样：`qo_indptr`、`kv_indices` 是 int64，`kv_indptr` 是 int32，张量是 bf16（老于 sm_80 的 NVIDIA 卡是 fp16）。
- 自己的参数写成带默认值的关键字，值只能是数字、字符串、真假，方便写进配置。
- 别读显卡上的张量拿长度（会等一次同步）：长度从 `max_len_extend`、`extend_seq_lens_cpu`、`kv_indices.numel()` 拿。
- 临时显存自己开一块留着反复用，别每次新开。

## 可以有

```python
LABEL = "vLLM 切段核"                       # 报告里显示的名字
SOURCE = "vLLM #59132，提交 abc123，Apache-2.0"   # 出处，报告里照抄
CONFIGS = [{}, {"SPLITS": 8}]              # 要比哪几组参数；不写就是只比默认参数。每一组算一个臂
JUDGE = [{"SPLITS": 16}]                   # 只查对错、不计时的参数，例如强行切很多段来逼出空段
def supports(shape):                       # 不支持的形状返回原因，支持返回 None。shape 里有 heads、kv_heads、dim、q_lens、prefix_lens
    return None if shape["dim"] in (128, 256) else "只写了头维 128 和 256"
```

想退回 SGLang 原来的内核，就 `import arms` 然后调 `arms.default(...)`。

## 先查对错

```bash
python arms_run.py check 名字                  # 真实张量 + 边角用例，逐条报过没过
python arms_run.py check 名字 --set '{"SPLITS": 16}'
```

老于 sm_80 的 NVIDIA 卡默认用 fp16，要看 bf16 就在前面加 `KBENCH_DTYPE=bfloat16`。只看对错，不看速度。

## 再上卡比

```bash
bash run.sh --arms                                       # 一小时以内
bash run.sh --arms --base '名字'                          # 报告里再加一列：对这个臂快几倍
bash run.sh --arms --arms-file my.json                    # 只比文件里写的这几组
```

`my.json` 是一个列表，`null` 是默认核，不带 `arm` 的是给默认核换块参数：

```json
[{"BLOCK_M": 32, "BLOCK_N": 32, "num_warps": 4, "num_stages": 1}, {"arm": "vllm_seg"}, {"arm": "mine", "SPLITS": 8}]
```
