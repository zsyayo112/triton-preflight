"""把每个臂按要测的形状都启动一遍，不看结果。给体检用：

  python -m preflight run --gpu gfx1100,gfx1151,gfx1201 --triton 3.6.0,3.7.0,3.9.0 --tests kernels/launch_all.py --out results/speed/arms.jsonl

启动参数全由各臂自己的 fwd 算出来，这里只给空张量。环境变量 ARMS 可以只挑几个臂，逗号隔开。"""
import importlib
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # 臂所在的目录叫 arms
MODELS = [(32, 8, 128), (24, 4, 256)]  # 查询头、KV 头、头维。第一个是 Qwen3-8B
NEW, PREFIX = (4, 16, 32, 64, 256, 1024), (2048, 8192, 32768, 131072)


def launch(arm, cfg, H, KH, D, P, T):
    new = lambda n, h: torch.empty(n, h, D, dtype=torch.bfloat16, device="cuda")
    at = lambda n, ty: torch.tensor([0, n], dtype=ty, device="cuda")
    arm.fwd(new(T, H), new(T, KH), new(T, KH), new(T, H), new(P + T, KH), new(P + T, KH), at(T, torch.int64), at(P, torch.int32), torch.arange(P, device="cuda"),
            None, True, None, T, 1.0, 1.0, D**-0.5, extend_seq_lens_cpu=[T], **cfg)


names = os.environ.get("ARMS") or ",".join(sorted(f[:-3] for f in os.listdir(os.path.join(HERE, "arms")) if f.endswith(".py") and not f.startswith("_")))
for arm in (importlib.import_module("arms." + n) for n in names.split(",")):
    for cfg in arm.CONFIGS:
        for H, KH, D in MODELS:
            for P in PREFIX:
                for T in NEW:
                    if arm.supports({"heads": H, "kv_heads": KH, "dim": D, "q_lens": [T], "prefix_lens": [P]}) is None:
                        launch(arm, cfg, H, KH, D, P, T)
