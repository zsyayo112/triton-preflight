"""在影子里跑一个用例。文件名 pre-…：体检的格子；judge-0 到 judge-3：对错那一关的头 4 个用例，张量由 judge/judge.py 自己造"""
import os, sys


def go(script):
    import torch, spy, extend
    name, mod = os.path.basename(script).removesuffix(".py"), spy.load(os.environ["AGENT_CANDIDATE"])
    if name.startswith("pre-"): return extend.shape_case(mod, name[4:].replace("-", ":"))
    import judge as J
    assert J.__file__.endswith("judge/judge.py"), J.__file__
    cs = [J.Case(m, q, p, flat, torch.bfloat16) for m in J.MODELS for q, p in J.EDGES for flat in (True, False)]
    c = cs[int(name.split("-")[1])]; print("用例", name, c.name, file=sys.stderr, flush=True)
    c.launch(mod.extend_attention_fwd, c.make()[0], {})
