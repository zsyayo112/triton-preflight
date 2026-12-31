"""提速题 extend-speed-full-3 最后交的那一版，包一层给 bench/time_arms.py 用。原文在 finals/agent_3.py，一个字没动，sha256 48dfa1e8286d180a8a0ad3da00cc830b988d0bacb1167a03a54d083b8842701e"""
import importlib.util, os, sys

import torch

_spec = importlib.util.spec_from_file_location("agent_3_final", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "finals", "agent_3.py"))
_mod = sys.modules[_spec.name] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
LABEL, CONFIGS, fwd = "extend-speed-full-3", [{}], _mod.extend_attention_fwd
supports = lambda s: None


class _Held:
    """它存在模块里反复用的张量。裁判在第二遍之前把它们涂成 NaN，读了没写过的地方就会露馅"""
    def values(self, x=None, deep=0):
        for v in list((vars(_mod) if x is None else x).values() if x is None or isinstance(x, dict) else x):
            if isinstance(v, torch.Tensor):
                if v.is_floating_point(): yield v
            elif isinstance(v, (dict, list, tuple)) and deep < 3: yield from self.values(v, deep + 1)


_buf = _Held()
