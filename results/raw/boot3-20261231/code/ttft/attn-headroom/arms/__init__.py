"""别人的内核放这个目录：一个文件一个臂，写法见 README.md。下划线开头的文件不会被当成臂。

环境变量 ARMS_DIR 可以再指一个目录，里面的臂不用拷进来就能用（打包时要拷进来）。
"""
import importlib
import os
import pkgutil
import sys

if os.environ.get("ARMS_DIR"):
    __path__.append(os.path.abspath(os.environ["ARMS_DIR"]))
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in (os.path.dirname(os.path.abspath(os.environ.get("ARMS_DIR") or HERE)), os.path.join(HERE, "plugin")):  # 分派函数 dispatch.py 在臂目录的上一层，打包后在 plugin/
    if os.path.exists(os.path.join(_d, "dispatch.py")):
        if _d not in sys.path:
            sys.path.append(_d)
        break
default = None  # SGLang 1.0.1 原样的 extend_attention_fwd，加载时由 cases.Ops 填上。臂里想退回原路就调它


def load(name):
    return importlib.import_module(f"arms.{name}")


def names():
    return sorted({m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_")})
