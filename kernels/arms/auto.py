"""最后交付的那条路：按 kernels/dispatch.py 的表分派，没覆盖的形状退回默认核。裁判和计时把它当一个臂来查。"""
import dispatch
from arms import vllm_segmented as V

LABEL = "分派"
SOURCE = "见 dispatch.py 和它用到的各个臂"
CONFIGS = [{}]
PARTS = ("../dispatch", "own_blocks", "vllm_segmented")  # 这几个文件变了，查过的对错就要重查
_buf = V._buf
fwd = dispatch.fwd
supports = lambda shape: None
