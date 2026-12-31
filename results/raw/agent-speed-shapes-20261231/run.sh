#!/usr/bin/env bash
# 提速题考完以后，体检的形状从 6 种改成 54 种。这里是改之前、改之后的核对，不要显卡。结果写进第一个参数指的目录：TRITON=放 triton-3.6.0/site 的目录 bash run.sh /tmp/shapes
#   compare.txt   改之前：编不过的那两版，把体检的 6 格和对错的头 4 个用例一起编。edge_case.py 造启动，PyPI 的 3.6.0 和真卡镜像里那一版各编一遍，结果在 full-*-r4.*.jsonl
#   same.py       改之后：对错那一关自己造的张量，和体检喂的，截下来的启动是不是同一次。只截参数，不编译，约 4 分钟
#   new54.py      改之后：漏过的两版要拦下；原来的内核和三份交上来的，一格都不许误拦。六份真编译合计约 20 分钟，逐格的结果在 cells54.*.jsonl
# new54.txt 里写 0 秒，是编译结果先存好了，这一遍只重新判
set -eu
D=$(cd "$(dirname "$0")" && pwd); : "${TRITON:?写上放 triton-3.6.0/site 的目录}"; mkdir -p "$1"; export PYTHONDONTWRITEBYTECODE=1 TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PREFLIGHT_TRITON_DIR="$TRITON"; P=${PYTHON:-python3}
CUDA_VISIBLE_DEVICES=9 PYTHONPATH="$TRITON/triton-3.6.0/site" "$P" -W ignore "$D/same.py" > "$1/same.txt"
"$P" -W ignore "$D/new54.py" > "$1/new54.txt"
