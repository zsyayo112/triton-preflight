#!/usr/bin/env bash
# 提速题第 1 次第 9 轮那一版，W7900 上 90 个用例错 2 个。拿同样的数据在 RTX 2070 上重跑，看错不错。结果写进第一个参数指的文件：bash run.sh /tmp/rtx2070.jsonl
# 当时用的是 Triton 3.8.0、torch 2.15.0+cu134，每个用例 3 遍，约 7 分半。N 卡不认的三个启动选项去掉了，别的一字没动
set -eu
D=$(cd "$(dirname "$0")" && pwd); "${PYTHON:-python3}" "$D/replay_r9.py" "$D/../agent-speed-20261231" "$1" 3
