#!/usr/bin/env bash
# 重跑一遍，不要显卡。要 torch、pytest 和 Triton 3.6.0（没装会提示怎么下）。结果写进第一个参数指的目录：bash run.sh /tmp/small-m
set -eu
D=$(cd "$(dirname "$0")" && pwd); mkdir -p "$1"; O=$(cd "$1" && pwd); cd "$D/../../.."
for t in small_m r4; do "${PYTHON:-python3}" -m preflight run --gpu gfx1100 --triton 3.6.0 --jobs 1 --out "$O/$t.jsonl" --tests "$D/test_$t.py" > "$O/$t.txt" || true; done  # 有编不过的，退出码就是 1
