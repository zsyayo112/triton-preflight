#!/usr/bin/env bash
# 在租的机器上跑三种：独占跑一遍；三个进程一起跑一遍（当时是几次运行一起查对错）；换成 Triton 3.9.0 编的再独占跑一遍（看是不是编译器的事）。
# 用法: run.sh <封存目录> <结果目录>
cd "$(dirname "$(readlink -f "$0")")"; export RAW=$1 O=$2 PYTHONDONTWRITEBYTECODE=1; mkdir -p "$O"; L=${GPU_LOCK:-/workspace/gpu.lock}; N=${TIMES:-10}; export N
one() { timeout 400 python replay.py "$RAW" "$O/$1.jsonl" "$N" "$2" 2>&1 | grep -v -i warn | tee "$O/$1.log"; }; export -f one
export TRITON_CACHE_DIR=$O/cache
flock "$L" bash -c 'one alone 独占'
flock "$L" bash -c 'for i in 1 2 3; do one three-$i 一起跑$i & done; wait'
T=${T39:-/var/tmp/triton-3.9.0}; [ -d "$T/triton" ] || nice pip install -q --no-deps --target "$T" triton==3.9.0 2>&1 | tail -2
[ -d "$T/triton" ] && PYTHONPATH=$T${PYTHONPATH:+:$PYTHONPATH} TRITON_CACHE_DIR=$O/cache39 flock "$L" bash -c 'one t39 换3.9.0'
