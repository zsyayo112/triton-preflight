#!/usr/bin/env bash
# 探索：开着解码图捕获量线性层的三种走法（规则见 PROTOCOL「图捕获」那节）。排在所有正式步骤之后，最多 12 分钟
cd "$(dirname "$(readlink -f "$0")")"; python -c 'import triton' 2>/dev/null || . /workspace/job/cenv.sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache}; O=${OUT:-/workspace/out/${RUN:-boot3}/graph}; mkdir -p "$O"
L=${LINEAR:-/workspace/linear}; (cd "$L" && sha256sum -c --quiet FROZEN.sha256 && cd sealed && sha256sum -c --quiet SEAL.sha256) || { echo "linear 包和定稿的不一样，不测"; exit 2; }
timeout -k 20 ${LIMIT:-720} python graph_try.py --linear "$L" --model "${MODEL:-/workspace/models/Qwen3-8B}" --out "$O" ${ARGS:-}; c=$?; echo "$(TZ=Asia/Shanghai date '+%F %T') 图捕获探索，退出码 $c"; exit $c
