#!/usr/bin/env bash
# 重跑一遍。要一张 RTX 2070（sm_75）、Triton 3.8.0、torch。结果写到新文件，不动这里的记录
#   重新预测（不用显卡，在仓库根目录跑）: python -m preflight run --gpu sm_75 --triton 3.8.0 --jobs 2 --out 新文件.jsonl --tests <这个目录>/test_2070.py
#   真的启动: bash run.sh 新文件.jsonl    每次最多 45 秒，没跑完退出码是 3，再跑一遍接着来
set -u; D=$(cd "$(dirname "$0")" && pwd); OUT=$(realpath -m "${1:?写上结果放哪}"); export PYTHONDONTWRITEBYTECODE=1
cd "$D"; while true; do ${PYTHON:-python3} on_card.py --cases cases_2070 --pred pred-sm_75-3.8.0.jsonl --out "$OUT" --sec 45; rc=$?; [ $rc = 3 ] || exit $rc; done
