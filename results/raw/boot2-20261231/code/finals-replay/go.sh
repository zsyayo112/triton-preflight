#!/usr/bin/env bash
# 三个最终版本的重放（PROTOCOL 12-31 18:13 那节）。排到显卡锁以后：先编译，再拿几个用例试跑，没出错才跑正式的。
# 用法: go.sh <封存目录> <结果目录> <遍数>
cd "$(dirname "$(readlink -f "$0")")"; [ -f /workspace/job/cenv.sh ] && . /workspace/job/cenv.sh
RAW=$1 O=$2 N=${3:-10}; mkdir -p "$O"; export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TZ=Asia/Shanghai; export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache}; mkdir -p "$TRITON_CACHE_DIR"; J=${JOBS:-14}
say() { echo "$(date '+%F %T') $*" | tee -a "$O/go.log"; }; quiet() { grep -v --line-buffered -i 'warn\|aiter'; }
say "排锁"; exec 9>>"${GPU_LOCK:-/workspace/gpu.lock}"; until flock -n 9; do sleep 0.3; done; say "拿到锁，先编译"
p=(); for i in $(seq 0 $((J - 1))); do nice timeout 400 python replay_finals.py "$RAW" /dev/null 1 warm "$i" "$J" 2>&1 | grep '^不行\|Error' >> "$O/warm.log" & p+=($!); done; wait "${p[@]}"; say "编完，编不动的 $(grep -c '^不行' "$O/warm.log") 条"
rm -f /tmp/fin-try.jsonl; ONLY=few timeout 200 python replay_finals.py "$RAW" /tmp/fin-try.jsonl 1 2>&1 | quiet | tee "$O/try.log"; [ "${PIPESTATUS[0]}" = 0 ] || { say "试跑出错，停"; exit 1; }
say "正式开始"; timeout 700 python replay_finals.py "$RAW" "$O/finals.jsonl" "$N" 2>&1 | quiet | tee "$O/finals.log"; c=${PIPESTATUS[0]}; say "结束，退出码 $c"; exit "$c"
