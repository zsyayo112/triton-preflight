#!/usr/bin/env bash
# 第 3 次开机的补测三：编译提示 matrix_instr_nonkdim 由 16 改为 32，第 1 次开机量过一遍，换这张卡再量一遍。程序一个字不改。规则见 PROTOCOL 追加的那一节
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/workspace/boot3-cache; W=/workspace; O=$W/out/boot3-more; exec >> $O/main.log 2>&1
now() { date '+%F %T'; }
until grep -q '补测二结束' $O/main.log; do sleep 3; done
[ -e $O/matrix-hint ] && { echo "$(now) matrix-hint 已经有旧结果，停"; exit 1; }; mkdir -p $O/matrix-hint
echo "$(now) 开始 matrix-hint，最多 8 分钟"; t0=$SECONDS
timeout -k 30 480 flock $W/gpu.lock python $W/boot3-more/matrix-hint/w7900_timing.py $W/agent-retest $W/agent-retest/sglang $O/matrix-hint/w7900-timing.jsonl > $O/matrix-hint.log 2>&1; rc=$?
echo "$(now) 结束 matrix-hint，退出码 $rc，用了 $((SECONDS - t0)) 秒"; echo "$(now) 补测三结束"
