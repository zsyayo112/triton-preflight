#!/usr/bin/env bash
# 第 3 次开机的补测四：首 token 里 CPU 发命令和显卡干活各用多久。规则见 PROTOCOL 追加的那一节
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/workspace/boot3-cache; W=/workspace; O=$W/out/boot3-more; exec >> $O/main.log 2>&1
now() { date '+%F %T'; }; L=$W/linear; until grep -q '补测三结束' $O/main.log; do sleep 3; done
[ -e $O/dispatch ] && { echo "$(now) dispatch 已经有旧结果，停"; exit 1; }; mkdir -p $O/dispatch
echo "$(now) 开始 dispatch，最多 8 分钟"; t0=$SECONDS
timeout -k 30 480 flock $W/gpu.lock python $W/boot3-more/dispatch/dispatch.py --both $W/both/both.py --attn $W/headroom/pkg/attn-headroom --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $W/models/Qwen3-8B --out $O/dispatch > $O/dispatch.log 2>&1; rc=$?
echo "$(now) 结束 dispatch，退出码 $rc，用了 $((SECONDS - t0)) 秒"; echo "$(now) 补测四结束"
