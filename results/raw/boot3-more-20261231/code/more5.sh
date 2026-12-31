#!/usr/bin/env bash
# 第 3 次开机的补测五：关掉重叠调度，看短历史的首 token 是不是就正好相加，再量完整请求的代价；最后用处理器扫五种芯片。规则见 PROTOCOL 追加的那一节
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/workspace/boot3-cache; W=/workspace; O=$W/out/boot3-more; exec >> $O/main.log 2>&1
now() { date '+%F %T'; }; L=$W/linear; T=$W/headroom/pkg/attn-headroom; Q=$W/models/Qwen3-8B
step() { local n=$1 m=$2 t0=$SECONDS rc; shift 2; [ -e $O/$n ] && { echo "$(now) $n 已经有旧结果，停"; return 1; }; mkdir -p $O/$n; echo "$(now) 开始 $n，最多 $m 分钟"; timeout -k 30 $((m * 60)) flock $W/gpu.lock "$@" --out $O/$n > $O/$n.log 2>&1; rc=$?; echo "$(now) 结束 $n，退出码 $rc，用了 $((SECONDS - t0)) 秒"; }
C=(--attn $T --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $Q --server-args=--disable-overlap-schedule)
step dispatch-no-overlap 8 python $W/boot3-more/dispatch/dispatch.py --both $W/both/both.py "${C[@]}"
step both-no-overlap 12 python $W/both/both.py "${C[@]}"
echo "$(now) 补测五结束"; bash $W/boot3-more/scan5.sh
