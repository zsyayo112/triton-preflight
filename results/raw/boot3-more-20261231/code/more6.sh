#!/usr/bin/env bash
# 第 3 次开机的补测六：只在预填充之后先返回结果（照上游 #47716 的条件），解码照样重叠。规则见 PROTOCOL 追加的那一节。由 scan5.sh 在扫描之前调用
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/workspace/boot3-cache; W=/workspace; O=$W/out/boot3-more; exec >> $O/main.log 2>&1
now() { date '+%F %T'; }; L=$W/linear; T=$W/headroom/pkg/attn-headroom; Q=$W/models/Qwen3-8B
export PYTHONPATH=$W/boot3-more/after-prefill/plugin:$PYTHONPATH AFTER_PREFILL=1
step() { local n=$1 m=$2 t0=$SECONDS rc; shift 2; [ -e $O/$n ] && { echo "$(now) $n 已经有旧结果，停"; return 1; }; mkdir -p $O/$n; export AFTER_PREFILL_COUNT=$O/$n/count.bin; python -c "import numpy as np,sys; np.zeros(1,dtype=np.int64).tofile(sys.argv[1])" $AFTER_PREFILL_COUNT
  echo "$(now) 开始 $n，最多 $m 分钟"; timeout -k 30 $((m * 60)) flock $W/gpu.lock "$@" --out $O/$n > $O/$n.log 2>&1; rc=$?; echo "$(now) 结束 $n，退出码 $rc，用了 $((SECONDS - t0)) 秒，插件起作用 $(python -c "import numpy as np,sys; print(int(np.fromfile(sys.argv[1],dtype=np.int64)[0]))" $AFTER_PREFILL_COUNT) 次"; }
C=(--attn $T --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $Q)
step dispatch-after-prefill 8 python $W/boot3-more/dispatch/dispatch.py --both $W/both/both.py "${C[@]}"
step both-after-prefill 12 python $W/both/both.py "${C[@]}"
echo "$(now) 补测六结束"
