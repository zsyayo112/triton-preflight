#!/usr/bin/env bash
# 第 3 次开机：几个请求同时到达（规则见 PROTOCOL 2027-01-01 01:58 那节第二项）。等处理器扫描的进程全部退出、再静 20 秒才开始
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=/workspace/boot3-cache; W=/workspace; O=$W/out/boot3-conc; L=$W/linear; mkdir -p $O; exec >> $O/main.log 2>&1
now() { date '+%F %T'; }; [ -e $O/conc ] && { echo "$(now) conc 已经有旧结果，停"; exit 1; }
q=0; while [ $q -lt 4 ]; do if pgrep -f 'scan-agai[n]|scan5[.]sh|preflight[.]worker' >/dev/null; then q=0; else q=$((q+1)); fi; sleep 5; done
echo "$(now) 扫描进程已全部退出；主机启动号的指纹 $(cat /proc/sys/kernel/random/boot_id | sha256sum | cut -c1-6)；显卡编号的 sha256 前 16 位 $(rocm-smi --showuniqueid 2>/dev/null | grep -i 'unique id' | sha256sum | cut -c1-16)；负载 $(cut -d' ' -f1-3 /proc/loadavg)"
mkdir -p $O/code; cp $W/boot3-more/conc/conc.py $W/both/both.py $0 $O/code/; echo "$(now) 开始 conc，最多 14 分钟"; t0=$SECONDS
timeout -k 30 840 flock $W/gpu.lock python $W/boot3-more/conc/conc.py --both $W/both/both.py --attn $W/headroom/pkg/attn-headroom --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $W/models/Qwen3-8B --out $O/conc > $O/conc.log 2>&1; rc=$?
echo "$(now) 结束 conc，退出码 $rc，用了 $((SECONDS - t0)) 秒"
