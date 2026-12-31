#!/usr/bin/env bash
# 第 3 次开机的补测一：解码参数确认集、提速题的数值检查。程序不改，只把旧结果挪开
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; W=/workspace; O=$W/out/boot3-more; mkdir -p $O; rm -f $W/out/DONE
now() { date '+%F %T'; }; exec >> $O/main.log 2>&1
echo "$(now) 开始，主机启动号的指纹 $(cat /proc/sys/kernel/random/boot_id | sha256sum | cut -c1-6)"
cd $W/out/lean && [ ! -e C.boot2.jsonl ] && for f in C.jsonl C.log compile-C.log; do cp -p $f ${f/C/C.boot2} && : > /dev/null; done; mkdir -p $W/out/lean/boot2-old && mv C.boot2.* compile-C.boot2.* $W/out/lean/boot2-old/ 2>/dev/null; rm -f $W/out/lean/C.jsonl
echo "$(now) 解码参数开始"; flock $W/gpu.lock bash $W/lean/confirm.sh > $O/decode.log 2>&1; echo "$(now) 解码参数结束，退出码 $?，$(wc -l < $W/out/lean/C.jsonl) 格"
mkdir -p $O/decode && cp -p $W/out/lean/C.jsonl $W/out/lean/C.log $W/out/lean/compile-C.log $O/decode/
R=$O/agent-retest; if [ ! -e $R/time.jsonl ]; then mkdir -p $R; tail -c +134842 $W/out/bing/retest/time.jsonl > $R/time.jsonl; tail -c +24534 $W/out/bing/retest/run.log > $R/run.log; fi
echo "$(now) 数值检查开始"; OUT=$R bash $W/agent-retest/run.sh > $O/race.log 2>&1; echo "$(now) 数值检查结束，退出码 $?，$(wc -l < $R/judge.jsonl) 行，计时 $(grep -c '"t"' $R/time.jsonl) 格"
echo "$(now) 补测一结束"
