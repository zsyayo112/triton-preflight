#!/usr/bin/env bash
# 云主机上没轮到的 14 次，在本机照记录接着编；时限 1,500 秒处理器时间
. $PREFLIGHT_HOME/env.sh; cd $REPO; D=$OUT; now() { TZ=Asia/Shanghai date '+%F %T'; }
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)"
for g in gfx1100 gfx1151; do ( t0=$SECONDS; nice -n 15 $PY -m preflight run --from $D/360-$g.rest.jsonl --gpu $g --triton 3.6.0 --jobs 3 --compile-sec 1500 --out $D/360-$g-local.jsonl > $D/360-$g-local.md 2> $D/360-$g-local.err; rc=$?; echo "$(now) 结束 $g，退出码 $rc，用了 $((SECONDS-t0)) 秒，$(wc -l < $D/360-$g-local.jsonl) 条" ) & done; wait; echo "$(now) 全部结束"
