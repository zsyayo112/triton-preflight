#!/usr/bin/env bash
# 把一种芯片上启动失败的启动，原样换成别的 Triton 重新编译。用法：go.sh gfx1201 "3.7.0,3.7.1,3.8.0,3.9.0" 3
. $PREFLIGHT_HOME/env.sh; cd $REPO; D=$OUT
echo "$(TZ=Asia/Shanghai date '+%F %T') 开始 $1，$(wc -l < $D/fail-$1.jsonl) 次，指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)"
nice -n 10 $PY -m preflight run --from $D/fail-$1.jsonl --gpu $1 --triton "$2" --jobs ${3:-3} --out $D/$1.jsonl > $D/$1.md 2> $D/$1.err; echo "$(TZ=Asia/Shanghai date '+%F %T') 结束 $1，退出码 $?，$(wc -l < $D/$1.jsonl) 行"
