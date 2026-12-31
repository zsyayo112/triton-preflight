#!/usr/bin/env bash
# 换版复核里照封存参数重编的 458 次，用改好的预检再编一遍
. $PREFLIGHT_HOME/env.sh; A=results/raw/preflight-switch-20261231/again/changed-cases O=$OUT/redo458; mkdir -p $O
one() { local t0=$SECONDS; nice -n 10 $PY -m preflight run --from $A/in-$1.jsonl --sgl $PREFLIGHT_HOME/exam-src/$2 --triton "$3" --gpu $4 --jobs 3 --out $O/$1.jsonl > $O/$1.md 2> $O/$1.err; local rc=$?; echo "$(TZ=Asia/Shanghai date +%T) $1 退出码 $rc，$((SECONDS-t0)) 秒，$(wc -l < $O/$1.jsonl) 条" >> $O/run.log; }
AMD=3.7.0+amd.rocm7.2.0.git89002410
one F34-pre 7f43eb06f5 $AMD gfx942; one F34-post b67e35b5c7 $AMD gfx942; one F34-pre-370 7f43eb06f5 3.7.0 gfx942; one F34-post-370 b67e35b5c7 3.7.0 gfx942
one F23-pre ac20f5cb2c 3.9.0 gfx950; one F23-post 25d3a62f41 3.9.0 gfx950; echo 完 >> $O/run.log
