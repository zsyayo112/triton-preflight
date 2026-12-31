#!/usr/bin/env bash
# 补跑 3.6.0 版扫描在 gfx1100 上漏掉的一个测试文件。预检用扫描时的同一版
. $PREFLIGHT_HOME/env.sh; cd $REPO; export TZ=Asia/Shanghai; O=$OUT; T=$PREFLIGHT_HOME/upstream-tests/test/registered/kernels/ops/speculative/test_domino_rollout_fused.py; now() { date '+%F %T'; }; exec >> $O/main.log 2>&1
export PREFLIGHT_CACHE=$CACHE PYTHONPATH=$NOAITER SGLANG_RDNA3_ENABLE=0 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=""; t0=$SECONDS
echo "$(now) 开始 gfx1100，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)"
$PY -m preflight run --gpu gfx1100 --triton 3.6.0 --tests $T --workers 1 --jobs 4 --out $O/domino.jsonl > $O/domino.md 2> $O/domino.err; rc=$?
echo "$(now) 结束 gfx1100，退出码 $rc，用了 $((SECONDS-t0)) 秒，$(wc -l < $O/domino.jsonl) 行"
