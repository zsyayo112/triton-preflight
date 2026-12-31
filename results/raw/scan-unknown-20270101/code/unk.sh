#!/usr/bin/env bash
# 两遍扫描里编译用满 300 秒处理器时间、记为「没结论」的启动，照记录放宽到 3,600 秒再编一次。用法：unk.sh
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; C=/var/tmp/preflight-cache; here=/root/scan/preflight-new; O=/workspace/out/unknown; mkdir -p $O
now() { date '+%F %T'; }; exec >> $O/main.log 2>&1; cd $here
export PYTHONPATH=$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)"
for f in 370-gfx1100 370-gfx1151 360-gfx1100 360-gfx1151 360-gfx1201; do case $f in 360*) v=3.6.0;; *) v=3.7.0+amd.rocm7.2.0.git89002410;; esac; (
  t0=$SECONDS; nice -n 10 python3 -m preflight run --from $here/unk/$f.jsonl --gpu ${f#*-} --triton $v --sgl /root/scan/preflight-truth/sglang --jobs ${JOBS:-4} --compile-sec 3600 --out $O/$f.jsonl > $O/$f.md 2> $O/$f.err; rc=$?
  echo "$(now) 结束 $f，退出码 $rc，用了 $((SECONDS-t0)) 秒，$(wc -l < $O/$f.jsonl) 条"
) & done; wait; echo "$(now) 全部结束"
