#!/usr/bin/env bash
# 本机重编时超过 300 秒处理器时间的几次启动，在云主机的处理器上放宽到 1,800 秒再编。条件相同：参数照 3.6.0 上的记录，三份 Triton
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; C=/var/tmp/preflight-cache; here=/root/scan/preflight-new; O=/workspace/out/slow; mkdir -p $O
now() { date '+%F %T'; }; exec >> $O/main.log 2>&1; cd $here
export PYTHONPATH=$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)"
for g in gfx1151 gfx1100 gfx1201; do for v in 3.7.0+amd.rocm7.2.0.git89002410 3.8.0 3.9.0; do (
  t0=$SECONDS; nice -n 10 python3 -m preflight run --from $here/in-$g.jsonl --gpu $g --triton $v --sgl /root/scan/preflight-truth/sglang --jobs 3 --compile-sec 1800 --out $O/$g-$v.jsonl > $O/$g-$v.md 2> $O/$g-$v.err; rc=$?
  echo "$(now) 结束 $g $v，退出码 $rc，用了 $((SECONDS-t0)) 秒，$(wc -l < $O/$g-$v.jsonl) 条"
) & done; done; wait; echo "$(now) 全部结束"
