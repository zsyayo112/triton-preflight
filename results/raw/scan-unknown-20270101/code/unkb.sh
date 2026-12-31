#!/usr/bin/env bash
# gfx1151 的扫描 03:48 才跑完，又多出 1 次编译超时的启动；做法和 unk.sh 相同
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; C=/var/tmp/preflight-cache; here=/root/scan/preflight-new; O=/workspace/out/unknown
now() { date '+%F %T'; }; exec >> $O/main.log 2>&1; cd $here
export PYTHONPATH=$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
f=370-gfx1151b; t0=$SECONDS; echo "$(now) 开始 $f"
nice -n 10 python3 -m preflight run --from $here/unk/$f.jsonl --gpu gfx1151 --triton 3.7.0+amd.rocm7.2.0.git89002410 --sgl /root/scan/preflight-truth/sglang --jobs 1 --compile-sec 3600 --out $O/$f.jsonl > $O/$f.md 2> $O/$f.err; rc=$?
echo "$(now) 结束 $f，退出码 $rc，用了 $((SECONDS-t0)) 秒，$(wc -l < $O/$f.jsonl) 条"
