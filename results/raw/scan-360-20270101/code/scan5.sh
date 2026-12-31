#!/usr/bin/env bash
# 用云主机的处理器（不碰显卡）把 SGLang 1.0.1 自带的内核测试面向五种 AMD 芯片各编一遍，Triton 用公开发布的 3.6.0。排在所有显卡测试之后，规则见 PROTOCOL
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; C=/var/tmp/preflight-cache; here=/root/scan/preflight-truth; O=/workspace/out/scan-360; mkdir -p $O $C
now() { date '+%F %T'; }; exec >> $O/main.log 2>&1; site=$C/triton-3.6.0/site
[ -f $site/triton/__init__.py ] || python3 -m pip install -q --no-deps --no-cache-dir --target $site triton==3.6.0 || { echo "$(now) Triton 没装上"; exit 2; }
cd $here; export PYTHONPATH=$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)，测试文件 $(find test/registered -name 'test_*.py' | wc -l) 个"
for g in ${@:-gfx1201 gfx942 gfx950 gfx1151 gfx1100}; do
  [ -e $O/$g.ok ] && continue; t0=$SECONDS; echo "$(now) 开始 $g"; mkdir -p $O/$g
  nice -n 10 python3 -m preflight run --gpu $g --triton 3.6.0 --sgl $here/sglang --tests-root $here/test/registered --skip test_rope.py --workers ${WORKERS:-14} --jobs 1 --max-rss-mb 9000 --out $O/$g/$g-3.6.0.jsonl > $O/$g/report.md 2> $O/$g/err.txt; rc=$?
  echo "$(now) 结束 $g，退出码 $rc，用了 $(((SECONDS-t0)/60)) 分 $(((SECONDS-t0)%60)) 秒，$(cat $O/$g/*.jsonl | wc -l) 行"; date > $O/$g.ok
done
echo "$(now) 扫描结束"
