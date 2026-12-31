#!/usr/bin/env bash
# 用云主机的处理器（不碰显卡）把 SGLang 1.0.1 自带的内核测试面向五种 AMD 芯片各编一遍，Triton 用 SGLang 1.0.1 官方 ROCm 镜像里装的那个构建。规则见 PROTOCOL 2027-01-01 02:27 那节
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; C=/var/tmp/preflight-cache; here=/root/scan/preflight-truth; V=3.7.0+amd.rocm7.2.0.git89002410; O=/workspace/out/scan-370amd; mkdir -p $O $C
now() { date '+%F %T'; }; exec >> $O/main.log 2>&1; site=$C/triton-$V/site
[ -f $site/triton/__init__.py ] || { echo "$(now) 没有 Triton $V"; exit 2; }
cd $here; export PYTHONPATH=$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)，测试文件 $(find test/registered -name 'test_*.py' | wc -l) 个，libtriton.so 的 sha256 前 16 位 $(sha256sum $site/triton/_C/libtriton.so | cut -c1-16)"
for g in ${@:-gfx1201 gfx942 gfx950 gfx1151 gfx1100}; do
  [ -e $O/$g.ok ] && continue; t0=$SECONDS; echo "$(now) 开始 $g"; mkdir -p $O/$g
  nice -n 10 python3 -m preflight run --gpu $g --triton $V --sgl $here/sglang --tests-root $here/test/registered --skip test_rope.py --workers ${WORKERS:-14} --jobs 1 --max-rss-mb 9000 --out $O/$g/$g-$V.jsonl > $O/$g/report.md 2> $O/$g/err.txt; rc=$?
  echo "$(now) 结束 $g，退出码 $rc，用了 $(((SECONDS-t0)/60)) 分 $(((SECONDS-t0)%60)) 秒，$(cat $O/$g/*.jsonl | wc -l) 行"; date > $O/$g.ok
done
echo "$(now) 扫描结束"
