#!/usr/bin/env bash
# run.sh 的最后一段单独补跑：当时联网下载 Triton 3.9.0 太慢，改成从本机传同版本（PyTorch 自己编的 3.9.0+gitaad2a60d）。
# 解包和重放都拿显卡锁，夹在 linear 的两次测量之间，不和它抢。
. /workspace/job/cenv.sh
cd /workspace/r9replay; export RAW=/workspace/r9replay/raw O=/workspace/out/boot2/r9replay PYTHONDONTWRITEBYTECODE=1 N=10 L=/workspace/gpu.lock T=/var/tmp/triton-3.9.0
one() { timeout 400 python replay.py "$RAW" "$O/$1.jsonl" "$N" "$2" 2>&1 | grep -v -i warn | tee "$O/$1.log"; }; export -f one
flock "$L" bash -c '[ -d "$T/triton" ] || { mkdir -p "$T.new" && nice tar xzf /var/tmp/t39.tgz -C "$T.new" && mv "$T.new" "$T"; }'
[ -d "$T/triton" ] && PYTHONPATH=$T${PYTHONPATH:+:$PYTHONPATH} TRITON_CACHE_DIR=$O/cache39 flock "$L" bash -c 'one t39 换3.9.0'
echo "t39 结束 $? $(TZ=Asia/Shanghai date '+%F %T')"
