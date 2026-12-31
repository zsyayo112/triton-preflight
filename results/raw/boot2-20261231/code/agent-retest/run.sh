#!/usr/bin/env bash
# 提速题：换一次开机，把模型交的几份再测一遍。规矩在 PROTOCOL.md（08:01 那节第 8、9、13 条）。
#   bash run.sh        断了、没测完、又换了开机，都是再跑同一条命令；这次开机测过的格不重测
# 先在 CPU 上编好（不占卡），再拿共用锁查对错，最后独占着计时。一次独占不到 15 分钟，两段之间放开让别人用。
# 这个目录自带要用的一切，不要模型服务，不靠上次开机的缓存。结果在 $OUT：time.jsonl 原始记录，summary.md 汇总，run.log 经过。退出码 0 = 全部测完
set -o pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
python -c 'import triton' 2> /dev/null || . ./cenv.sh
OUT=${OUT:-/workspace/out/bing/retest} LOCK=${GPU_LOCK:-/workspace/gpu.lock} JOBS=${JOBS:-14}
export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache}
export ARMS="${REFS:-own_blocks vllm_segmented sgl_splitkv flaggems_packed} $(cd kernels/arms && ls agent_*.py | sed 's/\.py$//' | tr '\n' ' ')"
# 前 3 格是练习格，后 5 格是留出格：查询头,KV 头,头维,历史,新 token[,几个请求]
export CELLS="${CELLS:-32,8,128,32768,16 32,8,128,32768,64 32,8,128,32768,256 32,8,128,8192,64 32,8,128,131072,64 32,8,128,32768,1024 24,4,256,32768,64 32,8,128,8192,64,4}"
mkdir -p "$OUT" "$TRITON_CACHE_DIR"; exec > >(tee -a "$OUT/run.log") 2>&1
say() { echo "$(TZ=Asia/Shanghai date '+%F %T') $*"; }
quiet() { grep -v --line-buffered 'aiter\|warn_once\|UserWarning'; }
say "开始"; sha256sum -c --quiet FROZEN.sha256 || { echo "文件和定下来的不一样，不测"; exit 2; }

ok=$TRITON_CACHE_DIR/.compiled-$(cat FROZEN.sha256 <(echo "$ARMS $CELLS") | sha256sum | cut -c1-12)
if [ ! -e "$ok" ]; then
  pids=(); for i in $(seq 0 $((JOBS - 1))); do nice -n 19 python warm.py "$i" "$JOBS" 2>&1 | grep '^不行\|Error' & pids+=($!); done; wait "${pids[@]}"  # 点名等：光写 wait 会连 tee 一起等，永远等不完
  touch "$ok"; say "编完"
fi
for i in $(seq 1 6); do  # 对错不计时，拿共用锁
  flock -s "$LOCK" timeout -k 20 600 python judge/judge.py 默认核 $ARMS --sgl sglang --dtype bfloat16 --out "$OUT/judge.jsonl" --budget 480 2>&1 | quiet; c=${PIPESTATUS[0]}; say "对错第 $i 段，退出码 $c"
  [ $c = 0 ] || [ $c = 1 ] || { sleep 2; continue; }; break  # 1 = 有的没过。没过的后面不计时，照样往下走
done
for i in $(seq 1 12); do
  flock "$LOCK" timeout -k 20 880 python bench/time_arms.py $ARMS --sgl sglang --out "$OUT" --budget 640 --cells $CELLS "$@" 2>&1 | quiet; c=${PIPESTATUS[0]}; say "计时第 $i 段，退出码 $c"
  [ $c != 0 ] || break; sleep 2
done
python report.py "$OUT" > "$OUT/summary.md" && say "汇总在 $OUT/summary.md"
exit $c
