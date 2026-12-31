#!/usr/bin/env bash
# 块表定稿的确认计时。规则在 PROTOCOL.md「块表定稿」一节。
#   bash confirm/run.sh        断了、没跑完、换了一次开机，都是再跑同一条命令；这次开机测过的格不重测
# 先在 CPU 上把内核编好（不占卡），再拿锁：查对错，然后计时。一次占卡不到 15 分钟，中间放开锁让别人先用。
# 这个目录自带要用的一切。结果在 $OUT：time.jsonl 是原始记录，summary.md 是汇总，run.log 是经过。退出码 0 = 全部测完
set -o pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
python -c 'import triton' 2>/dev/null || . ./cenv.sh
OUT=${OUT:-/workspace/out/${RUN:-confirm}/speed}; GPU_LOCK=${GPU_LOCK:-/workspace/gpu.lock}; JOBS=${JOBS:-14}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache} HK_CACHE_DIR=$PWD/hk-cache PYTHONPATH=$PWD/hk${PYTHONPATH:+:$PYTHONPATH}
mkdir -p "$OUT" "$TRITON_CACHE_DIR"
exec > >(tee -a "$OUT/run.log") 2>&1
now() { TZ=Asia/Shanghai date '+%F %T'; }
echo "#### $(now) 开始"
sha256sum -c --quiet FROZEN.sha256 || { echo "文件和定稿的不一样，不测"; exit 2; }
[ -d hk/hk ] || python -m pip install -q --target hk --no-deps --no-index ./hk_dsl-*.whl || echo "hk-dsl 没装上，少一条对照，不影响别的"

ok=$TRITON_CACHE_DIR/.compiled-$(sha256sum FROZEN.sha256 | cut -c1-12)
if [ ! -e "$ok" ]; then
  pids=()  # 等的时候要点名：光写 wait 会连上面的 tee 一起等，永远等不完
  for i in $(seq 0 $((JOBS - 1))); do nice -n 19 python warm.py "$i" "$JOBS" 2>&1 | grep '^第\|^不行\|Error' & pids+=($!); done; wait "${pids[@]}"
  touch "$ok"; echo "$(now) 编完"
fi

for i in $(seq 1 12); do
  flock "$GPU_LOCK" timeout -k 20 880 python bench/time_arms.py auto vllm_segmented sgl_splitkv flaggems_packed hk_dsl --sgl sglang --out "$OUT" --budget 640 "$@" 2>&1 | grep -v --line-buffered 'aiter\|warn_once\|UserWarning'
  c=${PIPESTATUS[0]}; echo "$(now) 第 $i 段，退出码 $c"
  [ $c = 0 ] && break; sleep 2
done
python bench/summary.py "$OUT/time.jsonl" > "$OUT/summary.md" && echo "$(now) 汇总在 $OUT/summary.md"
exit $c
