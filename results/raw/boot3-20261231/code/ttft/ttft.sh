#!/bin/bash
# 整机首字，一条命令：bash ttft.sh。自己退到后台排锁，拿到锁才起服务。跑的时候让同机的内核扫描停着，跑完恢复（quiet.sh）。
#   bash ttft.sh                正式。Qwen3-8B，三格：历史 32768 新 64、历史 32768 新 256、历史 8192 新 64。每格排一次锁、起一次服务，每次占卡不超过 15 分钟
#   NAME=ttft-2 bash ttft.sh    换个目录再来一遍（下一次开机用）。几次合起来看：python ttft.py report --out 目录1 --merge 目录2 目录3
#   SMOKE=1 bash ttft.sh        冒烟。历史 8192，每格一两道题，顺便把内核编好放进缓存
#   AITER=1 bash ttft.sh        只试一次 aiter 后端起不起得来，5 分钟起不来就杀掉，存报错
#   CELLS="32768:64 8192:64"    换格子；MODEL=/路径 换模型；SAY=一句话 写在报告最上面，几句用 | 隔开
#   DRAFT=1                     分派表没定稿时用，那次只看方向。包里现在是定稿的表，不用给
#   GO=1                        不退后台，排在别的步骤里跑时用
H=/workspace/headroom P=$H/pkg/attn-headroom N=ttft
[ -n "${SMOKE:-}" ] && N=ttft-smoke8b CELLS=${CELLS:-8192:64,8192:256}
O=/workspace/out/headroom/${NAME:-$N}; mkdir -p "$O"
if [ -z "${GO:-}" ]; then
  GO=1 setsid nohup bash "$(readlink -f "$0")" "$@" >> "$O/screen.log" 2>&1 < /dev/null &
  echo "后台在排锁，看 $O/screen.log；结果 $O/ttft.md"; exit
fi
. /workspace/job/cenv.sh
cd $P || exit 1
export TRITON_CACHE_DIR=$H/cache/ttft MODEL=${MODEL:-/workspace/models/Qwen3-8B} HF_HUB_OFFLINE=1 LIMIT_MIN=15 QUIET_MAX=1020 DRAFT=${DRAFT:-}
export SAY="${SAY:+$SAY|}镜像说明写着，这张卡（gfx1100）上开图捕获会卡死，所以它默认就关"
echo "$(date '+%F %T') 先把权重读进内存，不占着锁等网络盘"
cat "$MODEL"/*.safetensors > /dev/null
turn() {  # 锁在网络盘上，flock 自己等的时候最长 30 秒才去问一次，别人一放一拿之间就错过了，会一直排不上。改成每半秒问一次
  echo "$(date +%T) 排锁：$CELLS $*"
  (until flock -n 9; do sleep 0.5; done; exec bash $H/quiet.sh "$@") 9>> /workspace/gpu.lock
  local rc=$?
  echo "$(date +%T) 放锁，退出码 $rc"
  return $rc
}
bad=0
if [ -n "${AITER:-}" ]; then
  CELLS=8192:64 turn bash run.sh --ttft --aiter --out "$O" || bad=1
else
  for c in ${CELLS:-32768:64 32768:256 8192:64}; do CELLS=$c turn bash run.sh --ttft ${SMOKE:+--smoke} "$@" --out "$O" || bad=1; sleep 20; done  # 歇一下，让排着的别的活先进来
fi
echo "$(date '+%F %T') 跑完，$([ $bad = 0 ] && echo 每格都测完了 || echo 有格子没测完，再跑同一条命令会接着做)"
exit $bad
