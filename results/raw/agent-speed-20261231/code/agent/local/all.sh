#!/usr/bin/env bash
# 模型和闭环在同一台机器上跑：起服务 → 问完 → 关服务 → 上真卡收尾 → 出报告。
#   bash local/all.sh <llama-server> <放权重的目录>           修复题：每题每组 3 次。收尾：交上来的候选在这张卡上原样启动一遍
#   bash local/all.sh <llama-server> <放权重的目录> speed     提速题：3 次。收尾：交上来的和现成的快内核一起重新测，留出格也测。没跑完就不收尾，下次接着跑
# 断了、到点了，都用同一条命令接着跑：答过的不重问，查过的不重查。
# 环境变量：AGENT_OUT 结果放哪；MINUTES 最多问多久的模型（默认 270 分钟）；LOCK 显卡的锁文件，和别人共用一张卡时才用；PORT 端口；
# GROUPS_ 提速题跑哪几组（默认 full；要补对照组就写 "full bare"）；REPLAY=1 用回放演练一遍这条命令，不拿题目问模型。
set -u
D=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; end=$(($(date +%s) + ${MINUTES:-270} * 60)); pid=
export AGENT_OUT=${AGENT_OUT:-$D/../../results/agent} PORT=${PORT:-8080} SLOTS=4 AGENT_MODEL=Qwen4-35B-A3B-UD-Q6_K AGENT_EXTRA="$(cat "$D/ask.json")"
export AGENT_BASE_URL=http://127.0.0.1:$PORT/v1
if [ "${3:-}" = speed ]; then ALL=(race.py all --times 3 --jobs 3 --groups ${GROUPS_:-full}) LAST=(race.py final) HALF=(race.py report); else ALL=(loop.py all --times 3 --jobs 4) LAST=(loop.py card) HALF=(loop.py card); fi
mkdir -p "$AGENT_OUT"; exec 8> "$AGENT_OUT/.lock"; flock -n 8 || { echo "已经有一份在跑"; exit 2; }
left() { echo $((end - $(date +%s))); }
up() { "$PY" -c "import urllib.request as u; u.urlopen('http://127.0.0.1:$PORT/health', timeout=3)" 2> /dev/null; }
# 从起服务到收尾，一直拿着共用的锁，服务和 race.py 用的是同一把：race.py 测速那一会儿把它换成独占，别人就上不了卡
shared() { [ -z "${LOCK:-}" ] || until flock -s -n 9; do [ "$(left)" -gt 0 ] || return 1; sleep 1; done; }
[ -z "${LOCK:-}" ] || { exec 9<> "$LOCK"; export AGENT_CARD_FD=9 AGENT_GPU_WRAP="flock -s $LOCK"; }
shared || { echo "等到点了也没轮到上卡"; exit 124; }
down() { [ -z "$pid" ] || { kill "$pid" 2> /dev/null; wait "$pid" 2> /dev/null; pid=; }; }
trap down EXIT; trap 'exit 143' TERM INT
up && { echo "端口 $PORT 上已经有别的服务"; exit 2; }
rc=3
for i in 1 2 3 4 5 6; do  # 服务中途没了就重起，接着跑
  bash "$D/serve.sh" "$1" "$2" >> "$AGENT_OUT/serve.log" 2>&1 8>&- < /dev/null & pid=$!
  until up || ! kill -0 "$pid" 2> /dev/null || [ "$(left)" -le 0 ]; do sleep 2; done
  [ "$(left)" -gt 0 ] || { rc=124; break; }
  if up && bash "$D/../run.sh" ping; then
    echo "$(date '+%F %T') 第 $i 次起服务，开跑"; AGENT_MAIN=${ALL[0]} timeout -k 20 "$(left)" bash "$D/../run.sh" "${ALL[@]:1}" ${REPLAY:+--replay}; rc=$?; shared
  else echo "服务没起来，看 serve.log"; fi
  down; [ $rc = 3 ] || break; sleep 5
done
case $rc in 0) echo "全跑完了";; 124|137) echo "到点了，没跑完的下次接着跑";; *) echo "停在半路，退出码 $rc";; esac
[ $rc = 0 ] || LAST=("${HALF[@]}")
"$PY" "$D/../${LAST[0]}" "${LAST[1]}"; date '+%F %T'; exit $rc
