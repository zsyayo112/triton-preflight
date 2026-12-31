#!/usr/bin/env bash
# 一条命令跑到底：机器体检 → 长历史短追问 → 预编译 → 粗筛 → 精测 → 测试 → 汇总。
# 每测完一项就落盘；断了、崩了、机器重启了，再跑同一条命令会接着做。
#
#   bash run.sh            全扫（AMD 的卡，或 sm_80 以上的 NVIDIA 卡）
#   bash run.sh --hour     限时档：参数网格缩小，总时长不超过 50 分钟，给按小时计费的机器用
#   bash run.sh --smoke    冒烟，只验证能跑、数值核对能过，任何卡都行，速度数字作废
#   （--smoke --hour 一起给：按限时档的流程彩排一遍，速度数字同样作废）
#
# 只要求 Python 3.10 以上和 torch。缺 triton 或 numpy 时会用 pip 装到包内的 deps/，不动系统环境；其余全程不联网。
# 结果：results/<显卡名>/result.md 和 result.json，每一段结束都会更新。进度：run.log。
#
# 可选环境变量：
#   PYTHON=python3           用哪个解释器
#   LIMIT_MIN=50             --hour 的总时长上限（分钟），从这次启动算起
#   BUDGET=60                每段最多跑多少秒
#   JOBS=0                   同时开几个编译进程，0 为自动
#   KBENCH_DTYPE=bfloat16    换精度；默认跟着服务走：AMD 和 sm_80 以上 bf16，更老的卡 fp16
#   KBENCH_HOT / KBENCH_COOL 到几度停下等、降到几度继续（默认 NVIDIA 80/75，AMD 85/80）
#   KBENCH_EXCL / KBENCH_SHARED  多人共用一台机器时，计时段和编译段前面各加什么命令（例如 "flock gpu.lock"）
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
SMOKE= TIER=full OUT= LIMIT= ARGS="$*"
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=--smoke ;;
    --hour) TIER=hour; LIMIT=${LIMIT_MIN:-50} ;;
    --out) OUT=$2; shift ;;
    *) sed -n '2,24p' run.sh; exit 1 ;;
  esac
  shift
done
[ -n "$SMOKE" ] && [ $TIER = full ] && TIER=tiny
T0=$(date +%s)
BUDGET=${BUDGET:-60}
PY=${PYTHON:-python}
command -v "$PY" >/dev/null || PY=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache/triton} PYTHONPATH=$PWD/deps${PYTHONPATH:+:$PYTHONPATH}

check() {  # 缺什么补什么，最后把显卡名写进 .tag
  "$PY" - <<'P'
import importlib, importlib.metadata as m, importlib.util as u, re, subprocess, sys
if sys.version_info < (3, 10): sys.exit("要 Python 3.10 以上，现在是 " + sys.version.split()[0])
if not u.find_spec("torch"): sys.exit("缺 torch。AMD 的卡要装 ROCm 版 torch，换个带 PyTorch 的镜像最省事；或者用 PYTHON=... 指到装了 torch 的解释器")
miss = [x for x in ("triton", "numpy") if not u.find_spec(x)]
if miss:
    req = [r.split(";")[0].strip() for r in m.requires("torch") or []]  # 按 torch 自己要求的版本装
    want = [next((r for r in req if re.match(x + r"\b", r)), x) for x in miss]
    print("缺", "、".join(miss), "，装到 deps/：", " ".join(want), flush=True)
    if subprocess.call([sys.executable, "-m", "pip", "install", "-q", "--no-cache-dir", "--no-deps", "--target", "deps", *want]): sys.exit("装不上，先手动装好再跑")
    importlib.invalidate_caches()
import torch
if not torch.cuda.is_available(): sys.exit(f"torch 看不到显卡（torch {torch.__version__}，ROCm {torch.version.hip}，CUDA {torch.version.cuda}）。检查驱动、容器有没有把显卡放进来、torch 版本对不对")
sys.path.insert(0, ".")
import common
d = common.device()
open(".tag", "w").write(re.sub("[^a-z0-9]+", "-", (d["name"] + " " + d["arch"]).lower()).strip("-"))
P
}

main() {
  echo; echo "######## $(date '+%F %T')  run.sh $ARGS"
  [ -n "$LIMIT" ] && echo "限时档：最多 $LIMIT 分钟，$(date -d "@$((T0 + LIMIT * 60))" +%T) 前结束"
  check || return 1
  local s rc bad=0
  OUT=${OUT:-results/$(cat .tag)${SMOKE:+-smoke}}
  mkdir -p "$OUT"
  # 每段最多给「段长 + 4 分钟」，卡死就杀掉；下次启动会跳过卡住的那一项
  excl() { ${KBENCH_EXCL:-} timeout -k 15 $((BUDGET + 240)) "$PY" "$@"; }
  shar() { ${KBENCH_SHARED:-} timeout -k 15 $((BUDGET + 240)) "$PY" "$@"; }
  report() { "$PY" report.py --out "$OUT" "$@"; cp -f run.log "$OUT/run.log"; }
  step() { echo; echo "=== $1  $(date +%T)  已用 $(( ($(date +%s) - T0) / 60 )) 分钟"; }
  cap() { [ -n "$LIMIT" ] && echo $((T0 + LIMIT * 60 * $1 / 100)) || echo 0; }  # 限时档：这一步最晚做到总时长的百分之几
  again() {  # $1=结果文件名  $2=excl 或 shar  其余=命令。退出码 75 是这一段到时间了；别的非零是崩了，接着跑，连着 4 次没有进展才放弃
    local f=$OUT/$1.jsonl run=$2 rc now last=-1 same=0; shift 2
    while :; do
      $run "$@"; rc=$?
      report --quiet >/dev/null 2>&1 &
      [ $rc -eq 0 ] && return 0
      [ $rc -eq 75 ] && continue
      now=$(cat "$f" 2>/dev/null | wc -c); [ "$now" = "$last" ] && same=$((same + 1)) || same=0; last=$now
      echo "退出码 $rc，重新启动接着做"
      [ $same -ge 3 ] && return $rc
      sleep 3
    done
  }
  local A=(--out "$OUT" --budget "$BUDGET" --jobs "${JOBS:-0}" --tier $TIER $SMOKE)
  step "机器体检"
  excl health.py --out "$OUT/health.json" $SMOKE $([ -n "$SMOKE" ] && echo --reps 3); rc=$?
  if [ $rc -eq 3 ] || [ $rc -eq 4 ]; then
    if [ -z "$SMOKE" ]; then
      echo "没通过体检，不做正式计时。"; [ $rc -eq 3 ] && echo "等显卡凉下来再跑同一条命令。" || echo "要验证脚本就用 bash run.sh --smoke。"
      return $rc
    fi
  elif [ $rc -ne 0 ]; then
    echo "体检没做完（退出码 $rc），不影响后面的对比，接着做"; bad=1
  fi
  export KBENCH_TELEMETRY=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["telemetry"])' "$OUT/health.json" 2>/dev/null)
  step "长历史短追问"
  again compile shar bench.py compile "${A[@]}" --ops "" || bad=1
  again follow excl bench.py follow "${A[@]}" --until "$(cap 24)" || { echo "长历史短追问没做完"; bad=1; }
  step "预编译"
  again compile shar bench.py compile "${A[@]}" --until "$(cap 54)" || { echo "预编译没做完"; bad=1; }
  for s in "screen 粗筛 80" "tune 精测 92" "test 测试 98"; do
    set -- $s
    step "$2"
    [ "$1" = tune ] && again compile shar bench.py prep "${A[@]}" --until "$(cap 86)"
    again "$1" excl bench.py "$1" "${A[@]}" --until "$(cap "$3")" || { echo "$2 没做完"; bad=1; }
  done
  step "汇总"; wait
  report || bad=1
  echo; echo "$([ $bad -eq 0 ] && echo 全部完成 || echo 有步骤没做完，看上面的报错；再跑同一条命令会接着做)，共 $(( ($(date +%s) - T0) / 60 )) 分钟。结果：$OUT/result.md 和 $OUT/result.json"
  return $bad
}
exec 9>.lock  # 同一个目录只许跑一份，两份一起计时数就全废了
if command -v flock >/dev/null && ! flock -n 9; then echo "已经有一份在跑，看 run.log。确定要重来，先 pkill -f 'run.sh|bench.py|health.py'"; exit 1; fi
main 2>&1 | grep -v --line-buffered 'TRITON_DEFAULT_FP_FUSION\|warn_once(FP_FUSION' | tee -a run.log
exit "${PIPESTATUS[0]}"
