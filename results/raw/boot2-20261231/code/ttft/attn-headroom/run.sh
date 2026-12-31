#!/usr/bin/env bash
# 一条命令跑到底：机器体检 → 长历史短追问 → 预编译 → 粗筛 → 精测 → 测试 → 汇总。
# 每测完一项就落盘；断了、崩了、机器重启了，再跑同一条命令会接着做。
#
#   bash run.sh            全扫（AMD 的卡，或 sm_80 以上的 NVIDIA 卡）
#   bash run.sh --hour     限时档：参数网格缩小，总时长不超过 50 分钟，给按小时计费的机器用
#   bash run.sh --arms     多臂对比：arms/ 里别人的内核和默认核轮着测 16 格，不超过 50 分钟；怎么放内核看 arms/README.md
#       --base 臂名         报告里多给一列「对这个臂快几倍」
#       --arms-file x.json  只比文件里写的几组
#   bash run.sh --ttft       整机首字：起一个 SGLang 服务，同一个进程里在原样、调好块的默认核、分派表选的新核之间切换着测，三格全测不超过 45 分钟。要装了 sglang、机器上有模型。--arm 可以换着比别的，写法见 README.md
#       --arm 臂名          和默认核比哪个，可以给几次：sgl_splitkv、'sgl_splitkv[SPLITS=8]'、32,32/4。不给就全比
#       --aiter             测完再试一次 aiter 后端起不起得来，5 分钟起不来就杀掉（可能把显卡卡死，放在别的都做完以后）
#   bash run.sh --arms --ttft   两样都做
#   bash run.sh --smoke    冒烟，只验证能跑、数值核对能过，任何卡都行，速度数字作废
#   （--smoke 和别的档一起给：按那一档的流程彩排一遍，速度数字同样作废）
#
# 只要求 Python 3.10 以上和 torch。缺 triton 或 numpy 时会用 pip 装到包内的 deps/，不动系统环境；其余全程不联网。
# 结果：results/<显卡名>/result.md 和 result.json，每一段结束都会更新。进度：run.log。
#
# 云上用 SSH 登录时容器自带的环境变量往往不在，会找不到 torch。脚本会自己从 1 号进程补上（带令牌、密钥字样的不取），再不行就试 /opt/venv 等常见位置。
#
# 可选环境变量：
#   PYTHON=python3           用哪个解释器；给了就只用它，不再自己找
#   LIMIT_MIN=50             每一样的时长上限（分钟），从开始做这一样算起；默认 --hour、--arms 是 50，--ttft 是 45
#   MODEL=/路径              --ttft 用哪个模型；不给就在 /workspace/models、/models 和下载缓存里挑，优先 Qwen3-8B 那种形状
#   CELLS=32768:64,8192:64   --ttft 测哪几格、按什么先后，写成「历史:新 token」；默认 32768:64,32768:256,8192:64。想分几次做，一次给一格、--out 给同一个目录
#   MEASURE_MIN=15           --ttft 服务起来以后最多测几分钟，起服务的时间不算；默认不限
#   SAY="这次是探索数据"      --ttft 写在报告最上面的话，几句用 | 隔开
#   DOWNLOAD=Qwen/Qwen3-8B   机器上没有模型时下载哪个；不给就不联网
#   SERVER_ARGS="..."        --ttft 另外传给 SGLang 的参数
#   BUDGET=60                每段最多跑多少秒
#   JOBS=0                   同时开几个编译进程，0 为自动
#   KBENCH_DTYPE=bfloat16    换精度；默认跟着服务走：AMD 和 sm_80 以上 bf16，更老的卡 fp16
#   KBENCH_HOT / KBENCH_COOL 到几度停下等、降到几度继续（默认 NVIDIA 80/75，AMD 85/80）
#   KBENCH_EXCL / KBENCH_SHARED  多人共用一台机器时，计时段和编译段前面各加什么命令（例如 "flock gpu.lock"）
set -u
cd "$(dirname "${BASH_SOURCE[0]}")"
SMOKE= TIER=full OUT= LIMIT= MODES= BASE= FILE= AITER= ARGS="$*"
PICK=()
while [ $# -gt 0 ]; do
  case "$1" in
    --smoke) SMOKE=--smoke ;;
    --hour) TIER=hour; LIMIT=${LIMIT_MIN:-50} ;;
    --arms) MODES="$MODES arms"; LIMIT=${LIMIT_MIN:-50} ;;
    --ttft) MODES="$MODES ttft"; LIMIT=${LIMIT_MIN:-50} ;;
    --base) BASE=$2; shift ;;
    --arms-file) FILE=$2; shift ;;
    --arm) PICK+=(--arm "$2"); shift ;;
    --aiter) AITER=1 ;;
    --out) OUT=$2; shift ;;
    *) sed -n '2,/^set -u/p' run.sh | grep '^#'; exit 1 ;;
  esac
  shift
done
[ -n "$SMOKE" ] && [ $TIER = full ] && TIER=tiny
GIVEN=$OUT MODES=${MODES:-ops}
BUDGET=${BUDGET:-60}

adopt() {  # 从 1 号进程的环境里补变量：$1=add 只补没有的；$1=take 时 PATH、LD_LIBRARY_PATH、PYTHONPATH 也拿来接在前面。其余参数是要哪些名字
  [ -r /proc/1/environ ] || return 0
  local how=$1 kv k p; shift
  while IFS= read -r -d '' kv; do
    k=${kv%%=*}
    [[ $k =~ ^[A-Za-z_][A-Za-z0-9_]*$ && ! $k =~ (TOKEN|SECRET|PASS|CRED|KEY) ]] || continue
    for p in "$@"; do
      [[ $k == $p ]] || continue
      if [ -z "${!k+x}" ]; then export "$kv"; ADDED="$ADDED $k"
      elif [ "$how" = take ] && [ "${!k}" != "${kv#*=}" ]; then export "$k=${kv#*=}:${!k}"; ADDED="$ADDED $k"; fi
      break
    done
  done < /proc/1/environ 2>/dev/null
}
torchy() { command -v "$1" >/dev/null && "$1" -c 'import importlib.util as u, sys; sys.exit(not u.find_spec("torch"))' 2>/dev/null; }
ADDED= PY=${PYTHON:-python}
adopt add 'HF_*' 'http_proxy' 'https_proxy' 'no_proxy' 'HTTP_PROXY' 'HTTPS_PROXY' 'NO_PROXY' 'ROCM_*' 'HIP_*' 'HSA_*' 'ROCR_*' PIP_INDEX_URL
torchy "$PY" || adopt take PATH LD_LIBRARY_PATH PYTHONPATH
if [ -z "${PYTHON:-}" ] && ! torchy "$PY"; then
  for p in python3 /opt/venv/bin/python /opt/conda/bin/python /venv/bin/python /usr/local/bin/python3 /usr/bin/python3; do torchy "$p" && PY=$p && break; done
fi
command -v "$PY" >/dev/null || PY=python3
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache/triton} PYTHONPATH=$PWD/deps${PYTHONPATH:+:$PYTHONPATH}

check() {  # 缺什么补什么，最后把显卡名写进 .tag
  "$PY" - <<'P'
import importlib, importlib.metadata as m, importlib.util as u, re, subprocess, sys
if sys.version_info < (3, 10): sys.exit("要 Python 3.10 以上，现在是 " + sys.version.split()[0])
if not u.find_spec("torch"): sys.exit("缺 torch。用的解释器是 " + sys.executable + "，1 号进程的环境和常见位置也都找过了。用 PYTHON=/路径/python 指到装了 torch 的解释器；没有就换个带 PyTorch 的镜像，AMD 的卡要 ROCm 版")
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
  [ -n "$ADDED" ] && echo "从容器的 1 号进程补了环境变量：$ADDED"
  check || return 1
  local m bad=0
  for m in $MODES; do one "$m" || bad=$?; done
  return $bad
}

one() {  # 做一样：ops 默认核扫参数，arms 多臂对比，ttft 整机首字
  local MODE=$1 LIMIT=$LIMIT s rc f bad=0 T0=$(date +%s)
  [ "$MODE" = ttft ] && LIMIT=${LIMIT_MIN:-45}
  [ -n "$LIMIT" ] && echo && echo "限时档：最多 $LIMIT 分钟，$(date -d "@$((T0 + LIMIT * 60))" +%T) 前结束"
  OUT=${GIVEN:-results/$(cat .tag)$([ "$MODE" = ops ] || echo "-$MODE")${SMOKE:+-smoke}}
  mkdir -p "$OUT"
  # 每段最多给「段长 + 4 分钟」，卡死就杀掉；下次启动会跳过卡住的那一项
  excl() { ${KBENCH_EXCL:-} timeout -k 15 $((BUDGET + 240)) "$PY" "$@"; }
  shar() { ${KBENCH_SHARED:-} timeout -k 15 $((BUDGET + 240)) "$PY" "$@"; }
  report() {
    case $MODE in
      arms) "$PY" arms_report.py --out "$OUT" --base "$BASE" "$@" ;;
      ttft) "$PY" ttft.py report --out "$OUT" "$@" ;;
      *) "$PY" report.py --out "$OUT" "$@" ;;
    esac
    local r=$?; cp -f run.log "$OUT/run.log"; return $r
  }
  step() { echo; echo "=== $1  $(date +%T)  已用 $(( ($(date +%s) - T0) / 60 )) 分钟"; }
  cap() { [ -n "$LIMIT" ] && echo $((T0 + LIMIT * 60 * $1 / 100)) || echo 0; }  # 限时档：这一步最晚做到总时长的百分之几
  again() {  # $1=结果文件名  $2=excl 或 shar  其余=命令。退出码 75 是这一段到时间了；别的非零是崩了，接着跑，连着 4 次没有进展才放弃
    local f=$OUT/$1.jsonl run=$2 rc now last=-1 same=0; shift 2
    while :; do
      $run "$@"; rc=$?
      report --quiet >/dev/null 2>&1 &
      [ $rc -eq 0 ] && return 0
      [ $rc -eq 75 ] && continue
      [ $rc -eq 5 ] && return 5  # 显存不够，重来也没用
      now=$(cat "$f" 2>/dev/null | wc -c); [ "$now" = "$last" ] && same=$((same + 1)) || same=0; last=$now
      echo "退出码 $rc，重新启动接着做"
      [ $same -ge 3 ] && return $rc
      sleep 3
    done
  }
  finish() {
    step "汇总"; wait
    report || bad=1
    f=$MODE; [ "$MODE" = ops ] && f=result
    echo; echo "$([ $bad -eq 0 ] && echo 全部完成 || echo 有步骤没做完，看上面的报错；再跑同一条命令会接着做)，共 $(( ($(date +%s) - T0) / 60 )) 分钟。结果：$OUT/$f.md 和 $OUT/$f.json"
    return $bad
  }
  if [ "$MODE" = ttft ]; then
    adopt add 'SGLANG_*' 'USE_ROCM_*' 'PYTORCH_*' 'MIOPEN_*' GPU_ARCHS  # 服务要和镜像自己起的时候一个环境
    # 一个服务要一直开着，不能按段切：每一步最多给到它的最晚时刻再加 2 分钟
    long() { ${KBENCH_EXCL:-} timeout -k 60 $(($(cap "$1") > $(date +%s) ? $(cap "$1") - $(date +%s) + 120 : 120)) "$PY" "${@:2}"; }
    local A=(--out "$OUT" $SMOKE ${PICK[@]+"${PICK[@]}"}) end=$([ -n "$AITER" ] && echo 70 || echo 92); [ -n "$FILE" ] && A+=(--arms-file "$FILE")
    step "整机首字：triton 后端，同一个服务里切换内核"
    again ttft_cells "long $end" ttft.py run "${A[@]}" --until "$(cap $end)" || { echo "首字没测完"; bad=1; }
    if [ -n "$AITER" ]; then
      step "试 aiter 后端，只试一次"
      long 95 ttft.py aiter "${A[@]}" --until "$(cap 95)" || echo "aiter 没试完，不影响上面的结果"
    fi
    finish; return
  fi
  local A=(--out "$OUT" --budget "$BUDGET" --jobs "${JOBS:-0}" --tier $TIER $SMOKE)
  step "机器体检"
  excl health.py --out "$OUT/health.json" $SMOKE $([ -n "$SMOKE" ] && echo --reps 3); rc=$?
  [ $rc -eq 5 ] && { echo "不做正式计时。"; return 5; }
  if [ $rc -eq 3 ] || [ $rc -eq 4 ]; then
    if [ -z "$SMOKE" ]; then
      echo "没通过体检，不做正式计时。"; [ $rc -eq 3 ] && echo "等显卡凉下来再跑同一条命令。" || echo "要验证脚本就用 bash run.sh --smoke。"
      return $rc
    fi
  elif [ $rc -ne 0 ]; then
    echo "体检没做完（退出码 $rc），不影响后面的对比，接着做"; bad=1
  fi
  export KBENCH_TELEMETRY=$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["telemetry"])' "$OUT/health.json" 2>/dev/null)
  if [ "$MODE" = arms ]; then
    A=(--out "$OUT" --budget "$BUDGET" --jobs "${JOBS:-0}" --tier $([ -n "$SMOKE" ] && echo tiny || echo arms) $SMOKE); [ -n "$FILE" ] && A+=(--arms-file "$FILE")
    step "编译各臂"
    again arms_compile shar arms_run.py compile "${A[@]}" --until "$(cap 36)" || { echo "编译没做完，测的时候现编"; bad=1; }
    step "默认对默认，量噪声"
    again arms_noise excl arms_run.py noise "${A[@]}" --until "$(cap 48)" || { echo "默认对默认没做完"; bad=1; }
    step "裁判：各臂算得对不对"
    again arms_judge excl arms_run.py judge "${A[@]}" --until "$(cap 58)" || { echo "裁判没做完"; bad=1; }
    step "各臂轮着测，第一遍"
    again arms_rotate excl arms_run.py rotate "${A[@]}" --until "$(cap 80)" || { echo "第一遍没做完"; bad=1; }
    step "倒过来，第二遍"
    again arms_rotate excl arms_run.py rotate --pass 2 "${A[@]}" --until "$(cap 95)" || { echo "第二遍没做完"; bad=1; }
    if [ -z "$SMOKE" ]; then
      step "加测：前缀 131072"
      again arms_rotate excl arms_run.py rotate --extra "${A[@]}" --until "$(cap 98)" || echo "加测没做完，不影响主要的 16 格"
    fi
    finish; return
  fi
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
  finish
}
exec 9>.lock  # 同一个目录只许跑一份，两份一起计时数就全废了
if command -v flock >/dev/null && ! flock -n 9; then echo "已经有一份在跑，看 run.log。确定要重来，先 pkill -f 'run.sh|bench.py|health.py|arms_run.py|ttft.py'"; exit 1; fi
main 2>&1 | grep -v --line-buffered 'TRITON_DEFAULT_FP_FUSION\|warn_once(FP_FUSION\|^\[aiter\]' | tee -a run.log
exit "${PIPESTATUS[0]}"
