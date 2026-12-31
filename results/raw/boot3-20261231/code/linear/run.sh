#!/usr/bin/env bash
# W7900 上行数很少时的线性层，只确认：不扫参，不重新挑。规则在 PROTOCOL.md「线性层」那几节。
#   bash run.sh        断了、到点了，都是再跑同一条命令，接着做；这次开机测过的不重测
# 启动参数表、整机中间那一档、ROCBLAS_USE_HIPBLASLT 三样都从 sealed/ 里拿，是第 2 次开机的结果，用 seal.py 封的。指纹对不上就不测
# 只测 T = 1、8、64。次序：核指纹 → 编内核 → 对错（连故意写错的）→ 计时 → 整机的 1 路和 8 路解码 → 留出组 → 和第 2 次开机并排汇总
# 一次最多 20 分钟（LIMIT 秒）。用显卡时自己拿锁，一次不到 12 分钟。结果在 $OUT，看 summary.md
# 退出码 0 = 全部做完，2 = 指纹对不上、没测，75 = 到点了还有剩的，3 = 模型还没下好
set -o pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
python -c 'import triton' 2>/dev/null || . ./cenv.sh
OUT=${OUT:-/workspace/out/${RUN:-linear}/linear-confirm}; GPU_LOCK=${GPU_LOCK:-/workspace/gpu.lock}; JOBS=${JOBS:-14}; SMOKE=${SMOKE:-}; LIMIT=${LIMIT:-1200}; HOLD=${HOLD:-700}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache} WV_DIR=$PWD/sealed LINEAR_TABLE=$PWD/sealed/table.json
mkdir -p "$OUT" "$TRITON_CACHE_DIR"
exec > >(tee -a "$OUT/run.log") 2>&1
now() { TZ=Asia/Shanghai date '+%F %T'; }
echo "#### $(now) 开始"
[ -s sealed/SEAL.sha256 ] || { echo "还没封第 2 次开机的结果，不测"; exit 2; }
sha256sum -c --quiet FROZEN.sha256 && (cd sealed && sha256sum -c --quiet SEAL.sha256) || { echo "文件和定稿的不一样，不测"; exit 2; }
echo "定稿 $(sha256sum FROZEN.sha256 | cut -c1-12)，封存 $(sha256sum sealed/SEAL.sha256 | cut -c1-12)"
unset ROCBLAS_USE_HIPBLASLT; v=$(cat sealed/env.txt); [ -n "$v" ] && export ROCBLAS_USE_HIPBLASLT=$v
few=(); [ -n "$SMOKE" ] && few=(--smoke --dtype float16)   # 冒烟：小形状、fp16，只看走不走得通

left() { echo $((LIMIT - SECONDS)); }
gpu() {  # 拿到锁再跑，最多 HOLD 秒，也不超过还剩的时间。每半秒问一次锁：网络盘上干等着排队，会一直抢不过别人
  local m; m=$(left); [ "$m" -gt "$HOLD" ] && m=$HOLD; [ "$m" -lt 45 ] && return 75
  [ -n "$GPU_RUN" ] && { $GPU_RUN timeout -k 20 "$m" "$@"; return; }
  ( until flock -n 9; do sleep 0.5; done; exec timeout -k 20 "$m" "$@" ) 9<>"$GPU_LOCK"
}
part() {  # 一段计时。退出码 75 是到点让出显卡，接着跑
  local b c=75; while [ $c = 75 ]; do
    b=$(($(left) - 60)); [ $b -gt 560 ] && b=560; [ $b -lt 60 ] && return 75
    gpu python bench/confirm.py "$1" --out "$OUT" --budget $b "${few[@]}" 2>&1 | grep -v --line-buffered 'UserWarning\|warnings.warn'; c=${PIPESTATUS[0]}; echo "$(now) $1，退出码 $c"; [ $c = 75 ] && sleep 2
  done; return $c
}
once() {  # 做成过的不再做；没做成的，下次再跑这条命令会再试，一共最多两回
  [ -e "$OUT/.ok-$1" ] && return 0
  local n; n=$(cat "$OUT/.tries-$1" 2>/dev/null || echo 0); [ "$n" -ge 2 ] && { echo "$(now) $1 试过两回没成，不再试"; return 0; }
  echo $((n + 1)) > "$OUT/.tries-$1"; "${@:2}" && touch "$OUT/.ok-$1"
}
report() { python bench/confirm.py report --out "$OUT" "${few[@]}" > /dev/null && echo "$(now) 汇总在 $OUT/summary.md"; }

# 1. 只编要用的几十个内核，在 CPU 上编，不拿锁。等的时候要点名：光写 wait 会连上面的 tee 一起等
ok=$TRITON_CACHE_DIR/.confirm-$(sha256sum FROZEN.sha256 | cut -c1-12)
if [ ! -e "$ok" ]; then
  pids=(); for i in $(seq 0 $((JOBS - 1))); do nice -n 19 python warm.py judge "$i" "$JOBS" "${few[@]}" 2>&1 | grep '^编不出来\|Error' & pids+=($!); done; wait "${pids[@]}"
  touch "$ok"; echo "$(now) 要用的内核编完了"
fi

# 2. 对错，再计时
once judge gpu python judge/judge.py kernels/rowmajor.py --wrong --out "$OUT/judge.jsonl" ${SMOKE:+--small --quick --dtype float16}; c0=$?; echo "$(now) 对错，退出码 $c0"
part confirm; c1=$?; report

# 3. 整机，只测解码：起服务、换算法的办法和第 2 次开机一样。剩下的时间不够就留给下一次
M=${MODEL:-/workspace/models/Qwen3-8B}; m=$((($(left) - 330) / 60)); [ $m -gt 5 ] && m=5
if [ -e "$OUT/.ok-serve" ]; then c3=0
elif [ ! -s "$M/config.json" ] || [ ! -s "$M/tokenizer.json" ]; then echo "$(now) 模型还没下好（$M），整机先不测"; c3=3
elif [ $m -lt 3 ]; then echo "$(now) 只剩 $(left) 秒，整机留给下一次"; c3=75
else once serve gpu python serve/serve.py --model "$M" --out "$OUT/serve" --table "$LINEAR_TABLE" --best "$(cat sealed/best.txt)" --decode-only --minutes $m ${SERVE_ARGS:-}; c3=$?; echo "$(now) 整机，退出码 $c3"
fi

# 4. 留出组：别的模型的形状。排最后，时间不够先砍它
part other; c2=$?
report; sed -n '/^## 按停手线/,/^## 对错/p' "$OUT/summary.md"
c=0; for x in $c3 $c2 $c1 $c0; do [ "$x" = 0 ] || c=$x; done
echo "#### $(now) 结束，用了 $((SECONDS / 60)) 分 $((SECONDS % 60)) 秒，退出码 $c"
exit $c
