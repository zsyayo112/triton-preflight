#!/usr/bin/env bash
# W7900 上行数很少时的线性层。规则和停手线在 PROTOCOL.md「线性层」一节。
#   bash linear/run.sh        断了、没跑完，都是再跑同一条命令，接着做；做过的不重做
# 次序：开关和垫行 → 对错（连故意写错的） → 扫启动参数 → 最好的几组和对手放在一起测 → 整机。前面的先出数，后面没跑完也能下结论
# 自带一切，不联网。编译在 CPU 上做，不拿锁；用显卡时自己拿锁，一次不到 12 分钟，两段之间放开让别人先用
# 结果在 $OUT：summary.md 汇总，*.jsonl 原始记录，table.json 选出来的启动参数，run.log 经过。退出码 0 = 全部做完
set -o pipefail
cd "$(dirname "$(readlink -f "$0")")" || exit 1
python -c 'import triton' 2>/dev/null || . ./cenv.sh
OUT=${OUT:-/workspace/out/${RUN:-linear}/linear}; GPU_LOCK=${GPU_LOCK:-/workspace/gpu.lock}; JOBS=${JOBS:-14}; SMOKE=${SMOKE:-}
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$PWD/cache} WV_DIR=${WV_DIR:-$OUT/wv}
mkdir -p "$OUT" "$TRITON_CACHE_DIR"
exec > >(tee -a "$OUT/run.log") 2>&1
now() { TZ=Asia/Shanghai date '+%F %T'; }
echo "#### $(now) 开始"
sha256sum -c --quiet FROZEN.sha256 || { echo "文件和定稿的不一样，不测"; exit 2; }
few=(); [ -n "$SMOKE" ] && few=(--smoke --dtype float16)   # 冒烟：小形状、fp16，只看走不走得通

gpu() {  # 拿到锁再跑。每半秒问一次：网络盘上干等着排队，会一直抢不过别人
  [ -n "$GPU_RUN" ] && { $GPU_RUN timeout -k 20 700 "$@"; return; }
  ( until flock -n 9; do sleep 0.5; done; exec timeout -k 20 700 "$@" ) 9<>"$GPU_LOCK"
}
part() {  # 一段。退出码 75 是到点让出显卡，接着跑
  local i c; for i in 1 2 3 4 5; do gpu python bench/bench.py "$@" --out "$OUT" --budget "${BUDGET:-560}" "${few[@]}" 2>&1 | grep -v --line-buffered 'UserWarning\|warnings.warn'; c=${PIPESTATUS[0]}; echo "$(now) $1 第 $i 次，退出码 $c"; [ $c = 75 ] || return $c; sleep 2; done; return $c
}
warm() {  # 编一批内核。等的时候要点名：光写 wait 会连上面的 tee 一起等
  local ok=$TRITON_CACHE_DIR/.linear-$1-$(sha256sum FROZEN.sha256 | cut -c1-12) pids=() i n=$2; [ -e "$ok" ] && return
  for i in $(seq 0 $((n - 1))); do nice -n 19 python warm.py "$1" "$i" "$n" "${few[@]}" 2>&1 | grep '^judge\|^sweep\|^编不出来\|Error' & pids+=($!); done; wait "${pids[@]}"
  touch "$ok"; echo "$(now) $1 要用的内核编完了"
}
once() { [ -e "$OUT/.ok-$1" ] && return 0; "${@:2}" && touch "$OUT/.ok-$1"; }
stamp() { cat kernels/*.py judge/*.py "$@" 2>/dev/null | sha256sum | cut -c1-8; }  # 内核、裁判、启动参数表有一样换了，就重新查对错

# 1. 不写新核能到哪。ROCBLAS_USE_HIPBLASLT 只在进程启动时读一次，所以三种各开一个进程
part switch
for v in 1 0; do ROCBLAS_USE_HIPBLASLT=$v part switch; done
python bench/bench.py env --out "$OUT" "${few[@]}" | tee "$OUT/env.sh"; . "$OUT/env.sh"
python bench/bench.py report --out "$OUT" "${few[@]}" > /dev/null && echo "$(now) 开关这一段的汇总出了"

# 2. 对错。扫参要用的内核和 wvSplitK 趁这时候在 CPU 上编；wvSplitK 编得慢，第 3 步扫完了再等它
warm judge "$JOBS"
( warm sweep "$((JOBS > 4 ? JOBS - 2 : JOBS))" ) & w1=$!
( bash kernels/wv/build.sh "$WV_DIR" ) & w2=$!
once "judge-$(stamp)" gpu python judge/judge.py kernels/rowmajor.py --wrong --out "$OUT/judge.jsonl" ${SMOKE:+--small --quick --dtype float16} || echo "$(now) 裁判没全过，看上面"
wait $w1

# 3. 扫启动参数，再把最好的两组和对手放在一起测
part sweep; wait $w2; part final; c=$?
[ -s "$OUT/table.json" ] && LINEAR_TABLE=$OUT/table.json once "table-$(stamp "$OUT/table.json")" gpu python judge/judge.py kernels/rowmajor.py --out "$OUT/judge.jsonl" ${SMOKE:+--small --quick --dtype float16}
python bench/bench.py report --out "$OUT" "${few[@]}" > /dev/null && echo "$(now) 汇总在 $OUT/summary.md"
grep -A3 '^## 按停手线' "$OUT/summary.md"

# 4. 整机：同一个服务里原样、只改设置、新核轮流测。模型是总脚本下好的；没下好、没起来，下次再跑这条命令会补，最多试两回
M=${MODEL:-/workspace/models/Qwen3-8B}; tries=$(cat "$OUT/.serve-tries" 2>/dev/null || echo 0)
if [ $c = 0 ] && [ -s "$OUT/table.json" ] && [ ! -e "$OUT/.ok-serve" ] && [ "$tries" -lt 2 ]; then
  if [ -s "$M/config.json" ] && [ -s "$M/tokenizer.json" ]; then
    echo $((tries + 1)) > "$OUT/.serve-tries"
    once serve gpu python serve/serve.py --model "$M" --out "$OUT/serve" --table "$OUT/table.json" --best "$(cat "$OUT/best.txt" 2>/dev/null || echo 垫行)" ${SERVE_ARGS:-}; c=$?; echo "$(now) 整机，退出码 $c"
  else echo "$(now) 模型还没下好（$M），整机先不测"; c=3; fi
fi
[ -s "$OUT/serve/serve.md" ] && cat "$OUT/serve/serve.md" >> "$OUT/summary.md"
echo "#### $(now) 结束，退出码 $c"
exit $c
