#!/usr/bin/env bash
# 补测 --enable-deterministic-inference 的那条核。规矩写在 det.py 开头。
#   bash run.sh 只确认包的目录 结果目录        显卡锁由外面拿，这里不抢。整步不到 5 分钟
# 退出码 0 = 三档都测成了，2 = 只确认包和定稿的不一样、没测，75 = 有没测成的，看结果目录里的 summary.md
[ $# = 2 ] || { sed -n 2,4p "$0"; exit 2; }
LINEAR=$(cd "$1" 2>/dev/null && pwd) || { echo "没有 $1"; exit 2; }; mkdir -p "$2"; OUT=$(cd "$2" && pwd)
cd "$(dirname "$(readlink -f "$0")")" || exit 1
python -c 'import triton' 2>/dev/null || . /workspace/job/cenv.sh
export LINEAR PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
[ -s "$LINEAR/sealed/SEAL.sha256" ] && (cd "$LINEAR" && sha256sum -c --quiet FROZEN.sha256) && (cd "$LINEAR/sealed" && sha256sum -c --quiet SEAL.sha256) || { echo "只确认包和定稿的不一样，不测"; exit 2; }
echo "定稿 $(sha256sum "$LINEAR/FROZEN.sha256" | cut -c1-12)，封存 $(sha256sum "$LINEAR/sealed/SEAL.sha256" | cut -c1-12)，det.py $(sha256sum det.py | cut -c1-12)"
timeout -k 10 "${LIMIT:-240}" python det.py --out "$OUT" ${ARGS:-} 2>&1 | grep -v --line-buffered 'UserWarning\|warnings.warn\|preferred_blas_library'; c=${PIPESTATUS[0]}
[ -s "$OUT/summary.md" ] || printf '# 补测：--enable-deterministic-inference 的那条核\n\n没测成，退出码 %s。测到一半的数在 det.jsonl，按规矩写「没测」。\n' "$c" > "$OUT/summary.md"
exit "$c"
