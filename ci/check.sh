#!/usr/bin/env bash
# 每种显卡一个进程，同时检查；再把记录写成结果表
set -uo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); V=$RUNNER_TEMP/preflight; OUT=$V/out; mkdir -p "$OUT"; . "$V/venv/bin/activate"
export PREFLIGHT_TRITON_DIR=$V/tritons PYTHONPATH=$HERE; start=$SECONDS; sgl=(); [ ! -d "$SGLANG" ] || sgl=(--sgl "$SGLANG"); files=()
read -ra tests <<< "$TESTS"
for g in ${GPUS//,/ }; do
  files+=("$OUT/$g.jsonl")
  python -m preflight run --gpu "$g" --triton "$TRITON" "${sgl[@]}" --tests "${tests[@]}" --jobs 1 --out "$OUT/$g.jsonl" > "$OUT/$g.txt" 2>&1 &
done
wait
for g in ${GPUS//,/ }; do echo "::group::$g"; cat "$OUT/$g.txt"; echo "::endgroup::"; done
python "$HERE/ci/gpu_check.py" "${files[@]}" --out "$V/comment.md" --lang "$OUT_LANG" --seconds $((SECONDS - start)) --fix --annotate "${sgl[@]}"; code=$?
[ -s "$V/comment.md" ] || { echo "没有生成结果表"; code=2; }
cat "$V/comment.md" >> "${GITHUB_STEP_SUMMARY:-/dev/stdout}"
echo "code=$code" >> "${GITHUB_OUTPUT:-/dev/stdout}"
