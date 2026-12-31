#!/usr/bin/env bash
# 装好一次检查要用的环境。给 action.yml 用，也可以在自己的机器上运行，需要 RUNNER_TEMP 指向一个空目录
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); V=$RUNNER_TEMP/preflight
python3 -m venv "$V/venv"; . "$V/venv/bin/activate"
pip install -q torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -q -r "$HERE/requirements.txt"
[ -d "$SGLANG" ] || pip install -q --no-deps "sglang==$SGLANG"
if [ -n "${OVERLAY:-}" ]; then
  [ ! -d "$SGLANG" ] || { echo "sglang 写目录时不能再用 overlay"; exit 2; }
  cp -r "$OVERLAY/sglang/." "$(python -c 'import importlib.util as u; print(u.find_spec("sglang").submodule_search_locations[0])')/"
fi
cd "$HERE"
for t in ${TRITON//,/ }; do  # 从哪里下载由版本号决定：AMD、PyTorch 和 PyPI 各有各的地址
  read -ra from <<< "$(python -c 'import sys; from preflight.runner import source; print(source(sys.argv[1]))' "$t")"
  pip install -q --no-deps --target "$V/tritons/triton-$t/site" "${from[@]}"
done
