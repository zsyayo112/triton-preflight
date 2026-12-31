#!/usr/bin/env bash
# 单独编 vLLM 的 wvSplitK。用法: build.sh 放库的目录。编过了就不再编；编不出来写明原因，不影响别的
cd "$(dirname "$(readlink -f "$0")")" || exit 1
out=$1; so=$out/wvsplitk.so; mkdir -p "$out"
[ -e "$so" ] && exit 0
cc=$(command -v hipcc || ls /opt/rocm*/bin/hipcc 2>/dev/null | head -1)
[ -n "$cc" ] || { echo "没有 hipcc，wvSplitK 没能同卡比"; exit 1; }
t0=$SECONDS
nice -n 19 timeout 1200 "$cc" -O3 -std=c++17 -fPIC -shared --offload-arch="${ARCH:-gfx1100}" -x hip wvsplitk.hip -o "$so.tmp" > "$out/build.log" 2>&1 && mv "$so.tmp" "$so" \
  && echo "wvSplitK 编好了，用了 $((SECONDS - t0)) 秒" || { echo "wvSplitK 没编出来，没能同卡比：$(grep -m1 'error' "$out/build.log" | cut -c1-200)"; exit 1; }
