#!/usr/bin/env bash
# 单独编译 vLLM 的 wvSplitK，用于在同一张卡上比较。用法：bash wv/build.sh 输出目录。已经编译过就直接退出
# 需要 ROCm 的 hipcc。环境变量 ARCH 指定芯片，默认 gfx1100；编译日志在 输出目录/build.log
out=$(mkdir -p "${1:?输出目录}" && cd "$1" && pwd); so=$out/wvsplitk.so
cd "$(dirname "$(readlink -f "$0")")" || exit 1
[ -e "$so" ] && exit 0
cc=$(command -v hipcc || ls /opt/rocm*/bin/hipcc 2>/dev/null | head -1)
[ -n "$cc" ] || { echo "没有找到 hipcc，wvSplitK 无法参与比较"; exit 1; }
t0=$SECONDS
nice -n 19 timeout 1200 "$cc" -O3 -std=c++17 -fPIC -shared --offload-arch="${ARCH:-gfx1100}" -x hip wvsplitk.hip -o "$so.tmp" > "$out/build.log" 2>&1 && mv "$so.tmp" "$so" \
  && echo "wvSplitK 编译完成，用了 $((SECONDS - t0)) 秒" || { echo "wvSplitK 编译失败：$(grep -m1 'error' "$out/build.log" | cut -c1-200)"; exit 1; }
