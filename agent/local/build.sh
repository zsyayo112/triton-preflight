#!/usr/bin/env bash
# 用本机的 ROCm 编 llama.cpp 的 llama-server。源码是官方稳定版 v1.2.0，按提交号核对。只编译，不用显卡。
#   nice -n 19 bash build.sh /workspace/engine      编好的程序：/workspace/engine/llama-server
# 官方不发 ROCm 的 Linux 包，所以自己编。编译目录放 BUILD_DIR（默认 /var/tmp/llama-build），编完可以删。
set -eu
TO=$(mkdir -p "$1" && cd "$1" && pwd); TAG=v1.2.0; COMMIT=7b923e60af99239b876f33c192b736623ab573cf; W=${BUILD_DIR:-/var/tmp/llama-build}
mkdir -p "$W"; cd "$W"
[ -d src ] || git clone -q --depth 1 -b "$TAG" https://github.com/ggml-org/llama.cpp src
[ "$(git -C src rev-parse HEAD)" = "$COMMIT" ] || { echo "源码的提交号对不上，停"; exit 1; }
if ! command -v cmake > /dev/null; then  # 没有 cmake 就装到编译目录里，不动系统
  [ -d py ] || python3 -m pip install -q --no-deps --target py cmake==4.5.2
  export PYTHONPATH="$W/py" PATH="$W/py/bin:$PATH"
fi
# 静态链接，只出一个文件（HIP 那部分不是 PIE，链接要加 -no-pie）；不按本机 CPU 调优，换一台机器也能跑；网页界面和联网下载都不要
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S src -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DGGML_HIP=ON -DGPU_TARGETS="${GPU_TARGETS:-gfx1100}" -DGGML_NATIVE=OFF -DCMAKE_EXE_LINKER_FLAGS=-no-pie \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_IS_DEV=OFF > cmake.log 2>&1 || { tail -30 cmake.log; exit 1; }
cmake --build build --target llama-server -j "${JOBS:-6}" > make.log 2>&1 || { grep -m5 -A5 "error" make.log; tail -15 make.log; exit 1; }
cp build/bin/llama-server "$TO/llama-server"; "$TO/llama-server" --version 2>&1 | tail -3; sha256sum "$TO/llama-server" | tee "$TO/llama-server.sha256"
