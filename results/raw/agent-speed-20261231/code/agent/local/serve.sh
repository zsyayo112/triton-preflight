#!/usr/bin/env bash
# 起模型服务，只听本机 127.0.0.1，OpenAI 格式。前台跑，Ctrl-C 停。
#   bash serve.sh /workspace/engine/llama-server /var/tmp/models
# 环境变量：PORT 端口（默认 8080）；SLOTS 同时答几个（默认 4，每个 64K 上下文）。
# n-gram 表（第二个文件，21.8 GB）留在主内存，按需映射；其余都进显存。
set -eu
SLOTS=${SLOTS:-4}
exec "$1" -m "$2/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf" --alias Qwen4-35B-A3B-UD-Q6_K --host 127.0.0.1 --port "${PORT:-8080}" \
  -ngl 999 -c $((65536 * SLOTS)) -np "$SLOTS" -t 6 --cache-ram 0 --top-k 20 --min-p 0 --no-ui
