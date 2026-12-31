#!/bin/bash
# 解码参数确认集（PROTOCOL 2026-12-31 05:15）。要在第一次开机之外的机器上跑。用法：flock /workspace/gpu.lock bash confirm.sh
. /workspace/job/cenv.sh
export TRITON_CACHE_DIR=/workspace/lean/tcache
cd /workspace/lean; O=/workspace/out/lean; mkdir -p $O; M=16x8,24x8,40x8,16x2,32x4
python lean_bench.py /workspace/bench/attn-headroom /dev/null --compile --models $M --arms grouped,pr48969,grouped_w2_c32 > $O/compile-C.log 2>&1
python lean_bench.py /workspace/bench/attn-headroom $O/C.jsonl --phase C --models $M --arms grouped,grouped_again,pr48969,grouped_w2_c32 > $O/C.log 2>&1; echo "退出码 $?" >> $O/C.log
