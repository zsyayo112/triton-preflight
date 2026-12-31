#!/usr/bin/env bash
# 两种改法的真卡实测。用法: bash run.sh <结果目录>
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai TRITON_CACHE_DIR=/workspace/lean/tcache PYTHONDONTWRITEBYTECODE=1
H=$(cd "$(dirname "$0")" && pwd); O=${1:?结果目录}; mkdir -p "$O"; cd /workspace/lean; A=grouped,grouped_again,lean_orig,lean_n128_w8_x1,lean_s1
python $H/lean_fix.py /workspace/lean/lean_bench.py /workspace/bench/attn-headroom /dev/null --compile --arms $A > "$O/compile.log" 2>&1
python $H/lean_fix.py /workspace/lean/lean_bench.py /workspace/bench/attn-headroom "$O/leanfix.jsonl" --phase A --arms $A > "$O/run.log" 2>&1; echo "退出码 $?" >> "$O/run.log"
