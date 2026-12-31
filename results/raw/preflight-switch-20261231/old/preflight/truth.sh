#!/bin/bash
# 真卡核对，一条命令：bash run.sh [结果目录] [别的参数]
#   bash run.sh /workspace/preflight-truth              全跑。随时可以停，再跑一遍就是接着跑
#   bash run.sh /workspace/preflight-truth --smoke      先花几分钟查流程通不通
#   bash run.sh /workspace/preflight-truth --minutes 60 到点自己停
#   EXTRA_TRITON=3.9.0 bash run.sh ...                  机器自带的 Triton 跑完，再装一份别的版本到单独目录接着跑
# 看结果：结果目录里的 compare-<Triton 版本>.md，每分钟重写一次。
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-/workspace/preflight-truth}; shift
mkdir -p "$out"
export PYTHONPATH=$here:$PYTHONPATH PREFLIGHT_CACHE=${PREFLIGHT_CACHE:-/var/tmp/preflight-cache} PYTHONUNBUFFERED=1
export SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0  # 有的镜像会在启动 Python 时给 SGLang 打补丁，关掉：要查的是原版
cd "$here" || exit 2
# 镜像里的 SGLang 比包里的旧，缺的纯依赖装到单独目录，不动镜像自带的环境
extra=$PREFLIGHT_CACHE/extra; export PYTHONPATH=$PYTHONPATH:$extra
for m in meteorjson; do python3 -c "import $m" 2>/dev/null || python3 -m pip install -q --no-deps --no-cache-dir --target "$extra" $m; done
go() {
  setsid python3 -m preflight truth --out "$out" --tests-root "$here/test/registered" --sgl "${SGL:-$here/sglang}" "$@" > >(tee -a "$out/screen.txt") 2>&1 &
  p=$!; trap 'kill -TERM -$p; exit 130' INT TERM; wait $p
}
go "$@"
for v in $EXTRA_TRITON; do
  site=$PREFLIGHT_CACHE/triton-$v/site
  [ -f "$site/triton/__init__.py" ] || python3 -m pip install --no-deps --no-cache-dir --target "$site" "triton==$v" || continue
  go --triton "$v" "$@"
done
