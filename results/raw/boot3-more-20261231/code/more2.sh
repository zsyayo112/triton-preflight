#!/usr/bin/env bash
# 第 3 次开机的补测二：两种改法的真卡实测 → 换模型的完整请求 → GSM8K 全部题 → 图捕获。规则见 PROTOCOL 追加的那一节
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai RUN=boot3 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1; W=/workspace; O=$W/out/boot3-more; mkdir -p $O/ok; exec >> $O/main.log 2>&1
now() { date '+%F %T'; }; LOCK="flock $W/gpu.lock"; L=$W/linear; T=$W/headroom/pkg/attn-headroom; Q=$W/models/Qwen3-8B; M=/root/m/Llama-3.1-8B-Instruct; P=$W/boot3-more
step() { local n=$1 m=$2 t0=$SECONDS rc; shift 2; [ -e $O/ok/$n ] && { echo "$(now) 跳过 $n（做过了）"; return; }; echo "$(now) 开始 $n，最多 $m 分钟"; timeout -k 30 $((m * 60)) "$@" > $O/$n.log 2>&1; rc=$?; echo "$(now) 结束 $n，退出码 $rc，用了 $(((SECONDS - t0) / 60)) 分 $(((SECONDS - t0) % 60)) 秒"; [ $rc = 0 ] && touch $O/ok/$n; return $rc; }
until grep -q '补测一结束' $O/main.log; do sleep 3; done
export TRITON_CACHE_DIR=$W/boot3-cache
step leanfix 8 $LOCK bash $P/leanfix/run.sh $O/leanfix
for i in $(seq 1 120); do pgrep -f 'modelscope download' > /dev/null || break; sleep 5; done
if (cd $M && sha256sum -c $P/sha256_Llama-3.1-8B-Instruct.txt > $O/llama-sha.log 2>&1); then
  step both-llama 17 $LOCK python $W/both/both.py --attn $T --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $M --layers 32 --out $O/both-llama
else echo "$(now) Llama 的文件没下全或校验码不对，先不测"; fi
step acc-full 72 $LOCK python $W/acc/acc.py --attn $T --linear $L --model $Q --out $O/acc-full --n 1319 --minutes 62
export OUT=$O/graph SERVER_ARGS="--cuda-graph-backend-decode full"; step graph 14 $LOCK bash $W/graph-try/run.sh; unset OUT SERVER_ARGS
echo "$(now) 补测二结束"
