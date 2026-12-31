# 第 4 次开机：只重测第 3 次开机只量过一次的几项（规则见 PROTOCOL 2026-12-31 23:49 那节第五项、2027-01-01 01:58 那节第三项）。由 main.sh 读进来，每一步自己拿锁。
# 用的都是云盘上原来的包，程序一个字不改；结果只写 /workspace/out/$RUN/，开跑前先确认这个目录里没有旧结果，免得又被跳过。
export TRITON_CACHE_DIR=/root/tcache-$RUN; mkdir -p "$TRITON_CACHE_DIR" /root/m
LOCK="flock $W/gpu.lock"; L=$W/linear; T=$W/headroom/pkg/attn-headroom; Q=$W/models/Qwen3-8B; ML=/root/m/Llama-3.1-8B-Instruct; P=$W/boot3-more
echo "$(now) 开跑前的结果目录：$(cd "$O" && ls | tr '\n' ' ')"; for x in both both-llama linear-det health leanfix acc conc dispatch dispatch-no-overlap dispatch-after-prefill both-no-overlap both-after-prefill graph; do [ ! -e "$O/$x" ] || { echo "$(now) $x 已经有旧结果，停"; date > "$W/out/DONE"; exit 1; }; done
(cd "$L" && sha256sum -c --quiet FROZEN.sha256 && cd sealed && sha256sum -c --quiet SEAL.sha256) || { echo "$(now) linear 包和定稿的不一样，停"; date > "$W/out/DONE"; exit 1; }
(/opt/venv/bin/modelscope download --max-workers 4 --local-dir $ML --exclude "original/*" --model LLM-Research/Meta-Llama-3.1-8B-Instruct > "$O/llama-dl.log" 2>&1) & LP=$!
# 读一次显卡报的代号，核对五种芯片那一页里「RDNA 3 的 major 是 11」这句推断。不占显卡，几秒钟
python -c "import json,torch; print(json.dumps(dict(capability=list(torch.cuda.get_device_capability(0)), name=torch.cuda.get_device_name(0), gcn=getattr(torch.cuda.get_device_properties(0),'gcnArchName',None), torch=torch.__version__)))" > "$O/capability.json" 2> "$O/capability.err"; echo "$(now) 显卡代号 $(cat "$O/capability.json")"
wait $MP; MP=
step both 16 $LOCK python $W/both/both.py --attn $T --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $Q --out $O/both
wait $LP
if (cd $ML && sha256sum -c $P/sha256_Llama-3.1-8B-Instruct.txt > $O/llama-sha.log 2>&1); then
  step both-llama 17 $LOCK python $W/both/both.py --attn $T --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $ML --layers 32 --out $O/both-llama
else echo "$(now) Llama 的文件没下全或校验码不对，不测"; fi
step linear-det 6 $LOCK bash $W/linear-det/run.sh "$L" "$O/linear-det"
step health 4 $LOCK bash -c "mkdir -p '$O/health' && cd '$T' && python health.py --out '$O/health/health.json'"
step leanfix 8 $LOCK bash $P/leanfix/run.sh $O/leanfix
step acc 15 $LOCK python $W/acc/acc.py --attn $T --linear $L --model $Q --out $O/acc --minutes 11
C=(--attn $T --linear $L --table $L/sealed/table.json --best "$(cat $L/sealed/best.txt)" --model $Q)
step conc 14 $LOCK python $P/conc/conc.py --both $W/both/both.py "${C[@]}" --out $O/conc
step dispatch 8 $LOCK python $P/dispatch/dispatch.py --both $W/both/both.py "${C[@]}" --out $O/dispatch
step dispatch-no-overlap 8 $LOCK python $P/dispatch/dispatch.py --both $W/both/both.py "${C[@]}" --server-args=--disable-overlap-schedule --out $O/dispatch-no-overlap
step both-no-overlap 12 $LOCK python $W/both/both.py "${C[@]}" --server-args=--disable-overlap-schedule --out $O/both-no-overlap
early() {  # 只在预填充之后先返回结果：插件只装给这一步，计数留在结果目录里
  local n=$1 m=$2 c=/dev/shm/after_prefill_$1.bin; shift 2; python -c "import numpy as np,sys; np.zeros(1,dtype=np.int64).tofile(sys.argv[1])" $c
  PYTHONPATH=$P/after-prefill/plugin:$PYTHONPATH AFTER_PREFILL=1 AFTER_PREFILL_COUNT=$c step $n $m $LOCK "$@" --out $O/$n; mkdir -p $O/$n; cp $c $O/$n/count.bin
  echo "$(now) $n 的插件起作用 $(python -c "import numpy as np,sys; print(int(np.fromfile(sys.argv[1],dtype=np.int64)[0]))" $c) 次"; }
early dispatch-after-prefill 8 python $P/dispatch/dispatch.py --both $W/both/both.py "${C[@]}"
early both-after-prefill 12 python $W/both/both.py "${C[@]}"
if [ -f $W/graph-works ]; then export OUT=$O/graph SERVER_ARGS="--cuda-graph-backend-decode full"; step graph 14 $LOCK bash $W/graph-try/run.sh; unset OUT SERVER_ARGS; else echo "$(now) 第 3 次开机图捕获没有开成，这次不测"; fi
true
