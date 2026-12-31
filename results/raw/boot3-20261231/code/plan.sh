# 上显卡的步骤，由 main.sh 读进来。每一步自己拿锁；先做最要紧的，后面的没做完也不影响前面的结论。
# 时间到了（main.sh 没有总限时，靠看门狗），没跑到的步骤写进 main.log，下一次开机再补。
# run.env 里要有：RUN（boot2 / boot3）、SPEED_CMD（定稿块表复测）、ARMS（定稿目录名）；RACE_CMD 可以没有。
export TRITON_CACHE_DIR=$W/$RUN-cache; mkdir -p "$TRITON_CACHE_DIR"
LOCK="flock $W/gpu.lock"

# 1. 定稿块表复测：A 组对外要报的格，B 组挑块时没碰过的格（规则见 PROTOCOL「块表定稿」一节）
step speed 75 bash -c "$SPEED_CMD"

# 2. 整机首字：三格，每格自己拿锁、自己起服务。要等模型下好
wait $MP; MP=
step ttft 45 bash -c 'cd /workspace/headroom && NAME=ttft-'"$RUN"' DRAFT= SAY= GO=1 bash ttft.sh'

# 3. 解码参数确认集（规则见 PROTOCOL 05:15）
step decode 40 $LOCK bash $W/lean/confirm.sh

# 4. 提速题：模型交上来的候选，换一次开机再测一遍（PROTOCOL 08:01 第 13 条）
[ -n "${RACE_CMD:-}" ] && step race 25 bash -c "$RACE_CMD"

# 5. 提速题第 1 次第 9 轮那版，反复重放（PROTOCOL 15:48、15:56、16:01）。只在第 2 次开机跑
[ "$RUN" = boot2 ] && step r9replay 15 bash "$W/r9replay/run.sh" "$W/r9replay/raw" "$O/r9replay"

# 6. 前面到点没做完的，再给一次机会（两条命令都会接着做，测过的不重测）
[ -e "$O/ok/speed" ] || step speed_more 30 bash -c "$SPEED_CMD"
[ -e "$O/ok/ttft" ] || step ttft_more 20 bash -c 'cd /workspace/headroom && NAME=ttft-'"$RUN"' DRAFT= SAY= GO=1 bash ttft.sh'

# 7. 小批次线性层，支线，排在主线后面（规则见 PROTOCOL 15:04、15:46；run.sh 断了会接着做）
# 第 3 次只认带 sealed/ 的「只确认」包：/workspace 是网络盘，第 2 次的旧包可能还留在上面
[ -f "$W/linear/run.sh" ] && { [ "$RUN" = boot2 ] || [ -f "$W/linear/sealed/SEAL.sha256" ]; } && step linear 55 bash "$W/linear/run.sh"

# 9.（写在 8 前面，因为 8 只在第 2 次开机跑）下面五步只在第 3 次开机跑，都排在所有正式步骤之后，都不参与停手线的主线部分（规则见 PROTOCOL 18:37 那节和它后面那节）
if [ "$RUN" = boot3 ] && [ -f "$W/linear/sealed/SEAL.sha256" ]; then
  L=$W/linear; M=$W/models/Qwen3-8B
  # 9〇. 在这块卡上量一遍硬件上限（显存带宽、矩阵乘、普通乘加），一两分钟
  [ -f "$W/headroom/pkg/attn-headroom/health.py" ] && step health 4 $LOCK bash -c "mkdir -p '$O/health' && cd '$W/headroom/pkg/attn-headroom' && python health.py --out '$O/health/health.json'"
  # 9a. 线性层补一条对照：SGLang 自带的确定性推理开关，只量单层
  [ -f "$W/linear-det/run.sh" ] && step linear-det 6 $LOCK bash "$W/linear-det/run.sh" "$L" "$O/linear-det"
  # 9b. 两项改动放进同一个服务，量完整的请求
  [ -f "$W/both/both.py" ] && step both 16 $LOCK python "$W/both/both.py" --attn "$W/headroom/pkg/attn-headroom" --linear "$L" --table "$L/sealed/table.json" --best "$(cat "$L/sealed/best.txt")" --model "$M" --out "$O/both"
  # 9c. 同样 200 道 GSM8K，原样、两项都换、原样再测各答一遍，比答对几道
  [ -f "$W/acc/acc.py" ] && step acc 15 $LOCK python "$W/acc/acc.py" --attn "$W/headroom/pkg/attn-headroom" --linear "$L" --model "$M" --out "$O/acc" --minutes 11
  # 9d. 探索：开着解码图捕获，线性层三种走法各起一次服务。可能卡死，放最后
  [ -f "$W/graph-try/run.sh" ] && step graph 13 $LOCK bash "$W/graph-try/run.sh"
fi

# 8. AMD 自家的 aiter 后端在这张卡上起不起得来，只试一次，只在第 2 次开机。可能卡住显卡，放最后。目录要和第 2 步同一个：脚本会先补没测完的格子，换新目录就得先花 8 分钟
[ "$RUN" = boot2 ] && [ -e "$O/ok/ttft" ] && step aiter 9 bash -c 'cd /workspace/headroom && NAME=ttft-'"$RUN"' AITER=1 GO=1 bash ttft.sh'
true
