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
[ -f "$W/linear/run.sh" ] && step linear 55 bash "$W/linear/run.sh"

# 8. AMD 自家的 aiter 后端在这张卡上起不起得来，只试一次，只在第 2 次开机。可能卡住显卡，放最后。目录要和第 2 步同一个：脚本会先补没测完的格子，换新目录就得先花 8 分钟
[ "$RUN" = boot2 ] && [ -e "$O/ok/ttft" ] && step aiter 9 bash -c 'cd /workspace/headroom && NAME=ttft-'"$RUN"' AITER=1 GO=1 bash ttft.sh'
true
