#!/usr/bin/env bash
# 第二次以后每次开机自动跑的总脚本。上传后由 watch.sh 启动；断了再跑同一条命令会接着做（做完的步骤有 .ok，跳过）。
# 输入只认 /workspace/job 里的包（自带校验码），不依赖上一次开机留下的东西。结果在 /workspace/out/$RUN/。
#   RUN=boot2 bash main.sh
J=$(cd "$(dirname "$0")" && pwd); . "$J/cenv.sh"; W=/workspace; [ -f "$J/run.env" ] && . "$J/run.env"
export RUN=${RUN:-boot2}; O=$W/out/$RUN; mkdir -p "$O/ok"; rm -f "$W/out/DONE"; exec >> "$O/main.log" 2>&1
now() { TZ=Asia/Shanghai date '+%F %T'; }
echo "######## $(now) 开始 $RUN"

step() {  # step 名字 最多几分钟 命令…    成功留 .ok；失败记下来接着做下一步，不拦后面的
  local n=$1 m=$2 t0=$SECONDS rc; shift 2
  [ -e "$O/ok/$n" ] && { echo "$(now) 跳过 $n（做过了）"; return 0; }
  echo "$(now) 开始 $n，最多 $m 分钟"
  timeout -k 30 $((m * 60)) "$@" > "$O/$n.log" 2>&1; rc=$?
  echo "$(now) 结束 $n，退出码 $rc，用了 $(((SECONDS - t0) / 60)) 分 $(((SECONDS - t0) % 60)) 秒"
  [ $rc = 0 ] && touch "$O/ok/$n"; return $rc
}

ident() {  # 这次开机的凭据：和前几次是不是同一次开机、同一块卡
  echo "开机时间 $(uptime -s)  主机启动号 $(cat /proc/sys/kernel/random/boot_id)"
  echo "实例 $(cat "$J/iid" 2>/dev/null)  显卡唯一编号的 sha256 前 16 位 $(rocm-smi --showuniqueid 2>/dev/null | grep -i 'unique id' | sha256sum | cut -c1-16)"
  python - <<'P'
import torch, triton, importlib.metadata as m, platform
p = torch.cuda.get_device_properties(0)
print("显卡", p.name, p.gcnArchName, "核心", p.multi_processor_count, "显存 GB", round(p.total_memory / 2**30, 2))
print("torch", torch.__version__, "triton", triton.__version__, "python", platform.python_version())
for k in ("sglang", "transformers", "amd-aiter"):
    try: print(k, m.version(k))
    except Exception as e: print(k, "没有")
P
  rocm-smi --showdriverversion --showmaxpower --showperflevel 2>/dev/null | grep -E '^GPU|Driver'
}

unpack() {  # 校验码不对就不往下走
  cd "$J" && sha256sum -c SHA256SUMS || return 1
  for f in pack-*.tar.gz; do tar xzf "$f" -C "$W" --no-same-owner || return 1; done   # 包里的目录就是 /workspace 下的目录，直接盖上去
  ls -la "$W"
}

models() {  # 整机首字要用的模型；已经有就只核校验码
  mkdir -p $W/models; local m=Qwen3-8B
  /opt/venv/bin/modelscope download --max-workers 4 --local-dir $W/models/$m Qwen/$m || return 1
  cd $W/models/$m && sha256sum -c "$J/sha256_$m.txt"
}

step ident 3 bash -c "$(declare -f ident); J=$J ident"
step unpack 5 bash -c "$(declare -f unpack); J=$J W=$W RUN=$RUN unpack" || { echo "$(now) 包坏了，停"; date > "$W/out/DONE"; exit 1; }
step models 25 bash -c "$(declare -f models); J=$J W=$W models" & MP=$!

. "$J/plan.sh"      # 上显卡的步骤写在这里，每一步自己拿锁

[ -n "$MP" ] && wait $MP
echo "$(now) 全部跑完"; ls "$O/ok" | tr '\n' ' '; echo
date > "$W/out/DONE"
