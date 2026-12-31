#!/usr/bin/env bash
# 真模型的入口：在这个子进程里载入密钥，再把参数原样交给 loop.py（AGENT_MAIN=race.py 就是提速题）。例如：bash agent/run.sh all --times 3
# 模型跑在自己的卡上时：AGENT_BASE_URL=http://127.0.0.1:8080/v1 AGENT_MODEL=名字 bash agent/run.sh all --times 3 --jobs 4
# 密钥文件里只认 AGENT_API_KEY=... 这一行。只读出来，不执行它，不打印，不拷贝；回放用不着，不读。
{ set +x; } 2>/dev/null
set -eu
export AGENT_BASE_URL=${AGENT_BASE_URL:-https://api-inference.modelscope.cn/v1} AGENT_MODEL=${AGENT_MODEL:-moonshotai/Kimi-K3.1-Pro}
F=${AGENT_KEY_FILE:-$HOME/.config/triton-preflight/agent.env}
case " $AGENT_BASE_URL $* " in
*" --replay "*) unset AGENT_API_KEY;;
" http://127.0.0.1:"*|" http://localhost:"*) export AGENT_API_KEY=own-server-$(od -An -tx1 -N16 /dev/urandom | tr -d ' \n');;  # 自己起的服务不要密钥，真密钥不读也不发。占位的要长、要随机：落盘前会从正文里抹掉它，不能撞上代码
*)
  if [ -z "${AGENT_API_KEY:-}" ] && [ -f "$F" ]; then
    [ "$(stat -c %a "$F")" = 600 ] || { echo "密钥文件别人也能读，先执行：chmod 600 '$F'" >&2; exit 2; }
    while IFS= read -r line || [ -n "$line" ]; do case $line in AGENT_API_KEY=*) export AGENT_API_KEY="${line#*=}";; esac; done < "$F"
  fi;;
esac
exec "${PYTHON:-python3}" "$(dirname "$0")/${AGENT_MAIN:-loop.py}" "$@"
