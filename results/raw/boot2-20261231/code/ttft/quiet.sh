#!/bin/bash
# 跑一条命令，期间让同机的内核扫描停着，跑完马上让它们接着跑：bash quiet.sh 命令 参数…
# 只停这几种进程：工作目录在 /var/tmp/preflight* 下面的 python -m preflight run 和 devscan.sh，还有它们开出来的 python -m preflight.worker。别的一概不碰，别人自己跑的 preflight 也不碰。
# 一定会恢复：自己退出（正常、出错、被终止）时恢复一遍；另有一个脱离出去的看门进程，发现这边没了，或者满 QUIET_MAX 秒，替它恢复。
MAX=${QUIET_MAX:-1800} ROOT=${QUIET_ROOT:-/var/tmp/preflight}

kind() {  # 看命令行是哪一种：run、worker、devscan，都不是就没有输出
  local c=()
  mapfile -d '' c < "/proc/$1/cmdline" 2>/dev/null
  case "${c[0]##*/} ${c[1]##*/} ${c[2]} ${c[3]}" in
    python*" -m preflight run") echo run ;;
    python*" -m preflight.worker "*) echo worker ;;
    "bash devscan.sh "*) echo devscan ;;
  esac
}
ours() {  # 这个进程号要不要停
  case "$(kind "$1" 2>/dev/null)" in
    run|devscan) [[ $(readlink "/proc/$1/cwd" 2>/dev/null) == "$ROOT"* ]] ;;
    worker) ours "$(ps -o ppid= -p "$1" | tr -d ' ')" ;;  # 工作进程的目录是 /tmp，看它是谁开的
    *) return 1 ;;
  esac
}
hush() {  # 没停的都停下，记到单子上
  local p
  for p in $(pgrep -f 'preflight|devscan'); do
    ours "$p" && [[ $(ps -o stat= -p "$p") != [TZ]* ]] && kill -STOP "$p" 2>/dev/null && echo "$p" >> "$LIST"
  done
}
wake() {  # 单子上的都接着跑
  local p n=0
  for p in $(sort -un "$LIST" 2>/dev/null); do [ -n "$(kind "$p" 2>/dev/null)" ] && kill -CONT "$p" 2>/dev/null && n=$((n + 1)); done
  echo "$(date +%T) 恢复了 $n 个扫描进程"
}

drop() { local f; for f in /proc/$BASHPID/fd/*; do f=${f##*/}; [ "$f" -gt 2 ] && [ "$f" != 255 ] && eval "exec $f>&-"; done 2>/dev/null; }  # 不占着外面 flock 传进来的锁

if [ "$1" = --watch ]; then  # 看门：$2 是主进程，$3 是单子
  drop; LIST=$3
  while kill -0 "$2" 2>/dev/null && [ $SECONDS -lt "$MAX" ]; do sleep 1; done
  wake; sleep 4; wake  # 主进程死的那一刻，下面的巡查可能刚好又停了一个，再恢复一遍
  kill -0 "$2" 2>/dev/null || rm -f "$LIST"
  exit
fi

LIST=/tmp/quiet.$$; : > "$LIST"
setsid bash "$(readlink -f "$0")" --watch $$ "$LIST" > /dev/null 2>&1 < /dev/null &
kid= sweep=
tree() { local p; for p in $(pgrep -P "$1"); do tree "$p"; echo "$p"; done; }  # 它的子子孙孙
end() {
  trap - EXIT INT TERM HUP
  [ -n "$sweep" ] && kill "$sweep" 2>/dev/null
  [ -n "$kid" ] && kill $(tree "$kid") "$kid" 2>/dev/null && wait "$kid"
  wake; rm -f "$LIST"; exit "$1"
}
trap 'end $?' EXIT
trap 'end 143' INT TERM HUP
hush; sleep 0.3; hush
echo "$(date +%T) 停了 $(sort -un "$LIST" | wc -l) 个扫描进程"
(drop; while sleep 3 && kill -0 $$ 2>/dev/null && [ $SECONDS -lt "$MAX" ]; do hush; done) &  # 巡查：期间新冒出来的也停下。主进程没了就不再管
sweep=$!
"$@" &
kid=$!
wait $kid; rc=$?; kid=
end $rc
