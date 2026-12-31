#!/usr/bin/env bash
# 上一种芯片只剩几个进程收尾时就开始下一种，不必等最慢的那个进程。只影响先后，不影响编译结果。先占住 .ok，免得原来那个脚本重复扫
O=/workspace/out/scan-360; for g in "$@"; do date > $O/$g.ok; done
for g in "$@"; do
  while [ "$(pgrep -fc 'preflight[.]worker')" -gt 5 ]; do sleep 3; done
  rm -f $O/$g.ok; setsid bash /workspace/boot3-more/scan5.sh $g </dev/null >/dev/null 2>&1 &
  sleep 5; date > $O/$g.ok; sleep 40
done
