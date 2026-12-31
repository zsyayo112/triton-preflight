#!/usr/bin/env bash
# 停下正在跑的扫描，旧结果改名留着，换上「看不到 aiter」的环境从头扫。上一种芯片剩 9 个进程以内就开始下一种
pkill -f 'scan-nex[t]'; pkill -f 'scan5[.]sh'; pkill -f 'prefligh[t][. ]'; sleep 2; pkill -9 -f 'prefligh[t][. ]'; O=/workspace/out/scan-360; C=/var/tmp/preflight-cache
[ -d $O ] && mv $O ${O}-void2; mkdir -p $O $C/extra; cp /workspace/boot3-more/no-aiter/sitecustomize.py $C/extra/
for g in "$@"; do date > $O/$g.ok; done; first=1
for g in "$@"; do
  while [ $first = 0 ] && [ "$(pgrep -fc 'preflight[.]worker')" -gt 9 ]; do sleep 2; done
  first=0; rm -f $O/$g.ok; setsid bash /workspace/boot3-more/scan5.sh $g </dev/null >/dev/null 2>&1 &
  sleep 5; date > $O/$g.ok; sleep 35
done
