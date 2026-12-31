#!/usr/bin/env bash
# 等并发测试跑完，再用官方镜像所带的 Triton 从头扫五种芯片。上一种芯片剩 9 个进程以内就开始下一种，和 01:58 那节第三遍一样
export TZ=Asia/Shanghai; O=/workspace/out/scan-370amd; mkdir -p $O; W=/workspace/boot3-more/scan-img
until grep -q '结束 conc' /workspace/out/boot3-conc/main.log 2>/dev/null; do sleep 3; done
for g in "$@"; do date > $O/$g.ok; done; first=1
for g in "$@"; do
  while [ $first = 0 ] && [ "$(pgrep -fc 'preflight[.]worker')" -gt 9 ]; do sleep 2; done
  first=0; rm -f $O/$g.ok; setsid bash $W/scan5i.sh $g </dev/null >/dev/null 2>&1 &
  sleep 5; date > $O/$g.ok; sleep 35
done
