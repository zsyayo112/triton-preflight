#!/usr/bin/env bash
# 并发测试跑完以后，接着扫 gfx1100（3.6.0）停下时没做完的几个文件；已经做完的用例预检会跳过
export TZ=Asia/Shanghai; O=/workspace/out/scan-360
until grep -q '结束 conc' /workspace/out/boot3-conc/main.log 2>/dev/null; do sleep 3; done
rm -f $O/gfx1100.ok; exec bash /workspace/boot3-more/scan5.sh gfx1100
