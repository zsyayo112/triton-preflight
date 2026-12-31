#!/usr/bin/env bash
# 第 5 次开机时用云主机的处理器（不碰显卡）把 SGLang 1.0.1 自带的内核测试面向 gfx1151 和 gfx1100 各编一遍，Triton 用公开发布的 3.9.0。
# 规则见 PROTOCOL.md 2027-01-01 04:35 那节和后面的补记。最慢的 test_triton_sparse_mla_hip.py 单独做：先按官方镜像那遍的记录把它的启动并行编进缓存，再用一个进程跑测试
. $JOB/cenv.sh; export TZ=Asia/Shanghai; C=$CACHE; W=$WORK; here=$W/preflight-truth; V=3.9.0; O=$OUT/scan-390; P=$IN; J=/workspace/job; S=test_triton_sparse_mla_hip.py
mkdir -p $O/again $C/extra $C/noaiter $W; now() { date '+%F %T'; }; exec >> $O/main.log 2>&1; site=$C/triton-$V/site
[ -d $here ] || tar xzf $P/preflight-truth39.tar.gz -C $W --no-same-owner
[ -f $site/triton/__init__.py ] || { mkdir -p $site && tar xzf $P/triton390.tgz -C $site --no-same-owner; }
cp $P/sitecustomize.py $C/noaiter/; python3 -m pip install -q --no-deps --no-index --no-cache-dir --target $C/extra $J/*.whl 2>&1 | grep -v notice
# SGLang 1.0.1 要用 meteorjson，云主机的环境里没有；缺了它，大部分测试在导入时就中断（第 5 次开机的前两台机器上就是这样，那两份作废）
PYTHONPATH=$C/extra python3 -c 'import meteorjson, blake3; print("依赖", "meteorjson", meteorjson.__version__, "blake3", blake3.__version__)' || { echo "$(now) 依赖没装上，不扫"; exit 3; }
(cd $site && python3 -I - <<'P'
import csv,hashlib,base64,os
bad=n=0
for p,h,_ in csv.reader(open("triton-3.9.0.dist-info/RECORD")):
    if not h or p.startswith("../"): continue
    n+=1; bad+=not(os.path.exists(p) and base64.urlsafe_b64encode(hashlib.new(h.split("=")[0],open(p,"rb").read()).digest()).rstrip(b"=").decode()==h.split("=")[1])
print("Triton 3.9.0 按官方清单核对",n,"个文件，不一致",bad)
P
)
[ -d $C/compiled-$V ] || { tar xf $P/cache.tar -C $C && echo "$(now) 取回前一台机器上已经编译完成的缓存，$(find $C/compiled-$V -type f | wc -l) 个文件"; }
cd $here; export PYTHONPATH=$C/noaiter:$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)，测试文件 $(find test/registered -name 'test_*.py' | wc -l) 个，libtriton.so 的 sha256 前 16 位 $(sha256sum $site/triton/_C/libtriton.so | cut -c1-16)"
# 同一时间显卡上在答题，扫描只用 13 个核：隔 3 秒读两次占用，挑两个线程都空闲的物理核
CPUS=$(python3 -I - <<'P'
import time
def read(): return {int(l.split()[0][3:]):(sum(map(int,l.split()[1:9])),int(l.split()[4])+int(l.split()[5])) for l in open("/proc/stat") if l[:3]=="cpu" and l[3].isdigit()}
a=read(); time.sleep(3); b=read(); busy={c:1-(b[c][1]-a[c][1])/max(1,b[c][0]-a[c][0]) for c in b}; n=len(b)//2
print(",".join(map(str,sorted(sorted(range(n),key=lambda c:busy[c]+busy.get(c+n,0))[:13]))))
P
); echo "$(now) 扫描使用的处理器核：$CPUS"
run() { nice -n 10 taskset -c $CPUS python3 -m preflight run --triton $V --sgl $here/sglang "$@"; }  # 其余参数由各步给出
took() { echo "$(( ($(date +%s)-$1)/60 )) 分 $(( ($(date +%s)-$1)%60 )) 秒"; }
again() { local g=$1 f=$2 t=$(date +%s) rc; run --from $f --gpu $g --jobs $3 --compile-sec 1500 --out $O/again/$g.$4.jsonl > $O/again/$g.$4.md 2> $O/again/$g.$4.err; rc=$?; echo "$(now) $g 按记录编译（$4），退出码 $rc，用了 $(took $t)，$(wc -l < $O/again/$g.$4.jsonl) 条，其中没有结论 $(grep -c '"verdict": "没结论"' $O/again/$g.$4.jsonl) 条"; }
rest() { local g=$1 t=$(date +%s) rc; mkdir -p $O/$g; echo "$(now) 开始 $g，其余的测试文件"
  run --gpu $g --tests-root $here/test/registered --skip test_rope.py,$S --workers 10 --jobs 1 --max-rss-mb 9000 --out $O/$g/main.jsonl > $O/$g/main.md 2> $O/$g/main.err; rc=$?; echo "$(now) 结束 $g，其余的测试文件，退出码 $rc，用了 $(took $t)，$(cat $O/$g/main*.jsonl | wc -l) 行"; }
slow() { local g=$1 t p rc lim=300; mkdir -p $O/$g; echo "$(now) 开始 $g，$S：先按记录编进缓存"; again $g $P/pre-$g.jsonl 7 pre & p=$!
  for i in $(seq 200); do kill -0 $p 2>/dev/null || break; sleep 10; done; { kill -0 $p 2>/dev/null || grep -q '"verdict": "没结论"' $O/again/$g.pre.jsonl; } && lim=60  # 放宽时限都没有编完的，测试里不再等满 300 秒
  t=$(date +%s); echo "$(now) $g，$S：开始跑测试，一次编译最多 $lim 秒"; run --gpu $g --tests $here/test/registered/kernels/ops/attention/$S --workers 1 --jobs 1 --max-rss-mb 9000 --compile-sec $lim --out $O/$g/slow.jsonl > $O/$g/slow.md 2> $O/$g/slow.err; rc=$?
  echo "$(now) 结束 $g，$S，退出码 $rc，用了 $(took $t)，$(cat $O/$g/slow*.jsonl | wc -l) 行"; wait $p; }
redo() { local g=$1 t=$(date +%s) rc; local fs=($(python3 -I $P/leak.py $O/$g $here)); [ ${#fs[@]} = 0 ] && { echo "$(now) $g 没有因为环境变量在导入时中断的文件"; return; }  # 前一个文件设的 SGLANG_USE_AITER 会漏给同一进程里的下一个
  run --gpu $g --tests "${fs[@]}" --workers 1 --jobs 4 --max-rss-mb 9000 --out $O/$g/redo.jsonl > $O/$g/redo.md 2> $O/$g/redo.err; rc=$?; echo "$(now) 结束 $g 重跑 ${#fs[@]} 个文件（${fs[*]##*/}），退出码 $rc，用了 $(took $t)，$(cat $O/$g/redo*.jsonl | wc -l) 行"; }
fill() { local g=$1; redo $g; { cat $P/have-$g.txt; python3 -I -c 'import sys,json
for l in open(sys.argv[1],encoding="utf-8"):
    r=json.loads(l)
    if r["verdict"]!="没结论": print(r.get("was") or r["launch"])' $O/again/$g.pre.jsonl; } > $O/again/$g.have.txt; python3 -I $P/pick.py $O/$g $O/again/$g.have.txt > $O/again/$g.in.jsonl; echo "$(now) $g 还没有结论的启动 $(wc -l < $O/again/$g.in.jsonl) 次"; [ -s $O/again/$g.in.jsonl ] && again $g $O/again/$g.in.jsonl 6 rest; }
slow gfx1151 & slow gfx1100 & rest gfx1151 & sleep 60; while [ "$(pgrep -fc 'preflight[.]worker')" -gt 6 ]; do sleep 2; done; rest gfx1100 & wait
fill gfx1151 & fill gfx1100 & wait; echo "$(now) 两种芯片全部结束"
