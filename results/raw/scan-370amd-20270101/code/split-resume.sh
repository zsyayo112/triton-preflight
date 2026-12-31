#!/usr/bin/env bash
# 串行的主进程做完 [1024-kv_dtype0]、[1024-kv_dtype1]，并且 split-B…F 都结束以后：停掉主进程，在它的流水里把 split-B…F 跑过的用例标成「由别的进程跑」，
# 再用原来的命令接着跑（同一个 --out 再跑一遍就是接着跑），把排在这个文件后面的测试文件做完
export TZ=Asia/Shanghai; O=/workspace/out/scan-370amd; exec >> $O/split.log 2>&1; now() { date '+%F %T'; }
one() { g=$1
  while sleep 2; do
    n=$(grep -c "结束 $g [BCDEF]，" $O/split.log); grep -h '"event": "test"' $O/$g/*.13.*.log.jsonl | grep -qF 'test_scaled_kv_prefill_matches_reference[1024-kv_dtype1]' || continue
    [ "$n" -ge 5 ] && break
  done
  p=$(pgrep -f "python3 -m preflight run --gpu $g .*--workers 14"); w=$(pgrep -P $p); kill -9 $p; for x in $w; do pkill -9 -P $x; kill -9 $x; done; sleep 2
  python3 -I - $O $g <<'P'
import sys,glob,json
O,g=sys.argv[1:]; F="test/registered/kernels/ops/attention/test_triton_sparse_mla_hip.py"
main=glob.glob(f"{O}/{g}/*.13.*.log.jsonl"); assert len(main)==1; load=lambda f: [json.loads(l) for l in open(f) if l.strip().endswith("}")]
mine={e["test"] for e in load(main[0]) if e.get("event")=="test" and e["file"]==F}
other={e["test"] for f in glob.glob(f"{O}/{g}/split-*.log.jsonl") for e in load(f) if e.get("event")=="test" and e["file"]==F and e["outcome"]!="由别的进程跑"}
with open(main[0],"a") as h:
    for t in sorted(other-mine): h.write(json.dumps(dict(event="test",file=F,test=t,outcome="由别的进程跑",why="",calls=0,new=0,launches=[]),ensure_ascii=False)+"\n")
print("  ",g,"主进程做完",len(mine),"个，别的进程做完",len(other-mine),"个，合计",len(mine|other))
P
  echo "$(now) $g 停掉串行的主进程，接着跑后面的文件"; sleep 1; rm -f $O/$g.ok; WORKERS=14 bash /workspace/boot3-more/scan-img/scan5i.sh $g; echo "$(now) $g 接着跑的部分结束"; }
for g in "$@"; do one $g & done; wait
