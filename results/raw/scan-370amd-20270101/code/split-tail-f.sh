#!/usr/bin/env bash
# 官方镜像版 Triton 的扫描，三款 RDNA 芯片都卡在 test_triton_sparse_mla_hip.py（一次编译 30 到 300 秒，一个进程串着跑）。
# 把这个文件里还没开始的用例拆成 4 份同时跑，条件和 scan5i.sh 完全相同；每份各写各的文件 split-A…D
. /workspace/job/cenv.sh; export TZ=Asia/Shanghai; C=/var/tmp/preflight-cache; here=/root/scan/preflight-truth; V=3.7.0+amd.rocm7.2.0.git89002410; O=/workspace/out/scan-370amd
now() { date '+%F %T'; }; exec >> $O/split.log 2>&1
cd $here; export PYTHONPATH=$here:$PYTHONPATH:$C/extra PREFLIGHT_CACHE=$C SGLANG_RDNA3_ENABLE=0 RC_SGLANG_DEFAULTS=0 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES="" ROCR_VISIBLE_DEVICES=""
echo "$(now) 开始，预检指纹 $(cat preflight/*.py preflight/hook/*.py | sha256sum | cut -c1-16)"
for g in "$@"; do for k in F; do (
  out=$O/$g/split-$k.jsonl
  python3 -I - $O $g $k $V <<'P'
import sys,glob,json,re
O,g,k,V=sys.argv[1:]
F="test/registered/kernels/ops/attention/test_triton_sparse_mla_hip.py"
want={"A":["test_scaled_kv_prefill_matches_reference[1024-kv_dtype1]","test_scaled_kv_decode_matches_reference[1-None]","test_scaled_kv_decode_matches_reference[1-1]"],
"B":["test_scaled_kv_decode_matches_reference[8-None]","test_scaled_kv_decode_matches_reference[8-1]","test_mxfp4_writer_roundtrip","test_mxfp4_writer_overwrites_nonfinite_slot"],
"C":["test_scaled_kv_decode_matches_reference[48-None]","test_scaled_kv_decode_matches_reference[48-1]","test_dcp_partial_reads_the_indexer_local_slots"],
"F":["test_mxfp4_reader_matches_dense_keys[split_dim-True-gfx950]","test_mxfp4_reader_matches_dense_keys[fused-False-gfx950]","test_mxfp4_reader_matches_dense_keys[split_k-True-gfx950]","test_sparse_mla_decode_gfx950_reads_counted_slots[1]","test_sparse_mla_decode_gfx950_reads_counted_slots[8]","test_sparse_mla_prefill_gfx950","test_sparse_mla_gfx950_reads_rows_past_2gib[None]","test_sparse_mla_gfx950_reads_rows_past_2gib[8]"],
"E":["test_scaled_kv_decode_matches_reference[1-None]","test_scaled_kv_decode_matches_reference[1-1]"],
"D":["test_mxfp4_reader_matches_dense_keys[split_dim-True-software]","test_mxfp4_reader_matches_dense_keys[fused-False-software]","test_mxfp4_reader_matches_dense_keys[split_k-True-software]"]}
full=[]
for f in glob.glob(f"{O}/gfx942/*.log.jsonl"):
    for l in open(f):
        e=json.loads(l)
        if e.get("event")=="test" and e["file"]==F: full.append(e["test"])
assert all(w in full for v in want.values() for w in v), "用例名对不上"
tail=re.search(rf"{re.escape(g)}_\d+c_.*\.log\.jsonl$",glob.glob(f"{O}/{g}/*.13.*.log.jsonl")[0])[0]
for name in (f"split-{k}.{tail}",f"split-{k}.0.{tail}"):
    with open(f"{O}/{g}/{name}","w") as h:
        for t in dict.fromkeys(full):
            if t not in want[k]: h.write(json.dumps(dict(event="test",file=F,test=t,outcome="由别的进程跑",why="",calls=0,new=0,launches=[]),ensure_ascii=False)+"\n")
P
  echo "$(now) 开始 $g $k"
  nice -n 10 python3 -m preflight run --gpu $g --triton $V --sgl $here/sglang --tests $here/test/registered/kernels/ops/attention/test_triton_sparse_mla_hip.py --workers 1 --jobs 1 --max-rss-mb 9000 --out $out > $O/$g/split-$k.md 2> $O/$g/split-$k.err; rc=$?
  echo "$(now) 结束 $g $k，退出码 $rc，$(cat $O/$g/split-$k.jsonl $O/$g/split-$k.0.jsonl 2>/dev/null | wc -l) 条"
) & done; done; wait
echo "$(now) 拆开的部分都跑完"
