"""从旁边的记录数出 verdicts.json：1.0.1 上起不来的算子，换成主干的源码和测试，还坏不坏。没重编的不写"""
import collections, glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); FAILS = ("起不来·编译", "起不来·内存")
WANT = ["_small_copy_kernel", "_decode_score_kernel", "_verify_score_kernel", "set_mla_kv_buffer_fp8_quant_kernel", "_pack_kda_inputs", "bmm_kernel_persistent"]
got = collections.defaultdict(dict)
for f in glob.glob(os.path.join(HERE, "*.jsonl")):
    if f.endswith(".log.jsonl"): continue
    for l in open(f, encoding="utf-8"):
        r = json.loads(l)
        if r["kernel"] in WANT: got[r["kernel"], r["gpu"], r["triton"]][r["launch"]] = r
out = []
for (k, g, t), v in sorted(got.items()):
    c = collections.Counter(r["verdict"] for r in v.values()); bad = sum(c[x] for x in FAILS)
    out.append(dict(kernel=k, gpu=g, triton=t, verdict=next((x for x in FAILS if c[x]), "起得来"), commit=next(iter(v.values()))["sglang"], launches=len(v), bad=bad, note="跑的是主干自己的测试，启动和 1.0.1 的不完全一样"))
with open(os.path.join(HERE, "verdicts.json"), "w", encoding="utf-8") as f: f.write("[\n" + ",\n".join(" " + json.dumps(x, ensure_ascii=False) for x in out) + "\n]\n")
for x in out: print(x["kernel"], x["triton"], x["verdict"], f"{x['bad']}/{x['launches']}")
