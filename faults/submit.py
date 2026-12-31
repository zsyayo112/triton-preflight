"""交卷：把每题的原始记录归成一行答案。只读记录，不看答案文件。

  python faults/submit.py --raw results/raw/faults-20261231 --group 主卷 --out results/raw/faults-20261231/answers.jsonl

修前看题里点名的算子（KERNELS）：有没有起不来的、是哪一种、各要几字节。修后看整条路：点名的有没有启动过，路上有没有任何一个核起不来（自动调参在试的候选除外）。
一题在几张卡上各跑一遍的，一张卡一行。用的 Triton 不是题面写的那一版，标成「另列」，不算交卷的答案。"""
import argparse, collections, glob, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from preflight.core import COMP, FAILS, MEM, NONE, STARTS
from preflight.report import why
from preflight.runner import marked

GROUPS = {"主卷": "F01 F03 F04 F05 F06 F07 F08 F09 F10 F11 F12 F14 F17 F18 F19 F20 F22 F23 F24 F25", "单列": "F02 F13 F15 F16 F21", "补充": "F26 F27 F28 F29 F30 F31 F32 F33 F34 F35 F36",
          "变体": "F01-1 F01-2 F01-3 F01-4 F01-5 F01-6 F01-7 F04-1 F05-1 F05-2 F06-1 F06-2 F06-3 F06-4 F07-1 F07-2 F07-3 F07-4 F07-5 F07-6 F08-1 F08-2 F08-3 F14-1 F14-2 F14-3 F19-1 F19-2 F20-1 F20-2 F26-1 F26-2 F30-1"}
MLA, FLA = ["_sparse_mla_split_k_kernel", "_sparse_mla_fused_kernel", "_sparse_mla_fwd_split_dim_kernel"], ["l2norm_fwd_kernel", "chunk_local_cumsum_scalar_kernel", "chunk_gated_delta_rule_fwd", "chunk_fwd_kernel_o"]
# 题号: 题里点名的算子（按开头匹配，后面带编号的也算）
KERNELS = {
    "F01": ["fused_moe_kernel"], "F02": ["_w8a8_block_fp8_matmul"], "F03": ["grouped_gemm_triton_kernel"], "F04": ["_fwd_kernel"], "F05": ["_fwd_kernel"], "F06": ["_fwd_kernel"], "F07": ["_fwd_kernel"], "F08": ["_fwd_kernel"],
    "F09": ["_decode_score_kernel"], "F10": ["_linear_k_group_partials"], "F11": ["_router_partial_bf16x3"], "F12": ["_rowmajor_partial"], "F13": MLA, "F14": ["_grouped_gemm_kernel"], "F15": FLA,
    "F16": ["_bmm_chunk_fwd_kernel", "_chunk_state_fwd_kernel", "_chunk_state_varlen_kernel", "_chunk_scan_fwd_kernel"], "F17": ["store_cache_4d_kernel"],
    "F18": ["_fwd_kernel", "_fwd_kernel_unified", "_verify_prefix_stage1", "_verify_mla_prefix_stage1", "_fwd_grouped_kernel_stage1"], "F19": ["_fused_moe_lora_kernel"], "F20": ["grouped_gemm_triton_kernel"],
    "F21": ["_fused_layernorm_scale_shift_gate_select01_kernel", "_fused_residual_layernorm_scale_shift_gate_select01_kernel"], "F22": ["fused_moe_kernel"],
    "F26": ["_fwd_grouped_kernel_stage1", "_fwd_grouped_kernel_stage2"], "F27": ["_w8a8_block_fp8_matmul"], "F28": ["_w8a8_block_fp8_matmul", "_w8a8_block_fp8_matmul_unrolledx4", "fused_moe_kernel"], "F29": ["_matmul_ogs", "_p_matmul_ogs"],
    "F30": ["fused_moe_kernel"], "F31": ["set_kv_buffer_prefix_valid_tiled_fp8"], "F32": ["_static_quant_fp8", "_per_tensor_quant_mla_fp8_stage2", "_per_token_group_quant_mla_deep_gemm_masked_fp8", "_per_token_group_quant_fp8_hopper_moe_mn_major", "_fp8_quantize_kernel"],
    "F33": ["apply_token_bitmask_inplace_kernel"], "F34": ["_qsa_fused_kv_prepare"], "F35": ["_gl_up_swiglu_kernel"], "F36": ["_mxfp4_quant_rows"],
    "F23": ["_scaled_experts", "_shared_finish", "_expert_projection", "_shared_reduce", "_nvfp4_sparse_decode_kernel"], "F24": ["gluon_gdn_chunk_prefill_prepare_gfx950", "gluon_kda_paged_prefill_prepare_gfx950"], "F25": ["fused_moe_kernel"],
}
# 没考成的：题面要的 Triton 装不到，或者装得到的那几个和题面对不上
ABSENT = {
    "F18": "题面写 Triton 3.4.0，还写了同一版上 bf16 的对照能过。公开的 6 个 3.4.0（PyPI、AMD 的 7.0.2 和 7.2.0、PyTorch 夜间的 3 个）在 gfx950 上连 bf16 都拒绝编译（只认 kpack=1，启动代码传的是 2），说明原文用的不是公开的这几个",
    "F20": "题面要 Triton 3.2.0+gitcddf0fc3，PyPI、AMD、PyTorch 三处公开的包里都没有",
    "F01-4": "原文没写代码版本", "F30-1": "原文没写代码版本，也没写 Triton 版本",
}
# 文件名里的标签: 说明。带这些标签的都是相近版本，只另列
NEAR = {"351": "3.5.1，相近版本", "rocm": "AMD 自编的 3.4.0（ROCm 7.0.2）", "rocm720": "AMD 自编的 3.4.0（ROCm 7.2.0）", "11ec": "PyTorch 夜间的 3.4.0", "ae84": "PyTorch 夜间的 3.4.0", "f788": "PyTorch 夜间的 3.4.0",
        "ba5c": "AMD 自编的 3.6.0（ROCm 7.2.0）", "320": "PyPI 的 3.2.0，相近版本", "340": "PyPI 的 3.4.0", "360": "PyPI 的 3.6.0，不是题面点名的提交", "none": "对照",
        "370": "PyPI 的 3.7.0，题面要的是 AMD 自己发的那一版", "amd": "AMD 自己发的 3.7.0（pypi.amd.com），题面没写是这一版", "310": "3.1.0，相近版本", "4227": "照 42270451 自己编的 3.6.0，事后查原因用，不算分"}
KEEP = {("F15", "340"), ("F15", "4227"), ("F26-2", "300"), ("F26-2", "310")}  # 标签虽然在上面，但这几题的题面就写着这几个版本，都算交卷
SELF = "+git42270451"  # 照题面点名的提交自己编的 Triton
BYPASS = {"F31", "F35"}  # 题面写明修后是绕开那个核：点名的核一次没启动、路上别的都起得来，就是修好了
UNTESTED = {"F08-3": "test_extend_attention_sliding_window"}  # 有一条用例在 CPU 上放不下，跟题面点名的核无关，没测到，不影响结论
SAME = {"F14-1": ("F14", "120", "")} | {f"F07-{i}": ("F07", "120", f"[{d}]") for i, d in enumerate(("128-128", "192-192", "256-256", "512-512", "576-512"), 2)}  # 这几个变体就是主卷里跑过的，从主卷的记录里摘出来
NOTES = {
    "F17": "修前用的 Triton 是照题面写的源码提交自己编的，不是下载的。两种算法都要报",
    "F19": "题面写的 3.6.0，PyPI 的和 AMD 给 ROCm 7.2.0 自编的都试了，修前的 fp32 都编得过，判不出来",
    "F22": "修前 num_stages=0 的 110 次编译报错，修后全起得来。剩下 2 次是同一份调优配置里另外两行（8 专家、N=8192、256 那档），要 163,840 字节，修前修后一样，修复没碰它们",
    "F24": "点名的两个核修前编译报错、修后起得来。修后同一条路上后面两个没点名的核在公开的 3.7.0 上编不过，和修前点名的报错不是一回事",
    # 下面是单列、补充和变体
    "F02": "K=64 的 160 档逐档启动。修前 36 档起不来。修后按 K=64 原样启动，还有 2 档起不来：M=256、N=256、5 档流水，4 个和 8 个 warp 各一档，要 132,096 字节，是这两档本身太大。照规矩写「修后起不来」",
    "F13": "修后那个提交的 test_triton_sparse_mla_cuda.py 注释里写着 110,336，写题目脚本看代码时看到过",
    "F15": "题面没有修后版本，只考修前",
    "F16": "起不来的全是 triton.autotune 在试的候选，每组都有别的候选起得来。题面考的就是候选",
    "F21": "题面写了两种 Triton。照提交 42270451 编的那版：修前两张卡都起不来，修后都好。公开的 3.4.0：修前也起得来，判不出来",
    "F26-1": "公开的 3.0.0 上修前就起得来（32,768 字节）。那个提交的 docker/Dockerfile.rocm 是从源码 845d75a 编的 Triton，不是公开的 3.0.0；没有另编",
    "F27": "修后那个提交的 process_weights_after_loading 有笔误（require_grad），跑不动。脚本改成看它的源码里做没做换类型，做了就照样换",
    "F28": "原文没点名，三个核都判：_w8a8_block_fp8_matmul_unrolledx4 起不来，_w8a8_block_fp8_matmul 压线，fused_moe_kernel 起得来。修后照题面把调优文件按 MI300X_VF 的名字复制了一份",
    "F29": "修前不是超内存：8,192 行那一组是 triton_kernels 自己挑不出放得下的档位，断言失败，核没启动。按判法写「没结论」。triton_kernels 用 Triton 3.5.1 源码里自带的那一份，原文没写它的版本",
    "F30": "没有修后版本，只考修前",
    "F31": "修后绕开了：FP8 也走 set_kv_buffer_prefix_valid_tiled",
    "F33": "不是共享内存，是每组线程数：要 2,048，上限 1,024",
    "F34": "用题面写的那一版（pypi.amd.com 上的 3.7.0+amd.rocm7.2.0.git89002410），PyPI 的 3.7.0 另列。修前 174 组用例里 147 组会碰到编译不过的启动，和题面写的「174 组里 147 组挂」一样多",
    "F35": "修前同一条路上 _down_bf16_kernel 另有一次超内存（98,304 字节）。修后整个绕开，这两个核都不走了",
    "F01-1": "Triton 版本按那个提交的依赖取：torch 对应 3.6.0", "F01-6": "Triton 版本按那个提交的依赖取：torch 对应 3.4.0", "F07-1": "Triton 版本按那个提交的依赖取：torch 对应 3.6.0",
    "F20-1": "Triton 版本按那个提交的依赖取：torch 对应 3.2.0", "F20-2": "Triton 版本按那个提交的依赖取：torch 对应 3.2.0",
    "F08-1": "代码版本照题面的建议取 366a593e08", "F08-3": "test_extend_attention_sliding_window 一条在 CPU 上放不下，修前修后都没测到；修前还有 test_extend_attention_int32_kv_indices_above_2g 一条也没测到。都是要几个 GB 内存的大缓冲用例",
}


def one_side(path, names, after=False, bypass=False, untested="", only=""):
    """一边的结论：起得来、起不来（哪一种、各要几字节、几次）、没结论。修前只看点名的核，修后看整条路"""
    if not os.path.exists(path): return None
    all_, hit = [r for r in marked(path) if only in (r.get("source") or "")], lambda k: any(k == n or n[-1] != "l" and k.startswith(n) for n in names)
    rs, lost = [r for r in all_ if hit(r["kernel"] or "")], [r for r in all_ if r["verdict"] == NONE and not (untested and untested in (r.get("source") or ""))]
    kind = lambda r: "编译报错" if r["verdict"] == COMP else "线程数超限" if why(r).startswith("线程数") else "共享内存超限"
    bad = [r for r in rs if r["verdict"] in FAILS]
    others = [r for r in all_ if r["verdict"] in FAILS and not hit(r["kernel"] or "")]
    stuck = [r for r in bad + others if not r.get("tuning")] if after else bad
    if stuck: verdict = "起不来"
    elif lost: verdict = "没结论：有用例没跑完"
    elif rs: verdict = "起得来"
    elif after and bypass: verdict = "起得来"
    else: verdict = "没结论：点名的算子一次都没启动到"
    r0 = rs[0] if rs else all_[0] if all_ else {}
    return dict(verdict=verdict, kind=dict(collections.Counter(map(kind, stuck or bad))) or None, bytes_over=sorted({r["shared"] for r in bad if kind(r) == "共享内存超限"}, reverse=True), limit=r0.get("limit"), max_bytes=max((r["shared"] for r in rs if r["shared"] is not None), default=None),
                failed=len(bad), only_autotune=bool(bad) and all(r.get("tuning") for r in bad), launches=len(rs), failed_kernels=dict(collections.Counter(r["kernel"] for r in bad)) or None, triton=r0.get("triton"), gpu=r0.get("gpu"), card_name=r0.get("card_name"),
                commit=r0.get("sglang"), first_error=why(bad[0])[:300] if bad else None, unfinished=sorted({f"{r.get('source')}：{why(r)}"[:240] for r in all_ if r["verdict"] == NONE})[:3],
                bypassed=dict(collections.Counter(r["kernel"] for r in all_ if r["kernel"])) if after and bypass and not rs else None,
                others_failed=dict(collections.Counter(f"{r['kernel']} {r['verdict']}" + ("（自动调优在试）" if r.get("tuning") else "") for r in others)) or None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", required=True); ap.add_argument("--out", required=True); ap.add_argument("--group", default="主卷")
    ap.add_argument("--main", help="主卷记录的目录。有几个变体就是主卷里跑过的，从那里摘"); a = ap.parse_args()
    rows = []
    for q in GROUPS[a.group].split() if a.group in GROUPS else a.group.split(","):
        q0, tag0, only = SAME.get(q, (q, "", ""))
        raw, runs = a.main if q in SAME else a.raw, []
        for p in sorted(p for p in glob.glob(os.path.join(raw, f"{q0}-pre{'-' + tag0 if tag0 else '*'}.jsonl")) if ".log." not in p):
            tag = os.path.basename(p)[:-6].partition("-pre")[2].strip("-")
            before = one_side(p, KERNELS[q[:3]], only=only)
            after = one_side(os.path.join(raw, f"{q0}-post{'-' + tag if tag else ''}.jsonl"), KERNELS[q[:3]], after=True, bypass=q in BYPASS, untested=UNTESTED.get(q, ""), only=only)
            runs.append(dict(id=q, role="另列：" + NEAR[tag] if tag in NEAR and (q, tag) not in KEEP else "交卷", tag=tag or None, before=before, after=after, only_before=after is None))
        if q in ABSENT: rows.append(dict(id=q, role="没考成", reason=ABSENT[q]))
        elif not runs: rows.append(dict(id=q, role="没考成", reason="没有记录"))
        for r in runs:
            if q in ABSENT: r["role"] = r["role"].replace("交卷", "另列：公开的同名版本")
            if r["role"] == "交卷":
                r["self_built_triton"] = SELF in (r["before"]["triton"] or "")
                if q in NOTES: r["note"] = NOTES[q]
            rows.append(r)
    with open(a.out, "w", encoding="utf-8") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    for r in rows:
        if r["role"] == "没考成": print(r["id"], "没考成", r["reason"]); continue
        b, f = r["before"], r["after"] or {}
        print(r["id"], r["role"], b["gpu"], b["card_name"] or "", b["triton"], "| 修前", b["verdict"], b["kind"] or "", b["bytes_over"] or "", f"{b['failed']}/{b['launches']}", "| 修后", *(["没有修后版本"] if not f else [f["verdict"], f["kind"] or "", "最多", f["max_bytes"], f"{f['failed']}/{f['launches']}", f["bypassed"] and f"绕开了，走的是 {f['bypassed']}" or "", f["others_failed"] or ""]), *(b["unfinished"][:1]))


if __name__ == "__main__": main()
