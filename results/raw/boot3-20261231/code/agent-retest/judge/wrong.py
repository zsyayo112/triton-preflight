"""故意写错的版本，考裁判用。每个都是在那个臂的真源码上改一处、重新编译，都是写这类内核时真会犯的错。
只挑读写不会跑出张量的：裁判也要在别人合用的真卡上跑，不能把卡弄死。

WRONG[臂] = [(错在哪, 参数, [(原文, 改成, 原文应该出现几次), ...]), ...]"""

WRONG = {
    "sgl_splitkv": [
        ("漏掉最后一段：段长向下取整，尾巴没人算", {}, [("tl.cdiv(tl.cdiv(cur_batch_seq_len, N_SPLITS), MIN_BLOCK_KV) * MIN_BLOCK_KV", "tl.maximum(cur_batch_seq_len // N_SPLITS // MIN_BLOCK_KV, 1) * MIN_BLOCK_KV", 1)]),
        ("合并时没按同一个最大值缩放", {}, [("tl.exp(scores - peak)", "tl.exp(scores - tl.max(scores, 0))", 1)]),
        ("因果掩码差一位：看到了下一个新 token", {}, [("j[:, None] <= i", "j[:, None] <= i + 1", 2), ("tl.where(j <= i,", "tl.where(j <= i + 1,", 1)]),
        ("空段不置零：没跑的段，结果照样读进来", {}, [(", mask=valid[:, None], other=0.0", "", 1)]),
        ("空段没写 log 权重", {}, [("Att_Lse + offs_lse,\n            tl.zeros([L_EXT], tl.float32) - float(\"inf\"),\n            mask=mask_l,", "Att_Lse + offs_lse,\n            tl.zeros([L_EXT], tl.float32) - float(\"inf\"),\n            mask=offs_l < 0,", 1)]),
        ("不满一块的尾巴没遮住", {}, [("qk = tl.where(n_mask[None, :], qk, float(\"-inf\"))", "pass", 1)]),
        ("查询头配错 KV 头", {}, [("cur_kv_head = cur_head // kv_group_num\n\n    offs_d = tl.arange(0, BLOCK_DMODEL)\n    offs_dv = tl.arange(0, BLOCK_DV)\n    offs_l = tl.arange(0, L_EXT)\n\n    # real number", "cur_kv_head = cur_head % kv_group_num\n\n    offs_d = tl.arange(0, BLOCK_DMODEL)\n    offs_dv = tl.arange(0, BLOCK_DV)\n    offs_l = tl.arange(0, L_EXT)\n\n    # real number", 1)]),
        ("V 不看槽位表，按顺序读", {}, [("offs_buf_v = kv_loc[:, None]", "offs_buf_v = offs_n[:, None]", 1)]),
        ("按补齐后的行数启动，写出界", {}, [("_append_merge[(t, H)]", "_append_merge[(L, H)]", 1)]),
        ("多请求合并时，都拿第一个请求的前缀结果", {}, [("part[b * so[0]:]", "part[:]", 1)]),
        ("一个请求拆成几块时，中间结果没错开，后一块盖住前一块", {"TILE": 64}, [("((M * D, *so[1:]), (M, *sl[1:]))", "((0, *so[1:]), (0, *sl[1:]))", 1)]),
        ("多请求时，前缀核都从第一个请求的前缀读起", {}, [("cur_batch_kv_start_idx = tl.load(kv_indptr + cur_batch)", "cur_batch_kv_start_idx = tl.load(kv_indptr)", 1)]),
        ("8 行以内那条路：前缀和新 token 两边的权重没换算", {}, [("wd = tl.exp(lse_draft - m)", "wd = tl.exp(lse_draft - m_d)", 1)]),
        ("8 行以内那条路：因果掩码差一位，看不到自己", {}, [("causal = (offs_l[None, :] <= offs_l[:, None])", "causal = ((offs_l[None, :] < offs_l[:, None]) | (offs_l[:, None] == 0))", 1)]),
    ],
    "vllm_segmented": [
        ("漏掉最后一段：段长向下取整，尾巴没人算", {}, [("segment = tl.cdiv(range_end, SPLITS * BN) * BN", "segment = tl.maximum(range_end // (SPLITS * BN), 1) * BN", 1)]),
        ("最大值变了，前面累加的没跟着缩", {}, [("alpha = tl.exp2(maximum - safe_max)", "alpha = tl.full((BM,), 1.0, tl.float32)", 1)]),
        ("合并时只看每段的最大值，忘了段内总权重", {"GROUPS": 4096}, [("maximum + tl.log2(denom)", "maximum", 1)]),
        ("因果掩码差一位：看到了下一个新 token", {}, [("ns[None, :] <= qpos[:, None]", "ns[None, :] <= qpos[:, None] + 1", 1)]),
        ("空段直接返回，没置零", {"GROUPS": 4096}, [("    end = tl.minimum(begin + segment, range_end)\n", "    end = tl.minimum(begin + segment, range_end)\n    if begin >= end:\n        return\n", 1)]),
        ("新 token 不满一格就没看到", {}, [("head = tl.cdiv(seen, BN) * BN", "head = seen // BN * BN", 1)]),
        ("不满一块的尾巴没遮住", {}, [("score_mask = valid[None, :] & (m[:, None] < nq * G)", "score_mask = (ns[None, :] >= 0) & (m[:, None] < nq * G)", 1)]),
        ("查询头配错 KV 头", {}, [("qpos, qh = m // G, kh * G + m % G", "qpos, qh = m // G, kh + m % G * HK", 1)]),
        ("V 不看槽位表，按顺序读", {}, [("VS + slot[:, None] * K0", "VS + tl.where(ns < head, slot, (pfirst + ns - head).to(tl.int64))[:, None] * K0", 3)]),
        ("批里每个请求都从第一个请求的前缀读起", {}, [("pfirst = tl.load(PSTARTS + seq)", "pfirst = tl.load(PSTARTS)", 1)]),
        ("头维分几次归并时，每次都写在开头", {}, [("d = db * REDUCE_D + tl.arange(0, REDUCE_D)", "d = tl.arange(0, REDUCE_D)", 1)]),
    ],
    "flaggems_packed": [
        ("前缀的尾巴没算", {}, [("for key_start in range(0, prefix_length, block_n):", "for key_start in range(0, prefix_length // block_n * block_n, block_n):", 1)]),
        ("最大值变了，前面累加的没跟着缩", {}, [("acc = acc * alpha[:, None] + tl.dot(", "acc = acc + tl.dot(", 1)]),
        ("因果掩码差一位：看到了下一个新 token", {}, [("keys[None, :] <= token[:, None]", "keys[None, :] <= token[:, None] + 1", 1)]),
        ("新 token 的范围少算一块，看不到自己", {}, [("extend_limit = tl.minimum(extend_length, (m_block + 1) * tokens)", "extend_limit = tl.minimum(extend_length, m_block * tokens)", 1)]),
        ("新 token 除不尽时，最后几行没写", {}, [("num_m = tl.cdiv(extend_length, tokens)", "num_m = extend_length // tokens", 1)]),
        ("查询头配错 KV 头", {}, [("head = kv_head * group_size + r % group_size", "head = kv_head + r % group_size * tl.num_programs(1)", 1)]),
        ("不看槽位表，按顺序读缓存", {}, [("rows = tl.load(\n                kvi_ptr + prefix_start + key_start + key_offsets,\n                mask=key_valid,\n                other=0,\n            )", "rows = prefix_start + key_start + key_offsets", 1)]),
        ("批里每个请求都从第一个请求的前缀读起", {}, [("prefix_start = tl.load(kvp_ptr + seq)", "prefix_start = tl.load(kvp_ptr)", 1)]),
    ],
}
