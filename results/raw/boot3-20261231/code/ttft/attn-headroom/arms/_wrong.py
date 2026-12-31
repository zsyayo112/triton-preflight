"""故意写错的内核，考裁判用，不参加比较。每一种都是写这类内核时真会犯的错，名单在 judge.WRONG。"""
import judge


def fwd(q, k, v, o, kb, vb, qo, kv, idx, custom_mask, is_causal, mask_indptr, max_len_extend, k_scale, v_scale, sm_scale=None, *, how, **_):
    judge.plain(q, k, v, o, kb, vb, qo, kv, idx, sm_scale or q.shape[-1] ** -0.5, how)
