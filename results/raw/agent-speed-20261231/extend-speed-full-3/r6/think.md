The issue: kernel signature has `total_q, head_num` params, but the call passes only `head_num` after l_partial... Let's check. Signature order: o_partial, m_partial, l_partial, total_q, head_num. Call passes: ..., o_partial, m_partial, l_partial, head_num, SPLIT_COUNT=... So total_q missing. Fix: add total_q before head_num.

Let me fix that.

Also there's a leftover unused `part_off` computed twice — fine.

Let me produce the minimal fix.