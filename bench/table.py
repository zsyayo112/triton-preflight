#!/usr/bin/env python3
"""对外写的块表。快慢怎么判、对手怎么挑，全用冻结的 summary.py，一行不改；这里只换写出来的数。

  python bench/table.py 第二次开机/time.jsonl 第三次开机/time.jsonl

一格有 16 组，是偶数，中位数有两种取法。summary.py 取中间两个里偏大的那个（PROTOCOL 09:28 写定的，判定照它算）；
这里写出来的倍数和毫秒取中间两个的平均，也就是普通的中位数，别人拿原始记录重算能对上（PROTOCOL 15:05）。
两种取法判得不一样的格，最后点名。"""
import statistics

import summary

frozen, differ = summary.read, []


def read(r):
    x = frozen(r)
    if not x: return x
    at = {n: i for i, n in enumerate(r["names"])}
    col = lambda n: [g[at[n]] for g in r["t"]]
    aa = [g[0] / g[1] for g in r["t"]]
    tuned = min((n for n in at if n.startswith("vllm_segmented TRY=")), key=lambda n: (summary.mid(col(n)), n), default=None)
    for key, foe in zip(summary.KEYS, ("默认核", x["dft"][1], x["ready"][1], "vllm_segmented", tuned)):
        if key not in x: continue
        ratio = [a / b for a, b in zip(col(foe), col("auto"))]
        old, lo, hi, word = x[key]
        assert old == summary.mid(ratio), (r["cell"], key)  # 对手和冻结的那份挑得一样
        m = statistics.median(ratio)
        also = "快" if m >= 1.1 and lo > max(aa) else "慢" if m <= 1 / 1.1 and hi < min(aa) else "打平"
        if also != word: differ.append(f"{r['cell']}，{r['boot']}，{key}：判「{word}」，换成普通的中位数是「{also}」")
        x[key] = (m, lo, hi, word)
    for role in ("us", "plain", "dft", "ready", "hk"):
        if x[role]: x[role] = (statistics.median(col(x[role][1])), x[role][1])
    return x


if __name__ == "__main__":
    summary.read = read
    summary.main()
    print("\n中位数的两种取法，判得" + ("不一样的格：\n- " + "\n- ".join(differ) if differ else "都一样。"))
