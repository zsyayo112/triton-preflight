"""SGLang 插件：包住 extend_attention_fwd，由一小块共享内存里的开关决定这一次走原来的内核，还是换上的内核；再包住一次前向，记下 CPU 和显卡各用了多久。

不改 SGLang 的源码，用的是它自己的插件钩子（sglang.srt.plugins）。0.5.19 和 1.0.1 的钩子接口、函数路径、前 16 个位置参数都一样。
只要这个目录在 PYTHONPATH 里就会被 SGLang 自动找到，不用 pip 安装。服务的每个进程起来时都会先走 install()。

环境变量：
  TTFT_SWITCH  开关文件（测速脚本建好）。没有就什么都不做
  TTFT_ARMS    JSON 列表，第 k 个（从 1 数）是开关拨到 k 时用的分派表：[[新 token 上限, 内核], …]，上限 null 管其余的，内核 null 是走原来的。
               内核写成 {"arm": 名字, 参数…} 是 arms/ 里的，{"BLOCK_M": …} 是原内核换块参数，{"dispatch": 1} 是每次问旁边的 dispatch.py 该用哪个
  TTFT_ARMS_DIR  arms/ 在哪
  TTFT_PROBE   各种长度实际用了哪个内核、退回默认核的原因，写到哪个文件
  KBENCH_CARD  这张卡在 /sys 里的目录。给了就把 torch.cuda.mem_get_info 换掉，见 own_memory。没有开关文件也照换
  TTFT_MIN_PREFIX  问 dispatch.py 时，历史不到这么长的按这么长算。只有冒烟用，为了拿短历史把路走通

开关文件是一串 int64。前 HEAD 个：
  [0] 走哪个（0 是原来的）  [1] 要不要拆账（见 forward）  [2] 请求编号  [3] 第几次开服务
  [8] 一共调了多少次  [9] 走了换上的  [10] 换上的不支持、退回原来的  [11] 换上的报错、退回原来的  [12] 表里写着走原来的
后面每个请求一行，WIDE 个数，第 编号 % ROWS 行。各是什么见 FIELDS，时间都是微秒。
"""
import json
import os
import time

EXTEND, FORWARD = "sglang.kernels.ops.attention.extend_attention.extend_attention_fwd", "sglang.srt.model_executor.model_runner.ModelRunner.forward"
HEAD, ROWS, WIDE = 64, 128, 16
SIZE = HEAD + ROWS * WIDE
FIELDS = (
    "id",  # 请求编号，最后才写，写上就是全了
    "at",  # 进入前向的时刻。单调时钟，和别的进程可以直接相减
    "cpu",  # CPU 把这次前向的命令全发完用了多久
    "gpu",  # 显卡从这次前向的头一个命令走到最后一个用了多久，等命令的空档也在里面
    "busy",  # 进来时显卡上还有没算完的活
    "calls",  # 几次前向（长的预填充会切成几段）
    "attn",  # 注意力一共多久，拆账时才有
    "layers",  # 注意力几次，拆账时才有
    "queued",  # 这段时间里，调度线程想跑却没排上 CPU 多久
    "ahead",  # CPU 发完时，显卡还没开始算这次前向
)
# 这些参数只有等于「没用到」的值时，才换内核；没见过的参数一律当成用到了
IDLE = {"logit_cap": lambda x: not x, "skip_prefix_custom_mask": lambda x: True, "sliding_window_size": lambda x: x is None or x < 0, "sinks": lambda x: x is None, "window_kv_offsets": lambda x: x is None,
        "xai_temperature_len": lambda x: x is None or x <= 0, "lse_extend": lambda x: x is None, "skip_prefix": lambda x: not x, "skip_extend": lambda x: not x, "page_size": lambda x: x == 1, "score_mod": lambda x: x is None,
        "aux_tensors": lambda x: x is None, "extend_seq_lens_cpu": lambda x: True, "identity_kv_indices": lambda x: not x, "bf16_dot": lambda x: not x, "block_boundaries": lambda x: x is None}
S, ARMS, memo, said = None, [], {}, set()
now = {"end": None, "wait": [], "attn": [], "pad": None}  # 最近一次前向的结尾、还没读时间的前向、这次前向里的注意力、垫的活


def install():
    global S, ARMS
    path = os.environ.get("TTFT_SWITCH")
    if path and os.path.exists(path):
        import numpy as np
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType

        S, ARMS = np.memmap(path, dtype=np.int64, mode="r+", shape=(SIZE,)), json.loads(os.environ.get("TTFT_ARMS", "[]"))
        HookRegistry.register(EXTEND, extend, HookType.AROUND)
        HookRegistry.register(FORWARD, forward, HookType.AROUND)
    own_memory()


def own_memory():
    """空闲显存改成按这张卡自己算：总量减去 /sys 里它的已用。
    驱动会把同一台主机上别人那张卡的占用也算进来，空闲能报成 0；SGLang 照它定缓存放多少，就起不来。没有别人时两个数几乎一样。
    谁来问都记一笔（每个进程最多 20 笔）：驱动报多少、换成多少、哪个函数问的。"""
    import sys

    import torch

    path, ask, n = os.environ.get("KBENCH_CARD", "") + "/mem_info_vram_used", torch.cuda.mem_get_info, [0]
    if not os.access(path, os.R_OK):
        return say(memory=None, why="没给这张卡的 /sys 目录，或者读不了，用驱动报的")

    def mem_get_info(device=None):
        told, total = ask(device)
        if torch.cuda._utils._get_device_index(device, optional=True):  # 目录是 0 号卡的，别的卡不换
            return told, total
        with open(path) as f:
            own = max(0, total - int(f.read()))
        n[0] += 1
        if n[0] <= 20:
            say(memory={"driver_free": told, "own_free": own, "total": total}, pid=os.getpid(), who=sys._getframe(1).f_code.co_name)
        return own, total

    torch.cuda.mem_get_info = torch.cuda.memory.mem_get_info = mem_get_info


def arms():
    """按路径载入 arms/ 这个包。不把整个包目录放进 PYTHONPATH，免得里面的文件名和别人的模块撞上。"""
    import importlib.util
    import sys

    if "arms" not in sys.modules:
        d = os.environ["TTFT_ARMS_DIR"]
        spec = importlib.util.spec_from_file_location("arms", os.path.join(d, "__init__.py"), submodule_search_locations=[d])
        sys.modules["arms"] = m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    return sys.modules["arms"]


def reject(a, kw, cfg):
    """不合条件返回原因。只看 CPU 上现成的信息，不读显卡张量。"""
    if len(a) != 16:
        return f"位置参数是 {len(a)} 个，不是 16 个"
    if a[9] is not None or not a[10]:
        return "有自定义掩码，或不是因果"
    if a[13] != 1 or a[14] != 1:
        return "KV 带缩放"
    for k, v in kw.items():
        if k not in IDLE or not IDLE[k](v):
            return f"用到了 {k}"
    if "arm" in cfg:
        f = getattr(arms().load(cfg["arm"]), "supports", None)
        lens = kw.get("extend_seq_lens_cpu")
        lens = [int(x) for x in lens] if lens is not None else [int(a[12])]
        return f({"op": "extend", "heads": a[0].shape[1], "kv_heads": a[1].shape[1], "dim": a[0].shape[2], "q_lens": lens, "prefix_lens": [a[8].numel()] if len(lens) == 1 else [a[8].numel() // len(lens)] * len(lens)}) if f else None
    return None


def swapped(orig, cfg, a, kw):
    """跑换上的内核。"""
    if "arm" in cfg:
        arms().default = orig  # 臂里想退回原路，就调 arms.default
        return arms().load(cfg["arm"]).fwd(*a, **kw, **{k: v for k, v in cfg.items() if k != "arm"})
    import sglang.kernels.ops.attention.extend_attention as E

    real = E._get_block_sizes_for_extend_attention

    def sizes(Lq, Lv):
        dm, dpe, dv, *_ = real(Lq, Lv)
        return dm, dpe, dv, cfg["BLOCK_M"], cfg["BLOCK_N"], cfg["num_warps"]

    E._get_block_sizes_for_extend_attention = sizes
    try:
        return orig(*a, **kw)
    finally:
        E._get_block_sizes_for_extend_attention = real


def choose(mode, a):
    """查分派表：这一批该用哪个内核，None 是走原来的。同样的形状只查一次。"""
    n, batch, prefix = int(a[12]) if len(a) == 16 else a[0].shape[0], a[6].shape[0] - 1, a[8].numel()  # n：最长的那个请求有几个新 token
    key = (mode, a[0].shape[2], n, prefix, batch)
    if key not in memo:
        cfg = next((c for top, c in ARMS[mode - 1] if top is None or n <= top), None)
        if cfg and "dispatch" in cfg:
            arms()  # 它会把 dispatch.py 所在的目录放进查找路径
            import dispatch

            got = dispatch.pick(a[0].shape[2], n, max(prefix // max(batch, 1), int(os.environ.get("TTFT_MIN_PREFIX") or 0)), batch)
            cfg = {"arm": got[0], **got[1]} if got else None
        memo[key] = cfg
        say(chosen=cfg, mode=mode, new=n, prefix=prefix, batch=batch)
    return memo[key]


def say(**row):
    if os.environ.get("TTFT_PROBE"):
        with open(os.environ["TTFT_PROBE"], "a") as f:
            f.write(json.dumps({"run": 0 if S is None else int(S[3]), **row}, ensure_ascii=False) + "\n")


def extend(orig, *a, **kw):
    mode = int(S[0])
    S[8] += 1
    if not S[1]:
        return go(orig, mode, a, kw)
    e = mark()
    out = go(orig, mode, a, kw)
    now["attn"].append((e, mark()))
    return out


def go(orig, mode, a, kw):
    if mode == 0:
        return orig(*a, **kw)
    cfg = None
    try:
        cfg = choose(mode, a)
        if cfg is None:
            S[12] += 1
            return orig(*a, **kw)
        r = reject(a, kw, cfg)
        if r is None:
            out = swapped(orig, cfg, a, kw)
            S[9] += 1
            return out
        S[10] += 1
    except Exception as e:  # noqa: BLE001  换上的内核出错不能让服务倒下：退回原来的，记一笔
        r = f"{type(e).__name__}: {e}"[:300]
        S[11] += 1
    if (mode, r) not in said:
        said.add((mode, r))
        say(fell_back=r, mode=mode, cfg=cfg)
    return orig(*a, **kw)


# ---- 一次前向：CPU 发命令多久，显卡干活多久
def mark():
    import torch

    e = torch.cuda.Event(enable_timing=True)
    e.record()
    return e


def waited():
    """这个线程至今排队等 CPU 一共多久，纳秒。"""
    try:
        with open("/proc/thread-self/schedstat") as f:
            return int(f.read().split()[1])
    except (OSError, IndexError, ValueError):
        return 0


def forward(orig, self, batch, *a, **kw):
    """平时只在前后各插一个显卡事件，开销可以不计。
    S[1] 不是 0 时拆账：先垫一段活，CPU 就能赶在显卡前面把命令全发完，量到的是显卡净干活的时间；每次注意力前后也插事件。"""
    collect()
    if not batch.forward_mode.is_extend():
        out = orig(self, batch, *a, **kw)
        now["end"] = mark()
        return out
    busy = now["end"] is not None and not now["end"].query()
    if S[1]:
        pad()
    now["attn"], e0, w0, t0 = [], mark(), waited(), time.perf_counter()
    out = orig(self, batch, *a, **kw)
    t1 = time.perf_counter()
    now["end"] = e1 = mark()
    now["wait"].append((int(S[2]), t0, t1, e0, e1, now["attn"], {"busy": busy, "queued": (waited() - w0) // 1000, "ahead": not e0.query()}))
    return out


def collect():
    """算完了的前向，把时间读出来写进开关文件。没算完的下次再看，不等。"""
    while now["wait"] and now["wait"][0][4].query():
        rid, t0, t1, e0, e1, attn, more = now["wait"].pop(0)
        i = HEAD + rid % ROWS * WIDE
        r = dict(zip(FIELDS, (int(x) for x in S[i: i + WIDE])))
        if r["id"] != rid:
            r = {**dict.fromkeys(FIELDS, 0), "at": int(t0 * 1e6), "busy": int(more["busy"])}
        add = {"cpu": (t1 - t0) * 1e6, "gpu": e0.elapsed_time(e1) * 1e3, "calls": 1, "attn": sum(x.elapsed_time(y) for x, y in attn) * 1e3, "layers": len(attn), "queued": more["queued"], "ahead": more["ahead"]}
        for k, v in add.items():
            r[k] += int(v)
        S[i] = 0
        S[i + 1: i + len(FIELDS)] = [r[k] for k in FIELDS[1:]]
        S[i] = rid


def pad():
    """垫约 150 毫秒的活：反复读一块显存。读显存功耗不高，频率也不会掉。"""
    import torch

    if now["pad"] is None:
        x = torch.ones(2**26, device="cuda")  # 256 MB
        for n in (50, 50):
            e = mark()
            for _ in range(n):
                x.sum()
            f = mark()
            f.synchronize()
        now["pad"] = x, max(1, int(150 / (e.elapsed_time(f) / n)))
    x, n = now["pad"]
    for _ in range(n):
        x.sum()
