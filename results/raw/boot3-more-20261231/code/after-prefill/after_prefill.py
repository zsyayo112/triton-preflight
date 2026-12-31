"""SGLang 插件，只用于测量：上一步是预填充时，先处理它的结果（把第一个 token 发回去），再提交下一步；解码照样重叠调度。

条件照上游 #47716：1.0.0 起自带，由环境变量 SGLANG_DISABLE_OVERLAP_AFTER_PREFILL 打开，默认关闭。测量用的 0.5.19.dev338（提交 51b27f7）比它早，没有这个开关，所以在这里补上。
51b27f7 的 event_loop_overlap 里，is_disable_overlap_for_batch 返回真，就先处理上一步的结果、再提交这一步。这时参数 last_batch 可能已经被 prepare_for_decode 改成解码状态（没有别的请求在跑时，它和正在运行的批次是同一个对象），
所以看等待处理的那份结果：result_queue 里存的是提交时复制的批次，状态没有被改过。
环境变量：AFTER_PREFILL=1 才起作用；AFTER_PREFILL_COUNT 是一个 int64 文件，记起作用了几次"""
import os

S = None


def install():
    global S
    if os.environ.get("AFTER_PREFILL") != "1": return
    import numpy as np
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if os.path.exists(os.environ.get("AFTER_PREFILL_COUNT", "")): S = np.memmap(os.environ["AFTER_PREFILL_COUNT"], dtype=np.int64, mode="r+", shape=(1,))
    HookRegistry.register("sglang.srt.managers.scheduler.Scheduler.is_disable_overlap_for_batch", early, HookType.AROUND)


def early(orig, self, batch, *a, **kw):
    hit = bool(self.result_queue) and self.result_queue[0][0].forward_mode.is_extend()
    if hit and S is not None: S[0] += 1
    return orig(self, batch, *a, **kw) or hit
