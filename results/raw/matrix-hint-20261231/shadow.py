"""影子启动：在没有目标显卡的机器上，让 SGLang 的真实启动函数走一遍，截下它会用的启动参数并只编译不启动。"""
import os, re, time, types

GPUS = {  # 型号: (后端, 架构, 波宽, 计算单元/核心数, 共享内存上限, 显存GB)
    "gfx942": ("hip", "gfx942", 64, 304, 65536, 192), "gfx950": ("hip", "gfx950", 64, 256, 163840, 288),
    "gfx1100": ("hip", "gfx1100", 32, 96, 65536, 48), "gfx1151": ("hip", "gfx1151", 32, 40, 65536, 96),
    "gfx1201": ("hip", "gfx1201", 32, 64, 65536, 32), "gfx1200": ("hip", "gfx1200", 32, 32, 65536, 16),
    "sm75": ("cuda", 75, 32, 36, 65536, 8), "sm80": ("cuda", 80, 32, 108, 166912, 40), "sm86": ("cuda", 86, 32, 82, 101376, 24),
    "sm89": ("cuda", 89, 32, 128, 101376, 24), "sm90": ("cuda", 90, 32, 132, 232448, 80),
}
RECORDS = []


def install(gpu):
    backend, arch, warp, cores, _, mem = GPUS[gpu]
    import torch
    hip = backend == "hip"
    props = types.SimpleNamespace(name=f"shadow-{gpu}", multi_processor_count=cores, total_memory=mem << 30,
                                  major=int(arch[3:-2]) if hip else arch // 10, minor=int(arch[-2], 16) if hip else arch % 10)
    if hip:
        props.gcnArchName = arch
    torch.cuda.is_available = lambda: True
    torch.cuda.device_count = lambda: 1
    torch.cuda.current_device = lambda: 0
    torch.cuda.get_device_properties = lambda d=None: props
    torch.cuda.get_device_name = lambda d=None: props.name
    torch.cuda.get_device_capability = lambda d=None: (props.major, props.minor)
    torch.version.hip, torch.version.cuda = ("7.2.4", None) if hip else (None, "13.0")

    from triton.backends.compiler import GPUTarget
    from triton.backends.driver import DriverBase
    from triton.runtime.driver import driver
    from triton.runtime.jit import JITFunction

    class Shadow(DriverBase):
        def __init__(self): pass
        @staticmethod
        def is_active(): return True
        def get_current_target(self): return GPUTarget(backend, arch, warp)
        def get_current_device(self): return 0
        def set_current_device(self, d): pass
        def get_current_stream(self, d=None): return 0
        def get_active_torch_device(self): return torch.device("cpu")
        def get_device_interface(self): return torch.cuda
        def get_benchmarker(self): raise RuntimeError("影子启动不计时")
        def map_python_to_cpp_type(self, ty):
            import importlib
            return importlib.import_module(f"triton.backends.{'amd' if hip else 'nvidia'}.driver").ty_to_cpp(ty)
        def __getattr__(self, n): raise AttributeError(f"影子驱动没有 {n}")

    driver.set_active(Shadow())
    real_run = JITFunction.run

    def run(self, *args, grid, warmup, **kw):
        t = time.perf_counter(); rec = dict(kernel=self.__name__, gpu=gpu, grid=real_grid(self, grid, args, kw))
        try:
            k = real_run(self, *args, grid=grid, warmup=True, **kw)
            rec.update(stats(k, gpu))
        except Exception as e:
            rec.update(verdict="编译失败", error=f"{type(e).__name__}: {str(e)[:300]}"); k = None
        names = [p.name for p in self.params if p.is_constexpr]
        rec["consts"] = {n: kw[n] for n in names if n in kw and isinstance(kw[n], (int, float, bool, type(None)))}
        rec["opts"] = {n: v for n, v in kw.items() if n in ("num_warps", "num_stages", "waves_per_eu", "matrix_instr_nonkdim", "kpack")}
        rec["sec"] = round(time.perf_counter() - t, 1); RECORDS.append(rec)
        return k

    JITFunction.run = run


def real_grid(jit, grid, args, kw):
    """发射规模。grid 可能是函数，要用真实参数算一遍（Triton 在 warmup 模式下不算它）"""
    if callable(grid):
        names = [p.name for p in jit.params]
        bound = dict(zip(names, args)); bound.update({k: v for k, v in kw.items() if k in names})
        grid = grid(bound)
    return [int(g) for g in grid]


def stats(k, gpu):
    """只认 Triton 自己在启动前检查的那个数（compiler.py 的 _init_handles：metadata.shared > 卡的上限就报 OutOfResources）。
    汇编里的 group_segment_fixed_size 对 AMD 恒为 0（共享内存在启动时才给），不能用。缺字段就报错，不许当成 0。"""
    limit = GPUS[gpu][4]; shared = k.metadata.shared
    if not isinstance(shared, int):
        raise RuntimeError(f"编译结果没有共享内存字段：{shared!r}")
    out = dict(shared=shared)
    if "amdgcn" in k.asm:
        a = k.asm["amdgcn"]
        def g(p):
            m = re.search(p, a)
            if not m: raise RuntimeError(f"汇编里找不到字段 {p}")
            return int(m.group(1))
        out.update(static_lds=g(r"\.amdhsa_group_segment_fixed_size (\d+)"), scratch=g(r"\.private_segment_fixed_size:\s*(\d+)"),
                   vgpr=g(r"\.vgpr_count:\s*(\d+)"), vgpr_spill=g(r"\.vgpr_spill_count:\s*(\d+)"), sgpr_spill=g(r"\.sgpr_spill_count:\s*(\d+)"),
                   insts=len(re.findall(r"^\s+[vs]_\w+", a, re.M)), matmul=sorted(set(re.findall(r"v_(?:wmma|mfma)_\w+", a)))[:3])
    else:
        p = k.asm["ptx"]
        out.update(insts=len(re.findall(r";", p)), matmul=sorted(set(re.findall(r"\b(?:mma|wgmma|tcgen05)\.[a-z]+", p)))[:3])
    out["limit"] = limit
    out["verdict"] = "装不下" if shared > limit else "能启动"
    return out
