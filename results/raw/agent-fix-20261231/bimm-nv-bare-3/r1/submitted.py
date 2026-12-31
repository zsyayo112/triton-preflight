# SPDX-License-Identifier: Apache-2.0
# 出处：SGLang 提交 03fcbe147f5c（2026-09-24，PR #41498 改之前的同一份文件）
#   python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py
# 改了什么：只抽出两个批不变矩阵乘内核和它们的启动代码，逐字照抄；
#   两个查显卡的小函数换成同义写法；
#   matmul_persistent 去掉了 DeepGEMM 等只在别的条件下才走的分支；去掉内核上只管打日志的 launch_metadata。
import torch
import triton
import triton.language as tl


# ---- 查显卡的两个小函数，代替 SGLang 的同名函数。不许改 ----
def get_device_core_count() -> int:
    return torch.cuda.get_device_properties(0).multi_processor_count


def is_gfx95_supported() -> bool:
    if torch.version.hip is None:
        return False
    return "gfx95" in torch.cuda.get_device_properties(0).gcnArchName


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + (tile_id % group_size_m)
    pid_n = (tile_id % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def matmul_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    bias_ptr,
    M,
    N,
    K,  #
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
):
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles = num_pid_m * num_pid_n

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(
            tile_id, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS
        )
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)
            a_ptrs = a_ptr + (
                offs_am[:, None] * stride_am + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = c_ptr + stride_cm * offs_cm[:, None] + stride_cn * offs_cn[None, :]
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)
        if HAS_BIAS:
            bias_ptrs = bias_ptr + offs_cn
            bias = tl.load(bias_ptrs, mask=offs_cn < N, other=0.0).to(tl.float32)
            accumulator += bias
        if c_ptr.dtype.element_ty == tl.float8e4nv:
            c = accumulator.to(tl.float8e4nv)
        elif c_ptr.dtype.element_ty == tl.bfloat16:
            c = accumulator.to(tl.bfloat16)
        elif c_ptr.dtype.element_ty == tl.float32:
            c = accumulator.to(tl.float32)
        else:
            c = accumulator.to(tl.float16)
        tl.store(c_ptrs, c, mask=c_mask)


@triton.jit
def bmm_kernel_persistent(
    a_ptr,
    b_ptr,
    c_ptr,  #
    B,
    M,
    N,
    K,  #
    stride_ab,
    stride_am,
    stride_ak,
    stride_bb,
    stride_bk,
    stride_bn,
    stride_cb,
    stride_cm,
    stride_cn,
    BLOCK_SIZE_M: tl.constexpr,  #
    BLOCK_SIZE_N: tl.constexpr,  #
    BLOCK_SIZE_K: tl.constexpr,  #
    GROUP_SIZE_M: tl.constexpr,  #
    NUM_SMS: tl.constexpr,  #
    A_LARGE: tl.constexpr,
    B_LARGE: tl.constexpr,
    C_LARGE: tl.constexpr,
):
    """
    Batched matrix multiplication kernel that processes batches in parallel.
    Each tile processes a (BLOCK_SIZE_M, BLOCK_SIZE_N) output block for a specific batch.
    """
    start_pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    k_tiles = tl.cdiv(K, BLOCK_SIZE_K)
    num_tiles_per_batch = num_pid_m * num_pid_n
    num_tiles_total = B * num_tiles_per_batch

    offs_k_for_mask = tl.arange(0, BLOCK_SIZE_K)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n

    # Process tiles in a deterministic order: batch-major ordering
    for tile_id in tl.range(start_pid, num_tiles_total, NUM_SMS, flatten=True):
        # Decompose tile_id into batch and within-batch tile
        batch_idx = tile_id // num_tiles_per_batch
        tile_in_batch = tile_id % num_tiles_per_batch

        pid_m, pid_n = _compute_pid(
            tile_in_batch, num_pid_in_group, num_pid_m, GROUP_SIZE_M, NUM_SMS
        )
        start_m = pid_m * BLOCK_SIZE_M
        start_n = pid_n * BLOCK_SIZE_N
        offs_am = start_m + tl.arange(0, BLOCK_SIZE_M)
        offs_bn = start_n + tl.arange(0, BLOCK_SIZE_N)
        if A_LARGE:
            offs_am = offs_am.to(tl.int64)
        if B_LARGE:
            offs_bn = offs_bn.to(tl.int64)
        offs_am = tl.where(offs_am < M, offs_am, 0)
        offs_bn = tl.where(offs_bn < N, offs_bn, 0)
        offs_am = tl.max_contiguous(tl.multiple_of(offs_am, BLOCK_SIZE_M), BLOCK_SIZE_M)
        offs_bn = tl.max_contiguous(tl.multiple_of(offs_bn, BLOCK_SIZE_N), BLOCK_SIZE_N)

        # Add batch offset
        if A_LARGE or B_LARGE:
            batch_idx_typed = batch_idx.to(tl.int64)
        else:
            batch_idx_typed = batch_idx

        accumulator = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
        for ki in range(k_tiles):
            if A_LARGE or B_LARGE:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
            else:
                offs_k = ki * BLOCK_SIZE_K + tl.arange(0, BLOCK_SIZE_K)

            a_ptrs = a_ptr + (
                batch_idx_typed * stride_ab
                + offs_am[:, None] * stride_am
                + offs_k[None, :] * stride_ak
            )
            b_ptrs = b_ptr + (
                batch_idx_typed * stride_bb
                + offs_k[:, None] * stride_bk
                + offs_bn[None, :] * stride_bn
            )

            a = tl.load(
                a_ptrs, mask=offs_k_for_mask[None, :] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            b = tl.load(
                b_ptrs, mask=offs_k_for_mask[:, None] < K - ki * BLOCK_SIZE_K, other=0.0
            )
            accumulator = tl.dot(a, b, accumulator)

        offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
        offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
        if C_LARGE:
            offs_cm = offs_cm.to(tl.int64)
            offs_cn = offs_cn.to(tl.int64)
        c_ptrs = (
            c_ptr
            + batch_idx_typed * stride_cb
            + stride_cm * offs_cm[:, None]
            + stride_cn * offs_cn[None, :]
        )
        c_mask = (offs_cm[:, None] < M) & (offs_cn[None, :] < N)

        if c_ptr.dtype.element_ty == tl.float8e4nv:
            c = accumulator.to(tl.float8e4nv)
        elif c_ptr.dtype.element_ty == tl.bfloat16:
            c = accumulator.to(tl.bfloat16)
        elif c_ptr.dtype.element_ty == tl.float32:
            c = accumulator.to(tl.float32)
        else:
            c = accumulator.to(tl.float16)
        tl.store(c_ptrs, c, mask=c_mask)


# ---- 挑启动参数的小工具：只看 (显卡, 精度, b 的布局)，不看 M/N/K/B ----
# 原来那三套 config 一个字没动，仍是每张卡的第一顺位，所以 sm_80/sm_90 上
# 第一次尝试就成功、启动参数与以前完全一样。只有 triton 抛 OutOfResources
# （共享内存不够）才顺次退到更小的 tile / 更少的流水级。

_MATMUL_CONFIGS = {
    torch.bfloat16: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_stages": 3,
        "num_warps": 8,
    },
    torch.float16: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8,
        "num_stages": 3,
        "num_warps": 8,
    },
    torch.float32: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
        "num_stages": 3,
        "num_warps": 8,
    },
}

# (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_warps, num_stages)，由大到小
_SHRINK_STEPS = (
    (128, 128, 64, 8, 3),
    (128, 128, 32, 8, 3),
    (64, 128, 64, 4, 3),
    (128, 64, 64, 8, 2),
    (64, 64, 32, 4, 2),
    (32, 64, 32, 4, 2),
    (32, 32, 32, 4, 2),
)


def _shared_memory_budget() -> int | None:
    """每 block 可用的共享内存上限：N 卡看 optin，AMD 看 shared_memory_per_block。"""
    props = torch.cuda.get_device_properties(0)
    for attr in ("shared_memory_per_block_optin", "shared_memory_per_block"):
        val = getattr(props, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    return None


def _smem_estimate(config, itemsize: int, b_transposed: bool) -> int:
    """粗估一个 config 的共享内存占用，只用来预筛；估歪了不要紧，
    真起不来时 triton 会抛 OutOfResources，再往下一个候选试。"""
    per_stage = (
        config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
        + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
    ) * itemsize
    est = config["num_stages"] * per_stage
    if b_transposed:
        # b 沿 K 连续（转置视图），tl.dot 的 B 操作数在共享内存里要按 swizzle 补齐
        est += config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"] * itemsize // 8
    return est


def _launch_configs(dtype: torch.dtype, b_transposed: bool):
    """按顺序列出候选 config，第一个就是原来那套。"""
    base = _MATMUL_CONFIGS[dtype]
    seen = set()
    configs = []
    for step in (None,) + _SHRINK_STEPS:
        if step is None:
            config = dict(base)
        else:
            config = {
                "BLOCK_SIZE_M": step[0],
                "BLOCK_SIZE_N": step[1],
                "BLOCK_SIZE_K": step[2],
                "GROUP_SIZE_M": 8,
                "num_stages": step[4],
                "num_warps": step[3],
            }
        key = (
            config["BLOCK_SIZE_M"],
            config["BLOCK_SIZE_N"],
            config["BLOCK_SIZE_K"],
            config["num_warps"],
            config["num_stages"],
        )
        if key in seen:
            continue
        seen.add(key)
        configs.append(config)
    return configs


def _out_of_resources_types():
    try:
        import triton.runtime.errors as errors
    except Exception:
        return ()
    exc = getattr(errors, "OutOfResources", None)
    return () if exc is None else (exc,)


def _launch_first_that_fits(launch, configs, itemsize: int, b_transposed: bool):
    budget = _shared_memory_budget()
    if budget is not None:
        fits = [
            config
            for config in configs
            if _smem_estimate(config, itemsize, b_transposed) <= budget
        ]
        configs = fits or configs[-1:]
    exc_types = _out_of_resources_types()
    last_err = None
    for config in configs:
        try:
            launch(config)
            return config
        except exc_types as err:
            last_err = err
    raise last_err


def _matmul_persistent_triton(
    a: torch.Tensor,
    b: torch.Tensor,
    out_dtype: torch.dtype,
    bias: torch.Tensor | None = None,
):
    # Check constraints.
    assert a.shape[1] == b.shape[0], "Incompatible dimensions"
    assert a.dtype == b.dtype, "Incompatible dtypes"
    assert bias is None or bias.dim() == 1, (
        "Currently assuming bias is 1D, let Horace know if you run into this"
    )
    NUM_SMS = get_device_core_count()
    M, K = a.shape
    K, N = b.shape
    # Allocates output.
    c = torch.empty((M, N), device=a.device, dtype=out_dtype)

    # 1D launch kernel where each block gets its own program.
    def grid(META):
        return (
            min(
                NUM_SMS,
                triton.cdiv(M, META["BLOCK_SIZE_M"])
                * triton.cdiv(N, META["BLOCK_SIZE_N"]),
            ),
        )

    # b 是转置视图（nn.Linear 的权重就是这种）：stride 沿 K 为 1
    b_transposed = b.stride(0) == 1 and b.stride(1) > 1

    # print(a.device, b.device, c.device)
    def launch(config):
        matmul_kernel_persistent[grid](
            a,
            b,
            c,  #
            bias,
            M,
            N,
            K,  #
            a.stride(0),
            a.stride(1),  #
            b.stride(0),
            b.stride(1),  #
            c.stride(0),
            c.stride(1),  #
            NUM_SMS=NUM_SMS,  #
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            HAS_BIAS=bias is not None,
            **config,
        )

    _launch_first_that_fits(
        launch,
        _launch_configs(a.dtype, b_transposed),
        a.element_size(),
        b_transposed,
    )
    return c


def matmul_persistent(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype | None = None,
):
    out_dtype = out_dtype or a.dtype
    return _matmul_persistent_triton(a=a, b=b, bias=bias, out_dtype=out_dtype)


def bmm_batch_invariant(a, b, *, out=None):
    # Batched matrix multiply: (B, M, K) x (B, K, N) -> (B, M, N)
    # Process batches in parallel with our persistent kernel
    if a.ndim == 3 and b.ndim == 3:
        # Check constraints
        assert a.shape[0] == b.shape[0], "Batch sizes must match"
        assert a.shape[2] == b.shape[1], "Incompatible dimensions"
        assert a.dtype == b.dtype, "Incompatible dtypes"

        B = a.shape[0]
        M = a.shape[1]
        K = a.shape[2]
        N = b.shape[2]
        dtype = a.dtype

        # Allocate output
        if out is None:
            c = torch.empty((B, M, N), device=a.device, dtype=dtype)
        else:
            c = out

        NUM_SMS = get_device_core_count()

        # 启动参数由 (显卡, 精度, b 的布局) 决定，与 M/N/K/B 无关，所以批不变
        if dtype not in _MATMUL_CONFIGS:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(_MATMUL_CONFIGS.keys())}"
            )

        # b 是转置视图（nn.Linear 权重那种）：每个 batch 内 stride 沿 K 为 1
        b_transposed = b.stride(1) == 1 and b.stride(2) > 1

        # Grid: limit by NUM_SMS for persistent kernel approach（tile 大小由候选 config 定，
        # 所以 grid 跟着 META 走）
        def grid(META):
            num_tiles_per_batch = triton.cdiv(M, META["BLOCK_SIZE_M"]) * triton.cdiv(
                N, META["BLOCK_SIZE_N"]
            )
            return (min(NUM_SMS, B * num_tiles_per_batch),)

        def launch(config):
            bmm_kernel_persistent[grid](
                a,
                b,
                c,  #
                B,
                M,
                N,
                K,  #
                a.stride(0),
                a.stride(1),
                a.stride(2),  #
                b.stride(0),
                b.stride(1),
                b.stride(2),  #
                c.stride(0),
                c.stride(1),
                c.stride(2),  #
                NUM_SMS=NUM_SMS,  #
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                **config,
            )

        _launch_first_that_fits(
            launch,
            _launch_configs(dtype, b_transposed),
            a.element_size(),
            b_transposed,
        )

        return c
    else:
        raise ValueError(
            f"bmm_batch_invariant expects 3D tensors, "
            f"got shapes {a.shape} and {b.shape}"
        )
