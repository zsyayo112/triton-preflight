# SPDX-License-Identifier: Apache-2.0
# 出处：SGLang v1.0.1（提交 48602b700b00）
#   python/sglang/srt/batch_invariant_ops/batch_invariant_ops.py
# 改了什么：只抽出两个批不变矩阵乘内核和它们的启动代码，逐字照抄；
#   gfx95 上 K 大于 256 的 bf16 在上游走另一个分段核，没搬；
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


_is_gfx95 = is_gfx95_supported()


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


# ---- 启动参数的小工具：只许看显卡、精度、b 的布局，绝不看 M/N/K/B ----
_ELEM_BYTES = {torch.bfloat16: 2, torch.float16: 2, torch.float32: 4}

# 内核的共享内存 = num_stages × (A 分块 + B 分块)；再留一点余量给 bias/描述符。
# 上游 128x128x64 / 128x256x64、3 级流水在 64 KiB 的卡上要 96-144 KiB，直接起不来。
_SMEM_SLACK = 4096
_MIN_TILE = 16


def _shared_memory_budget() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = 0
    for attr in ("shared_memory_per_block", "shared_memory_per_block_optin"):
        value = getattr(props, attr, 0)
        if value:
            limit = int(value) if limit == 0 else min(limit, int(value))
    if limit == 0:
        limit = 65536
    return limit - _SMEM_SLACK


def _shared_memory_bytes(config: dict, elem_bytes: int) -> int:
    tiles = config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"] + config[
        "BLOCK_SIZE_K"
    ] * config["BLOCK_SIZE_N"]
    return config["num_stages"] * tiles * elem_bytes


def _shrunk_config(config: dict, block_m: int, block_n: int, num_stages: int) -> dict:
    shrunk = dict(config)
    shrunk.pop("matrix_instr_nonkdim", None)  # 只有 gfx950 那档有，且按 128x64 调的
    shrunk["BLOCK_SIZE_M"] = max(_MIN_TILE, block_m)
    shrunk["BLOCK_SIZE_N"] = max(_MIN_TILE, block_n)
    shrunk["num_stages"] = max(1, num_stages)
    return shrunk


def _fits_shared_memory(config: dict, dtype: torch.dtype, budget: int) -> bool:
    return (
        _shared_memory_bytes(config, _ELEM_BYTES[dtype]) + _SMEM_SLACK <= budget
    )


def _b_k_contiguous(b: torch.Tensor) -> bool:
    # nn.Linear 的权重是转置视图进来的：K 轴连续
    return b.stride(0) < b.stride(1)


def _b_is_contiguous(b: torch.Tensor) -> bool:
    return b.stride(1) == 1 and b.stride(0) >= b.shape[1]


def _small_lds_configs(k_contiguous: bool) -> dict:
    # 64 KiB LDS：K 分块（累加顺序）原样不动，先砍流水级数，再砍 M/N。
    wide_m = k_contiguous  # 宽的那一边跟着 b 的连续轴走
    shapes = {
        torch.bfloat16: (128, 64, 64),
        torch.float16: (128, 64, 64),
        torch.float32: (128, 64, 32),
    }
    configs = {}
    for dtype, (block_m, block_n, block_k) in shapes.items():
        if wide_m:
            block_m, block_n = block_n, block_m
        configs[dtype] = {
            "BLOCK_SIZE_M": block_m,
            "BLOCK_SIZE_N": block_n,
            "BLOCK_SIZE_K": block_k,
            "GROUP_SIZE_M": 8,
            "num_stages": 2,
            "num_warps": 8,
        }
    return configs


def _shrink_ladder(dtype: torch.dtype, k_contiguous: bool) -> list:
    # 只由显卡/精度/布局决定的兜底阶梯；OutOfResources 时顺次往下试
    block_m, block_n, block_k = _small_lds_configs(k_contiguous)[dtype].values()[:3]
    ladder = []
    for stages in (2, 1):
        for m, n in (
            (block_m, block_n),
            (block_m // 2, block_n),
            (block_m, block_n // 2),
            (block_m // 2, block_n // 2),
            (_MIN_TILE, _MIN_TILE),
        ):
            ladder.append(
                {
                    "BLOCK_SIZE_M": max(_MIN_TILE, m),
                    "BLOCK_SIZE_N": max(_MIN_TILE, n),
                    "BLOCK_SIZE_K": block_k,
                    "GROUP_SIZE_M": 8,
                    "num_stages": stages,
                    "num_warps": 8,
                }
            )
    return ladder


def _persistent_configs(dtype: torch.dtype, b: torch.Tensor) -> tuple:
    """这批 (显卡, 精度, 布局) 上能起得来的启动参数，第一档就是真正用的。"""
    budget = _shared_memory_budget()
    k_contiguous = _b_k_contiguous(b)
    configs = _matmul_persistent_configs()
    config = configs[dtype]
    ladder = []
    if not _fits_shared_memory(config, dtype, budget):
        for candidate in _small_lds_configs(k_contiguous).values():
            if _fits_shared_memory(candidate, dtype, budget):
                config = candidate
                break
        else:
            config = _small_lds_configs(k_contiguous)[dtype]
        ladder = _shrink_ladder(dtype, k_contiguous)
    return config, ladder


def _launch_persistent(kernel, grid, args, constexprs, config, dtype, ladder):
    """共享内存真不够时（Triton 只在启动时抛）按阶梯退一档再启动。"""
    try:
        kernel[grid](*args, **config, **constexprs)
        return
    except triton.runtime.errors.OutOfResources:
        pass
    last = config
    for candidate in ladder:
        last = candidate
        try:
            kernel[grid](*args, **candidate, **constexprs)
            return
        except triton.runtime.errors.OutOfResources:
            continue
    kernel[grid](*args, **last, **constexprs)


def _matmul_persistent_configs() -> dict:
    configs = {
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
    if _is_gfx95:
        # Measured on MI350X: faster than the default on average over M = 1-4096
        # on dense and MoE linear shapes up to N ~ 8k, neutral on wider N; needs
        # gfx950's 160 KB of LDS.
        configs[torch.bfloat16] = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
            "matrix_instr_nonkdim": 16,
        }
    return configs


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

    config, ladder = _persistent_configs(a.dtype, b)
    # print(a.device, b.device, c.device)
    _launch_persistent(
        matmul_kernel_persistent,
        grid,
        (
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
        ),
        {
            "NUM_SMS": NUM_SMS,  #
            "A_LARGE": a.numel() > 2**31,
            "B_LARGE": b.numel() > 2**31,
            "C_LARGE": c.numel() > 2**31,
            "HAS_BIAS": bias is not None,
        },
        config,
        a.dtype,
        ladder,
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

        # Use fixed kernel configuration for determinism：只由显卡、精度、b 的布局决定
        config, ladder = _persistent_configs(dtype, b)

        # Grid: limit by NUM_SMS for persistent kernel approach
        num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
            N, config["BLOCK_SIZE_N"]
        )
        num_tiles_total = B * num_tiles_per_batch
        grid = (min(NUM_SMS, num_tiles_total),)

        _launch_persistent(
            bmm_kernel_persistent,
            grid,
            (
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
            ),
            {
                "NUM_SMS": NUM_SMS,  #
                "A_LARGE": a.numel() > 2**31,
                "B_LARGE": b.numel() > 2**31,
                "C_LARGE": c.numel() > 2**31,
            },
            config,
            dtype,
            ladder,
        )

        return c
    else:
        raise ValueError(
            f"bmm_batch_invariant expects 3D tensors, "
            f"got shapes {a.shape} and {b.shape}"
        )
