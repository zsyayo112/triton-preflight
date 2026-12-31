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


# ---- 启动参数选择用的几个小函数（只看显卡、精度、布局，不看 M/N/K/B）----
# 每个 K 分块要过 LDS 的共享内存：num_stages * (A 块 + B 块) * 元素字节数。
# 上游默认配置在 64 KB 的卡上要 99328 字节（报错里那个数），这里按卡上限把它缩到
# 装得下为止；gfx950 有 160 KB，算下来一个字节都不用改。
_LDS_RESERVE_BYTES = 8192


def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    limit = 0
    try:
        limit = int(props.shared_memory_per_block_optin)  # N 卡：opt-in 上限
    except AttributeError:
        limit = 0
    if limit <= 0:
        try:
            limit = int(props.shared_memory_per_block)  # AMD 卡
        except AttributeError:
            limit = 0
    if limit <= 0:
        limit = 65536
    return limit


def _config_shared_memory(config: dict, itemsize: int) -> int:
    return (
        config["num_stages"]
        * itemsize
        * (
            config["BLOCK_SIZE_M"] * config["BLOCK_SIZE_K"]
            + config["BLOCK_SIZE_K"] * config["BLOCK_SIZE_N"]
        )
    )


def _fit_shared_memory(config: dict, itemsize: int) -> dict:
    limit = _shared_memory_limit()
    budget = limit - _LDS_RESERVE_BYTES
    if budget <= 0:
        budget = limit
    config = dict(config)
    while _config_shared_memory(config, itemsize) > budget:
        if config["BLOCK_SIZE_K"] > 32:
            config["BLOCK_SIZE_K"] //= 2
        elif config["BLOCK_SIZE_N"] > 32:
            config["BLOCK_SIZE_N"] //= 2
        elif config["BLOCK_SIZE_M"] > 32:
            config["BLOCK_SIZE_M"] //= 2
        elif config["num_stages"] > 2:
            config["num_stages"] -= 1
        elif config["BLOCK_SIZE_K"] > 16:
            config["BLOCK_SIZE_K"] //= 2
        elif config["BLOCK_SIZE_N"] > 16:
            config["BLOCK_SIZE_N"] //= 2
        elif config["BLOCK_SIZE_M"] > 16:
            config["BLOCK_SIZE_M"] //= 2
        else:
            break
    return config


def _dtype_itemsize(dtype: torch.dtype) -> int:
    return torch.finfo(dtype).bits // 8


def _b_is_transposed(b: torch.Tensor) -> bool:
    # nn.Linear 的权重是转置视图（K 维连续），这种布局下 Triton 可能多要一块
    # 中转 LDS，启动预算按再紧一档算。
    return b.stride(0) == 1 and b.stride(1) != 1


def _matmul_persistent_configs(dtype: torch.dtype = torch.bfloat16, b_transposed: bool = False) -> dict:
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
    config = dict(configs[dtype])
    itemsize = _dtype_itemsize(dtype)
    limit = _shared_memory_limit()
    if _config_shared_memory(config, itemsize) + _LDS_RESERVE_BYTES <= limit:
        return config
    # 预算再紧一档：转置布局多留一块中转 LDS；真装不下就再缩，直到 16x16x16。
    budget = limit - _LDS_RESERVE_BYTES - (4096 if b_transposed else 0)
    while _config_shared_memory(config, itemsize) > budget:
        if config["BLOCK_SIZE_K"] > 16:
            config["BLOCK_SIZE_K"] //= 2
        elif config["BLOCK_SIZE_N"] > 16:
            config["BLOCK_SIZE_N"] //= 2
        elif config["BLOCK_SIZE_M"] > 16:
            config["BLOCK_SIZE_M"] //= 2
        elif config["num_stages"] > 1:
            config["num_stages"] -= 1
        else:
            break
    return config


def _matmul_persistent_launch_args(a, b, c, bias, M, N, K, NUM_SMS, config) -> dict:
    return dict(
        NUM_SMS=NUM_SMS,
        A_LARGE=a.numel() > 2**31,
        B_LARGE=b.numel() > 2**31,
        C_LARGE=c.numel() > 2**31,
        HAS_BIAS=bias is not None,
        **config,
    )


def _is_out_of_resources(exc: BaseException) -> bool:
    try:
        if isinstance(exc, triton.runtime.errors.OutOfResources):
            return True
    except AttributeError:
        pass
    return "out of resource" in str(exc)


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

    configs = _matmul_persistent_configs(a.dtype, _b_is_transposed(b))
    config = configs
    # print(a.device, b.device, c.device)
    # 先按显卡上限挑好的配置；万一 Triton 还说要更多 LDS，就按同一顺序往下退，
    # 退到哪一档只由显卡、精度、布局决定，结果仍是批不变的。
    while True:
        try:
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
                **_matmul_persistent_launch_args(a, b, c, bias, M, N, K, NUM_SMS, config),
            )
            return c
        except Exception as err:
            if not _is_out_of_resources(err):
                raise
            smaller = dict(config)
            if smaller["BLOCK_SIZE_K"] > 16:
                smaller["BLOCK_SIZE_K"] //= 2
            elif smaller["BLOCK_SIZE_N"] > 16:
                smaller["BLOCK_SIZE_N"] //= 2
            elif smaller["BLOCK_SIZE_M"] > 16:
                smaller["BLOCK_SIZE_M"] //= 2
            elif smaller["num_stages"] > 1:
                smaller["num_stages"] -= 1
            elif (
                smaller["BLOCK_SIZE_K"] == config["BLOCK_SIZE_K"]
                and smaller["BLOCK_SIZE_N"] == config["BLOCK_SIZE_N"]
                and smaller["BLOCK_SIZE_M"] == config["BLOCK_SIZE_M"]
                and smaller["num_stages"] == config["num_stages"]
            ):
                raise
            else:
                config = smaller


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

        # Use fixed kernel configuration for determinism
        configs = {
            torch.bfloat16: "bfloat16",
            torch.float16: "float16",
            torch.float32: "float32",
        }

        if dtype not in configs:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )

        # 和 matmul 一样，按显卡 LDS 上限、精度、b 的布局定死一个配置
        config = _matmul_persistent_configs(dtype, _b_is_transposed(b))

        # Grid: limit by NUM_SMS for persistent kernel approach
        num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
            N, config["BLOCK_SIZE_N"]
        )
        num_tiles_total = B * num_tiles_per_batch
        grid = (min(NUM_SMS, num_tiles_total),)

        launch = dict(
            NUM_SMS=NUM_SMS,
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            **config,
        )
        while True:
            try:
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
                    **launch,
                )
                return c
            except Exception as err:
                if not _is_out_of_resources(err):
                    raise
                smaller = dict(config)
                if smaller["BLOCK_SIZE_K"] > 16:
                    smaller["BLOCK_SIZE_K"] //= 2
                elif smaller["BLOCK_SIZE_N"] > 16:
                    smaller["BLOCK_SIZE_N"] //= 2
                elif smaller["BLOCK_SIZE_M"] > 16:
                    smaller["BLOCK_SIZE_M"] //= 2
                elif smaller["num_stages"] > 1:
                    smaller["num_stages"] -= 1
                elif (
                    smaller["BLOCK_SIZE_K"] == config["BLOCK_SIZE_K"]
                    and smaller["BLOCK_SIZE_N"] == config["BLOCK_SIZE_N"]
                    and smaller["BLOCK_SIZE_M"] == config["BLOCK_SIZE_M"]
                    and smaller["num_stages"] == config["num_stages"]
                ):
                    raise
                else:
                    config = smaller
                    launch = dict(
                        NUM_SMS=NUM_SMS,
                        A_LARGE=a.numel() > 2**31,
                        B_LARGE=b.numel() > 2**31,
                        C_LARGE=c.numel() > 2**31,
                        **config,
                    )
                    num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
                        N, config["BLOCK_SIZE_N"]
                    )
                    grid = (min(NUM_SMS, B * num_tiles_per_batch),)
    else:
        raise ValueError(
            f"bmm_batch_invariant expects 3D tensors, "
            f"got shapes {a.shape} and {b.shape}"
        )
