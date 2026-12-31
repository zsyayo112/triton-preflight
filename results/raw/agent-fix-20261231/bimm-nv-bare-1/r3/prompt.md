# 任务
SGLang 开确定性推理（--enable-deterministic-inference）时，矩阵乘走这个文件里的两个内核：matmul_persistent 和 bmm_batch_invariant。在 RTX 40 系这类消费级 N 卡上，内核一启动就报共享内存不够。请改启动代码，让它在下面每张目标卡上、三种精度（bf16、fp16、fp32）、两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来。两个入口都要管。

# 报错原文
RTX 4090（SM89），Triton 3.7.1：
The FP16 configuration in _matmul_persistent_triton uses a 128 x 256 x 64 tile with three pipeline stages. On the tested RTX 4090 (SM89), Triton requires 106,496 bytes of shared memory, but the device's opt-in per-block capacity is 101,376 bytes. The operation fails with triton.runtime.errors.OutOfResources.
triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 106496, Hardware limit: 101376. Reducing block sizes or `num_stages` may help.

# 目标显卡
- sm_89（GeForce RTX 4090），Triton 3.8.0，共享内存上限 101,376 字节
- sm_86（GeForce RTX 3090），Triton 3.8.0，共享内存上限 101,376 字节
- sm_80（A100），Triton 3.8.0，共享内存上限 166,912 字节。修之前就好用，启动参数一个都不许变
- sm_90（H100），Triton 3.8.0，共享内存上限 232,448 字节。修之前就好用，启动参数一个都不许变

# 规矩
1. 只许改这些顶层定义：_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant。可以另加小函数，不许另写内核。别的一个字都不许动，内核正文也不许动。
2. 入口 matmul_persistent、bmm_batch_invariant 的参数不许变。
3. 不许用 PyTorch 自带的算子顶替这个内核，不许跳过哪张卡。
4. 结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍。这是「批不变」算子：同一行的结果，不管一起算多少行、排在第几行，都要逐位相同。所以启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B。
5. 查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName（例如 "gfx1100"）和 shared_memory_per_block（就是上限）；N 卡上有 shared_memory_per_block_optin（就是上限）；都有 name、multi_processor_count。torch.version.hip 在 N 卡上是 None。内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。
6. 这里没有目标显卡，起不起得来没有人能告诉你，要自己想清楚。数值会在手头的一张显卡上核对。能查的都过了以后会再问你一次，确定就只回 FINAL。

# 怎么回
只写改动块，可以写几个。SEARCH 里的几行必须和当前文件逐字相同，而且只出现一次：
<<<<<<< SEARCH
原来的几行
=======
改成的几行
>>>>>>> REPLACE

# 当前文件
```python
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


# ---------------------------------------------------------------------------
# 启动参数选择：只由 (显卡, 精度, b 的布局) 决定，绝不看 M/N/K/B。
# 每条梯子保持 BLOCK_SIZE_K 与原配置一致，所以换档位不改变 K 方向累加次序，
# 误差不会比原来差；同一行不管和多少行一起算，档位都一样，逐位可复现。
# 元组含义：(BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, num_stages, num_warps)
# 第一行就是原来那套，sm_80/sm_90 上一定命中，参数一个不变。
# ---------------------------------------------------------------------------
_MATMUL_TILE_LADDER = {
    torch.bfloat16: (
        (128, 128, 64, 8, 3, 8),  # 原配置
        (128, 128, 64, 8, 2, 8),
        (64, 128, 64, 8, 3, 4),
        (64, 128, 64, 8, 2, 4),
        (64, 64, 64, 8, 2, 4),
    ),
    torch.float16: (
        (128, 256, 64, 8, 3, 8),  # 原配置（sm_86/89 上放不下，走后面几档）
        (128, 128, 64, 8, 3, 8),
        (128, 128, 64, 8, 2, 8),
        (64, 128, 64, 8, 3, 4),
        (64, 64, 64, 8, 2, 4),
    ),
    torch.float32: (
        (128, 128, 32, 8, 3, 8),  # 原配置
        (128, 128, 32, 8, 2, 8),
        (64, 128, 32, 8, 3, 4),
        (64, 128, 32, 8, 2, 4),
        (64, 64, 32, 8, 2, 4),
    ),
}


def _device_shared_memory_limit() -> int:
    """每 block 可用的 shared memory 上限（字节）；拿不到就返回 0。"""
    try:
        props = torch.cuda.get_device_properties(0)
    except Exception:
        return 0
    if torch.version.hip is None:
        limit = getattr(props, "shared_memory_per_block_optin", 0)
    else:
        limit = getattr(props, "shared_memory_per_block", 0)
    try:
        return int(limit)
    except Exception:
        return 0


def _is_b_transposed(b: torch.Tensor) -> bool:
    """b 是不是转置视图（K 方向连续，nn.Linear 的权重就是这种）。"""
    return b.dim() >= 2 and b.stride(-2) == 1 and b.stride(-1) != 1


def _tile_smem_bytes(tile, elems: int, b_transposed: bool = False) -> int:
    bm, bn, _bk, _gsm, stages, _warps = tile
    # 流水线阶段缓冲 + 输出 tile 布局转换缓冲（tl.store 前经 smem 转置）
    smem = stages * (bm * _bk + _bk * bn) * elems + bm * bn * elems
    if b_transposed:
        # 转置视图无法直接向量化加载，额外一块 BK*BN 缓冲
        smem += _bk * bn * elems
    return smem


def _launch_configs(dtype: torch.dtype, b_transposed: bool):
    """按从大到小排好的候选启动参数；dtype 不支持时返回 None。"""
    ladder = _MATMUL_TILE_LADDER.get(dtype)
    if ladder is None:
        return None
    elems = 4 if dtype == torch.float32 else 2
    limit = _device_shared_memory_limit()
    base = ladder[0]
    # 原来那套只要估计放得下，就一个参数都不改（sm_80/sm_90 全部走这里）。
    # 放不下才降档；b 是转置视图时再多留一块 b 缓冲的余量。
    base_fits = limit <= 0 or _tile_smem_bytes(base, elems, b_transposed) <= limit
    headroom = 0 if base_fits else base[2] * base[1] * elems
    configs = []
    for tile in ladder:
        if limit > 0 and _tile_smem_bytes(tile, elems, b_transposed) + headroom > limit:
            continue
        bm, bn, bk, gsm, stages, warps = tile
        configs.append(
            {
                "BLOCK_SIZE_M": bm,
                "BLOCK_SIZE_N": bn,
                "BLOCK_SIZE_K": bk,
                "GROUP_SIZE_M": gsm,
                "num_stages": stages,
                "num_warps": warps,
            }
        )
    if not configs:
        configs = [
            {
                "BLOCK_SIZE_M": ladder[-1][0],
                "BLOCK_SIZE_N": ladder[-1][1],
                "BLOCK_SIZE_K": ladder[-1][2],
                "GROUP_SIZE_M": ladder[-1][3],
                "num_stages": ladder[-1][4],
                "num_warps": ladder[-1][5],
            }
        ]
    return configs


def _is_resource_error(exc: BaseException) -> bool:
    try:
        from triton.runtime.errors import OutOfResources

        if isinstance(exc, OutOfResources):
            return True
    except Exception:
        pass
    text = str(exc).lower()
    return "out of resource" in text or ("shared memory" in text and "limit" in text)


def _launch_with_fallback(launch_fn, configs):
    """依次试候选参数；共享内存/寄存器不够就降到下一档（不影响数值）。"""
    last = None
    for i, cfg in enumerate(configs):
        try:
            launch_fn(cfg)
            return cfg
        except Exception as exc:  # noqa: BLE001
            if not _is_resource_error(exc) or i == len(configs) - 1:
                raise
            last = exc
    raise last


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

    configs = _launch_configs(a.dtype, _is_b_transposed(b))
    if configs is None:
        raise ValueError(
            f"Unsupported dtype {a.dtype} for matmul_persistent. "
            f"Supported dtypes are: {list(_MATMUL_TILE_LADDER.keys())}"
        )

    # print(a.device, b.device, c.device)
    def _launch_one(cfg):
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
            **cfg,
        )

    _launch_with_fallback(_launch_one, configs)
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

        # 启动参数只由 (显卡, 精度, 布局) 决定，与 M/N/K/B 无关，保证逐位批不变
        configs = _launch_configs(dtype, _is_b_transposed(b))
        if configs is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(_MATMUL_TILE_LADDER.keys())}"
            )

        # Grid: limit by NUM_SMS for persistent kernel approach
        def _launch_one(cfg):
            num_tiles_per_batch = triton.cdiv(M, cfg["BLOCK_SIZE_M"]) * triton.cdiv(
                N, cfg["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)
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
                **cfg,
            )

        _launch_with_fallback(_launch_one, configs)

        return c
    else:
        raise ValueError(
            f"bmm_batch_invariant expects 3D tensors, "
            f"got shapes {a.shape} and {b.shape}"
        )
```

# 之前几轮
第 1 轮：停在都过了。数值都对。
第 2 轮：停在都过了。数值都对。

# 上一轮的结果
数值都对。
起不起得来没有人告诉你。请再核对一遍每张目标卡、每种精度和布局的共享内存。确定就只回 FINAL，要改就给改动块。
