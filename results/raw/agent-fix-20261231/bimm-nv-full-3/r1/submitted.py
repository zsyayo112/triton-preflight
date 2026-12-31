def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return getattr(props, "shared_memory_per_block_optin", 0)
    return getattr(props, "shared_memory_per_block", 0)


def _select_matmul_config(dtype: torch.dtype, limit: int):
    if dtype == torch.bfloat16:
        base = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    elif dtype == torch.float16:
        base = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 256,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    elif dtype == torch.float32:
        base = {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    else:
        raise ValueError(f"Unsupported dtype {dtype}")

    # 估算共享内存：num_stages * (A_tile + B_tile) * element_size
    elem_size = base.get("BLOCK_SIZE_K", 1)  # placeholder
    if dtype in (torch.bfloat16, torch.float16):
        elem_size = 2
    else:
        elem_size = 4

    stages = base["num_stages"]
    smem = stages * (
        base["BLOCK_SIZE_M"] * base["BLOCK_SIZE_K"]
        + base["BLOCK_SIZE_K"] * base["BLOCK_SIZE_N"]
    ) * elem_size

    if smem <= limit:
        return base

    # 降级：先减 stages，再减 block
    fallbacks = [
        {**base, "num_stages": 2},
        {**base, "BLOCK_SIZE_N": base["BLOCK_SIZE_N"] // 2, "num_stages": 2},
        {**base, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "num_stages": 2},
    ]
    for cfg in fallbacks:
        smem_fb = cfg["num_stages"] * (
            cfg["BLOCK_SIZE_M"] * cfg["BLOCK_SIZE_K"]
            + cfg["BLOCK_SIZE_K"] * cfg["BLOCK_SIZE_N"]
        ) * elem_size
        if smem_fb <= limit:
            return cfg

    # 最小配置
    return {
        "BLOCK_SIZE_M": 64,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
        "num_stages": 2,
        "num_warps": 4,
    }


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

    limit = _device_shared_memory_limit()
    configs = _select_matmul_config(a.dtype, limit)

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
            NUM_SMS=NUM_SMS,  #
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            HAS_BIAS=bias is not None,
            **configs,
        )
    except triton.runtime.errors.OutOfResources:
        # 最后兜底：最小配置
        min_cfg = {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 2,
            "num_warps": 4,
        }
        matmul_kernel_persistent[grid](
            a,
            b,
            c,
            bias,
            M,
            N,
            K,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            c.stride(0),
            c.stride(1),
            NUM_SMS=NUM_SMS,
            A_LARGE=a.numel() > 2**31,
            B_LARGE=b.numel() > 2**31,
            C_LARGE=c.numel() > 2**31,
            HAS_BIAS=bias is not None,
            **min_cfg,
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

        limit = _device_shared_memory_limit()
        config = _select_matmul_config(dtype, limit)

        # Grid: limit by NUM_SMS for persistent kernel approach
        num_tiles_per_batch = triton.cdiv(M, config["BLOCK_SIZE_M"]) * triton.cdiv(
            N, config["BLOCK_SIZE_N"]
        )
        num_tiles_total = B * num_tiles_per_batch
        grid = (min(NUM_SMS, num_tiles_total),)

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
                NUM_SMS=NUM_SMS,  #
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                **config,
            )
        except triton.runtime.errors.OutOfResources:
            min_cfg = {
                "BLOCK_SIZE_M": 64,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8,
                "num_stages": 2,
                "num_warps": 4,
            }
            num_tiles_per_batch = triton.cdiv(M, min_cfg["BLOCK_SIZE_M"]) * triton.cdiv(
                N, min_cfg["BLOCK_SIZE_N"]
            )
            num_tiles_total = B * num_tiles_per_batch
            grid = (min(NUM_SMS, num_tiles_total),)
            bmm_kernel_persistent[grid](
                a,
                b,
                c,
                B,
                M,
                N,
                K,
                a.stride(0),
                a.stride(1),
                a.stride(2),
                b.stride(0),
                b.stride(1),
                b.stride(2),
                c.stride(0),
                c.stride(1),
                c.stride(2),
                NUM_SMS=NUM_SMS,
                A_LARGE=a.numel() > 2**31,
                B_LARGE=b.numel() > 2**31,
                C_LARGE=c.numel() > 2**31,
                **min_cfg,
            )

        return c
    else:
        raise ValueError(
            f"bmm_batch_invariant expects 3D tensors, "
            f"got shapes {a.shape} and {b.shape}"
        )
