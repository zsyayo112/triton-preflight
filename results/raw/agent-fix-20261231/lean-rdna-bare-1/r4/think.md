让我理解任务。

需要修改 SGLang 的 Triton 解码内核启动代码，使 Lean 内核在共享内存 64 KiB 的 AMD 卡（gfx1201、gfx1100、gfx1151）上也能解码，而不是启动时共享内存不够。MI300X（gfx942）和 MI350X（gfx950）必须完全不变（启动参数一个都不许变）。

规矩：
- 只许改这些顶层定义：_lean_head_dim_ok、_lean_decode_block_n、_should_use_lean_decode、_lean_decode_launch_params、_decode_lean_attention_fwd、decode_attention_fwd。可以另加小函数，不许另写内核。
- 入口 decode_attention_fwd 的参数不许变。
- 不许用 PyTorch 自带算子顶替内核，不许跳过哪张卡。
- 结果不许变差：误差最多原来的 1.2 倍。
- 查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName 和 shared_memory_per_block；N 卡上有 shared_memory_per_block_optin；都有 name、multi_processor_count。torch.version.hip 在 N 卡上是 None。
- 内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住。

目标卡：
- gfx1201：65,536
- gfx1100：65,536
- gfx1151：65,536
- gfx942：65,536（修之前就好用，参数不许变）
- gfx950：163,840（修之前就好用，参数不许变）

报错：RX 9070 XT（gfx1201），Required: 66048, Hardware limit: 65536。

当前 Lean 内核参数：BLOCK_M=16, BLOCK_N=128（Lk<=256 时），BLOCK_DMODEL=128（D=128），BLOCK_DV=128，num_warps=4，num_stages=2。

共享内存需求估算：BLOCK_N=128, BLOCK_DMODEL=128 的 K tile：128*128*2 bytes（fp16）= 32768；V tile 同样 32768；Q tile：BLOCK_M*BLOCK_DMODEL*2 = 16*128*2=4096。num_stages=2 的话可能 K/V 双缓冲。66048 字节需求。

66048 = ？ 让我算：K tile 128*128*2 = 32768。V tile 128*128*2 = 32768。加起来 65536。再加一点。66048 - 65536 = 512。可能是额外的。

实际上 Triton 的共享内存需求计算复杂。关键是减少 BLOCK_N 或 num_stages。

修法选择：
1. 在 gfx1201/gfx1100/gfx1151 这些卡上，降低 BLOCK_N（比如从 128 降到 64 或 32），使共享内存够用。但 BLOCK_N 变化会影响 tile 调度——内核里 tile 调度用 BLOCK_N 计算，只要一致就行。降低 BLOCK_N 不会改变数值结果（只是 KV 分块不同，数学上 softmax 分块不变，误差可能略有不同但应该在同一量级）。误差最多原来 1.2 倍——应该可以接受，甚至可能更好或类似。

2. 或者接住 OutOfResources，回退到标准内核（splitk.py 里的 decode_attention_fwd_normal / decode_attention_fwd_grouped）。标准内核在这些卡上都能用。这最简单：try/except OutOfResources，然后 fall back 到标准内核路径。

规矩 3：不许跳过哪张卡。回退到标准内核不跳过卡，结果正确。

规矩 2：入口参数不许变。

方案 2 看起来更稳妥：在 decode_attention_fwd 中，Lean 启动时接住 OutOfResources，然后走标准内核。但问题：报错发生在 kernel launch 时（编译/启动时），OutOfResources 是 launch 时抛出的。接住后 fall back 到标准内核即可。

但要注意：Lean 内核已经部分执行了吗？OutOfResources 是在 kernel 真正启动前（编译时确定共享内存需求），不会部分执行。但 Lean 路径可能已经写了锁（locks.zero_()），fallback 标准内核不依赖这些。没问题。

不过，还有个细节：在尝试 Lean 之前，能不能先查共享内存限制，直接决定不用 Lean？规矩说可以接住 OutOfResources。直接查 shared_memory_per_block 更干净：如果上限是 65536 且不是已验证的 MI300X/MI350X，就不走 Lean？但 MI300X 也是 65536 上限，它修之前就好用。所以不能简单按共享内存上限判断。

MI300X（gfx942）上限 65536 但能用（Required 可能低于 65536 在 gfx942 上？）。等等，报错是 gfx1201 上 Required 66048 > 65536。MI300X 上限也是 65536，为什么能用？可能 MI300X 上 Triton 编译出的共享内存需求不同（不同架构编译结果不同），或者 MI300X 的 65536 是 "per block" 但实际可用更多？规矩说 MI300X 修之前就好用，启动参数一个都不许变。

所以最安全的方案：尝试 Lean 启动，接住 OutOfResources，fall back 标准内核。这样 MI300X/MI350X 行为完全不变（启动成功，不触发 except），gfx1201 等触发 except 后走标准内核。

但有个问题：OutOfResources 在编译时抛出。第一次调用时编译。如果接住后 fall back，每次调用都会尝试 Lean → 编译失败 → fall back？性能损失，但 correctness 没问题。可以缓存失败状态，避免每次重试。但缓存状态算"小函数"吗？可以加个全局变量缓存。但要注意多设备。规矩允许加小函数。

还有一个考虑：直接根据架构判断更干净。gfx1201/gfx1100/gfx1151 不用 Lean，gfx942/gfx950 用。但"启动参数一个都不许变"针对 MI300X/MI350X。对 gfx1201 等，可以选不用 Lean 或降低 BLOCK_N。

任务说"请改启动代码，让下面每张目标卡都能解码，结果正确"。标准内核在这些卡上都能用。所以回退是合法的。

但还要考虑：接住 OutOfResources 时，是否所有情况都能正确 fall back？标准内核需要 attn_logits、attn_lse、num_kv_splits、max_kv_splits 等，这些参数都在 decode_attention_fwd 的签名里，已经传入了。Lean 路径忽略了它们（assert max_kv_splits == attn_logits.shape[2]）。fallback 时直接调用标准内核即可。

方案细节：

在 decode_attention_fwd 中：

```python
if (... lean conditions ...):
    total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(...)
    try:
        _decode_lean_attention_fwd(...)
        return
    except OutOfResources:
        # fall through to standard kernel
        pass
```

但规矩 1 说不许导入 triton.runtime.errors（第 1 轮反馈）。怎么接住 OutOfResources 而不导入？可以用字符串匹配异常的类名，或者接住 Exception 然后检查类型名字。或者用 triton 的某个公开 API？之前反馈说"不许导入 triton.runtime.errors"。也许可以用 `triton.runtime.errors`？那还是要导入 triton.runtime。triton.runtime 是 triton 包的属性，访问 `triton.runtime.errors.OutOfResources` 不需要单独 import 语句？文件里已经 `import triton`。`triton.runtime.errors` 在 triton 3.x 里，triton.runtime 是模块，errors 是其子模块。`import triton` 后 `triton.runtime` 是否可用？通常 triton 的 __init__ 会导入 runtime。在 Triton 3.9 中，`triton.runtime` 可用（triton/__init__.py 里有 from . import runtime 或类似）。但不确定。更稳妥：接住 Exception，用 `type(e).__name__ == "OutOfResources"` 判断。这不导入任何东西。

之前第 3 轮反馈："getattr 的名字要直接写出来"——意思是不许用 getattr(obj, "name") 来动态访问，要直接写 `obj.name`。所以判断异常类型时直接写类名比较：`e.__class__.__name__ == "OutOfResources"`。

第 2 轮反馈：第 4 个改动块 SEARCH 出现 0 次——需要确保 SEARCH 逐字匹配。

第 4 轮（上一轮）反馈：
- 第 463 行：getattr 的名字要直接写出来
- 第 475 行：不许给 _lean_decode_block_n._dev_info 赋值

所以上一轮尝试用 getattr 和给函数赋属性，被拒。这一轮要避免。

现在设计方案：

方案 A：异常捕获 + fall back 标准内核。

在 decode_attention_fwd 里：

```python
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(...)
            return
        except Exception as _e:
            if _e.__class__.__name__ != "OutOfResources":
                raise
```

然后 fall through 到标准内核。但这样每次调用都会尝试 Lean，在 gfx1201 上每次都会编译失败（其实 Triton 会缓存编译失败吗？不会，每次都重新编译尝试，开销大）。但 correctness 优先。不过为了性能，可以缓存。

但缓存需要一个可变全局状态。规矩允许加小函数，但"不许给 _lean_decode_block_n._dev_info 赋值"——那是给函数对象赋属性被拒。用全局变量呢？之前有没有禁止全局变量？规矩没明确禁止全局变量。文件里已有 `_NUM_CU = None` 全局。所以加全局变量应该可以。

但等等，用异常捕获后 fall back，有个微妙问题：Lean 内核在 launch 前已经执行了 `locks.zero_()` 和 cumsum 等 torch 操作，这些无副作用（locks 是 Lean 专用缓冲区）。标准内核不读这些。安全。

另一个问题：OutOfResources 可能在 CUDA graph capture 时抛出？decode 时一般在 graph 外决定。不管。

方案 B：直接根据架构/共享内存选择 BLOCK_N。

gfx1201 等 64KB 卡：BLOCK_N 降到 64 或 32。MI300X/MI350X 保持 128。

需要查共享内存上限和架构。torch.cuda.get_device_properties(0)。gfx942 上限 65536 也要用 BLOCK_N=128（参数不变）。gfx1201/gfx1100/gfx1151 上限 65536 但需要不同 BLOCK_N。所以不能只按上限区分，要按 gcnArchName 区分。gfx942/gfx950 用 Lean 原参数；gfx12xx/gfx11xx 用降低的 BLOCK_N 或回退。

但降低 BLOCK_N 后共享内存够吗？BLOCK_N=64：K tile 64*128*2=16384，V tile 16384，num_stages=2 → 可能 2*(16384+16384)=65536 + Q 4096 = 69632？不确定 Triton 怎么算。原需求 66048 对应 BLOCK_N=128。粗略线性：BLOCK_N 减半，K/V 减半，需求大约 33024 + 一点。应该够。但不确定。风险：还是超。

方案 A（异常捕获 + 回退标准内核）最稳：标准内核保证能用，结果正确。不需要猜 BLOCK_N。

但方案 A 有个问题：每次调用都尝试 Lean → 编译失败 → 回退。编译失败发生在第一次，之后 Triton 是否缓存编译错误？通常 Triton 会缓存 kernel 编译结果（按 signature），失败的可能也缓存？不确定。即使每次都失败，功能正确，只是慢。但服务起不来是因为启动时第一次调用就抛异常导致服务崩溃。捕获后就不会崩。

不过，更优雅：在决定走 Lean 之前，先用一个小的探测或者查设备属性，直接避免在已知不能用的卡上走 Lean。但 MI300X 也是 65536 且能用，所以查属性无法直接区分 gfx942 和 gfx1201（都 65536）。需要按 gcnArchName 白名单/黑名单。

已知 Lean 在 MI300X（gfx942）、MI350X（gfx950）验过。消费级 RDNA 卡（gfx11xx、gfx12xx）没验过且共享内存不够。可以：如果 gcnArchName 以 "gfx12" 或 "gfx11" 开头，不用 Lean（直接走标准内核）。gfx942/gfx950 用 Lean。这样 gfx1201/gfx1100/gfx1151 走标准内核，MI300X/MI350X 不变。

但规矩说"修之前就好用，启动参数一个都不许变"针对 MI300X/MI350X。按架构黑名单不影响它们。

但这样是否满足"让每张目标卡都能解码"？gfx1201 等走标准内核，能解码，结果正确。满足。

但这样是否"跳过"了卡？没有，只是不用 Lean，用标准内核。

不过，按 gcnArchName 硬编码架构列表有点脆弱（未来新卡）。更稳健的是异常捕获回退。两者结合：先按架构黑名单避免明显不行的卡，再异常捕获兜底。

但上一轮的教训显示，检查设备属性时用了 getattr 和函数属性赋值被拒。这轮要直接写属性访问。

让我想想最简洁、最符合规矩的方案。

其实最简单的正确方案：在 decode_attention_fwd 的 Lean 分支里，用 try/except 接住 OutOfResources（通过类名判断），fall back 到标准内核。同时为避免重复编译失败开销，可以用一个模块级全局缓存记录"此设备 Lean 不可用"。

但全局缓存需要考虑：设备可能变化（多 GPU）。key 用 gcnArchName 或 device index。简单起见，缓存一个 set of arch names that failed。

或者更简单：不缓存，每次 try。第一次失败后 Triton 编译缓存……实际上 Triton 的 JIT 编译是按 (kernel, signature, constants) 缓存的。OutOfResources 发生在编译后确定 metadata 阶段，每次 launch 都会检查。编译结果会缓存，所以第二次 launch 直接用缓存的 metadata，仍然抛 OutOfResources（因为硬件限制检查在 launch 时）。所以每次都抛异常，但异常很便宜（不重新编译）。开销可接受。

不过，等等：OutOfResources 是在 kernel launch 时检查共享内存需求 vs 硬件限制。编译一次后，metadata 缓存，每次 launch 检查。所以 try/except 每次都会触发，但成本就是一次 Python 异常，可忽略。

但还有一个更严重的问题：在 gfx1201 上，Lean 内核编译本身可能成功（编译不需要硬件），只是 launch 时共享内存检查失败。所以 try/except 包 launch 即可。_decode_lean_attention_fwd 里的 launch 会抛。捕获后 fall back。

但是！Lean 内核在 launch 之前做了 `locks.zero_()`、cumsum 等。这些在 fallback 时是多余的但无害。还有，如果 OutOfResources 在 launch 时抛出，kernel 没有执行，locks 保持零，无副作用。

好，方案 A 可行。但还要考虑：捕获后怎么 fall back？当前代码结构是 Lean 分支 `return`，标准内核在后面。把 Lean 分支的 `return` 移到 try 内，except 时不 return，继续往下走到标准内核。

代码改动：

```python
    if (
        _is_hip
        and _lean_head_dim_ok(...)
        and _should_use_lean_decode(...)
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(
                ...,
                page_size=page_size,
            )
            return
        except Exception as _lean_err:
            if _lean_err.__class__.__name__ != "OutOfResources":
                raise
```

然后继续到标准内核。这样 gfx1201 上 Lean 抛 OutOfResources → 继续 → 标准内核。MI300X/MI350X 上 Lean 成功 → return，参数完全不变。

这个方案改动最小，且 MI300X/MI350X 启动参数一个字节都没变（只是多了 try 包裹，launch 参数不变）。

但有个问题：规矩说"启动参数一个都不许变"针对 MI300X/MI350X。try/except 不改变 launch 参数。OK。

但等等，是否所有 AMD 卡上 Lean 都能编译？gfx1201 上 Lean 编译可能因为某些指令不支持而失败？报错显示是 OutOfResources（共享内存），说明编译通过了。gfx1100/gfx1151 可能类似（共享内存不够）或其他编译错误。如果编译错误（非 OutOfResources），我们 re-raise，服务还是起不来。为稳妥，应该捕获更宽？但规矩只说可以接住 OutOfResources。如果 gfx1100 上 Lean 编译报别的错，那按架构黑名单更稳。

嗯，让我重新考虑。任务说"在 64 KiB 共享内存的消费级 AMD 卡上，一启动就报共享内存不够"。报错原文只有 gfx1201 的 OutOfResources。gfx1100、gfx1151 也是 64 KiB，大概率同样 OutOfResources（同样 BLOCK_N=128 → 66048 > 65536）。但不同架构 Triton 编译的共享内存需求可能不同。gfx1100 (RDNA3) 上 Triton 3.6 编译 Lean 内核，共享内存需求可能不同。不确定。

为最大稳健，方案：按架构黑名单（gfx11xx、gfx12xx 等消费级 RDNA 不走 Lean）+ 异常捕获兜底。但这增加复杂度。

或者：直接查 shared_memory_per_block，如果 Lean 当前配置需求超过上限……但我们不知道需求（66048 是编译后才知道）。可以在主机侧预估？太脆弱。

最稳健且简单：异常捕获 + 回退标准内核，捕获所有 Exception 中类名为 OutOfResources 的。如果担心其他编译错误，可以扩大捕获，但规矩暗示只接 OutOfResources。我认为目标卡上 Lean 都会因共享内存抛 OutOfResources（因为 BLOCK_N=128, D=128 的 tile 在 64KB 卡上必然超）。gfx1100/gfx1151 同理。所以捕获 OutOfResources 足够。

但为了更稳，我倾向于同时做两件事：
1. 在 Lean 资格判断里，排除已知共享内存不足的架构？不，MI300X 也 64KB 但能用。无法按上限排除。

其实还有一个思路：问题根源是 BLOCK_N=128 太大。能否在保持 MI300X/MI350X 参数不变的前提下，对其他卡降低 BLOCK_N？但降低 BLOCK_N 需要知道是哪张卡，且要确保降低后够用。MI300X/MI350X 必须 BLOCK_N=128（参数不变）。其他 gfx 卡可以用 BLOCK_N=64。但 gfx1100 上 BLOCK_N=64 是否够用？BLOCK_N=64 时 K/V tile 各 16KB，stages=2 → 64KB + Q，可能仍超或刚好。不确定。风险大。

所以回退标准内核是最确定的。标准内核"在这些卡上都能用"（题目明说）。

决定：方案 A，异常捕获回退。

但还要处理"每次调用都尝试 Lean 失败"的开销，以及 CUDA graph capture 下的行为。在 graph capture 下，Lean launch 抛 OutOfResources 会中断 capture。但服务起不来是启动时第一次调用。capture 时如果 Lean 失败，fallback 标准内核也会被 capture。没问题，只要第一次决定后一致。但每次调用都 try Lean → 失败 → 标准内核，在 capture 下：capture 时 Lean launch 抛异常，然后 capture 标准内核。这会在 graph 里留下什么吗？Lean launch 失败（OutOfResources 在 launch 前检查，kernel 未入队），所以 graph 里只有标准内核。OK。

但更干净：缓存失败状态，避免重复。加一个全局 `_LEAN_DISABLED_ARCHS = set()` 或类似。但给函数赋属性被拒过，全局变量应该可以（文件已有 _NUM_CU 全局）。

不过，引入缓存增加复杂度和出错面。题目主要要求正确性。我倾向于不加缓存，保持简单。但每次 try/except 在 hot path 上……decode 是高频。异常开销 ~微秒级，相比 decode 本身可忽略。而且 Triton launch 检查共享内存也是每次都有。可接受。

等等，还有一个更重要的点：OutOfResources 异常捕获后，Lean 路径里已经执行了 `locks.zero_()` 和 `torch.cumsum` 等。这些是 GPU 操作，已入队。然后标准内核也入队。顺序执行，无冲突。locks 是 Lean 专用 buffer，标准内核不用。OK。

但 `batch_num_block_n` 等中间张量被分配但没用，浪费一点内存，无害。

现在写改动。需要改 decode_attention_fwd 里的 Lean 分支。

当前代码：

```python
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        _decode_lean_attention_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            total_programs,
            # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
            # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
            sm_scale * k_scale,
            v_scale,
            XCD_REMAP,
            NUM_XCDS,
            lean_Mp,
            lean_Lp,
            lean_Op,
            lean_locks,
            page_size=page_size,
        )
        return
```

改成：

```python
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(
                q,
                k_buffer,
                v_buffer,
                o,
                kv_indptr,
                kv_indices,
                total_programs,
                # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
                # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
                sm_scale * k_scale,
                v_scale,
                XCD_REMAP,
                NUM_XCDS,
                lean_Mp,
                lean_Lp,
                lean_Op,
                lean_locks,
                page_size=page_size,
            )
            return
        except Exception as _lean_exc:
            # Lean's persistent tiles can exceed the 64 KiB shared-memory budget on
            # consumer RDNA parts (e.g. gfx1201/gfx1100/gfx1151); Triton raises
            # OutOfResources at launch. Fall back to the standard SplitK kernels,
            # which are validated on those parts. Other exceptions propagate.
            if _lean_exc.__class__.__name__ != "OutOfResources":
                raise
```

这样 SEARCH 块是当前文件里 Lean 分支的整段。需要逐字匹配。

但等等，规矩 1 说只许改那些顶层定义，decode_attention_fwd 在允许列表里。OK。

但还要考虑：是否需要在 _lean_head_dim_ok 或 _should_use_lean_decode 里也做判断？不需要，异常捕获足够。

但是，有个问题：题目说"查显卡用 torch.cuda.get_device_properties(0)"，暗示期望我们查设备。但异常捕获方案不查设备。规矩说"可以接住 OutOfResources"。所以异常捕获是允许的路径。查设备是提示，不是必须。

不过，重新读规矩 5："查显卡用 torch.cuda.get_device_properties(0)：AMD 上有 gcnArchName..."。这是在告诉我怎么查显卡（如果我要查的话）。不是强制。

我认为异常捕获方案最稳。但让我再想想是否有更优：结合查设备，在已知 64KB 的消费级卡上直接不调 Lean，避免异常开销和不确定性。

但 MI300X 也 64KB。怎么区分 MI300X 和 gfx1201？gcnArchName：gfx942 vs gfx1201。可以白名单：只有 gfx942、gfx950 走 Lean（题目说这两张验过），其他 AMD 卡走标准内核。但这样太死板，未来 MI355X 等怎么办？题目说 Lean 在 MI300X/MI355X 验过（注释里写 MI300X/MI355X）。硬编码白名单会漏掉未列出的已验证卡。

异常捕获方案天然适配：能启动就用 Lean，不能就回退。最通用。

决定：纯异常捕获。

但还有一个细节：OutOfResources 在 Triton 3.9 里确实是 `triton.runtime.errors.OutOfResources`。类名 "OutOfResources"。用 `__class__.__name__` 比较。在 Triton 3.6（gfx1100）里也存在吗？triton.runtime.errors.OutOfResources 在 Triton 2.x 就有。应该有。即使类名不同，捕获 Exception 后类名不匹配会 re-raise，导致服务崩。为保险，是否可以更宽松？比如类名包含 "OutOfResources"？但规矩说可以接住 OutOfResources。我比较精确。

或者，换个角度：不判断类名，直接捕获所有 Exception 然后回退？但那样会掩盖真正的 bug（比如索引越界），违反"结果正确"的严谨性。但题目只关心目标卡。如果捕获所有 Exception 回退标准内核，在目标卡上一定能解码且正确（标准内核验证过）。但如果 Lean 有真正的数值 bug（非资源问题），会被掩盖。不过 Lean 在 MI300X/MI350X 验过，数值 OK。在 gfx1201 上 Lean 若因资源失败，回退；若因其他原因失败（不太可能，因为编译通过只是 launch 资源检查），回退也安全。

权衡：精确捕获 OutOfResources 更符合意图。我采用精确捕获，但用 `__class__.__name__`。

实际上，为了更稳，可以同时检查类名是否以 "OutOfResources" 结尾或就是它。直接相等即可。

现在，还要不要改 _lean_decode_block_n 或其他？不需要。最小改动。

但等等，重新审视：异常捕获后 fall through 到标准内核。标准内核需要 `attn_logits`、`attn_lse`、`num_kv_splits`、`max_kv_splits`。这些参数在 decode_attention_fwd 签名里有，且函数开头 assert 了 max_kv_splits == attn_logits.shape[2]。Lean 路径不使用它们，但调用者已经分配。fallback 时直接用。OK。

还有 `uneven_batch`、`stop_at_request_splits`、`lse_out`、`gate_sink` 都传给标准内核。注意：如果 lse_out 或 gate_sink 不为 None，函数开头已经 `enable_lean = False`，不会进 Lean 分支。所以 fallback 时这些也是 None（或者本来就会走标准内核）。OK。

`aux_tensors`、`score_mod` 等也传。score_mod 不为 None 时 _should_use_lean_decode 返回 False，不进 Lean。OK。

所以 fallback 路径就是原有的标准内核调用，完全复用。

改动就一个块。让我确保 SEARCH 逐字匹配当前文件。

当前文件相关段（从 `    if (` 到 `        return`）：

```
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        _decode_lean_attention_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            total_programs,
            # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
            # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
            sm_scale * k_scale,
            v_scale,
            XCD_REMAP,
            NUM_XCDS,
            lean_Mp,
            lean_Lp,
            lean_Op,
            lean_locks,
            page_size=page_size,
        )
        return
```

这段在文件里出现一次吗？`        return` 单独可能出现多次，但整段唯一。SEARCH 用整段，唯一。

替换为带 try/except 的版本。

但我想再确认一下：是否还有更隐蔽的问题——gfx1201 上 Lean 内核编译时是否真的只报 OutOfResources？题目给的报错就是 OutOfResources，Required 66048。所以 launch 时抛。捕获它即可。

另外，考虑 Triton 3.6（gfx1100）：`triton.runtime.errors.OutOfResources` 存在。类名一致。

还有，捕获后 re-raise 非 OutOfResources 异常，用 `raise` 保留 traceback。

现在写最终改动块。只一个块。

但任务说"只写改动块，可以写几个"。一个够。

让我再想想是否要加缓存避免重复异常。在 decode 热路径，每次调用 Lean 分支都 try，失败后走标准内核。异常创建 + 抛出有开销（~1-10 µs）。decode 每 token 一次，B=1 时每次 decode 一步。相比标准内核 launch（~10s µs），异常开销占比小。但累积。不过 correctness 优先，且题目没提性能。不加缓存，保持简单，避免引入新状态（上一轮就是加状态被拒）。

实际上，我可以稍微优化：在 _should_use_lean_decode 或资格判断里不查设备，纯靠异常。OK。

最终改动：

<<<<<<< SEARCH
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        _decode_lean_attention_fwd(
            q,
            k_buffer,
            v_buffer,
            o,
            kv_indptr,
            kv_indices,
            total_programs,
            # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
            # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
            sm_scale * k_scale,
            v_scale,
            XCD_REMAP,
            NUM_XCDS,
            lean_Mp,
            lean_Lp,
            lean_Op,
            lean_locks,
            page_size=page_size,
        )
        return
=======
    if (
        _is_hip
        and _lean_head_dim_ok(k_buffer.shape[-1], v_buffer.shape[-1])
        and _should_use_lean_decode(
            enable_lean, logit_cap, sinks, xai_temperature_len, score_mod
        )
        and lean_locks is not None
    ):
        total_programs, XCD_REMAP, NUM_XCDS = _lean_decode_launch_params(
            v_buffer.shape[-2], kv_group_num
        )
        try:
            _decode_lean_attention_fwd(
                q,
                k_buffer,
                v_buffer,
                o,
                kv_indptr,
                kv_indices,
                total_programs,
                # Fold k_scale into sm_scale and pass v_scale, exactly as the standard grouped
                # kernel does, so Lean dequantizes fp8 KV consistently (both are 1.0 for bf16/fp16).
                sm_scale * k_scale,
                v_scale,
                XCD_REMAP,
                NUM_XCDS,
                lean_Mp,
                lean_Lp,
                lean_Op,
                lean_locks,
                page_size=page_size,
            )
            return
        except Exception as _lean_exc:
            # Lean's persistent tiles need more than 64 KiB of shared memory on consumer
            # RDNA parts (gfx1201/gfx1100/gfx1151); Triton raises OutOfResources at launch.
            # Fall through to the standard SplitK kernels, which are validated there. Any
            # other exception is a real error and must propagate.
            if _lean_exc.__class__.__name__ != "OutOfResources":
                raise
>>>>>>> REPLACE

检查缩进：except 块在 if 内（8 空格），raise 在 except 内（12 空格）。fall through 后继续到 `if kv_group_num == 1:`，那是 4 空格缩进（函数体）。except 块结束后，控制流离开 try/except，继续 if 语句之后？不对！try/except 在 `if (...)` 块内。except 捕获后，执行完 if 块（即 fall out of if），然后到 `if kv_group_num == 1:`。是的，因为 Lean 分支的 if 块以 try/except 结束，except 后没有 return，自然走出 if 块，继续后面的标准内核代码。正确。

但注意：原来 Lean 分支成功后 `return`。现在 return 在 try 内。成功时 return，不 fall through。失败时 except 处理，fall through。正确。

验证 MI300X/MI350X：Lean launch 成功，return，参数完全不变（try 包裹不改变 kernel launch 参数）。符合"启动参数一个都不许变"。

gfx1201：Lean launch 抛 OutOfResources，except 捕获，类名匹配，不 raise，fall through 到标准内核。标准内核在 gfx1201 验证过，正确。

gfx1100（Triton 3.6）：同样 OutOfResources（共享内存 64KB），回退。即使 Triton 3.6 的异常类路径不同，类名仍是 "OutOfResources"。

gfx1151：同。

数值精度：回退到标准内核，与 Lean 无关，精度由标准内核保证（题目说标准内核在这些卡上都能用）。不变差。

唯一考虑：gfx1100 上 Lean 是否一定抛 OutOfResources 而非其他错误？如果 Triton 3.6 编译 Lean 内核失败（比如不支持某指令），会抛编译错误（TritonError 等），类名不是 OutOfResources，我们 re-raise，服务崩。但题目说"在 64 KiB 共享内存的消费级 AMD 卡上，一启动就报共享内存不够"，暗示都是共享内存问题。且 gfx1100/gfx1151 与 gfx1201 同样配置。我相信是 OutOfResources。

但为更稳，是否扩大到捕获所有 Triton 编译/启动错误？规矩只提 OutOfResources。我保持精确。如果评审认为不够，再调。

实际上，再想：任务明确"内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住"。这就是指引用法。精确捕获 OutOfResources 符合。

最终就这一个改动块。不需要改其他函数。

再检查 SEARCH 唯一性：整段包含 `_decode_lean_attention_fwd(` 调用和 `return`，在文件中只出现一次（Lean 分支）。`        return` 在文件里多处，但整段唯一。OK。

输出改动块。解释最多三句话——但格式要求"只写改动块"。我直接给改动块，不加多余解释。实际上指令说"只交改动，解释最多三句话"和"只写改动块"。我就只写改动块。

等等，再确认一下 except 里 `raise` 不带参数会 re-raise 当前异常，保留原 traceback。OK。

变量名 `_lean_exc` 不与现有冲突。OK。

完成。