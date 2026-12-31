让我理解一下这个任务。

需要修改 SGLang 的 batch_invariant_ops.py 中的启动代码，使得在 64 KiB 共享内存的 AMD 显卡上能跑起来。目标卡都是 64 KiB 共享内存（除了 gfx950 是 160 KiB，它已经能跑）。

关键：共享内存不够。内核需要的共享内存大约是 num_stages * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * element_size。

当前配置：
- bf16: BM=128, BN=128, BK=64, num_stages=3
  - 每 stage: (128*64 + 64*128) * 2 bytes = (8192 + 8192) * 2 = 32768 bytes
  - 3 stages: 98304 bytes. 加上一些额外开销，报错说 Required: 99328。对，65536 不够。
- fp16: BM=128, BN=256, BK=64, num_stages=3
  - 每 stage: (128*64 + 64*256) * 2 = (8192 + 16384) * 2 = 49152
  - 3 stages: 147456. 远超。
- fp32: BM=128, BN=128, BK=32, num_stages=3
  - 每 stage: (128*32 + 32*128) * 4 = (4096 + 4096) * 4 = 32768
  - 3 stages: 98304. 不够。

所以要减少 BLOCK sizes 或 num_stages。

批不变要求：同一行的结果，不管一起算多少行、排在第几行，都要逐位相同。启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B。

所以我们需要一个配置选择函数，根据显卡（arch、shared memory 限制）、精度（dtype）、布局（b 是否连续/转置）来决定 BLOCK_SIZE_M/N/K、GROUP_SIZE_M、num_stages、num_warps。

而且不能改变内核正文。只能改 `_matmul_persistent_configs`、`_matmul_persistent_triton`、`matmul_persistent`、`bmm_batch_invariant`。可以另加小函数。

需要确保：
1. 在 64 KiB 卡上共享内存够用。
2. 在 gfx950（160 KiB）上，原来的 bf16 配置仍然好用（修之前就好用，启动参数一个都不许变——这里"启动参数一个都不许变"应该是指不能改变入口参数；对于 gfx950 的 bf16，应该保持原有性能配置）。

等等，"修之前就好用，启动参数一个都不许变"。这句话的意思可能是：在 gfx950 上修之前就好用，那么它的启动参数一个都不许变？让我再读一遍。

"- gfx950（Instinct MI350X），Triton 3.9.0，共享内存上限 163,840 字节。修之前就好用，启动参数一个都不许变"

我理解为：gfx950 在修之前就好用（因为 160KB LDS 够），所以它的启动参数一个都不许变（保持原有的配置）。也就是 gfx950 上保持 `_is_gfx95` 的 bf16 特殊配置，以及其它 dtype 的默认配置。

实际上，原来 `_matmul_persistent_configs` 在 gfx95 上把 bf16 改成 BLOCK_M=128, BLOCK_N=64, BLOCK_K=128, num_stages=3, matrix_instr_nonkdim=16。这个配置共享内存需求：
- 每 stage: (128*128 + 128*64) * 2 = (16384 + 8192) * 2 = 49152
- 3 stages: 147456. 160KB = 163840. 够。

fp16 默认：BM=128, BN=256, BK=64, stages=3 = 147456，在 gfx950 上 160KB 够。

fp32 默认：BM=128, BN=128, BK=32, stages=3 = 98304，160KB 够。

所以在 gfx950 上全部保持原配置。

现在需要在 64 KiB 卡上调整。让我们想一个安全的配置。

对于 64 KiB 限制，我们需要 num_stages * (BM*BK + BK*BN) * dtype_size <= 65536（还要留一点余量，因为 Triton 可能额外使用一些共享内存，比如 reduction？这里没有 reduction，只有 dot，可能还有 swizzle padding？保守起见，用 <= 60KB 或类似）。

不过报错信息 "Required: 99328" 对应 bf16 配置 98304 + 1024 = 99328。所以额外开销约 1024 字节。为了安全，我们估算时使用 num_stages * (BM*BK + BK*BN) * dtype_size + 1024 <= limit。或者干脆用更小的配置。

批不变：参数只由显卡、精度、布局决定。布局影响什么？b 是转置视图时，b.stride(0)=1, b.stride(1)=K（假设 b 是 (K, N) 且是转置视图，即 b = W.T where W is (N, K) contiguous，那么 b.shape=(K,N), b.stride()=(1, K)）。而 b 连续存放时，b.stride()=(N, 1)。

在 Triton dot 中，布局（stride）会影响性能，甚至可能需要不同的 BLOCK_K 或者影响共享内存 bank conflict。但共享内存大小只取决于 BLOCK sizes 和 dtype 和 num_stages，不取决于 stride。所以理论上布局不影响共享内存需求。

那为什么任务强调"两种布局"？可能是因为内核在某些 stride 下需要不同的配置（比如 b 转置时，tl.dot 可能需要 trans，影响共享内存？）。实际上 Triton 的 tl.dot 对 a (M,K) 和 b (K,N) 都会根据 stride 决定是否需要 transpose，但共享内存分配是按 BLOCK 大小来的，应该一样。

不过任务明确说"三种精度（bf16、fp16、fp32）、两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来"。所以启动代码要能处理布局，可能需要根据布局选择配置（比如转置视图时 BLOCK_K 要小一点以避免某些问题？）。

但核心约束是共享内存。让我们先设计一个安全的配置。

关键：矩阵乘的共享内存使用量近似为：
shared = num_stages * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * element_size

对 fp32（4 bytes）：
- 默认 BM=128, BN=128, BK=32, stages=3: 3*(4096+4096)*4 = 98304 > 65536.
需要降。比如 BM=64, BN=64, BK=32, stages=2: 2*(2048+2048)*4 = 32768. OK.
或者 BM=128, BN=64, BK=32, stages=2: 2*(4096+2048)*4 = 49152. OK.
或者 BM=64, BN=128, BK=32, stages=2: 49152.
或者 BM=128, BN=128, BK=16, stages=2: 2*(2048+2048)*4 = 32768.
或者 stages=3, BM=64, BN=128, BK=32: 3*(2048+4096)*4 = 73728 > 65536. 不行。
BM=64, BN=64, BK=64, stages=2: 2*(4096+4096)*4 = 65536. 正好等于上限，可能不够（因为额外开销）。BM=64, BN=64, BK=32, stages=3: 3*(2048+2048)*4 = 49152. OK，stages 更多性能好。

fp32 需要保证精度？误差最多 1.2 倍。BLOCK_K 小一点其实对精度影响不大（累加在 fp32）。其实 fp32 用 BK=32 没问题。

bf16 (2 bytes):
- 默认 BM=128, BN=128, BK=64, stages=3 = 98304.
降：BM=128, BN=64, BK=64, stages=3: 3*(8192+4096)*2 = 73728 > 65536.
BM=64, BN=128, BK=64, stages=3: 同样 73728.
BM=128, BN=128, BK=32, stages=3: 3*(4096+4096)*2 = 49152. OK.
BM=128, BN=64, BK=64, stages=2: 2*(8192+4096)*2 = 49152. OK.
BM=64, BN=64, BK=64, stages=3: 3*(4096+4096)*2 = 49152. OK.
BM=128, BN=128, BK=64, stages=2: 2*(8192+8192)*2 = 65536. 正好，可能不够。

fp16 同 bf16 (2 bytes):
- 默认 BM=128, BN=256, BK=64, stages=3 = 147456.
降：BM=128, BN=128, BK=64, stages=2: 65536. 正好可能不够。
BM=128, BN=128, BK=32, stages=3: 49152. OK.
BM=64, BN=256, BK=64, stages=2: 2*(4096+16384)*2 = 81920. 不行。
BM=128, BN=64, BK=64, stages=3: 73728. 不行。

为了稳妥，我们选一个对所有 64KB 卡都安全、性能不至于太差的配置，并且共享内存需求明显低于 65536（比如 <= 57344 或 61440）。

不过还要考虑 Triton 实际分配的共享内存可能比估算的多（padding、barrier 等）。报错显示 98304 -> 99328，多 1024。所以估算 + 1024 应该够。但不同卡/triton 版本可能不同。保守起见，我们把需求控制在 <= 60KB（61440）甚至 57344。

让我设计一个通用方案：写一个函数根据 dtype、arch、shared_memory_limit 选择配置。

但规矩说"启动参数只能由显卡、精度、布局决定"。显卡信息可以用 torch.cuda.get_device_properties(0)：gcnArchName、shared_memory_per_block（AMD）、shared_memory_per_block_optin（N 卡）、name、multi_processor_count。torch.version.hip。

我们不需要对 N 卡特殊处理？目标卡都是 AMD。但函数可能要在 N 卡上也能跑（体检不用显卡，但数值核对在手头一张卡上）。其实只要不崩就行。我们可以用 shared_memory_per_block（AMD）或 shared_memory_per_block_optin（N 卡）来获取上限。getattr 的名字要直接写出来（之前轮次反馈）。

反馈历史：
- 第 290 行：不许调用 finfo。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数。
- 第 280 行：getattr 的名字要直接写出来。
- 第 324 行：不许用 __name__。
- 第 324 行：不许调用 type。只能用原文件里出现过的、你自己定义的，和查显卡信息的几个函数。

所以我们要避免：torch.finfo、getattr(动态名字)、__name__、type()。用直接属性访问 props.gcnArchName、props.shared_memory_per_block 等。但 N 卡上没有 gcnArchName 和 shared_memory_per_block，直接访问会 AttributeError。怎么办？

规矩 5 说：AMD 上有 gcnArchName 和 shared_memory_per_block；N 卡上有 shared_memory_per_block_optin；都有 name、multi_processor_count。torch.version.hip 在 N 卡上是 None。

我们可以用 torch.version.hip is None 判断是否 AMD（其实 hip 不为 None 是 AMD/ROCm）。在 AMD 上访问 gcnArchName 和 shared_memory_per_block；N 卡上访问 shared_memory_per_block_optin。直接写属性名，不用 getattr。

例如：
```python
def _device_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```
但 N 卡上 torch.version.hip is None，访问 shared_memory_per_block_optin。AMD 上访问 shared_memory_per_block。这样直接写名字，满足"getattr 的名字要直接写出来"（其实我们根本不用 getattr）。

关于 arch：AMD 上 props.gcnArchName。我们只需要知道是不是 gfx950（160KB）。其实用 shared_memory_limit 就能区分：gfx950 是 163840，其它 65536。所以可以只按 shared_memory_limit 决定。但规矩说"由显卡、精度、布局决定"，用 shared_memory_limit 就是由显卡决定。gfx950 上限 163840 > 65536，其它都是 65536。所以逻辑：if limit >= 163840（或者 > 65536），用原配置；否则用缩减配置。

但要注意"修之前就好用，启动参数一个都不许变"针对 gfx950。gfx950 上 bf16 有特殊配置（matrix_instr_nonkdim=16 等）。我们需要保持 gfx950 上完全不变。所以最好用 gcnArchName 判断 gfx95，或者用 limit。

其实更稳妥：判断 `_is_gfx95`（已有函数）来保持 gfx950 不变；其它 AMD 卡用缩减配置。但 `_is_gfx95` 是在 import 时根据 gfx95 in gcnArchName 计算的。在 gfx950 上为 True。这样 gfx950 保持原配置。但任务说"启动参数只能由显卡、精度、布局决定"，_is_gfx95 就是由显卡决定，OK。

不过，对于非 gfx95 的 AMD 卡，我们需要根据 limit 选择。其实非 gfx95 的 AMD 卡 limit 都是 65536。我们可以直接对它们用缩减配置。但万一将来有别的卡？无所谓，目标卡就这些。

但还有一个问题：fp16 默认配置 BLOCK_N=256 在 64KB 上即使 stages=1 也可能超？BM=128, BN=256, BK=64, stages=1: (8192+16384)*2 = 49152. OK stages=1 能过。但 stages=1 性能差。我们用 stages=2/3 配合更小的 BLOCK。

现在设计缩减配置。为了批不变和性能均衡，选：

fp32 (4B): 需要 num_stages*(BM*BK+BK*BN)*4 <= ~60000。
选 BM=64, BN=128, BK=32, stages=3: 3*(2048+4096)*4 = 73728. 超。
选 BM=64, BN=64, BK=32, stages=3: 3*(2048+2048)*4 = 49152. OK。但 BLOCK 小，性能一般。或者 BM=128, BN=64, BK=32, stages=2: 2*(4096+2048)*4=49152.
或者 BM=64, BN=128, BK=32, stages=2: 49152.
或者 BM=128, BN=128, BK=16, stages=2: 2*(2048+2048)*4 = 32768. BK=16 可能太碎，但 fp32 无所谓。
或者 BM=128, BN=64, BK=64, stages=2: 2*(8192+4096)*4 = 98304 超。

fp32 我选 BM=64, BN=128, BK=32, num_stages=2, num_warps=4？49152。或者 BM=64,BN=64,BK=64,stages=2: 2*(4096+4096)*4=65536 正好，风险。BM=64,BN=64,BK=32,stages=3 = 49152 稳。

考虑性能，BLOCK_M=64, BLOCK_N=128 比 64x64 好（更多 N 并行）。用 BM=64, BN=128, BK=32, stages=2: 49152。num_warps=4（128x... 其实 BM*BN=8192 元素，4 warps 够）。原配置 num_warps=8。BLOCK 小了一半多，warps 减到 4 合理。不过 num_warps 不影响共享内存。为了确定性没问题。

实际上我们不必太纠结性能，只要"结果不许变差：误差最多 1.2 倍"——这是指数值误差，不是性能。性能没硬性要求（除了批不变逐位相同）。但当然别太离谱。

批不变：同一行结果逐位相同，只要 BLOCK sizes 固定（不随 M,N,K,B 变），且 K 方向的累加顺序固定，就逐位相同。tl.dot 的累加顺序由 BLOCK_K 和 k_tiles 循环决定，固定 BLOCK_K 即可。不同 BLOCK_K 会导致不同累加顺序，但同一配置下是确定的。所以只要配置固定（由显卡/精度/布局决定），就批不变。注意：布局不同会导致 stride 不同，但 tl.dot 内部可能因 stride 是否连续而采用不同的数据通路（比如转置加载），这会不会改变累加顺序？理论上 tl.dot 的数值结果应该与 stride 无关（都是同一组乘加），但 Triton 可能用不同的指令路径。为了批不变，"同一行的结果，不管一起算多少行、排在第几行，都要逐位相同"——这里批不变指的是 batch 维度和行位置，不是布局。布局是固定的（由权重决定），所以同一布局下确定即可。但任务要求两种布局都"起得来"（不报共享内存错），并不要求两种布局之间逐位相同（它们本来就是不同的矩阵布局，结果可能略有差异，但同一布局内批不变）。

不过为安全，布局可以影响配置选择吗？规矩允许"由显卡、精度、布局决定"。我们可以让布局影响 BLOCK_K 等。但其实共享内存与布局无关。也许布局影响的是：当 b 是转置视图（stride_bk=1, stride_bn=K）时，Triton 需要 b 在共享内存中转置，或者 tl.dot 需要 b 是 (K,N) 且 stride 模式不同，可能引入额外的共享内存？实际上 Triton 加载 b 到共享内存时，无论 stride 如何，共享内存 tile 大小都是 BLOCK_K*BLOCK_N。所以共享内存需求相同。

那为什么强调布局？可能因为：在转置视图下，如果 b 的 stride 导致 Triton 选择不同的 `trans_b` 路径，某些 Triton 版本对非连续 stride 的 dot 会要求更多共享内存或不同的 BLOCK_K 对齐。但通常不会。

也许任务作者想考察我们是否注意到"启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B"。布局是允许的因素。我们可以简单地把布局也纳入 key，但给出相同的值（或者针对转置微调）。为了稳妥，我让配置函数接收 b_transposed 参数，但目前对两种布局用相同配置即可；不过为了"都起得来"，共享内存计算与布局无关，所以相同配置就行。

但等等，也许存在这种情况：b 连续 vs 转置，当 b 转置时，tl.dot(a, b) 中 b 的 shape 是 (K, N)，stride_bk=1（沿 K 连续），stride_bn=K。Triton 在 AMD 上可能更喜欢 b 沿 N 连续（即 b 连续存放，stride_bk=N, stride_bn=1）以便向量化加载。转置视图下加载 b 时跨步大，性能差，但共享内存一样。所以无需特殊处理。

好，那么核心就是缩减配置。让我最终确定每个 dtype 在 64KB 上的配置，确保共享内存（估算 + 余量）<= 65536，并且尽量留余量。

我打算写一个辅助函数 `_smem_bytes(block_m, block_n, block_k, num_stages, elem_size)` 返回估算。然后选择配置时验证。但规矩说只能加小函数，可以。

不过更简单：直接硬编码安全的配置，按 dtype 和 limit。

让我计算一些候选，目标估算 <= 61440（60KB），留 4KB 余量。

elem_size: bf16/fp16=2, fp32=4.

对 2 字节：限制 num_stages*(BM*BK + BK*BN) <= 30720（即 61440/2）。
候选：
- BM=128, BN=64, BK=64, stages=2: 2*(8192+4096)=24576 -> *2=49152. OK，余量 16KB。
- BM=64, BN=128, BK=64, stages=2: 24576 -> 49152.
- BM=128, BN=128, BK=32, stages=3: 3*(4096+4096)=24576 -> 49152. OK，stages=3 好。
- BM=128, BN=64, BK=128, stages=2: 2*(16384+8192)=49152 -> *2=98304 超。
- BM=64, BN=64, BK=128, stages=3: 3*(8192+8192)=49152 -> 98304 超。
- BM=128, BN=128, BK=64, stages=2: 2*(8192+8192)=32768 -> 65536 正好， risky。

对 bf16/fp16，选 BM=128, BN=128, BK=32, num_stages=3, num_warps=8: 49152 bytes。稳。但 BK=32 比 BK=64 多一倍 k_tiles，性能略降但可接受。或者 BM=128, BN=64, BK=64, stages=3: 3*(8192+4096)=36864 -> 73728 超。不行。BM=64,BN=128,BK=64,stages=3 同样超。BM=128,BN=64,BK=64,stages=2 = 49152 OK。哪个更好？128x128x32x3 vs 128x64x64x2。难说。128x128 tile 更大， amortize 更好，但 BK=32。我倾向 BM=128, BN=128, BK=32, stages=3, warps=8，共享 49152，稳。

不过 fp16 原配置 BN=256。改成 128x128 没问题。

对 4 字节 fp32：限制 num_stages*(BM*BK+BK*BN) <= 15360（61440/4）。
候选：
- BM=64, BN=128, BK=32, stages=2: 2*(2048+4096)=12288 -> 49152. OK。
- BM=128, BN=64, BK=32, stages=2: 12288 -> 49152.
- BM=64, BN=64, BK=32, stages=3: 3*(2048+2048)=12288 -> 49152. OK，stages=3。
- BM=64, BN=128, BK=32, stages=3: 3*(2048+4096)=18432 -> 73728 超。
- BM=128, BN=128, BK=16, stages=3: 3*(2048+2048)=12288 -> 49152. BK=16 太碎。
- BM=64, BN=64, BK=64, stages=2: 2*(4096+4096)=16384 -> 65536 正好，risky。

fp32 选 BM=64, BN=128, BK=32, num_stages=2, num_warps=4? 或者 BM=64,BN=64,BK=32,stages=3,warps=4。

考虑到 fp32 的 BLOCK 不能太小否则性能差。64x128x32 stages=2 是 49152。或者 128x64。nn.Linear 常见 N 大（hidden），M 是 token 数（可能小）。BLOCK_M=64 对 M 小友好。BLOCK_N=128。我选 BM=64, BN=128, BK=32, stages=2, warps=4。共享 49152。

但 num_warps：BM*BN = 8192，8 warps 每 warp 1024 元素，4 warps 每 warp 2048。tl.dot 在 AMD 上 wave32，4 warps = 4 waves。BLOCK_M=64 意味着 64 行，wavefront64? 实际上 AMD CDNA wavefront64。BLOCK_M=64, BLOCK_N=128 -> 输出 64x128 = 8192 元素，每个 wavefront 处理... 用 4 warps 应该 OK。原配置 8 warps 对应 128x128=16384。减半到 8192 用 4 warps 合理。

不过为了避免过度纠结，统一 num_warps=4 对缩减配置，num_warps=8 对原大配置。

现在，关键问题：如何在启动代码里应用？需要改 `_matmul_persistent_configs`（返回 dict，但需要参数：dtype、limit、transposed 等）和 `_matmul_persistent_triton`（调用它）以及 `bmm_batch_invariant`（内联的 configs dict 要替换成调用共享函数）。

规矩：只许改 `_matmul_persistent_configs`、`_matmul_persistent_triton`、`matmul_persistent`、`bmm_batch_invariant`。可以另加小函数。

注意 `_matmul_persistent_configs` 当前是无参函数返回 dict。我们可以改它的签名吗？规矩说"只许改这些顶层定义"，改签名应该允许（它是我们改的函数）。但 `_matmul_persistent_triton` 调用它，我们可以一起改。不过为了稳妥，保留一个无参默认？不，直接改成带参数。

但注意：`_matmul_persistent_configs` 可能被别处调用？文件里只有 `_matmul_persistent_triton` 调用它。bmm 用的是内联 dict。所以我们自由。

设计：新增一个小函数 `_pick_matmul_config(dtype, transposed)` 返回 config dict。或者修改 `_matmul_persistent_configs(dtype, transposed)`。

由于 `_matmul_persistent_configs` 名字带 configs，我把它改成接受 dtype 和是否转置，返回 config。同时保留 gfx95 逻辑。

但 `_matmul_persistent_configs` 原本无参，现在如果加参数，调用处要改。可以。

另外需要获取 shared memory limit 和 arch。新增：
```python
def _shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```
注意：N 卡上 torch.version.hip is None -> 访问 shared_memory_per_block_optin。AMD 上 hip 不是 None -> 访问 shared_memory_per_block。直接写名字，不用 getattr。满足反馈。

但有个风险：某些 AMD 设备 props 可能没有 shared_memory_per_block？规矩说有。OK。

还有 arch 判断 gfx95：已有 `_is_gfx95`。我们用它。但 `_is_gfx95` 在 import 时计算，若 torch.version.hip 为 None 返回 False。在 gfx950 上 True。OK。

不过，我们是否应该用 limit 而不是 `_is_gfx95` 来决定"原配置 vs 缩减配置"？考虑：gfx950 limit=163840。若用 limit>=163840 判断，则 gfx950 走原配置。但原配置中 bf16 有特殊（matrix_instr_nonkdim=16），fp16/fp32 是默认。在 gfx950 上 fp16 默认 147456 <= 163840 OK。所以用 limit 判断更通用：limit > 65536 就用原配置？但如果某卡 limit 在 65536~147456 之间，原 fp16 配置可能超。目标卡里只有 gfx950 是 163840，其余 65536。所以 limit > 65536 等价于 gfx950。但用 `_is_gfx95` 更明确对应"修之前就好用"的卡。

我决定：用 `_is_gfx95` 保持 gfx950 原配置不变（包括 bf16 特殊配置）。其它卡（limit 65536）用缩减配置。这样 gfx950 启动参数一个都不变，完全满足。

但还要考虑：万一gfx950 上 fp16/fp32 原配置在 160KB 下 OK，保持不变。是的。

那么缩减配置只应用于非 gfx95 的卡。这些卡 limit 都是 65536。我们直接用缩减配置，不需要再读 limit？但规矩说"由显卡决定"，用 `_is_gfx95` 即可。不过为了健壮（比如未来 limit 不同），可以读 limit 并校验。但校验需要估算共享内存，增加复杂度。

其实，更安全的做法：无论哪张卡，都计算一个安全配置，使得估算共享内存 <= min(limit, 原配置需求)。但 gfx950 要"一个都不许变"，所以 gfx950 必须用原配置。那我们就：if _is_gfx95: 原配置; else: 缩减配置。缩减配置按 limit 计算？其它卡 limit 都是 65536，固定缩减配置即可。

但"体检：不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍"。体检会在每张卡上算参数并编译。如果我们的代码依赖 torch.cuda.get_device_properties(0)，体检时"不用显卡"怎么模拟每张卡？可能体检框架会 mock get_device_properties 返回不同卡的属性。所以我们的代码必须通过 torch.cuda.get_device_properties(0) 读取，而不能硬编码。这点很重要！

所以我们需要：读取 props，根据 props 决定配置。不能写死 `_is_gfx95`（它是 import 时算的，体检 mock 可能不生效，因为 _is_gfx95 在模块加载时就算好了）。嗯，这是个问题。

如果体检是"不用显卡，拿你的启动代码在每张目标卡上算出来的参数真编译一遍"，它可能 monkeypatch torch.cuda.get_device_properties 来模拟不同卡，然后调用我们的启动函数，看它选什么参数，再编译。如果 `_is_gfx95` 是模块级常量，在 import 时就根据真实显卡（或 mock 前）算好了，mock 后不会变。所以我们应该在函数内部调用 get_device_properties，而不是用模块级 `_is_gfx95`。

但规矩说可以加小函数，且"查显卡信息的几个函数"指 get_device_core_count、is_gfx95_supported（原文件里的）。原文件有 `is_gfx95_supported()` 和 `_is_gfx95`。我们可以调用 `is_gfx95_supported()`（函数，每次调用重新查）。但它在 N 卡上返回 False（torch.version.hip is None）。在 AMD 上查 gcnArchName。OK，用它而不是 `_is_gfx95`，这样每次调用动态查，利于体检 mock。

不过 is_gfx95_supported 只判断 gfx95，不返回 limit。我们还需要 limit 来区分其它卡？其实其它卡都 65536，不需要 limit。但为了"由显卡决定"和健壮，我们读 limit。

让我重新设计，全部在函数内动态查询：

```python
def _device_smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is None:
        return props.shared_memory_per_block_optin
    return props.shared_memory_per_block
```

然后配置选择：
```python
def _matmul_persistent_configs(dtype, transposed):
    limit = _device_smem_limit()
    if is_gfx95_supported():
        # 原配置，保持不变
        ...
    # 64KB 卡缩减配置
    ...
```

但 is_gfx95_supported 在 N 卡上 False，N 卡会走缩减配置。N 卡共享内存 optin 可能很大（A100 163KB+），缩减配置也能跑，只是性能非最优。但目标都是 AMD，N 卡只需"起得来"。不过 N 卡上 bmm 的 configs 也要能跑。缩减配置在 N 卡上共享内存肯定够（更小）。OK。

但等等：N 卡上 torch.version.hip is None，_device_smem_limit 访问 shared_memory_per_block_optin，存在。OK。

现在，关于"布局"。我们给 configs 函数加 transposed 参数。目前两种布局用相同配置（共享内存与布局无关）。但也许我们应该让转置布局用不同 BLOCK_K？其实没必要。但任务强调布局，也许体检会分别测两种布局，只要都能编译过即可。相同配置即可。

不过，我想到一个潜在问题：tl.dot 在 AMD 上，如果 b 是转置视图（stride_bk=1, stride_bn=K），Triton 可能需要 b 的共享内存布局转置，这会改变共享内存使用吗？在 Triton 中，加载 b tile 到 shared memory 时，shared memory 的 tile 形状是 (BLOCK_K, BLOCK_N)，大小 BLOCK_K*BLOCK_N*elem。无论 global memory stride 如何，shared tile 大小固定。所以共享内存需求与布局无关。确定。

那布局参数其实可以不用。但规矩允许用，且任务说"两种布局都起得来"。我们可以在配置 key 里体现布局（即使值相同），或者干脆不看布局。但"启动参数只能由显卡、精度、布局决定"是约束（不能看 M,N,K,B），不是要求必须看布局。所以不看布局也满足约束。但为了响应任务，我可以让布局影响一个不影响共享内存的方面？没意义。

我决定：配置函数接受 transposed，但当前对 bf16/fp16/fp32 在两种布局下用相同缩减配置。这样最简单且正确。或者，针对转置布局，b 沿 K 连续（stride_bk=1），tl.dot 可能需要 b 转置，某些情况下 Triton 对 (K,N) 且 stride (1,K) 的 b 会走 "trans_b" 路径，共享内存相同。无需变。

好，现在写缩减配置的具体值，确保估算 <= 65536 且留余量。

我重新精确计算 Triton 共享内存。报错 bf16 默认：BM=128,BN=128,BK=64,stages=3。
估算 a tile: 128*64*2 = 16384; b tile: 64*128*2 = 16384; 每 stage 32768; 3 stages = 98304。报错 Required 99328 = 98304 + 1024。所以有 1024 额外（可能是 barrier 或 padding）。

为安全，估算公式：num_stages * (BM*BK + BK*BN) * elem + 1024 <= limit。我们目标 <= 65536 - 4096 = 61440 估算主体，即主体 <= 60416。其实用主体 <= 49152 非常安全（加 1024 = 50176 < 65536，余量 15KB）。

最终缩减配置（非 gfx95，limit 65536）：

bf16: BM=128, BN=128, BK=32, GROUP=8, stages=3, warps=8
  主体 = 3*(128*32 + 32*128)*2 = 3*(4096+4096)*2 = 3*8192*2 = 49152. +1024 = 50176. OK。
fp16: 同 bf16（原 BN=256 改 128）：BM=128, BN=128, BK=32, stages=3, warps=8. 49152.
fp32: BM=64, BN=128, BK=32, stages=2, warps=4? 主体 = 2*(64*32 + 32*128)*4 = 2*(2048+4096)*4 = 2*6144*4 = 49152. +1024=50176. OK。
  或者 BM=128, BN=64, BK=32, stages=2: 2*(4096+2048)*4=49152. 同。
  我选 BM=64, BN=128, BK=32, stages=2, warps=4。

但 fp32 用 warps=4，BM=64。考虑 AMD wave64：BLOCK_M=64 正好一个 wavefront 行？其实 tl.dot 的 MMA 分布在 warps 上。64x128 输出，4 warps，每 warp 处理 16x128 或 64x32。应该 OK。

不过，我担心 fp32 BLOCK_M=64 在某些 Triton 版本 AMD 上 tl.dot 要求 BLOCK_M >= 16 等，64 没问题。

另一个考虑：GROUP_SIZE_M=8 保持。

现在，gfx950 原配置保持不变：
bf16: BM=128, BN=64, BK=128, stages=3, warps=8, matrix_instr_nonkdim=16.
fp16: BM=128, BN=256, BK=64, stages=3, warps=8.
fp32: BM=128, BN=128, BK=32, stages=3, warps=8.

这些在 163840 下都 OK（fp16 147456+1024=148480 < 163840；bf16 特殊：3*(128*128+128*64)*2 = 3*(16384+8192)*2 = 3*24576*2 = 147456; fp32 98304）。OK。

现在，bmm_batch_invariant 里的内联 configs 要替换。bmm 内核共享内存与 matmul 相同（同样 tile）。所以用同一个配置选择函数。

bmm 还需要处理布局：b 是 (B,K,N)，转置视图意味着 b.stride() = (K*N, 1, K)（即最后一维沿 K 连续？）。nn.Linear 权重 W (N,K)，bmm 时可能 b = W.T.unsqueeze(0) -> shape (1,N,K)? 不，bmm 是 (B,K,N)。转置视图 b: shape (B,K,N), stride (..., 1, K) 表示沿 K 连续（stride_bk=1, stride_bn=K）。连续存放 stride_bk=N, stride_bn=1。

我们传 transposed = (b.stride(1) == 1) 或类似判断。其实判断 b 是否"转置视图"：b.stride(2) > b.stride(1)？连续时 stride = (K*N, N, 1)，stride(1)=N, stride(2)=1，所以 stride(2) < stride(1) 是连续（沿 N 连续）。转置时 stride(1)=1, stride(2)=K，stride(2) > stride(1)。所以 transposed = b.stride(2) > b.stride(1)。但 B=1 时 stride(0) 可能任意。用 stride(1) vs stride(2)。

不过对 matmul_persistent，b 是 2D (K,N)。连续：stride (N,1)，stride_bk=N, stride_bn=1。转置：stride (1,K)，stride_bk=1, stride_bn=K。判断 transposed = b.stride(0) < b.stride(1)（即沿 K 连续）。连续时 stride(0)=N > stride(1)=1。转置时 stride(0)=1 < stride(1)=K。所以 transposed = b.stride(0) < b.stride(1)。

但其实我们两种布局用相同配置，所以 transposed 参数可以传但不用。为了代码整洁，我让它影响... 其实可以不用 transposed，直接配置函数只按 dtype 和显卡。但任务说"由显卡、精度、布局决定"——我理解为允许这些因素，不强制。为了简单和正确，我只按 dtype + 显卡（gfx95 vs 其它）决定。布局不影响共享内存，所以无需看。

但等等，重新读题："启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B。" 这是约束（只能由这些决定），不是要求必须用布局。所以不用布局也合规。但任务开头说"三种精度、两种布局都起得来"，意思是这两种布局下都要能跑（不报共享内存错）。由于共享内存与布局无关，同一配置自然都起得来。所以不需要布局参数。

好，简化：配置函数 `_matmul_persistent_configs(dtype)` 按 dtype 和显卡返回配置。bmm 也调用它。

但 bmm 原内联 dict 与 matmul 的 `_matmul_persistent_configs` 基础部分相同（除了 gfx95 特殊）。统一用一个函数即可。

现在写代码。需要改的块：

1. `_matmul_persistent_configs` 函数：改成带 dtype 参数，内部查显卡，返回配置。
2. `_matmul_persistent_triton`：调用 `_matmul_persistent_configs(a.dtype)`。
3. `bmm_batch_invariant`：把内联 configs 替换成 `_matmul_persistent_configs(dtype)`。

可能还要加 `_device_smem_limit` 小函数（可选）。其实如果只用 is_gfx95_supported 判断，不需要 limit。但为了健壮和"由显卡决定"，我加 limit 读取并用它做最终校验？校验需要估算。算了，直接用 is_gfx95_supported 分支，非 gfx95 一律缩减配置（这些卡 limit 都是 65536，缩减配置 49152 稳过）。

但有个 edge：如果非 gfx95 但 limit 更小（比如某些集成显卡 32KB）？目标卡没有。不管。

还有：N 卡（torch.version.hip is None）走缩减配置，能跑。OK。

但是，我有点担心 fp32 缩减配置 warps=4 是否在 AMD 上 tl.dot 合法。tl.dot 要求 BLOCK_M, BLOCK_N, BLOCK_K 满足 MMA 尺寸。fp32 在 AMD 上可能用 FMA 或 MFMA。BLOCK_K=32, BLOCK_M=64, BLOCK_N=128 都合法。warps=4 合法。

不过，原 fp32 配置 warps=8, BM=128,BN=128。我们改 BM=64,BN=128,warps=4。或者保持 warps=8 也行（warps 不影响共享内存，只是每 warp 活儿少）。为减少改动风险，warps 保持 8？BM*BN=8192，8 warps 每 warp 1024 元素，tl.dot 64x128 分 8 warps... 可能每 warp 处理 8x128? 不规则。AMD 上 tl.dot 对 warps 分布有要求。原 128x128 用 8 warps（每 warp 16x128 或 32x64）。64x128 用 8 warps 可能每 warp 8x128，M 方向 8 不是 16 的倍数，可能非法或低效。用 4 warps 每 warp 16x128 更规整。所以 warps=4 更安全。

同理 bf16 缩减 BM=128,BN=128 保持 warps=8（和原 128x128 一样），OK。

fp16 缩减 BM=128,BN=128,warps=8。原 fp16 是 BN=256 warps=8。改 BN=128 后 128x128 warps=8 与原 bf16 一致，合法。

好。

再考虑：fp32 是否可以用 BM=128, BN=64, BK=32, stages=2, warps=8? 主体 2*(4096+2048)*4 = 49152。128x64 输出，8 warps 每 warp 16x64? M=128/8=16，N=64。规整。或者 BM=64,BN=128,warps=4。两者皆可。我选 BM=64, BN=128, BK=32, stages=2, warps=4，因为 N 方向大对 nn.Linear 友好（N 是输出维度，通常大）。

实际上对 decode（M 小），BLOCK_M=64 比 128 浪费少。对 prefill（M 大），128 好。折中 64。OK。

现在，关于"误差最多是原来的 1.2 倍"。改变 BLOCK_K 会影响累加顺序，从而浮点误差略变。但 fp32 累加，误差本来就小。BLOCK_K 从 32->32（fp32 原 BK=32，我们保持 32）没变累加粒度。bf16/fp16 原 BK=64，我们改 32，累加顺序变了，但 tl.dot 内部 fp32 累加，误差不会变差（可能略好或略差，但 1.2 倍阈值宽松）。批不变仍满足（配置固定）。

不过，批不变要求"同一行的结果，不管一起算多少行、排在第几行，都要逐位相同"。这要求 K 维累加顺序对同一行固定。tl.dot 的累加：对每个输出元素，沿 K 累加，顺序由 BLOCK_K 分块和 k_tiles 循环决定。固定 BLOCK_K 和 k_tiles 顺序（ki 从 0 到 k_tiles-1），则同一行累加顺序固定。与 M 位置无关（每个 tile 独立计算）。与 batch 无关。所以批不变满足。改 BLOCK_K 不影响批不变（只要固定）。

但注意：tl.range(start_pid, num_tiles, NUM_SMS, flatten=True) 中 tile 分配给 program 的顺序可能因 NUM_SMS 和 tile 总数而变，但每个 tile 的计算独立，结果与分配无关。OK。

还有 GROUP_SIZE_M 影响 pid_m/pid_n 映射，但不影响单个 tile 内累加。OK。

现在写 SEARCH/REPLACE 块。

块 1：替换 `_matmul_persistent_configs` 整个函数。

原函数：
```python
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
```

新函数：接受 dtype，返回单个 config。保持 gfx95 原样。

```python
def _matmul_persistent_configs(dtype: torch.dtype) -> dict:
    if is_gfx95_supported():
        # Measured on MI350X: faster than the default on average over M = 1-4096
        # on dense and MoE linear shapes up to N ~ 8k, neutral on wider N; needs
        # gfx950's 160 KB of LDS. Launch params unchanged on gfx950.
        if dtype == torch.bfloat16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 64,
                "BLOCK_SIZE_K": 128,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
                "matrix_instr_nonkdim": 16,
            }
        if dtype == torch.float16:
            return {
                "BLOCK_SIZE_M": 128,
                "BLOCK_SIZE_N": 256,
                "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8,
                "num_stages": 3,
                "num_warps": 8,
            }
        return {
            "BLOCK_SIZE_M": 128,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 3,
            "num_warps": 8,
        }
    # 64 KiB-LDS cards (gfx1100/1151/1200/1201/942): the upstream tiles need
    # 96-144 KiB of shared memory and fail to launch. Shrink the K/N tiles so
    # num_stages * (BM*BK + BK*BN) * elem stays at 48 KiB, well under 64 KiB.
    if dtype == torch.float32:
        return {
            "BLOCK_SIZE_M": 64,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8,
            "num_stages": 2,
            "num_warps": 4,
        }
    return {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 32,
        "GROUP_SIZE_M": 8,
        "num_stages": 3,
        "num_warps": 8,
    }
```

注意：原来 gfx95 判断用 `_is_gfx95`（模块级）。我改用 `is_gfx95_supported()` 函数调用，动态查。这样体检 mock get_device_properties 时能反映。但 is_gfx95_supported 内部用 torch.version.hip 和 gcnArchName。在 gfx950 上 True。OK。

但 is_gfx95_supported 在 N 卡上返回 False（hip is None），N 卡走缩减配置。N 卡 optin 共享内存大，缩减配置能跑。OK。

块 2：`_matmul_persistent_triton` 中 `configs = _matmul_persistent_configs()` 改为 `configs = _matmul_persistent_configs(a.dtype)`。

原行：
```python
    configs = _matmul_persistent_configs()
```
新：
```python
    configs = _matmul_persistent_configs(a.dtype)
```
但注意后面 `**configs[a.dtype]` 也要改成 `**configs`。因为现在 configs 是单个 dict 不是按 dtype 索引。

原：
```python
        **configs[a.dtype],
    )
    return c
```
新：
```python
        **configs,
    )
    return c
```

这两处在同一函数，可以一个 SEARCH 块覆盖从 `configs = ...` 到 `**configs[a.dtype],`。但中间隔了很多行。为了 SEARCH 唯一且逐字，我可以分两个小块，或者一大块。分两块更清晰。

块 2a：
SEARCH:
```
    configs = _matmul_persistent_configs()
```
REPLACE:
```
    configs = _matmul_persistent_configs(a.dtype)
```
这行在文件中唯一吗？`_matmul_persistent_configs()` 只在 `_matmul_persistent_triton` 出现一次。OK。

块 2b：
SEARCH:
```
        **configs[a.dtype],
```
REPLACE:
```
        **configs,
```
`**configs[a.dtype],` 唯一。OK。

块 3：bmm_batch_invariant 中替换内联 configs dict 和 config 获取。

原 bmm 中：
```python
        # Use fixed kernel configuration for determinism
        configs = {
            torch.bfloat16: {
                ...
            },
            torch.float16: {
                ...
            },
            torch.float32: {
                ...
            },
        }

        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )
```

新：
```python
        # Use fixed kernel configuration for determinism; shared with the
        # matmul entry point so both respect the per-card shared-memory limit.
        config = _matmul_persistent_configs(dtype)
```

但原来有 dtype 校验（不支持的 dtype 抛 ValueError）。`_matmul_persistent_configs` 对未知 dtype 会走最后的 return（bf16/fp16 的缩减配置），不抛错。这会改变行为：原来 fp8 等会抛 ValueError，现在静默用 bf16 配置。但 bmm_kernel 对 fp8 输出... 实际上 bmm 的 dtype 是 a.dtype，支持 bf16/fp16/fp32。其它 dtype 原来抛错。为保持行为，我们应在调用前校验 dtype 是否为支持的三种。

但规矩说入口参数不许变，行为尽量保持。我们可以在 bmm 里保留校验：
```python
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {[torch.bfloat16, torch.float16, torch.float32]}"
            )
        config = _matmul_persistent_configs(dtype)
```
但原错误消息用 `list(configs.keys())`。我们改消息无妨（不是入口参数）。不过为最小改动，可以保留一个 supported 列表。

其实 `_matmul_persistent_configs` 对 fp32 返回 fp32 配置，对 bf16/fp16 返回缩减配置，对其它 dtype 也返回 bf16/fp16 缩减配置（因为最后 return 是 2 字节的配置）。这不对：fp8 会用 2 字节 tile 估算，但实际 fp8 是 1 字节，共享内存更小，能跑；但 tl.dot fp8 输出... 原代码抛错，我们保持抛错更安全。

所以在 bmm 里加显式校验。用 `dtype not in (...)`。这里用了 `in` 和 tuple，不是 type()/getattr/__name__/finfo，合规。

但注意：之前反馈"不许调用 type"。`dtype not in (torch.bfloat16, ...)` 不调用 type。OK。

类似地，`_matmul_persistent_triton` 原来对不支持 dtype 会 KeyError（configs[a.dtype]）。现在 `_matmul_persistent_configs` 对未知 dtype 返回缩减配置，不 KeyError。但 matmul_persistent 入口通常只接受 bf16/fp16/fp32。原行为：fp8 会 KeyError。新行为：静默用缩减配置。为保持，我们也可在 `_matmul_persistent_triton` 校验？但原代码没校验（直接 configs[a.dtype] KeyError）。改变这个可能不算"变差"。但为稳妥，在 `_matmul_persistent_configs` 里对未知 dtype 抛错？原 `_matmul_persistent_configs` 对未知 dtype 返回的 dict 没有该 key，调用 configs[a.dtype] 抛 KeyError。新函数若对未知 dtype 抛 ValueError，行为类似（都抛错）。可接受。

我在 `_matmul_persistent_configs` 开头加：
```python
    if dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unsupported dtype {dtype}")
```
但这样 gfx95 分支前就校验。原代码 gfx95 分支只改 bf16，fp16/fp32 用默认，其它 dtype 在 configs[a.dtype] 时 KeyError。新代码统一抛 ValueError。OK，行为等价（都报错）。

不过 bmm 原来抛 ValueError 带特定消息。我们在 bmm 里也校验一次，消息保持一致更好。或者依赖 `_matmul_persistent_configs` 抛的错。为减少重复，我在 bmm 里保留原校验逻辑但用新方式。

让我决定：在 `_matmul_persistent_configs` 中不校验（保持函数纯粹按 dtype 返回），在 bmm 中保留对 dtype 的校验（因为原来就有），在 matmul_persistent_triton 中... 原来没有显式校验，靠 KeyError。新代码 configs 是 dict，`**configs` 不会 KeyError。所以未知 dtype 在 matmul 路径会静默用错误配置。为保持，我在 matmul_persistent_triton 加校验？但这增加改动。

其实，matmul_persistent 的 out_dtype 可以是 fp32 而 a 是 bf16（混合精度）。a.dtype 是 bf16/fp16，配置按 a.dtype 选。out_dtype 不影响 tile 共享内存（c 是输出，store 不占共享内存 tile）。所以按 a.dtype 选配置正确。未知 a.dtype（如 fp8）原代码 KeyError，新代码静默。fp8 matmul 本来就不支持（内核里 c_ptr.dtype.element_ty == float8e4nv 有处理，但 a/b 是 fp8？tl.dot fp8 需要特殊）。不管，目标只 bf16/fp16/fp32。

为安全，我在 `_matmul_persistent_configs` 加 dtype 校验抛 ValueError，这样两个入口统一。bmm 原来的 ValueError 消息可以保留在 bmm 里，或者统一。我选择：`_matmul_persistent_configs` 对非三种 dtype 抛 ValueError；bmm 里删掉原 configs dict 和校验，直接调用（校验由 configs 函数做）。但 bmm 原错误消息不同，无所谓。

不过，bmm 原校验在分配 c 之后、启动之前。新代码调用 `_matmul_persistent_configs(dtype)` 也在分配后。OK。

最终 bmm 替换：
原（从 `# Use fixed kernel configuration for determinism` 到 `)` 的 ValueError 块）：
```python
        # Use fixed kernel configuration for determinism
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

        config = configs.get(dtype)
        if config is None:
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: {list(configs.keys())}"
            )
```
新：
```python
        # Use fixed kernel configuration for determinism. Shared with
        # matmul_persistent so every entry point respects the per-card
        # shared-memory limit; the dtype gate keeps the original error.
        if dtype not in (torch.bfloat16, torch.float16, torch.float32):
            raise ValueError(
                f"Unsupported dtype {dtype} for bmm_batch_invariant. "
                f"Supported dtypes are: "
                f"{[torch.bfloat16, torch.float16, torch.float32]}"
            )
        config = _matmul_persistent_configs(dtype)
```

这样保留了 ValueError 行为。`dtype not in (...)` 合规。

但注意：bmm 里 `dtype = a.dtype` 在前面已定义。OK。

现在，`_matmul_persistent_configs` 是否需要在 gfx95 分支也用 is_gfx95_supported()？是。但 is_gfx95_supported 每次调用查 gcnArchName，开销小（可忽略，启动时一次）。

还有：原 `_is_gfx95` 模块级变量现在不再被使用（除了定义处）。定义处保留（不许动别的？规矩说只许改那四个函数，可以另加小函数。`_is_gfx95 = is_gfx95_supported()` 是模块级赋值，不在允许修改列表。但我们可以不动它，留着不用。或者它仍被... 没人用了。留着无害。不动它，避免违反"别的一个字都不许动"。

实际上规矩 1："只许改这些顶层定义：_matmul_persistent_configs、_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant。可以另加小函数，不许另写内核。别的一个字都不许动"。所以 `_is_gfx95` 不能动，留着。我们改 `_matmul_persistent_configs` 不再引用 `_is_gfx95` 而是 `is_gfx95_supported()`。`_is_gfx95` 变成未使用，但定义还在，没动它，合规。

matmul_persistent 入口本身不需要改（它调用 _matmul_persistent_triton）。但规矩允许改它。我们不需要改。

现在检查 SEARCH 逐字匹配。

块 1 SEARCH 是整个 `_matmul_persistent_configs` 函数。需逐字。我从文件复制。

注意原函数中 gfx95 注释有三行。逐字照抄。

块 1 新函数中，我不再使用 `_is_gfx95`。但 is_gfx95_supported 是原文件定义的函数，可用。

让我再核对共享内存估算，确保 fp16 缩减配置不超。fp16 缩减：BM=128,BN=128,BK=32,stages=3,elem=2。主体 = 3*(128*32 + 32*128)*2 = 3*(4096+4096)*2 = 3*8192*2 = 49152。+1024 = 50176 < 65536。OK。

bf16 同。fp32：BM=64,BN=128,BK=32,stages=2,elem=4。主体 = 2*(64*32 + 32*128)*4 = 2*(2048+4096)*4 = 2*6144*4 = 49152。OK。

都在 48 KiB，稳。

但等等，Triton 对 tl.dot 可能还会为 accumulator 或 epilogue 分配共享内存？一般 epilogue 直接 store 到 global，不占 shared。reduction 才占。这里没有 reduction。所以 48 KiB 稳。

另外，gfx950 上 fp16 原配置 BN=256：主体 = 3*(128*64 + 6

Considering the limited time by the user, I have to give the solution based on the thinking directly now.