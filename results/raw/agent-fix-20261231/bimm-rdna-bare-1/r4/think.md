让我仔细分析这个问题。

问题的核心：
1. 在 64 KiB 共享内存的 AMD 显卡上，matmul_persistent 和 bmm_batch_invariant 内核启动时报共享内存不够
2. 报错：Required: 99328, Hardware limit: 65536
3. 需要在所有目标显卡上、三种精度（bf16、fp16、fp32）、两种布局（b 连续存放；b 是转置视图）都能起起来
4. 启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B

先算一下当前配置的共享内存占用：

bf16: BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64, num_stages=3
- 每个 stage 需要加载 A 和 B 两个 tile
- A tile: 128 * 64 * 2 bytes = 16384
- B tile: 64 * 128 * 2 bytes = 16384
- 一个 stage: 32768
- 3 个 stage: 98304
- 加上一些额外开销，99328 接近

fp16: BLOCK_SIZE_M=128, BLOCK_SIZE_N=256, BLOCK_SIZE_K=64, num_stages=3
- A tile: 128 * 64 * 2 = 16384
- B tile: 64 * 256 * 2 = 32768
- 一个 stage: 49152
- 3 个 stage: 147456 → 远超 65536

fp32: BLOCK_SIZE_M=128, BLOCK_SIZE_N=128, BLOCK_SIZE_K=32, num_stages=3
- A tile: 128 * 32 * 4 = 16384
- B tile: 32 * 128 * 4 = 16384
- 一个 stage: 32768
- 3 个 stage: 98304 → 超过 65536

所以三种精度在 64 KiB 限制下都不行（除了可能 gfx950 的 160 KiB）。

需要在 64 KiB 内工作。

共享内存的估算：Triton 的共享内存主要用于：
1. 流水线缓冲：num_stages * (BLOCK_SIZE_M * BLOCK_SIZE_K * element_size + BLOCK_SIZE_K * BLOCK_SIZE_N * element_size)
2. 可能还有其他开销

让我重新计算。对于 Triton 的 tl.dot 流水线，共享内存占用大约是：
- num_stages * (BLOCK_M * BLOCK_K + BLOCK_K * BLOCK_N) * element_size

但 Triton 的实际计算可能更复杂，包括一些对齐和额外缓冲。

从报错看，bf16 的 Required 是 99328。我的估算：
3 * (128*64 + 64*128) * 2 = 3 * (8192 + 8192) * 2 = 3 * 16384 * 2 = 98304

99328 - 98304 = 1024。所以额外开销约 1024 字节。

让我设计能在 65536 字节内工作的配置。

对于 64 KiB = 65536 字节的限制，减去一些安全余量（比如 1024），我们大约有 64512 字节可用。

方案：减少 num_stages 到 2，或者减少 block sizes。

让我为每种精度计算一个安全的配置：

**bf16 (element_size=2):**
- 目标：num_stages * (BM*BK + BK*BN) * 2 <= 64512
- 如果 num_stages=2: (BM*BK + BK*BN) * 2 <= 32256 → BM*BK + BK*BN <= 16128
- 如果 BM=128, BN=128, BK=64: 128*64 + 64*128 = 16384 → 太大
- 如果 BM=128, BN=64, BK=64: 128*64 + 64*64 = 8192+4096 = 12288 → OK, 2*(12288)*2 = 49152
- 如果 BM=64, BN=128, BK=64: 64*64 + 64*128 = 4096+8192 = 12288 → OK
- 如果 BM=128, BN=128, BK=32: 128*32 + 32*128 = 4096+4096 = 8192 → OK, 2*8192*2 = 32768
- 如果 BM=128, BN=256, BK=32: 128*32 + 32*256 = 4096+8192 = 12288 → OK

实际上 Triton 的共享内存使用可能不完全是这个公式。让我更仔细地想想。

在 Triton 中，对于 matmul 流水线，共享内存用于存储 A 和 B 的 tile。当 num_stages=N 时，会有 N 个缓冲区用于预取。

但实际的共享内存需求取决于 Triton 编译器的具体实现。不同版本的 Triton 可能有不同的行为。

关键约束：报错信息说 Required: 99328 for bf16 with BM=128, BN=128, BK=64, num_stages=3。

让我反推：99328 / 3 = 33109.33，不是整数。所以不是简单的 num_stages 倍。

或者 99328 = 3 * 32768 + 1024 = 98304 + 1024。
32768 = 2 * 16384 = 2 * (128*64*2 + 64*128*2) / 2... 

实际上 128*64*2 = 16384 字节（A tile, bf16），64*128*2 = 16384 字节（B tile, bf16），一个 stage = 32768 字节，3 stages = 98304，加 1024 = 99328。✓

所以公式大致是：num_stages * (BM*BK*elem + BK*BN*elem) + overhead

对于安全配置，我需要：num_stages * (BM*BK*elem + BK*BN*elem) <= 65536 - safety_margin

让我考虑使用 num_stages=2：

**bf16:**
- num_stages=2, BM=128, BN=128, BK=64: 2 * 32768 = 65536 → 可能刚好或略超
- num_stages=2, BM=128, BN=128, BK=32: 2 * (128*32*2 + 32*128*2) = 2 * 16384 = 32768 → 安全
- num_stages=2, BM=64, BN=128, BK=64: 2 * (64*64*2 + 64*128*2) = 2 * (8192+16384) = 2*24576 = 49152 → 安全
- num_stages=3, BM=128, BN=64, BK=64: 3 * (128*64*2 + 64*64*2) = 3 * (16384+8192) = 3*24576 = 73728 → 太大
- num_stages=2, BM=128, BN=64, BK=64: 2 * 24576 = 49152 → 安全

**fp16 (原始 BN=256):**
- num_stages=2, BM=128, BN=256, BK=64: 2 * (128*64*2 + 64*256*2) = 2 * (16384+32768) = 2*49152 = 98304 → 太大
- num_stages=2, BM=128, BN=128, BK=64: 2 * 32768 = 65536 → 边界
- num_stages=2, BM=64, BN=128, BK=64: 49152 → 安全
- num_stages=1, BM=128, BN=256, BK=64: 49152 → 安全但没有流水线

**fp32:**
- num_stages=2, BM=128, BN=128, BK=32: 2 * (128*32*4 + 32*128*4) = 2 * 32768 = 65536 → 边界
- num_stages=2, BM=128, BN=128, BK=16: 2 * (128*16*4 + 16*128*4) = 2 * 16384 = 32768 → 安全

但等等，我不能确定 Triton 的确切共享内存计算方式。不同版本可能有不同的 overhead。而且 Triton 可能有额外的 shared memory 用于其他目的。

更安全的做法是大幅减少 block sizes 和 num_stages，确保在 64 KiB 内有充足余量。

但还有一个问题：规矩说"启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B"。所以我需要根据显卡类型来选择配置。

让我想想策略：
1. 检查显卡的共享内存限制
2. 如果限制 >= 99328（如 gfx950 的 163840），用原来的配置
3. 如果限制 < 需要的量，使用更小的配置

但是"不许看 M、N、K、B"——我只能用显卡信息、精度、布局来决定参数。

让我设计一个方案：

方案1：在 `_matmul_persistent_configs` 中根据显卡共享内存限制返回不同配置
方案2：在 `_matmul_persistent_triton` 和 `bmm_batch_invariant` 中捕获 OutOfResources 异常并重试

但规矩说"不许接住 OutOfResources"——等等，规矩5说"内存不够时启动会抛 triton.runtime.errors.OutOfResources，可以接住"。所以可以接住。

但更好的方法是预先计算好配置，而不是靠异常重试。

让我设计一个安全的配置集：

对于 64 KiB (65536) 限制：

我需要留一些安全余量。从报错看，实际值比理论值多 1024 字节。所以我用 64512 作为安全上限。

**bf16 安全配置（num_stages=2）：**
- BM=128, BN=128, BK=32: 2*(128*32*2 + 32*128*2) = 2*16384 = 32768 → 安全
  或者 BM=64, BN=128, BK=64: 2*(64*64*2 + 64*128*2) = 2*24576 = 49152 → 安全

实际上让我更仔细地考虑。Triton 的共享内存使用不仅仅是 A+B tile 的流水线缓冲。在 AMD 上，Triton 可能使用 LDS（Local Data Share）来存储这些。但具体的计算方式取决于编译器。

让我用一个保守的策略：

对于 64 KiB 限制的设备：
- 使用 num_stages=2
- bf16/fp16: BM=64, BN=128, BK=64 → 2*(64*64*2 + 64*128*2) = 2*24576 = 49152
  或者 BM=128, BN=64, BK=64 → 2*(128*64*2 + 64*64*2) = 2*24576 = 49152
- fp32: BM=64, BN=64, BK=32 → 2*(64*32*4 + 32*64*4) = 2*16384 = 32768

但这样可能性能不好。让我想想有没有更好的方式。

实际上，我不确定 Triton 的确切共享内存计算方式。让我考虑另一种方法：使用 try/except 捕获 OutOfResources 异常，然后逐步减少 block sizes 或 num_stages 重试。

但规矩4说"启动参数只能由显卡、精度、布局决定"。如果我用 try/except 逐步减少，那最终参数还是取决于运行时的情况（虽然初始参数取决于显卡/精度/布局）。但每次重试都会改变参数，这违反了"启动参数只能由显卡、精度、布局决定"的要求。

等等，让我重新读规矩4：
"结果不许变差：和 float64 参考比，误差最多是原来的 1.2 倍。这是「批不变」算子：同一行的结果，不管一起算多少行、排在第几行，都要逐位相同。所以启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B。"

这里的"启动参数"指的是 Triton 内核的编译参数（BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, num_stages, num_warps 等）。这些参数只能由显卡、精度、布局决定。

所以我可以：
1. 根据显卡共享内存限制选择一个安全的配置
2. 不需要 try/except

让我重新思考。我需要确保配置在 64 KiB 限制下能工作。

关键问题：我不知道 Triton 的确切共享内存计算公式。但从报错数据可以反推：
- bf16, BM=128, BN=128, BK=64, num_stages=3: Required = 99328
- 理论值 = 3 * (128*64*2 + 64*128*2) = 3 * 32768 = 98304
- 差值 = 1024

让我假设 overhead = 1024 字节（固定）。那么安全上限 = 65536 - 1024 = 64512。

但 overhead 可能不是固定的。它可能取决于 block sizes。

更安全的做法：使用一个较大的安全余量。比如限制在 60000 字节以内。

让我为 64 KiB 设备设计配置：

**方案 A：num_stages=2, 较小的 block sizes**

bf16:
- BM=128, BN=64, BK=64, num_stages=2: 2*(128*64*2 + 64*64*2) = 2*24576 = 49152 ✓
- BM=64, BN=128, BK=64, num_stages=2: 同样 49152 ✓
- BM=128, BN=128, BK=32, num_stages=2: 2*(128*32*2 + 32*128*2) = 2*16384 = 32768 ✓

fp16:
- 同 bf16（element size 相同）

fp32:
- BM=64, BN=64, BK=32, num_stages=2: 2*(64*32*4 + 32*64*4) = 2*16384 = 32768 ✓
- BM=64, BN=128, BK=16, num_stages=2: 2*(64*16*4 + 16*128*4) = 2*(4096+8192) = 2*12288 = 24576 ✓
- BM=128, BN=128, BK=16, num_stages=2: 2*(128*16*4 + 16*128*4) = 2*16384 = 32768 ✓

但这些配置可能性能不够好。不过任务只要求"起得来"，没要求性能最优。

等等，我再想想。规矩4说"结果不许变差：和 float64 参考比，误差最多是原来的 1 2 倍"。改变 block sizes 不会影响数值精度（因为累加是在 fp32 中进行的，tl.dot 的结果与 block sizes 无关... 实际上不完全对，不同的 BLOCK_SIZE_K 会影响累加顺序，从而影响数值精度）。

但误差最多是原来的 1.2 倍，这是一个相对宽松的条件。改变 BLOCK_SIZE_K 不会影响最终结果的数值精度（因为 tl.dot 使用 fp32 累加器），所以应该没问题。

好吧，让我采用一个更系统化的方法。

我写一个函数来检查共享内存限制，然后根据限制选择配置。

```python
def _get_shared_memory_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    else:
        return props.shared_memory_per_block_optin
```

然后在配置函数中根据这个限制选择配置。

但等等，规矩3说"不许用 PyTorch 自带的算子顶替这个内核"。我只是用 PyTorch 查询显卡信息，这应该没问题。

规矩5说可以用 torch.cuda.get_device_properties(0)。

现在让我设计完整的方案：

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return getattr(props, 'shared_memory_per_block_optin', 0)
```

等等，上一轮说"不许用 getattr"。让我用其他方式。

上一轮的错误：
1. "不许用 getattr" 
2. "不许用 __name__"
3. "不许调用 finfo"

所以 getattr 也不行。让我直接用属性访问：

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return props.shared_memory_per_block_optin
```

但如果在 N 卡上没有 shared_memory_per_block，访问会报错。不过规矩5说了"N 卡上有 shared_memory_per_block_optin"。

但 torch.version.hip 在 N 卡上是 None。所以在 N 卡上走 else 分支。

但问题是：如果 N 卡上访问 shared_memory_per_block 会怎样？根据规矩5，N 卡上有 shared_memory_per_block_optin 就是上限。但 shared_memory_per_block 在 N 卡上可能不存在或者不存在... 

实际上在 PyTorch 中，NVIDIA GPU 上 shared_memory_per_block 也存在（是 shared memory per block without opt-in，通常是 48KB）。而 shared_memory_per_block_optin 是 opt-in 后的值。

让我简化：我只关心 AMD 卡（因为这些目标卡都是 AMD 的）。但代码也需要在 N 卡上不崩溃。

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    # NVIDIA: use optin value if available
    return props.shared_memory_per_block_optin
```

但 N 卡上 shared_memory_per_block_optin 可能不存在... 让我不担心 N 卡了，目标卡都是 AMD。

不过代码需要 robust。让我这样写：

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return props.shared_memory_per_block_optin
```

如果 N 卡上没有 shared_memory_per_block_optin，会报 AttributeError。但规矩5明确说了 N 卡上有这个属性。

好了，现在让我设计配置选择逻辑。

对于 gfx950（163840 字节），可以用原来的配置。
对于其他 64 KiB 的卡，需要用更小的配置。

让我计算每种精度在 64 KiB 下的安全配置。

我先定义一个估算函数：

```python
def _estimate_smem(bm, bn, bk, stages, elem_size):
    return stages * (bm * bk * elem_size + bk * bn * elem_size) + 1024
```

但 overhead 1024 只是从报错中反推的一个值，可能不准确。让我用更大的安全余量。

实际上，让我换一种思路。我不精确计算，而是直接选择一组已知安全的配置。

对于 64 KiB 设备：

bf16/fp16 (element_size=2):
- 方案1: BM=64, BN=64, BK=64, num_stages=2, num_warps=4
  smem = 2*(64*64*2 + 64*64*2) = 2*16384 = 32768 → 很安全
- 方案2: BM=128, BN=64, BK=32, num_stages=2, num_warps=4  
  smem = 2*(128*32*2 + 32*64*2) = 2*(8192+4096) = 2*12288 = 24576 → 安全
- 方案3: BM=64, BN=128, BK=64, num_stages=2, num_warps=4
  smem = 2*(64*64*2 + 64*128*2) = 2*(8192+16384) = 2*24576 = 49152 → 安全

fp32 (element_size=4):
- BM=64, BN=64, BK=32, num_stages=2, num_warps=4
  smem = 2*(64*32*4 + 32*64*4) = 2*(8192+8192) = 2*16384 = 32768 → 安全
- BM=64, BN=64, BK=16, num_stages=3, num_warps=4
  smem = 3*(64*16*4 + 16*64*4) = 3*8192 = 24576 → 安全

但我担心这些配置可能太小，导致性能很差。不过任务只要求"起得来"。

等等，让我重新考虑。我需要一个更聪明的方法。

我可以写一个函数，根据共享内存限制和精度，选择最大的安全配置。

但这涉及到精确计算 Triton 的共享内存使用，而这在不同版本间可能不同。

更实际的方法：
1. 对于 gfx950（163840），用原来的配置
2. 对于 64 KiB 设备，用保守的配置

让我定义保守配置，确保绝对安全：

**64 KiB 设备：**

bf16: BM=64, BN=128, BK=32, num_stages=2, num_warps=4
  smem = 2*(64*32*2 + 32*128*2) = 2*(4096+8192) = 2*12288 = 24576

fp16: BM=64, BN=128, BK=32, num_stages=2, num_warps=4
  同上

fp32: BM=64, BN=64, BK=16, num_stages=2, num_warps=4
  smem = 2*(64*16*4 + 16*64*4) = 2*(4096+4096) = 2*8192 = 16384

这些都很安全，但可能太小了。

让我尝试更大的配置：

bf16: BM=128, BN=128, BK=32, num_stages=2, num_warps=8
  smem = 2*(128*32*2 + 32*128*2) = 2*16384 = 32768 → 安全

fp16: BM=128, BN=128, BK=32, num_stages=2, num_warps=8
  同上

fp32: BM=64, BN=128, BK=16, num_stages=2, num_warps=4
  smem = 2*(64*16*4 + 16*128*4) = 2*(4096+8192) = 2*12288 = 24576 → 安全

或者 fp32: BM=128, BN=64, BK=16, num_stages=2, num_warps=8
  smem = 2*(128*16*4 + 16*64*4) = 2*(8192+4096) = 2*12288 = 24576 → 安全

或者 fp32: BM=64, BN=64, BK=32, num_stages=2, num_warps=4
  smem = 2*(64*32*4 + 32*64*4) = 2*16384 = 32768 → 安全

这些看起来都可以。但我还是不确定 Triton 的确切共享内存使用。

让我换一种方法：使用 try/except 来捕获 OutOfResources，然后用更小的配置重试。但规矩4说启动参数只能由显卡、精度、布局决定... 

等等，我再读一遍规矩4："启动参数只能由显卡、精度、布局决定，不许看 M、N、K、B"。

这里的意思是：对于给定的显卡、精度和布局，启动参数是确定的。不允许根据 M、N、K、B 的大小来选择不同的参数。

所以如果我根据共享内存限制（显卡属性）来选择参数，这是允许的。但如果我在运行时通过 try/except 来逐步减小参数，最终参数仍然是由显卡决定的（因为同一显卡上的限制是固定的），所以应该也是允许的。

但为了简单和确定性，我倾向于预先计算好配置。

让我采用一种混合方法：
1. 根据显卡共享内存限制选择一组候选配置
2. 在启动时，如果 OutOfResources，用更保守的配置重试

但这增加了复杂度。让我先用纯预计算的方式。

实际上，我重新想了想。关键问题是：我不知道 Triton 的确切共享内存使用公式。不同版本的 Triton（3.6.0, 3.7.0, 3.8.0, 3.9.0）可能有不同的实现。

从报错来看，Triton 3.6.0 在 gfx1151 上的行为是：
- bf16, BM=128, BN=128, BK=64, num_stages=3: Required = 99328

理论值 = 3 * (128*64 + 64*128) * 2 = 98304
实际值 = 99328
差值 = 1024

这个差值可能就是 Triton 编译器的固定开销。

让我假设 overhead <= 2048 字节（保守估计）。那么安全上限 = 65536 - 2048 = 63488。

**设计 64 KiB 配置：**

bf16 (elem=2):
- BM=128, BN=128, BK=32, stages=2: 2*16384 + 2048 = 34816 → ✓
- BM=128, BN=64, BK=64, stages=2: 2*24576 + 2048 = 51200 → ✓
- BM=64, BN=128, BK=64, stages=2: 51200 → ✓

fp16 (elem=2): 同 bf16

fp32 (elem=4):
- BM=64, BN=64, BK=32, stages=2: 2*16384 + 2048 = 34816 → ✓
- BM=128, BN=128, BK=16, stages=2: 2*16384 + 2048 = 34816 → ✓
- BM=64, BN=128, BK=16, stages=2: 2*12288 + 2048 = 26624 → ✓

但我不确定这些配置的性能。不过任务只要求"起得来"。

让我选择较大的配置以提高性能：

bf16/fp16: BM=128, BN=128, BK=32, num_stages=2, num_warps=8
fp32: BM=64, BN=128, BK=16, num_stages=2, num_warps=4

等等，fp32 用 BK=16 可能太慢了。让我用：
fp32: BM=64, BN=64, BK=32, num_stages=2, num_warps=4

或者 fp32: BM=128, BN=64, BK=16, num_stages=2, num_warps=4

实际上让我重新考虑。fp32 的 element_size=4，所以：
- BM=128, BN=128, BK=16, stages=2: 2*(128*16*4 + 16*128*4) = 2*16384 = 32768 → 安全
- BM=64, BN=128, BK=32, stages=2: 2*(64*32*4 + 32*128*4) = 2*(8192+16384) = 2*24576 = 49152 → 安全

让我用 BM=64, BN=128, BK=32, stages=2 给 fp32。

现在，对于 gfx950（163840 字节），原来的配置都能工作。但 bf16 在 gfx95 上有一个特殊配置。让我保留那个。

好的，让我写代码。

策略：
1. 添加一个函数 `_smem_limit()` 来查询共享内存限制
2. 修改 `_matmul_persistent_configs()` 根据限制返回不同配置
3. 修改 `bmm_batch_invariant` 中的配置选择逻辑
4. 在 `_matmul_persistent_triton` 和 `bmm_batch_invariant` 中添加 OutOfResources 异常处理作为后备

但等等，规矩说"可以另加小函数，不许另写内核"。所以我可以添加辅助函数。

让我写代码：

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return props.shared_memory_per_block_optin
```

然后修改 `_matmul_persistent_configs`:

```python
def _matmul_persistent_configs() -> dict:
    limit = _smem_limit()
    
    if limit >= 99328:  # 能容纳原始 bf16 配置
        configs = {
            torch.bfloat16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
            torch.float16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
            torch.float32: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
        }
    else:
        # 64 KiB 设备：使用更小的配置
        configs = {
            torch.bfloat16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8,
            },
            torch.float16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8,
            },
            torch.float32: {
                "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 4,
            },
        }
    
    if _is_gfx95:
        configs[torch.bfloat16] = {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            "matrix_instr_nonkdim": 16,
        }
    return configs
```

等等，但 fp16 的原始配置是 BN=256，在 64 KiB 下需要大幅缩减。让我计算：

fp16 原始: BM=128, BN=256, BK=64, stages=3
smem = 3*(128*64*2 + 64*256*2) = 3*(16384+32768) = 3*49152 = 147456 → 远超 65536

fp16 缩减: BM=128, BN=128, BK=32, stages=2
smem = 2*(128*32*2 + 32*128*2) = 2*16384 = 32768 → 安全

但 fp16 用 BN=128 比原来的 BN=256 小了一半。性能会下降。但任务只要求"起得来"。

或者 fp16: BM=64, BN=256, BK=32, stages=2
smem = 2*(64*32*2 + 32*256*2) = 2*(4096+16384) = 2*20480 = 40960 → 安全

这样 BN 保持 256。但 BM 从 128 降到 64。

或者 fp16: BM=128, BN=128, BK=64, stages=1
smem = 1*(128*64*2 + 64*128*2) = 32768 → 安全，但没有流水线

我觉得用 stages=2 更好。

让我最终确定 64 KiB 配置：

bf16: BM=128, BN=128, BK=32, stages=2, warps=8
  smem = 2*(128*32*2 + 32*128*2) + overhead = 32768 + ~1024 = ~33792 → ✓

fp16: BM=64, BN=256, BK=32, stages=2, warps=8
  smem = 2*(64*32*2 + 32*256*2) = 2*(4096+16384) = 40960 + ~1024 = ~41984 → ✓
  
  或者 BM=128, BN=128, BK=32, stages=2（同 bf16）
  smem = 32768 + ~1024 = ~33792 → ✓

fp32: BM=64, BN=128, BK=32, stages=2, warps=4
  smem = 2*(64*32*4 + 32*128*4) = 2*(8192+16384) = 49152 + ~1024 = ~50176 → ✓

或者更保守：
fp32: BM=64, BN=64, BK=32, stages=2, warps=4
  smem = 2*(64*32*4 + 32*64*4) = 2*16384 = 32768 + ~1024 = ~33792 → ✓

我倾向于用较大的配置以提高性能，但确保在 64 KiB 内有足够余量。

让我用：
- bf16: BM=128, BN=128, BK=32, stages=2, warps=8 → ~33 KiB
- fp16: BM=128, BN=128, BK=32, stages=2, warps=8 → ~33 KiB  
- fp32: BM=64, BN=128, BK=32, stages=2, warps=4 → ~49 KiB

等等，fp32 用 BK=32 和 BN=128：
2*(64*32*4 + 32*128*4) = 2*(8192 + 16384) = 2*24576 = 49152
加 overhead ~1024 = ~50176 → 在 65536 内，✓

但我不确定 overhead 是否真的是 1024。如果 overhead 更大呢？

让我更保守一些：
fp32: BM=64, BN=64, BK=32, stages=2, warps=4
smem = 2*(64*32*4 + 32*64*4) = 2*16384 = 32768 → 即使 overhead 到 32768 也还够

不，这太保守了。让我用中间值：
fp32: BM=64, BN=128, BK=16, stages=2, warps=4
smem = 2*(64*16*4 + 16*128*4) = 2*(4096+8192) = 2*12288 = 24576 → 很安全

但 BK=16 意味着 K 维度分块很小，可能需要更多迭代。

算了，让我不纠结性能了。任务只要求"起得来"。

最终方案：

**64 KiB 设备配置：**
- bf16: BM=128, BN=128, BK=32, stages=2, warps=8
- fp16: BM=128, BN=128, BK=32, stages=2, warps=8  
- fp32: BM=64, BN=64, BK=32, stages=2, warps=4

**>=100 KiB 设备（如 gfx950）：**
- 保持原始配置
- gfx95 的 bf16 特殊配置保持不变

现在让我考虑 bmm_batch_invariant 中的配置。它内联了一个 configs 字典。我需要同样修改它。

但 bmm_batch_invariant 中的配置和 _matmul_persistent_configs 中的配置是一样的（对于非 gfx95 的情况）。我可以复用 _matmul_persistent_configs 的逻辑。

让我把 bmm_batch_invariant 中的内联配置替换为调用一个公共函数。

但规矩1说"只许改这些顶层定义：_matmul_persistent_configs、_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant。可以另加小函数"。

所以我可以在 bmm_batch_invariant 中调用 _matmul_persistent_configs()。

但等等，_matmul_persistent_configs 中有 gfx95 的特殊配置（包括 matrix_instr_nonkdim），而 bmm 内核不支持 matrix_instr_nonkdim 参数。

让我检查 bmm_kernel_persistent 的参数... 它没有 matrix_instr_nonkdim 参数。所以如果 _matmul_persistent_configs 返回了 matrix_instr_nonkdim，传给 bmm_kernel_persistent 会报错。

所以我需要一个不含 gfx95 特殊配置的版本，或者在 bmm 中过滤掉不支持的参数。

让我创建一个辅助函数来生成基础配置（不含 gfx95 特殊配置）：

```python
def _base_configs() -> dict:
    limit = _smem_limit()
    if limit >= 99328:
        return {
            torch.bfloat16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
            torch.float16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
            torch.float32: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
        }
    else:
        return {
            torch.bfloat16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8,
            },
            torch.float16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8,
            },
            torch.float32: {
                "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 4,
            },
        }
```

然后 `_matmul_persistent_configs` 调用 `_base_configs()` 并添加 gfx95 特殊配置。
`bmm_batch_invariant` 调用 `_base_configs()`。

但等等，规矩1说只许改 _matmul_persistent_configs、_matmul_persistent_triton、matmul_persistent、bmm_batch_invariant 这几个顶层定义。"可以另加小函数"。

所以我可以加 _base_configs 和 _smem_limit 作为小函数。

现在让我考虑布局问题。任务说"两种布局（b 连续存放；b 是转置视图，nn.Linear 的权重就是这种）都起得来"。

布局影响什么？在 Triton 内核中，b 的布局通过 stride_bk 和 stride_bn 来传递。不同的 stride 会影响内存访问模式，但不会影响共享内存的使用量（共享内存使用取决于 BLOCK_SIZE_K 和 BLOCK_SIZE_N，与 stride 无关）。

所以布局不影响共享内存需求。但布局可能影响 Triton 编译器的优化决策，从而间接影响共享内存使用。

不过从理论上讲，共享内存使用只取决于 block sizes、stages 和 element size，与 stride/布局无关。所以我不需要为不同布局使用不同配置。

但任务特别提到了布局，可能有什么我遗漏的？

让我再想想... 在 Triton 中，当 b 是转置视图时，stride 不同。但 tl.load 的行为是一样的，只是地址计算不同。共享内存的使用不会因此改变。

所以我认为布局不影响共享内存需求，不需要为不同布局使用不同配置。

但等等，也许任务的意思是确保代码在不同布局下都能正确工作（即不会因为布局问题导致崩溃），而不仅仅是共享内存的问题。

让我检查原始代码中是否有布局相关的问题... 

在 _matmul_persistent_triton 中：
```python
K, N = b.shape
```
如果 b 是转置视图，b.shape 仍然是 (K, N)，因为 shape 不受 stride 影响。所以这应该没问题。

在 bmm_batch_invariant 中也是类似的。

所以布局不应该导致额外的问题。我只需要确保共享内存够就行。

好，现在让我考虑异常处理。即使我用了保守配置，不同 Triton 版本可能有不同的共享内存计算方式。为了 robust，我可以添加 try/except OutOfResources 作为后备。

但规矩4说"启动参数只能由显卡、精度、布局决定"。如果我用 try/except 来重试，那最终参数可能取决于运行时情况。但同一显卡上的重试路径是确定的（因为共享内存限制是固定的），所以应该是允许的。

不过为了简单起见，我先不用 try/except，只用预计算配置。如果配置足够保守，应该没问题。

让我最终确定方案并写代码。

实际上，让我再想想 overhead 的问题。从报错看：
- bf16, BM=128, BN=128, BK=64, stages=3: Required=99328
- 理论 = 3*(128*64*2 + 64*128*2) = 3*32768 = 98304
- 差 = 1024

但这只是一个数据点。overhead 可能随配置变化。

为了安全，让我用更保守的配置。特别是 fp32，因为 element_size=4 会放大共享内存使用。

**最终 64 KiB 配置：**
- bf16: BM=64, BN=128, BK=64, stages=2, warps=4
  smem = 2*(64*64*2 + 64*128*2) = 2*(8192+16384) = 2*24576 = 49152
  加 overhead ~1024 = ~50176 → 在 65536 内 ✓

- fp16: BM=64, BN=128, BK=64, stages=2, warps=4
  同上 ✓

- fp32: BM=64, BN=64, BK=32, stages=2, warps=4
  smem = 2*(64*32*4 + 32*64*4) = 2*16384 = 32768
  加 overhead ~1024 = ~33792 → 很安全 ✓

这些配置都很保守，绝对安全。

但等等，我想用更大的配置以提高性能。让我用：

- bf16: BM=128, BN=64, BK=64, stages=2, warps=4
  smem = 2*(128*64*2 + 64*64*2) = 2*(16384+8192) = 2*24576 = 49152 ✓

- fp16: BM=128, BN=64, BK=64, stages=2, warps=4
  同上 ✓

- fp32: BM=64, BN=64, BK=32, stages=2, warps=4
  smem = 32768 ✓

或者：
- bf16: BM=128, BN=128, BK=32, stages=2, warps=8
  smem = 2*(128*32*2 + 32*128*2) = 2*16384 = 32768 ✓

- fp16: BM=128, BN=128, BK=32, stages=2, warps=8
  同上 ✓

- fp32: BM=64, BN=64, BK=32, stages=2, warps=4
  smem = 32768 ✓

我选这组。让我最终确定：

64 KiB 配置：
- bf16: BM=128, BN=128, BK=32, stages=2, warps=8 → ~33 KiB
- fp16: BM=128, BN=128, BK=32, stages=2, warps=8 → ~33 KiB
- fp32: BM=64, BN=64, BK=32, stages=2, warps=4 → ~33 KiB

>=100 KiB 配置（原始）：
- bf16: BM=128, BN=128, BK=64, stages=3, warps=8 → ~99 KiB
- fp16: BM=128, BN=256, BK=64, stages=3, warps=8 → ~148 KiB
- fp32: BM=128, BN=128, BK=32, stages=3, warps=8 → ~99 KiB

但等等，fp16 原始配置需要 ~148 KiB，这在 gfx950 的 160 KiB 内。但在 64 KiB 设备上不行。

对于 gfx950（163840 = 160 KiB）：
- fp16 原始: 147456 + 1024 = 148480 → 在 163840 内 ✓

好的，这没问题。

现在让我写代码。我需要：

1. 添加 `_smem_limit()` 函数
2. 修改 `_matmul_persistent_configs()` 
3. 修改 `bmm_batch_invariant()` 中的配置

让我仔细写 SEARCH/REPLACE 块。

首先，添加 `_smem_limit` 函数。我可以在 `_matmul_persistent_configs` 之前添加。

然后修改 `_matmul_persistent_configs`。

然后修改 `bmm_batch_invariant` 中的内联配置。

让我想想怎么组织代码...

实际上，我可以把配置选择逻辑放在一个辅助函数中，这样 _matmul_persistent_configs 和 bmm_batch_invariant 都可以调用。

```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return props.shared_memory_per_block_optin


def _base_matmul_configs() -> dict:
    """Return per-dtype launch configs that fit in the device's shared memory."""
    limit = _smem_limit()
    if limit >= 99328:
        # Enough room for the original configs
        return {
            torch.bfloat16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
            torch.float16: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 256, "BLOCK_SIZE_K": 64,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
            torch.float32: {
                "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
                "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            },
        }
    # 64 KiB devices: reduce block sizes and stages
    return {
        torch.bfloat16: {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8,
        },
        torch.float16: {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 8,
        },
        torch.float32: {
            "BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32,
            "GROUP_SIZE_M": 8, "num_stages": 2, "num_warps": 4,
        },
    }
```

然后 `_matmul_persistent_configs` 变成：
```python
def _matmul_persistent_configs() -> dict:
    configs = _base_matmul_configs()
    if _is_gfx95:
        configs[torch.bfloat16] = {
            "BLOCK_SIZE_M": 128, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 8, "num_stages": 3, "num_warps": 8,
            "matrix_instr_nonkdim": 16,
        }
    return configs
```

然后 `bmm_batch_invariant` 中的内联配置替换为调用 `_base_matmul_configs()`。

但等等，bmm_batch_invariant 中有一个检查：
```python
config = configs.get(dtype)
if config is None:
    raise ValueError(...)
```

如果我用 _base_matmul_configs()，它总是返回包含三种精度的字典，所以 get 不会返回 None。但保留检查也没坏处。

现在让我写具体的 SEARCH/REPLACE 块。

第一个块：在 `_matmul_persistent_configs` 之前添加辅助函数，并修改 `_matmul_persistent_configs`。

当前文件中 `_matmul_persistent_configs` 从这行开始：
```python
def _matmul_persistent_configs() -> dict:
    configs = {
```

到：
```python
    return configs
```

我需要替换整个 `_matmul_persistent_configs` 函数，并在它之前添加新的辅助函数。

第二个块：修改 `bmm_batch_invariant` 中的内联配置。

在 bmm_batch_invariant 中，当前有：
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
```

我需要替换为：
```python
        # Use fixed kernel configuration for determinism
        configs = _base_matmul_configs()
```

好的，让我写出完整的 SEARCH/REPLACE 块。

等等，我还需要考虑一个问题：bmm_kernel_persistent 不接受 matrix_instr_nonkdim 参数。如果 _base_matmul_configs 在 gfx95 上返回的配置不包含 matrix_instr_nonkdim（因为它只在 _matmul_persistent_configs 中添加），那就没问题。

_base_matmul_configs 不包含 matrix_instr_nonkdim，所以 bmm_batch_invariant 调用它是安全的。✓

现在让我再检查一下规矩：
1. 只改了允许的顶层定义 ✓（_matmul_persistent_configs、bmm_batch_invariant，加了小函数 _smem_limit 和 _base_matmul_configs）
2. 入口参数没变 ✓
3. 没用 PyTorch 算子顶替 ✓
4. 启动参数只由显卡决定 ✓（不看 M、N、K、B）
5. 用了 torch.cuda.get_device_properties ✓

但上一轮说"不许用 getattr"、"不许用 __name__"、"不许调用 finfo"。我的代码中没有用这些。✓

让我再检查一下 _smem_limit 函数：
```python
def _smem_limit() -> int:
    props = torch.cuda.get_device_properties(0)
    if torch.version.hip is not None:
        return props.shared_memory_per_block
    return props.shared_memory_per_block_optin
```

这里用了 torch.version.hip（在原文件的 is_gfx95_supported 中已经用了）和 props 的属性。没有用 getattr、__name__、finfo。✓

但等等，在 N 卡上，如果 shared_memory_per_block_optin 不存在怎么办？规矩5说了 N 卡上有这个属性。但为了 robust... 不，规矩5是权威信息，我相信它。

好的，让我最终写代码。

实际上让我再想想。我需要确保 SEARCH 块中的文本与当前文件逐字相同。

让我仔细检查当前文件中 _matmul_persistent_configs 的内容：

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

我需要替换这个整个函数。

对于 bmm_batch_invariant 中的配置部分：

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
```

我需要替换为调用 _base_matmul_configs()。

好，让我写出最终的改动。

但还有一个问题：我需要在文件中某处添加 _smem_limit 和 _base_matmul_configs 函数。我可以把它们放在 _matmul_persistent_configs 之前。

让我把第一个 SEARCH 块设为从 `def _matmul_persistent_configs() -> dict:` 到 `    return configs`，然后 REPLACE 为新的函数（包括 _smem_limit、_base_matmul_configs 和修改后的 _matmul_persistent_configs）。

但 SEARCH 块必须逐字匹配且只出现一次。让我确保这一点。

`def _matmul_persistent_configs() -> dict:` 在文件中只出现一次。✓

好，让我写出来。

实际上，让我再考虑一下是否需要在 _matmul_persistent_triton 或 bmm_batch_invariant 中添加 try/except OutOfResources 作为后备。

考虑到不同 Triton 版本可能有不同的共享内存计算方式，我的保守配置应该足够安全。但为了额外保险，我可以添加 try/except。

但规矩4说"启动参数只能由显卡、精度、布局决定"。如果我用 try/except 来逐步减小配置，那最终参数取决于运行时。但同一显卡上的行为是确定的...

算了，我不加 try/except 了。我的配置足够保守。

让我最终确认配置的安全性：

64 KiB (65536 字节) 设备：

bf16 (elem=2): BM=128, BN=128, BK=32, stages=2
  smem = 2*(128*32*2 + 32*128*2) = 2*(8192+8192) = 2*16384 = 32768
  加 overhead 1024 = 33792 < 65536 ✓

fp16 (elem=2): BM=128, BN=128, BK=32, stages=2
  同上 = 33792 < 65536 ✓

fp32 (elem=4): BM=64, BN=64, BK=32, stages=2
  smem = 2*(64*32*4 + 32*64*4) = 2*(8192+8192) = 2*16384 = 32768
  加 overhead 1024 = 33792 < 65536 ✓

所有配置都在 65536 字节内，且有 50% 以上的余量。✓

gfx950 (163840 字节) 设备：使用原始配置。
  bf16: 99328 < 163840 ✓
  fp16: 148480 < 163840 ✓ (假设 overhead 1024)
  fp32: 99328 < 163840 ✓

gfx95 的 bf16 特殊配置：BM=128, BN=64, BK=128, stages=3
  smem = 3*(128*128*2 + 128*64*2) = 3*(32768+16384) = 3*49152 = 147456
  加 overhead 1024 = 148480 < 163840 ✓

好的，一切看起来都没问题。

等等，我需要重新计算 gfx95 bf16 特殊配置：
BM=128, BN=64, BK=128, stages=3, elem=2
smem = 3*(128*128*2 + 128*64*2) = 3*(32768 + 16384) = 3*49152 = 147456

147456 + 1024 = 148480 < 163840 ✓

好的。

现在让我写最终的代码改动。

我需要两个 SEARCH/REPLACE 块：

块1：替换 _matmul_persistent_configs 函数（并在前面添加辅助函数）
块2：替换 bmm_batch_invariant 中的内联配置

让我仔细写。