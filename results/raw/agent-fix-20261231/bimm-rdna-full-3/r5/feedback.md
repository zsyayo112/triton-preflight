体检没过。54 格里有 2 处问题：
- gfx950（Triton 3.9.0）matmul:bf16:T：要 202,688 字节共享内存，上限 163,840，超 38,848。matmul_kernel_persistent：num_stages=3 num_warps=8 matrix_instr_nonkdim=16 BLOCK_SIZE_M=128 BLOCK_SIZE_N=128 BLOCK_SIZE_K=128
- gfx950（Triton 3.9.0）bmm:bf16:C：要 199,648 字节共享内存，上限 163,840，超 35,808。bmm_kernel_persistent：num_stages=3 num_warps=8 matrix_instr_nonkdim=16 BLOCK_SIZE_M=128 BLOCK_SIZE_N=128 BLOCK_SIZE_K=128
起得来的格子里，离上限最近的：gfx950 matmul:fp16:T 要 149,728 字节，还剩 14,112；gfx950 bmm:fp16:C 要 148,208 字节，还剩 15,632；gfx1151 matmul:fp32:C 要 40,960 字节，还剩 24,576