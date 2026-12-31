体检没过。54 格里有 2 处问题：
- gfx950 matmul:bf16:T：这张卡修之前就好用，不许变，你把它改了：num_stages 从 3 变成 2、BLOCK_SIZE_N 从 64 变成 128
- gfx950 bmm:bf16:C：这张卡修之前就好用，不许变，你把它改了：num_stages 从 3 变成 2、BLOCK_SIZE_K 从 64 变成 128
起得来的格子里，离上限最近的：gfx950 matmul:fp16:T 要 149,728 字节，还剩 14,112；gfx950 bmm:fp16:C 要 148,208 字节，还剩 15,632；gfx1151 matmul:fp32:C 要 40,960 字节，还剩 24,576