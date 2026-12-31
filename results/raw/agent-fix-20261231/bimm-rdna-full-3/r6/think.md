We need to fix gfx950 bf16 config: currently BLOCK 128x128x128, stages 3 → 202,688 bytes. Need ≤163,840.

Let's estimate shared memory: per stage, A tile 128*128*2 = 32768 bytes, B tile 128*128*2 = 32768; with stages 3 → 3*(32768+32768)=196608 plus extra... reported 202,688. So overhead ~6080.

Reduce: options. Keep bf16 gfx950 config smaller. Try BLOCK_M=128, BLOCK_N=128, BLOCK_K=64, stages=3: per stage 128*64*2=16384 (A) + 64*128*2=16384 (B) = 32768; *3 = 98304 + overhead → fine. But accuracy? K block smaller doesn't change fp32 accumulate result ordering? Actually tl.dot accumulates in fp32 accumulator; changing BLOCK_SIZE_K changes the order of summation within the dot... but it's the same accumulator sequential over k_tiles, each dot adds. For bf16 inputs with fp32 accumulator, the products are exact (bf16*bf16 exact in fp32? bf16 has 8 mantissa bits, product has 16 bits ≤ 24, exact). Addition order changes with BLOCK_K grouping — dot with K=128 vs K=64 may sum in different tree order inside the MMA. Hmm. Requirement: error vs float64 reference at most 1.2× original. Determinism bit-wise across rows is preserved either way as long as config is fixed. Changing BLOCK_K could change numerics but likely small. Safer: keep BLOCK_K=128 and reduce stages to 2: 2*(32768+32768)=131072 + overhead ≈ 137,152 ≤ 163,840. That keeps K tiling identical → same numerics as before. Good.

But also the transposed case "T" for matmul bf16 gfx950 failed; "C" bmm bf16 failed too — wait bmm:bf16:C reported same config. The failing cells are only those two; gfx950 matmul:bf16:C and bmm:bf16:T presumably passed (since b config non-transposed uses same? Actually _matmul_persistent_configs ignores b_transposed for gfx95). Both bf16 layouts use the same config, so both should fail... but only 2 problems listed. Maybe check counted per entry, one layout each? Anyway, fix by num_stages=2 for gfx950 bf16.

Check fp16 gfx950: 128x256x64 stages3: per stage A 128*64*2=16384, B 64*256*2=32768 → 49152*3=147456 +overhead ≈149,728 ✓ under limit. fp32 gfx950: 128x128x32 stages3: A 128*32*4=16384, B 32*128*4=16384 → 32768*3=98304 ok.

So minimal change: gfx950 bf16 num_stages 3 → 2. Also check "matrix_instr_nonkdim": 16 is a valid triton kernel arg? It's passed as extra kwarg to kernel... the kernel doesn't declare it. Hmm, upstream passes it? Actually Triton accepts extra meta params? The error message mentions matrix_instr_nonkdim=16 in compiled params, so it's accepted. Keep it.

But also should we make sure 64KiB cards all pass — previous rounds reported they pass except fp16? Reported gfx1151 matmul:fp32:C 40,960 fine. So only gfx950 bf16 fix needed.

Also consider margin: 137,152 vs limit 163,840 fine.

Let me write the edit.