// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// 把 vLLM 的 wvSplitK 单独编译成一个小库，不依赖 libtorch，只用于在同一张卡上比较。
// 来源：https://github.com/vllm-project/vllm，提交 57701430bf09068fec8bba117adce20082d024b3
//   内核          csrc/rocm/skinny_gemms.cuh，原文在 wvsplitk_kernels.inc；下面的 __float2s、loadnt、min__、DOT2C 取自同一个文件
//   启动逻辑      csrc/rocm/skinny_gemms_wvsplitk.cu（blob 7f79e82d2a13392f04fa310cbed9e7d06daea89e）
//   T = 6–8      PR #69879，提交 c5d8b8e8a4a3a5b05073cda4e84d490b43dae051（尚未合并）：YTILE 1、UNRL 2
// 改动：内核正文没有改。启动逻辑只保留 wave32、bf16、不带偏置的一支，去掉 PyTorch 张量接口，改为 C 接口，由 wvsplitk.py 传入指针和行跨度。
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

#if defined(__GFX11__) || defined(__GFX12__)
  #define __HIP__GFX1X__
#endif
#define LDS_SIZE 64 * 1024
#define UNREACHABLE_CODE __builtin_trap()

template <typename T>
__device__ __forceinline__ T __float2s(float v);
template <>
__device__ __forceinline__ half __float2s(float v) { return __float2half(v); }
template <>
__device__ __forceinline__ __hip_bfloat16 __float2s(float v) { return __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ T loadnt(T* addr) { return __builtin_nontemporal_load(addr); }

__device__ inline unsigned int min__(uint32_t a, uint32_t b) { return min(a, b); }

#if defined(__HIP__GFX1X__)
  #define DOT2C(V0, V2, V3)                                                \
    if constexpr (std::is_same_v<scalar_t, half>) {                        \
      asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(V0) : "v"(V2), "v"(V3));  \
    } else if constexpr (std::is_same_v<scalar_t, __hip_bfloat16>) {       \
      asm("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(V0) : "v"(V2), "v"(V3)); \
    }
#endif

#include "wvsplitk_kernels.inc"

using fptype = __hip_bfloat16;

#define WVSPLITK_CFG(_YTILE, _UNRL, _N)                                                                    \
  {                                                                                                        \
    dim3 block(32, 16);                                                                                    \
    int wv = mindiv(M, CuCount * _YTILE, 16);                                                              \
    if ((Kbp * _N <= max_lds_len) && (M % _YTILE == 0))                                                    \
      wvSplitK_hf_sml_<fptype, 32, _YTILE, 16, 8, _UNRL, _N>                                               \
          <<<grid, block, 0, stream>>>(K, Kap, Kbp, M, 1, 1, a, b, nullptr, c, wv, CuCount);               \
    else if (Kbp * _N <= max_lds_len * 1.2)                                                                \
      wvSplitK_hf_<fptype, 32, _YTILE, 16, 8, _UNRL, _N>                                                   \
          <<<grid, block, 0, stream>>>(K, Kap, Kbp, M, 1, 1, a, b, nullptr, c, wv, CuCount);               \
    else                                                                                                   \
      wvSplitK_hf_big_<fptype, 32, _YTILE, 16, 8, _UNRL, _N>                                               \
          <<<grid, block, 0, stream>>>(K, Kap, Kbp, M, 1, 1, a, b, nullptr, c, wv, CuCount);               \
  }

#define WVSPLIT_TILE(_N)                                                  \
  {                                                                       \
    bool fit_lds = (Kbp * _N <= max_lds_len);                             \
    if (sYT <= 1) WVSPLITK_CFG(1, 4, _N)                                  \
    else if ((_N == 1) || (!fit_lds) || (sYT <= 4 * 2)) WVSPLITK_CFG(2, 2, _N) \
    else if (sYT <= 4 * 3) WVSPLITK_CFG(3, 2, _N)                         \
    else if (_N == 4) WVSPLITK_CFG(4, 1, _N)                              \
    else WVSPLITK_CFG(4, 2, _N)                                           \
  }

// w 是权重 [M, K]，行跨度 Kap；x 是输入 [N, K]，行跨度 Kbp；y 是 [N, M]。返回 0 是启动成功
extern "C" int wv_splitk(const void* w, const void* x, void* y, int N, int K, int M, int Kap, int Kbp, int CuCount, void* st) {
  const fptype *a = (const fptype*)w, *b = (const fptype*)x;
  fptype* c = (fptype*)y;
  hipStream_t stream = (hipStream_t)st;
  dim3 grid(CuCount);
  const int max_lds_len = 64 * 1024 / 2;
  const int sYT = (M + CuCount * 4 - 1) / (CuCount * 4);
  if (K % 8 != 0) return 1;
  switch (N) {
    case 1: WVSPLIT_TILE(1) break;
    case 2: WVSPLIT_TILE(2) break;
    case 3: WVSPLIT_TILE(3) break;
    case 4: WVSPLIT_TILE(4) break;
    case 5: WVSPLIT_TILE(5) break;
    case 6: WVSPLITK_CFG(1, 2, 6) break;
    case 7: WVSPLITK_CFG(1, 2, 7) break;
    case 8: WVSPLITK_CFG(1, 2, 8) break;
    default: return 2;
  }
  return (int)hipGetLastError();
}
