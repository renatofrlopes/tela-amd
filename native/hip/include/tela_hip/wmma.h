#pragma once
// tela-rocm (new file): RDNA4 (gfx12, wave32) WMMA wrappers for the HIP build.
//
// v_wmma_i32_16x16x16_iu8 register layout on gfx1201, checked on an RX 9070:
//   A (16 x 16 int8, row-major): lane l holds row l%16, K bytes [8*(l/16), 8*(l/16)+8)  (2 VGPRs)
//   B (16 x 16 int8, stored N x K): lane l holds column l%16, the same K bytes          (2 VGPRs)
//   D (16 x 16 int32): lane l, element v holds row 8*(l/16)+v, column l%16             (8 VGPRs)
// Integer products and sums are exact, so any K order shared by A and B gives the same result as mma.sync.
#include "tela_hip/runtime.h"

namespace tela_hip::wmma {

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

// D += A (signed int8) x B (signed int8); the int32 accumulator wraps like mma.sync without .satfinite.
__device__ __forceinline__ v8i mma_s8(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}

// D += A (signed int8) x B (unsigned int8), e.g. V^T x P^T with softmax probabilities quantized to u8.
__device__ __forceinline__ v8i mma_s8u8(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, false, b, c, false);
}

// D += A (unsigned int8) x B (signed int8), e.g. P x V with P quantized to u8.
__device__ __forceinline__ v8i mma_u8s8(v2i a, v2i b, v8i c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(false, a, true, b, c, false);
}

__device__ __forceinline__ v2i lds_v2i(const void* p) { return *static_cast<const v2i*>(p); }
// 8-byte LDS read at a 32-bit shared-window offset (the value __cvta_generic_to_shared returns).
__device__ __forceinline__ v2i lds_v2i(std::uint32_t addr) { return *static_cast<const v2i*>(tela_hip_shared_ptr(addr)); }

}  // namespace tela_hip::wmma
