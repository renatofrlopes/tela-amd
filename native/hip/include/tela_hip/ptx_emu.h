#pragma once
// tela-rocm (new file): portable emulation of the NVIDIA warp-level PTX that tela's kernels use, for the HIP
// build on RDNA (wave32).
//
// Every function reproduces the exact register-fragment semantics of the PTX instruction it replaces, so the
// kernels compile and produce the same results unchanged. Data movement between lanes is done with wave32
// shuffles; arithmetic is scalar. This is the correctness baseline (slow): hot kernels get native RDNA WMMA
// rewrites later, validated against this path and the existing parity tests.
//
// Fragment layout reference (PTX ISA, mma.m16n8k*): lane = 4*g + t (g = groupID 0..7, t = 0..3).
//   A (16 x K, row-major), each 32-bit register packs one "chunk" of K-consecutive elements
//   (2 x b16, 4 x b8 or 8 x b4; chunk = 4 bytes):
//     a0 = A[g][chunk t]   a1 = A[g+8][chunk t]   a2 = A[g][chunk t+4]   a3 = A[g+8][chunk t+4]
//   B (K x 8, col-major): b0 = B[chunk t][n=g]   b1 = B[chunk t+4][n=g]
//   C/D (16 x 8): d0,d1 = D[g][2t, 2t+1]   d2,d3 = D[g+8][2t, 2t+1]
#include "tela_hip/fp8.h"
#include "tela_hip/runtime.h"

#include <cstdint>

namespace tela_hip::emu {

__device__ __forceinline__ int lane() { return static_cast<int>(__lane_id()); }

__device__ __forceinline__ std::uint32_t shfl(std::uint32_t v, int src) {
  return static_cast<std::uint32_t>(__shfl(static_cast<int>(v), src));
}

// ---- per-chunk dot products ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_lo(std::uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(std::uint32_t v) { return __uint_as_float(v & 0xFFFF0000u); }

struct DotBf16 {
  __device__ float operator()(std::uint32_t a, std::uint32_t b) const {
    return bf16_lo(a) * bf16_lo(b) + bf16_hi(a) * bf16_hi(b);
  }
};

struct DotF16 {
  __device__ float operator()(std::uint32_t a, std::uint32_t b) const {
    const __half2 ha = *reinterpret_cast<const __half2*>(&a);
    const __half2 hb = *reinterpret_cast<const __half2*>(&b);
    const float2 fa = __half22float2(ha), fb = __half22float2(hb);
    return fa.x * fb.x + fa.y * fb.y;
  }
};

template <bool ASigned>
struct DotI8 {
  __device__ long long operator()(std::uint32_t a, std::uint32_t b) const {
    long long s = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int av = ASigned ? int(std::int8_t(a >> (8 * i))) : int(std::uint8_t(a >> (8 * i)));
      const int bv = int(std::int8_t(b >> (8 * i)));
      s += av * bv;
    }
    return s;
  }
};

struct DotI4 {
  __device__ long long operator()(std::uint32_t a, std::uint32_t b) const {
    long long s = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int av = int(std::int32_t(a << (28 - 4 * i)) >> 28);
      const int bv = int(std::int32_t(b << (28 - 4 * i)) >> 28);
      s += av * bv;
    }
    return s;
  }
};

struct DotE4m3 {
  __device__ float operator()(std::uint32_t a, std::uint32_t b) const {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) s += tela_e4m3_to_f32(std::uint8_t(a >> (8 * i))) * tela_e4m3_to_f32(std::uint8_t(b >> (8 * i)));
    return s;
  }
};

// ---- generic m16n8 MMA: acc[i] += sum over all 8 K-chunks ---------------------------------------------
template <class Acc, class Dot>
__device__ __forceinline__ void mma_m16n8(Acc (&acc)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                          std::uint32_t b1, Dot dot) {
  const int l = lane(), g = l >> 2, t = l & 3;
#pragma unroll
  for (int tp = 0; tp < 4; ++tp) {
    const int sa = 4 * g + tp;  // lane holding row g / g+8, chunks tp and tp+4
    const std::uint32_t ag_lo = shfl(a[0], sa), ag8_lo = shfl(a[1], sa);
    const std::uint32_t ag_hi = shfl(a[2], sa), ag8_hi = shfl(a[3], sa);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int sb = 4 * (2 * t + j) + tp;  // lane holding column n = 2t+j, chunks tp and tp+4
      const std::uint32_t bl = shfl(b0, sb), bh = shfl(b1, sb);
      acc[j] += dot(ag_lo, bl) + dot(ag_hi, bh);
      acc[2 + j] += dot(ag8_lo, bl) + dot(ag8_hi, bh);
    }
  }
}

__device__ __forceinline__ void mma_f32(float (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1,
                                        bool bf16) {
  if (bf16) mma_m16n8(d, a, b0, b1, DotBf16{});
  else mma_m16n8(d, a, b0, b1, DotF16{});
}

template <class Dot>
__device__ __forceinline__ void mma_s32(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t b0,
                                        std::uint32_t b1, bool satfinite, Dot dot) {
  long long acc[4] = {0, 0, 0, 0};
  mma_m16n8(acc, a, b0, b1, dot);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    long long v = static_cast<long long>(d[i]) + acc[i];
    if (satfinite) v = v > 2147483647ll ? 2147483647ll : (v < -2147483648ll ? -2147483648ll : v);
    d[i] = static_cast<std::int32_t>(static_cast<std::uint32_t>(v));  // non-sat: two's-complement wrap
  }
}

// e4m3 x e4m3 -> f16 accumulate; d[0] = half2 D[g][2t..], d[1] = half2 D[g+8][2t..].
__device__ __forceinline__ void mma_e4m3_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                             std::uint32_t b1) {
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  mma_m16n8(acc, a, b0, b1, DotE4m3{});
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&d[r]));
    const __half2 out = __floats2half2_rn(c.x + acc[2 * r], c.y + acc[2 * r + 1]);
    d[r] = *reinterpret_cast<const std::uint32_t*>(&out);
  }
}

// f16 x f16 -> f16 accumulate (m16n8k16): fp32 sums, one round to f16 per output, as mma_e4m3_f16.
__device__ __forceinline__ void mma_f16_f16(std::uint32_t (&d)[2], const std::uint32_t (&a)[4], std::uint32_t b0,
                                            std::uint32_t b1) {
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  mma_m16n8(acc, a, b0, b1, DotF16{});
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&d[r]));
    const __half2 out = __floats2half2_rn(c.x + acc[2 * r], c.y + acc[2 * r + 1]);
    d[r] = *reinterpret_cast<const std::uint32_t*>(&out);
  }
}

// ---- ldmatrix ------------------------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t lds_u32(std::uint32_t addr) {
  return *static_cast<const std::uint32_t*>(tela_hip_shared_ptr(addr));
}
__device__ __forceinline__ std::uint32_t lds_u16(std::uint32_t addr) {
  return *static_cast<const std::uint16_t*>(tela_hip_shared_ptr(addr));
}

// ldmatrix.m8n8.xN.b16: lanes 8i..8i+7 give the 8 row addresses of matrix i; lane L receives
// row L/4, columns 2(L%4), 2(L%4)+1 of each matrix.
template <int N>
__device__ __forceinline__ void ldsm(std::uint32_t (&r)[N], std::uint32_t addr) {
  const int l = lane();
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const std::uint32_t row = shfl(addr, 8 * i + (l >> 2));
    r[i] = lds_u32(row + 4u * std::uint32_t(l & 3));
  }
}

// .trans: lane L receives column L/4, rows 2(L%4) and 2(L%4)+1 of each matrix.
template <int N>
__device__ __forceinline__ void ldsm_t(std::uint32_t (&r)[N], std::uint32_t addr) {
  const int l = lane();
  const std::uint32_t col = 2u * std::uint32_t(l >> 2);
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const std::uint32_t r0 = shfl(addr, 8 * i + 2 * (l & 3));
    const std::uint32_t r1 = shfl(addr, 8 * i + 2 * (l & 3) + 1);
    r[i] = lds_u16(r0 + col) | (lds_u16(r1 + col) << 16);
  }
}

// ---- cp.async (made synchronous; commit/wait become no-ops) --------------------------------------------
__device__ __forceinline__ void cp16(std::uint32_t dst, const void* src, int src_bytes = 16) {
  auto* d = static_cast<uint4*>(tela_hip_shared_ptr(dst));
  if (src_bytes >= 16) {
    *d = *static_cast<const uint4*>(src);
  } else if (src_bytes <= 0) {
    *d = make_uint4(0u, 0u, 0u, 0u);
  } else {
    alignas(16) unsigned char tmp[16] = {};
    for (int i = 0; i < src_bytes; ++i) tmp[i] = static_cast<const unsigned char*>(src)[i];
    *d = *reinterpret_cast<const uint4*>(tmp);
  }
}

// ---- scalar helpers ------------------------------------------------------------------------------------
__device__ __forceinline__ std::uint32_t sat_u8(float x) {
  const int q = __float2int_rn(x);
  return std::uint32_t(q < 0 ? 0 : (q > 255 ? 255 : q));
}

// cvt.rni + cvt.pack.sat.u8: bytes [a, b, c, d] from low to high.
__device__ __forceinline__ std::uint32_t pack_u8(float a, float b, float c, float d) {
  return sat_u8(a) | (sat_u8(b) << 8) | (sat_u8(c) << 16) | (sat_u8(d) << 24);
}

// cvt.rn.satfinite.e4m3x2.f32 with operands (hi=b, lo=a).
__device__ __forceinline__ std::uint16_t pack_e4m3x2(float a, float b) {
  return std::uint16_t(tela_f32_to_e4m3(a)) | std::uint16_t(std::uint16_t(tela_f32_to_e4m3(b)) << 8);
}

}  // namespace tela_hip::emu
