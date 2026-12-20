#pragma once
// tela-rocm (new file): software OCP E4M3 ("e4m3fn", identical to NVIDIA __NV_E4M3) conversions for the HIP
// build. Bit-exact with cvt.rn.satfinite.e4m3x2.f32 (round-to-nearest-even, saturate to +-448, NaN kept).
#include "tela_hip/runtime.h"

#include <cmath>
#include <cstdint>

using __nv_fp8_storage_t = unsigned char;
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };

__host__ __device__ inline std::uint8_t tela_f32_to_e4m3(float x) {
  const std::uint8_t sign = std::signbit(x) ? 0x80u : 0x00u;
  if (x != x) return sign | 0x7Fu;
  const float a = std::fabs(x);
  if (a >= 448.f) return sign | 0x7Eu;
  if (a < 0.015625f) return sign | static_cast<std::uint8_t>(rintf(a * 512.f));  // subnormal; 8 == min normal
  int e = 0;
  const float f = frexpf(a, &e);  // a = f * 2^e, f in [0.5, 1)
  int m = static_cast<int>(rintf((f * 2.f - 1.f) * 8.f));
  int biased = e - 1 + 7;
  if (m == 8) m = 0, ++biased;
  if (biased > 15 || (biased == 15 && m == 7)) return sign | 0x7Eu;
  return sign | static_cast<std::uint8_t>((biased << 3) | m);
}

__host__ __device__ inline float tela_e4m3_to_f32(std::uint8_t b) {
  const int biased = (b >> 3) & 0xF, m = b & 7;
  float v;
  if (biased == 0) v = m * 0.001953125f;  // 2^-9
  else if (biased == 15 && m == 7) v = NAN;
  else v = ldexpf(1.f + m * 0.125f, biased - 7);
  return (b & 0x80u) ? -v : v;
}

__host__ __device__ inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t, __nv_fp8_interpretation_t) {
  return tela_f32_to_e4m3(x);
}

__host__ __device__ inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t b, __nv_fp8_interpretation_t) {
  const __half h = __float2half(tela_e4m3_to_f32(b));
  return static_cast<__half_raw>(h);
}
