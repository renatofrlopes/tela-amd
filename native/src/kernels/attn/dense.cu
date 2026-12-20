#include "kernels/attn/common/ptx.cuh"
#include "kernels/attn/dense_fp8.cuh"
#include "kernels/attn/phases.h"
#include "kernels/attn/rows.cuh"
#include "kernels/common/pdl.cuh"

#include "core/check.h"
#include "core/math.h"

#include <cuda_fp16.h>

#include <cmath>
#include <stdexcept>
#include <type_traits>

#if defined(TELA_HIP)
#include "tela_hip/wmma.h"
#endif

namespace tela::attn {

#if !defined(TELA_HAVE_SM120_ARCH)
namespace detail {
bool try_launch_dense_fp8_tma_120a(DenseParams, cudaStream_t) { return false; }
}  // namespace detail
#endif

namespace {

using detail::apply_max_rescale;
using detail::k_bytes;
using detail::load_q_stage;
using detail::min_ctas;
using detail::PvFp8;
using detail::reduce_top;
using detail::scale_log2;
using detail::Smem;
using detail::stage_queries;  // tela-rocm: the HIP WMMA kernel stages queries the same way
using Params = detail::DenseParams;

using namespace tela::attn::ptx;

struct PvF16 {
  static constexpr float pv_tau = -11.0f, limit = 32768.f;
  static constexpr int v_bytes = tile * head_dim * 2;
  static constexpr bool has_tile_v = false, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return swizzle_xor8(tid >> 4, tid & 15, 256); }

  __device__ static void accumulate_packed(const uint32_t (&a)[4][4], uint32_t v, int lane, float (&o)[16][4]) {
    const int key = ((lane >> 3) & 1) * 8 + (lane & 7), half = lane >> 4;
    uint32_t b[2][4];
    ldsm4_t(b[0], v + swizzle_xor8(key, half, 256));
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 8; ++dp) {
        const int cur = dp & 1, nxt = cur ^ 1;
        if (dp + 1 < 8)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * kk + key, 2 * (dp + 1) + half, 256));
        else if (kk + 1 < 4)
          ldsm4_t(b[nxt], v + swizzle_xor8(16 * (kk + 1) + key, half, 256));
        mma_f16(o[2 * dp], a[kk], b[cur][0], b[cur][1]);
        mma_f16(o[2 * dp + 1], a[kk], b[cur][2], b[cur][3]);
      }
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f, 1.f); }
};

struct PvInt8 {
  static constexpr int v_bytes = tile * head_dim;
  static constexpr float shift = 7.99435344f, pv_tau = -12.5f;
  static constexpr bool has_tile_v = true, has_f16_buf = false;

  __device__ static uint32_t v_dst(int tid) { return PvFp8::v_dst(tid); }

  __device__ static void pack_softmax(const float (&t)[8][4], const float (&qs)[2], const float (&ref)[2],
                                      uint32_t (&pa)[2][4], unsigned (&sum)[2]) {
    const float r0 = shift - ref[0], r1 = shift - ref[1];
    sum[0] = sum[1] = 0u;
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int n = 4 * kk;
      pa[kk][0] = pack_u8(ex2(fmaf(t[n][0], qs[0], r0)), ex2(fmaf(t[n][1], qs[0], r0)),
                          ex2(fmaf(t[n + 1][0], qs[0], r0)), ex2(fmaf(t[n + 1][1], qs[0], r0)));
      pa[kk][1] = pack_u8(ex2(fmaf(t[n][2], qs[1], r1)), ex2(fmaf(t[n][3], qs[1], r1)),
                          ex2(fmaf(t[n + 1][2], qs[1], r1)), ex2(fmaf(t[n + 1][3], qs[1], r1)));
      pa[kk][2] = pack_u8(ex2(fmaf(t[n + 2][0], qs[0], r0)), ex2(fmaf(t[n + 2][1], qs[0], r0)),
                          ex2(fmaf(t[n + 3][0], qs[0], r0)), ex2(fmaf(t[n + 3][1], qs[0], r0)));
      pa[kk][3] = pack_u8(ex2(fmaf(t[n + 2][2], qs[1], r1)), ex2(fmaf(t[n + 2][3], qs[1], r1)),
                          ex2(fmaf(t[n + 3][2], qs[1], r1)), ex2(fmaf(t[n + 3][3], qs[1], r1)));
      sum[0] = __dp4a(pa[kk][0], 0x01010101u, __dp4a(pa[kk][2], 0x01010101u, sum[0]));
      sum[1] = __dp4a(pa[kk][1], 0x01010101u, __dp4a(pa[kk][3], 0x01010101u, sum[1]));
    }
  }

  __device__ static void pv_accum(const uint32_t (&pa)[2][4], uint32_t v, const float* vpeak, int lane,
                                  const float (&alpha)[2], float (&o)[16][4]) {
    const uint32_t v0 = v + swizzle64(lane & 7, lane >> 3);
    const int vp_off = 2 * (lane & 3);
    uint32_t b0[4], b1[4];
    ldsm4(b0, v0);
#pragma unroll
    for (int np = 0; np < 8; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      ldsm4(b1, v0 + uint32_t(nt1 * 8 * tile));
      int d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
      mma_u8s8(d0, pa[0], b0[0], b0[1]);
      mma_u8s8(d1, pa[0], b1[0], b1[1]);
      mma_u8s8(d0, pa[1], b0[2], b0[3]);
      if (np + 1 < 8) ldsm4(b0, v0 + uint32_t((nt0 + 2) * 8 * tile));
      mma_u8s8(d1, pa[1], b1[2], b1[3]);
      const float2 u0 = *reinterpret_cast<const float2*>(vpeak + nt0 * 8 + vp_off);
      const float2 u1 = *reinterpret_cast<const float2*>(vpeak + nt1 * 8 + vp_off);
      const float bx0 = -k_i2f_bias * u0.x, by0 = -k_i2f_bias * u0.y;
      const float bx1 = -k_i2f_bias * u1.x, by1 = -k_i2f_bias * u1.y;
      o[nt0][0] = fmaf(o[nt0][0], alpha[0], fmaf(s32_to_f32_biased(d0[0]), u0.x, bx0));
      o[nt0][1] = fmaf(o[nt0][1], alpha[0], fmaf(s32_to_f32_biased(d0[1]), u0.y, by0));
      o[nt0][2] = fmaf(o[nt0][2], alpha[1], fmaf(s32_to_f32_biased(d0[2]), u0.x, bx0));
      o[nt0][3] = fmaf(o[nt0][3], alpha[1], fmaf(s32_to_f32_biased(d0[3]), u0.y, by0));
      o[nt1][0] = fmaf(o[nt1][0], alpha[0], fmaf(s32_to_f32_biased(d1[0]), u1.x, bx1));
      o[nt1][1] = fmaf(o[nt1][1], alpha[0], fmaf(s32_to_f32_biased(d1[1]), u1.y, by1));
      o[nt1][2] = fmaf(o[nt1][2], alpha[1], fmaf(s32_to_f32_biased(d1[2]), u1.x, bx1));
      o[nt1][3] = fmaf(o[nt1][3], alpha[1], fmaf(s32_to_f32_biased(d1[3]), u1.y, by1));
    }
  }

  __device__ static void pv_accum_lean(const float (&t)[8][4], const float (&qs)[2], const float (&ref)[2], uint32_t v,
                                       const float* vpeak, int lane, const float (&alpha)[2], float (&l)[2],
                                       float (&o)[16][4]) {
    const float r0 = shift - ref[0], r1 = shift - ref[1];
    uint32_t pa0[4], pa1[4];
    pa0[0] = pack_u8(ex2(fmaf(t[0][0], qs[0], r0)), ex2(fmaf(t[0][1], qs[0], r0)),
                     ex2(fmaf(t[1][0], qs[0], r0)), ex2(fmaf(t[1][1], qs[0], r0)));
    pa0[1] = pack_u8(ex2(fmaf(t[0][2], qs[1], r1)), ex2(fmaf(t[0][3], qs[1], r1)),
                     ex2(fmaf(t[1][2], qs[1], r1)), ex2(fmaf(t[1][3], qs[1], r1)));
    pa0[2] = pack_u8(ex2(fmaf(t[2][0], qs[0], r0)), ex2(fmaf(t[2][1], qs[0], r0)),
                     ex2(fmaf(t[3][0], qs[0], r0)), ex2(fmaf(t[3][1], qs[0], r0)));
    pa0[3] = pack_u8(ex2(fmaf(t[2][2], qs[1], r1)), ex2(fmaf(t[2][3], qs[1], r1)),
                     ex2(fmaf(t[3][2], qs[1], r1)), ex2(fmaf(t[3][3], qs[1], r1)));
    pa1[0] = pack_u8(ex2(fmaf(t[4][0], qs[0], r0)), ex2(fmaf(t[4][1], qs[0], r0)),
                     ex2(fmaf(t[5][0], qs[0], r0)), ex2(fmaf(t[5][1], qs[0], r0)));
    pa1[1] = pack_u8(ex2(fmaf(t[4][2], qs[1], r1)), ex2(fmaf(t[4][3], qs[1], r1)),
                     ex2(fmaf(t[5][2], qs[1], r1)), ex2(fmaf(t[5][3], qs[1], r1)));
    pa1[2] = pack_u8(ex2(fmaf(t[6][0], qs[0], r0)), ex2(fmaf(t[6][1], qs[0], r0)),
                     ex2(fmaf(t[7][0], qs[0], r0)), ex2(fmaf(t[7][1], qs[0], r0)));
    pa1[3] = pack_u8(ex2(fmaf(t[6][2], qs[1], r1)), ex2(fmaf(t[6][3], qs[1], r1)),
                     ex2(fmaf(t[7][2], qs[1], r1)), ex2(fmaf(t[7][3], qs[1], r1)));
    unsigned s0 = __dp4a(pa0[0], 0x01010101u, __dp4a(pa0[2], 0x01010101u, 0u));
    unsigned s1 = __dp4a(pa0[1], 0x01010101u, __dp4a(pa0[3], 0x01010101u, 0u));
    s0 = __dp4a(pa1[0], 0x01010101u, __dp4a(pa1[2], 0x01010101u, s0));
    s1 = __dp4a(pa1[1], 0x01010101u, __dp4a(pa1[3], 0x01010101u, s1));
    l[0] = fmaf(l[0], alpha[0], float(s0));
    l[1] = fmaf(l[1], alpha[1], float(s1));
    const uint32_t v_lo = v + swizzle64(lane & 7, (lane >> 3) & 1);
    const uint32_t v_hi = v_lo ^ 32u;
    const int vp_off = 2 * (lane & 3);
    uint32_t b0[2], b1[2];
    ldsm2(b0, v_lo);
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
      int d[4] = {0, 0, 0, 0};
      ldsm2(b1, v_hi + uint32_t(nt * 8 * tile));
      mma_u8s8(d, pa0, b0[0], b0[1]);
      if (nt + 1 < 16) ldsm2(b0, v_lo + uint32_t((nt + 1) * 8 * tile));
      mma_u8s8(d, pa1, b1[0], b1[1]);
      const float2 u = *reinterpret_cast<const float2*>(vpeak + nt * 8 + vp_off);
      o[nt][0] = fmaf(o[nt][0], alpha[0], (s32_to_f32_biased(d[0]) - k_i2f_bias) * u.x);
      o[nt][1] = fmaf(o[nt][1], alpha[0], (s32_to_f32_biased(d[1]) - k_i2f_bias) * u.y);
      o[nt][2] = fmaf(o[nt][2], alpha[1], (s32_to_f32_biased(d[2]) - k_i2f_bias) * u.x);
      o[nt][3] = fmaf(o[nt][3], alpha[1], (s32_to_f32_biased(d[3]) - k_i2f_bias) * u.y);
    }
  }

  __device__ static float2 v_scale2(const DenseOperands&, int, int) { return make_float2(1.f / 127.f, 1.f / 127.f); }
};

template <bool PairQk>
__device__ __forceinline__ void scores_and_scale(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4], int lane,
                                                 float (&t)[8][4], float (&top)[2]) {
  const int c = 2 * (lane & 3), r = lane & 7, col = lane >> 3;
  top[0] = top[1] = -3e38f;
  if constexpr (PairQk) {
    uint32_t b0[4], b1[4];
    ldsm4(b0, kt + swizzle_xor8(r, col, head_dim));
#pragma unroll
    for (int np = 0; np < 4; ++np) {
      const int nt0 = 2 * np, nt1 = nt0 + 1;
      int s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
      ldsm4(b1, kt + swizzle_xor8(nt1 * 8 + r, col, head_dim));
      mma_s8(s0, qa[0], b0[0], b0[1]);
      mma_s8(s1, qa[0], b1[0], b1[1]);
      mma_s8(s0, qa[1], b0[2], b0[3]);
      ldsm4(b0, kt + swizzle_xor8(nt0 * 8 + r, 4 + col, head_dim));
      mma_s8(s1, qa[1], b1[2], b1[3]);
      ldsm4(b1, kt + swizzle_xor8(nt1 * 8 + r, 4 + col, head_dim));
      mma_s8(s0, qa[2], b0[0], b0[1]);
      mma_s8(s1, qa[2], b1[0], b1[1]);
      mma_s8(s0, qa[3], b0[2], b0[3]);
      if (np + 1 < 4) ldsm4(b0, kt + swizzle_xor8((nt0 + 2) * 8 + r, col, head_dim));
      mma_s8(s1, qa[3], b1[2], b1[3]);
      const float4 kq0 = *reinterpret_cast<const float4*>(ks + nt0 * 8 + c);
      const float4 kq1 = *reinterpret_cast<const float4*>(ks + nt1 * 8 + c);
      t[nt0][0] = fmaf(s32_to_f32_biased(s0[0]), kq0.x, kq0.y);
      t[nt0][1] = fmaf(s32_to_f32_biased(s0[1]), kq0.z, kq0.w);
      t[nt0][2] = fmaf(s32_to_f32_biased(s0[2]), kq0.x, kq0.y);
      t[nt0][3] = fmaf(s32_to_f32_biased(s0[3]), kq0.z, kq0.w);
      t[nt1][0] = fmaf(s32_to_f32_biased(s1[0]), kq1.x, kq1.y);
      t[nt1][1] = fmaf(s32_to_f32_biased(s1[1]), kq1.z, kq1.w);
      t[nt1][2] = fmaf(s32_to_f32_biased(s1[2]), kq1.x, kq1.y);
      t[nt1][3] = fmaf(s32_to_f32_biased(s1[3]), kq1.z, kq1.w);
      top[0] = fmaxf(top[0], fmaxf(fmaxf(t[nt0][0], t[nt0][1]), fmaxf(t[nt1][0], t[nt1][1])));
      top[1] = fmaxf(top[1], fmaxf(fmaxf(t[nt0][2], t[nt0][3]), fmaxf(t[nt1][2], t[nt1][3])));
    }
  } else {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      int s[4] = {0, 0, 0, 0};
#pragma unroll
      for (int kp = 0; kp < 2; ++kp) {
        uint32_t b[4];
        ldsm4(b, kt + swizzle_xor8(nt * 8 + r, 4 * kp + col, head_dim));
        mma_s8(s, qa[2 * kp], b[0], b[1]);
        mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
      }
      const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
      t[nt][0] = fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y);
      t[nt][1] = fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w);
      t[nt][2] = fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y);
      t[nt][3] = fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w);
      top[0] = fmaxf(top[0], fmaxf(t[nt][0], t[nt][1]));
      top[1] = fmaxf(top[1], fmaxf(t[nt][2], t[nt][3]));
    }
  }
}

__device__ __forceinline__ void scores_ex2_pack_f16(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                    const float (&qs)[2], const float (&m)[2], int lane,
                                                    uint32_t (&a)[4][4], float (&sum)[2]) {
  const int c = 2 * (lane & 3);
  const float ref0 = -m[0], ref1 = -m[1];
  sum[0] = sum[1] = 0.f;
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    const float v0 = ex2(fmaf(fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y), qs[0], ref0));
    const float v1 = ex2(fmaf(fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w), qs[0], ref0));
    const float v2 = ex2(fmaf(fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y), qs[1], ref1));
    const float v3 = ex2(fmaf(fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w), qs[1], ref1));
    sum[0] += v0 + v1;
    sum[1] += v2 + v3;
    const int kk = nt >> 1, off = (nt & 1) << 1;
    a[kk][off] = pack_f16(v0, v1);
    a[kk][off + 1] = pack_f16(v2, v3);
  }
}

__device__ __forceinline__ void scores_track_max(uint32_t kt, const float2* ks, const uint32_t (&qa)[4][4],
                                                 const float (&qs)[2], float (&m)[2], float (&l)[2], float (&o)[16][4],
                                                 int lane) {
  const int c = 2 * (lane & 3);
  float top[2] = {-3e38f, -3e38f};
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    int s[4] = {0, 0, 0, 0};
#pragma unroll
    for (int kp = 0; kp < 2; ++kp) {
      uint32_t b[4];
      ldsm4(b, kt + swizzle_xor8(nt * 8 + (lane & 7), 4 * kp + (lane >> 3), head_dim));
      mma_s8(s, qa[2 * kp], b[0], b[1]);
      mma_s8(s, qa[2 * kp + 1], b[2], b[3]);
    }
    const float4 kq = *reinterpret_cast<const float4*>(ks + nt * 8 + c);
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[0]), kq.x, kq.y));
    top[0] = fmaxf(top[0], fmaf(s32_to_f32_biased(s[1]), kq.z, kq.w));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[2]), kq.x, kq.y));
    top[1] = fmaxf(top[1], fmaf(s32_to_f32_biased(s[3]), kq.z, kq.w));
  }
  bool up[2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 1));
    top[r] = fmaxf(top[r], __shfl_xor_sync(0xffffffffu, top[r], 2)) * qs[r];
    up[r] = top[r] > m[r];
  }
  if (__any_sync(0xffffffffu, up[0] || up[1])) apply_max_rescale(top, up, m, l, o);
}

template <class Pv, int warps, int stages>
__global__ void __launch_bounds__(warps * 32, (min_ctas<Pv, warps, stages>)) attend_dense(const Params p) {
  using S = Smem<Pv, stages>;
  constexpr int threads = warps * 32, block_rows = warps * 16;
  constexpr bool k_fp8 = std::is_same_v<Pv, PvFp8>;
  constexpr bool k_pair = (warps <= 8);
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, lane = tid & 31;
  const uint32_t base = to_smem(smem);

  static_assert(threads % 128 == 0, "the copy offsets assume a multiple of 128 threads");

  tela::kernels::pdl_wait();

  if constexpr (!k_fp8) {
    const int warp = tid >> 5, gid = lane >> 2, t4 = lane & 3;
    const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, false>(p, smem, h, row0, warp, lane, gid, qa, qs)) return;
    const unsigned live_q = (qs[0] >= 0.f ? 1u : 0u) | (qs[1] >= 0.f ? 2u : 0u);
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    const char* kg = reinterpret_cast<const char*>(p.ops.k) + std::size_t(h) * p.tiles * k_bytes;
    const char* vg = static_cast<const char*>(p.ops.v) + std::size_t(h) * p.tiles * Pv::v_bytes;
    const float2* ksg = p.ops.k_scale + std::size_t(h) * p.tiles * tile;
    const float* vpg = Pv::has_tile_v ? p.ops.v_peak + std::size_t(h) * p.tiles * head_dim : nullptr;
    const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim), vdst = k_bytes + Pv::v_dst(tid);
    const std::ptrdiff_t start_tile = p.reverse_kv ? (p.tiles - 1) : 0;
    const std::ptrdiff_t step_dir = p.reverse_kv ? -1 : 1;
    const char* ksrc = kg + start_tile * k_bytes + 16 * tid;
    const char* vsrc = vg + start_tile * Pv::v_bytes + 16 * tid;
    ksg += start_tile * tile;
    if constexpr (Pv::has_tile_v) vpg += start_tile * head_dim;
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const uint32_t st = base + slot * S::stage;
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          cp_async16(st + kdst + 16 * threads * n, ksrc + 16 * threads * n);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          cp_async16(st + vdst + 16 * threads * n, vsrc + 16 * threads * n);
      if (tid < tile * 8 / 16) cp_async16(base + S::scales + slot * S::per_stage + 16 * tid, ksg + 2 * tid);
      if constexpr (Pv::has_tile_v)
        if (tid >= 32 && tid < 64)
          cp_async16(base + S::scales + slot * S::per_stage + tile * 8 + 16 * (tid - 32), vpg + 4 * (tid - 32));
      ksrc += step_dir * k_bytes, vsrc += step_dir * Pv::v_bytes, ksg += step_dir * tile;
      if constexpr (Pv::has_tile_v) vpg += step_dir * head_dim;
    };
#pragma unroll
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;
    float c[2] = {-INFINITY, -INFINITY};
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(next);
      cp_commit();
      next = next + 1 == stages ? 0 : next + 1;
      const uint32_t kt = base + slot * S::stage;
      const unsigned char* scales = smem + S::scales + slot * S::per_stage;
      slot = slot + 1 == stages ? 0 : slot + 1;
      const float2* ks = reinterpret_cast<const float2*>(scales);
      const float* vp = reinterpret_cast<const float*>(scales + tile * 8);
      if constexpr (std::is_same_v<Pv, PvF16>) {
        uint32_t a[4][4];
        float sum[2];
        scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
        if (__any_sync(0xffffffffu, !(sum[0] <= Pv::limit && sum[1] <= Pv::limit))) {
          scores_track_max(kt, ks, qa, qs, m, l, o, lane);
          scores_ex2_pack_f16(kt, ks, qa, qs, m, lane, a, sum);
        }
        if (__any_sync(0xffffffffu, ((live_q & 1u) && sum[0] > p.pv_eps) || ((live_q & 2u) && sum[1] > p.pv_eps))) {
          l[0] += sum[0];
          l[1] += sum[1];
          Pv::accumulate_packed(a, kt + k_bytes, lane, o);
        }
      } else {
        float t[8][4], top[2];
        scores_and_scale<k_pair>(kt, ks, qa, lane, t, top);
        reduce_top(top, qs);
        if (!__any_sync(0xffffffffu, ((live_q & 1u) && top[0] > m[0] + p.pv_tau) ||
                                         ((live_q & 2u) && top[1] > m[1] + p.pv_tau)))
          continue;
        float ref[2], alpha[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          ref[r] = fmaxf(m[r] - 20.f, top[r]);
          alpha[r] = ex2(c[r] - ref[r]);
          c[r] = ref[r];
          m[r] = fmaxf(m[r], ref[r]);
        }
        if constexpr (k_pair) {
          uint32_t pa[2][4];
          unsigned sum[2];
          PvInt8::pack_softmax(t, qs, ref, pa, sum);
          l[0] = fmaf(l[0], alpha[0], float(sum[0]));
          l[1] = fmaf(l[1], alpha[1], float(sum[1]));
          PvInt8::pv_accum(pa, kt + k_bytes, vp, lane, alpha, o);
        } else {
          PvInt8::pv_accum_lean(t, qs, ref, kt + k_bytes, vp, lane, alpha, l, o);
        }
      }
    }
    cp_wait<0>();
    tela::kernels::pdl_launch_dependents();
    store_dense_output<false, false>(o, l, row0, gid, t4, h, p.rows, p.src.queries, p.out_heads, p.order, p.out,
                                     [&](int d) { return Pv::v_scale2(p.ops, h, d); });
    return;
  }

  int* meta = reinterpret_cast<int*>(smem + S::bytes);
  if (tid == 0) meta[0] = int(blockIdx.x);
  __syncthreads();
  const std::uint64_t pol_kv = tela::l2::policy<tela::l2::Evict::last>();

  while (meta[0] < p.total_tiles) {
    if (tid == 0) {
      std::uint32_t h_u = 0u, qb_u = 0u;
      p.q_blocks_div.divmod(std::uint32_t(meta[0]), h_u, qb_u);
      meta[1] = int(h_u);
      meta[2] = int(qb_u) * block_rows;
    }
    __syncthreads();
    const int h_init = meta[1], warp_init = tid >> 5, row0_init = meta[2] + warp_init * 16;

    uint32_t qa[4][4];
    float qs[2];
    if (!load_q_stage<warps, true>(p, smem, h_init, row0_init, warp_init, lane, lane >> 2, qa, qs)) {
      const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
      if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
      continue;
    }
    float m[2] = {qs[0] >= 0.f ? -INFINITY : 1e30f, qs[1] >= 0.f ? -INFINITY : 1e30f};
    qs[0] = fmaxf(qs[0], 0.f);
    qs[1] = fmaxf(qs[1], 0.f);

    int tile_off = h_init * p.tiles + (p.reverse_kv ? (p.tiles - 1) : 0);
    auto issue = [&](int slot) {
      constexpr int kc = k_bytes / 16, vc = Pv::v_bytes / 16;
      const std::size_t toff = std::size_t(tile_off);
      const char* ksrc = reinterpret_cast<const char*>(p.ops.k) + toff * k_bytes + 16 * tid;
      const char* vsrc = static_cast<const char*>(p.ops.v) + toff * Pv::v_bytes + 16 * tid;
      const float2* ksg = p.ops.k_scale + toff * tile;
      const uint32_t st = base + slot * S::stage;
      const uint32_t kdst = swizzle_xor8(tid >> 3, tid & 7, head_dim);
      const uint32_t vdst = k_bytes + Pv::v_dst(tid);
#pragma unroll
      for (int n = 0; n < (kc + threads - 1) / threads; ++n)
        if (kc % threads == 0 || tid + n * threads < kc)
          tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(st + kdst + 16 * threads * n,
                                                                ksrc + 16 * threads * n, pol_kv);
#pragma unroll
      for (int n = 0; n < (vc + threads - 1) / threads; ++n)
        if (vc % threads == 0 || tid + n * threads < vc)
          tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(st + vdst + 16 * threads * n,
                                                                vsrc + 16 * threads * n, pol_kv);
      if (tid < tile * 8 / 16)
        tela::l2::cp_async16_hint<tela::l2::Evict::last, 128>(base + S::scales + slot * S::per_stage + 16 * tid,
                                                              ksg + 2 * tid, pol_kv);
      tile_off += p.reverse_kv ? -1 : 1;
    };

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
    for (int j = 0; j < stages - 1; ++j) {
      if (j < p.tiles) issue(j);
      cp_commit();
    }

    float l[2] = {0.f, 0.f};
    float o[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o[nt][0] = o[nt][1] = o[nt][2] = o[nt][3] = 0.f;

    uint32_t o16[16][2];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) o16[nt][0] = o16[nt][1] = 0u;
    int acc_n = 0;
    int slot = 0, next = stages - 1;
    for (int j = 0; j < p.tiles; ++j) {
      const int cur_slot = (stages == 2) ? (j & 1) : slot;
      const int nxt_slot = (stages == 2) ? (cur_slot ^ 1) : next;
      cp_wait<stages - 2>();
      __syncthreads();
      if (j + stages - 1 < p.tiles) issue(nxt_slot);
      cp_commit();
      if constexpr (stages != 2) {
        slot = slot + 1 == stages ? 0 : slot + 1;
        next = next + 1 == stages ? 0 : next + 1;
      }
      const uint32_t kt = base + cur_slot * S::stage;
      const uint32_t ks_s = base + S::scales + cur_slot * S::per_stage;
      detail::process_fp8_tile(kt, ks_s, qa, qs, p.pv_tau, lane, m, l, o, o16, acc_n);
    }
    if (acc_n > 0) flush_f16(o16, o);
    cp_wait<0>();
    const int h_ep = meta[1], row0_ep = meta[2] + (tid >> 5) * 16;
    const int next_tile = tela::kernels::fetch_next_tile(p.tile_counter, p.total_tiles, &meta[0], tid);
    if (next_tile >= p.total_tiles) tela::kernels::pdl_launch_dependents();
    store_dense_output<false, false, true>(o, l, row0_ep, lane >> 2, lane & 3, h_ep, p.rows, p.src.queries, p.out_heads,
                                           p.order, p.out, [&](int d) { return Pv::v_scale2(p.ops, h_ep, d); });
    if (next_tile < p.total_tiles) __syncthreads();
  }
}

#if defined(TELA_HIP)
// tela-rocm: RDNA4 WMMA form of attend_dense<PvInt8>. Each wave computes S^T = K Q^T, so a lane owns query lane%16 and
// the u8 P bytes it quantizes are already the A operand of O = P V. Integer sums are exact and every float op matches
// PvInt8 element for element (l is kept as the four per-quad partials store_dense_output adds); like ex2.approx.ftz,
// exponentials flush denormal results. PvInt8's P fragment puts byte 4 t4 + j of each 16-key V chunk at
// key 8 (j / 2) + 2 t4 + j % 2, and V is stored in that order, so wave row r of the score tile is key chunk_key(r).
namespace wm = tela_hip::wmma;

__device__ __forceinline__ float biased(int s) { return __int_as_float(int(unsigned(s) + 0x4B400000u)); }
__device__ __forceinline__ int chunk_key(int r) { return 8 * ((r >> 1) & 1) + 2 * (r >> 2) + (r & 1); }

struct WaveInt8 {
  wm::v2i q[head_dim / 16];  // B fragments of this wave's queries, one per 16-byte d step
  float qs, m = -INFINITY, c = -INFINITY;
  float l[4] = {0.f, 0.f, 0.f, 0.f};  // per (key % 8) / 2 class, as the mma.sync quad lanes hold it
  float o[head_dim / 16][8] = {};     // O: query 8 (lane / 16) + v, d = 16 dt + lane % 16
  bool live;
};

// v_exp_f32 flushes subnormal results like ex2.approx.ftz; exp2f adds a subnormal fix-up per call.
__device__ __forceinline__ float ex2_ftz(float x) { return __builtin_amdgcn_exp2f(x); }
// v_cvt_pk_u8_f32 rounds to nearest even and saturates to [0, 255], as cvt.rni + cvt.pack.sat.u8 do.
__device__ __forceinline__ int pack_u8x4(float a, float b, float c, float d) {
  unsigned r = __builtin_amdgcn_cvt_pk_u8_f32(a, 0, 0u);
  r = __builtin_amdgcn_cvt_pk_u8_f32(b, 1, r);
  r = __builtin_amdgcn_cvt_pk_u8_f32(c, 2, r);
  return int(__builtin_amdgcn_cvt_pk_u8_f32(d, 3, r));
}

// o = fma(o, alpha, x) in o's own register. As v_fmac the compiler writes x's register and then copies all 64
// accumulators back at the end of every tile.
__device__ __forceinline__ void rescale_add(float& o, float alpha, float x) { asm("v_fma_f32 %0, %0, %1, %2" : "+v"(o) : "v"(alpha), "v"(x)); }

// v_sad_u8(x, 0) = byte sum
__device__ __forceinline__ unsigned byte_sum(unsigned x, unsigned acc) { return __builtin_amdgcn_sad_u8(x, 0u, acc); }

// DPP and permlane16 controls. row_share:n broadcasts lane n of each 16-lane row; row_xmask:8 swaps a row's halves.
constexpr int dpp_row_share = 0x150, dpp_row_xmask = 0x160;

template <int N>
__device__ __forceinline__ float row_lane(float x) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), dpp_row_share + N, 0xf, 0xf, true));
}

// Scores of key block Kb: S^T rows 16 Kb + chunk_key(r), scaled by the pairs of row lane 4 Kb + v / 2.
template <int Kb>
__device__ __forceinline__ void score_block(uint32_t k_lane, const wm::v2i (&q)[head_dim / 16], float4 kp, float (&t)[8]) {
  wm::v8i s = {};
#pragma unroll
  for (int ds = 0; ds < head_dim / 16; ++ds) s = wm::mma_s8(wm::lds_v2i((k_lane ^ uint32_t(ds << 4)) + Kb * 16 * head_dim), q[ds], s);
  t[0] = fmaf(biased(s[0]), row_lane<4 * Kb>(kp.x), row_lane<4 * Kb>(kp.y));
  t[1] = fmaf(biased(s[1]), row_lane<4 * Kb>(kp.z), row_lane<4 * Kb>(kp.w));
  t[2] = fmaf(biased(s[2]), row_lane<4 * Kb + 1>(kp.x), row_lane<4 * Kb + 1>(kp.y));
  t[3] = fmaf(biased(s[3]), row_lane<4 * Kb + 1>(kp.z), row_lane<4 * Kb + 1>(kp.w));
  t[4] = fmaf(biased(s[4]), row_lane<4 * Kb + 2>(kp.x), row_lane<4 * Kb + 2>(kp.y));
  t[5] = fmaf(biased(s[5]), row_lane<4 * Kb + 2>(kp.z), row_lane<4 * Kb + 2>(kp.w));
  t[6] = fmaf(biased(s[6]), row_lane<4 * Kb + 3>(kp.x), row_lane<4 * Kb + 3>(kp.y));
  t[7] = fmaf(biased(s[7]), row_lane<4 * Kb + 3>(kp.z), row_lane<4 * Kb + 3>(kp.w));
}

// x is held per query (lane % 16); y[v] is x of query 8 (lane / 16) + v, the query of D element v in this lane.
__device__ __forceinline__ void per_element(float x, float (&y)[8]) {
  const int z = __builtin_amdgcn_update_dpp(__float_as_int(x), __float_as_int(x), dpp_row_xmask + 8, 0x2, 0xf, false);
#pragma unroll
  for (int v = 0; v < 8; ++v) y[v] = __int_as_float(__builtin_amdgcn_permlane16(z, z, 0x11111111u * v, 0x11111111u * v, false, false));
}

// Scores are S^T = K Q^T, so this lane holds query lane % 16 against keys 16 kb + chunk_key(8 (lane / 16) + v), and its u8
// P bytes are the A operand of O = P V; lane % 16 is then the d column, so a lane needs one V unit per dt. The 32 key
// scale pairs a half-wave uses are spread one float4 per lane and broadcast with row_share. Both swizzles XOR a row's
// low bits into its chunk index, so each LDS address is a lane base XOR a chunk constant plus an immediate offset.
__device__ __forceinline__ void softmax_pv_wmma(uint32_t kt, const float2* ks, const float* vpeak, float pv_tau, int lane,
                                                WaveInt8& w) {
  const int half = 8 * (lane >> 4), row = lane & 15, ck = chunk_key(row);
  const uint32_t k_lane = (kt + ck * head_dim + half) ^ uint32_t((ck & 7) << 4);
  const uint32_t v_lane = (kt + k_bytes + row * 64 + half) ^ uint32_t(((row >> 1) & 3) << 4);
  // Lane n of a row holds the pairs of keys 16 (n / 4) + chunk_key(half + 2 (n % 4)) and the one after it.
  const float4 kp = *reinterpret_cast<const float4*>(ks + 16 * (row >> 2) + chunk_key(half + 2 * (row & 3)));
  float t[tile / 16][8];
  score_block<0>(k_lane, w.q, kp, t[0]);
  score_block<1>(k_lane, w.q, kp, t[1]);
  score_block<2>(k_lane, w.q, kp, t[2]);
  score_block<3>(k_lane, w.q, kp, t[3]);
  static_assert(tile / 16 == 4, "one score_block per 16 keys");
  float top = -3e38f;
#pragma unroll
  for (int kb = 0; kb < tile / 16; ++kb)
#pragma unroll
    for (int v = 0; v < 8; ++v) top = fmaxf(top, t[kb][v]);
  top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 16)) * w.qs;
  if (!__any_sync(0xffffffffu, w.live && top > w.m + pv_tau)) return;

  const float ref = fmaxf(w.m - 20.f, top), alpha = ex2_ftz(w.c - ref), bias = PvInt8::shift - ref;
  w.c = ref;
  w.m = fmaxf(w.m, ref);
  wm::v2i p[tile / 16];
  unsigned own[2] = {0u, 0u};  // key classes half / 4 and half / 4 + 1
#pragma unroll
  for (int kb = 0; kb < tile / 16; ++kb) {
    float e[8];
#pragma unroll
    for (int v = 0; v < 8; ++v) e[v] = ex2_ftz(fmaf(t[kb][v], w.qs, bias));
    p[kb][0] = pack_u8x4(e[0], e[1], e[2], e[3]);
    p[kb][1] = pack_u8x4(e[4], e[5], e[6], e[7]);
    own[0] = byte_sum(unsigned(p[kb][0]), own[0]);
    own[1] = byte_sum(unsigned(p[kb][1]), own[1]);
  }
  const unsigned other[2] = {unsigned(__shfl_xor_sync(0xffffffffu, int(own[0]), 16)),
                             unsigned(__shfl_xor_sync(0xffffffffu, int(own[1]), 16))};
  const unsigned sum[4] = {half ? other[0] : own[0], half ? other[1] : own[1], half ? own[0] : other[0], half ? own[1] : other[1]};
#pragma unroll
  for (int j = 0; j < 4; ++j) w.l[j] = fmaf(w.l[j], alpha, float(sum[j]));

  float alpha_e[8];
  per_element(alpha, alpha_e);
#pragma unroll
  for (int dt = 0; dt < head_dim / 16; ++dt) {
    wm::v8i acc = {};
#pragma unroll
    for (int kb = 0; kb < tile / 16; ++kb) acc = wm::mma_u8s8(p[kb], wm::lds_v2i((v_lane ^ uint32_t(kb << 4)) + dt * 16 * 64), acc);
    const float u = vpeak[16 * dt + row];
#pragma unroll
    for (int v = 0; v < 8; ++v) rescale_add(w.o[dt][v], alpha_e[v], float(acc[v]) * u);  // |acc| < 2^22: exact
  }
}

// Copies one tile (K, V, key scales, V units: 1088 16-byte chunks) into smem through a register ring, so a tile's global
// loads are in flight while the tile before it is computed. Chunk ranges are multiples of 32, so every branch below is
// wave-uniform.
template <int threads>
struct Ring {
  using S = Smem<PvInt8, 2>;
  static constexpr int k_chunks = k_bytes / 16, v_chunks = PvInt8::v_bytes / 16, s_chunks = tile * 8 / 16;
  static constexpr int chunks = k_chunks + v_chunks + 2 * s_chunks, per_thread = (chunks + threads - 1) / threads;
  typedef int v4i __attribute__((ext_vector_type(4)));  // HIP's uint4 struct ends up in scratch here
  v4i reg[per_thread];

  // Selects, not branches: a register loaded inside a branch is waited for at the branch's end.
  __device__ void load(const Params& p, int h, int t, int tid) {
    const std::size_t at = std::size_t(h) * p.tiles + t;
    const char* k = reinterpret_cast<const char*>(p.ops.k) + at * k_bytes;
    const char* v = static_cast<const char*>(p.ops.v) + at * PvInt8::v_bytes - 16 * k_chunks;
    const char* ks = reinterpret_cast<const char*>(p.ops.k_scale + at * tile) - 16 * (k_chunks + v_chunks);
    const char* vp = reinterpret_cast<const char*>(p.ops.v_peak + at * head_dim) - 16 * (k_chunks + v_chunks + s_chunks);
#pragma unroll
    for (int n = 0; n < per_thread; ++n) {
      const int i = min(tid + n * threads, chunks - 1);
      const char* src = i < k_chunks ? k : i < k_chunks + v_chunks ? v : i < k_chunks + v_chunks + s_chunks ? ks : vp;
      reg[n] = *reinterpret_cast<const v4i*>(src + 16 * i);
    }
  }

  __device__ void store(unsigned char* smem, int slot, int tid) const {
#pragma unroll
    for (int n = 0; n < per_thread; ++n) {
      const int i = tid + n * threads;
      uint32_t dst;
      if (i < k_chunks) dst = slot * S::stage + swizzle_xor8(i >> 3, i & 7, head_dim);
      else if (i < k_chunks + v_chunks) dst = slot * S::stage + k_bytes + PvInt8::v_dst(i - k_chunks);
      else if (i < k_chunks + v_chunks + s_chunks) dst = S::scales + slot * S::per_stage + 16 * (i - k_chunks - v_chunks);
      else if (i < chunks) dst = S::scales + slot * S::per_stage + tile * 8 + 16 * (i - k_chunks - v_chunks - s_chunks);
      else continue;
      *reinterpret_cast<v4i*>(smem + dst) = reg[n];
    }
  }
};

// Two LDS slots whatever `stages` is: tile j + 1 is stored after the barrier that ends tile j - 1 and tile j + 2 is
// loaded into registers, so one barrier per tile orders both slots.
template <int warps, int stages>
__global__ void __launch_bounds__(warps * 32) attend_dense_wmma(const Params p) {
  using S = Smem<PvInt8, 2>;
  static_assert(Smem<PvInt8, stages>::bytes >= S::bytes, "the launch reserves at least two slots");
  constexpr int threads = warps * 32, block_rows = warps * 16;
  extern __shared__ __align__(128) unsigned char smem[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, half = 8 * (lane >> 4), row = lane & 15;
  const int h = blockIdx.y, row0 = blockIdx.x * block_rows + warp * 16;
  const uint32_t base = to_smem(smem);

  tela::kernels::pdl_wait();

  WaveInt8 w;
  bool any_query;
  {
    unsigned char* q8 = smem + warp * 16 * head_dim;
    float* qscale = reinterpret_cast<float*>(smem + block_rows * head_dim) + warp * 16;
    any_query = stage_queries(p, h, row0, lane, q8, qscale);
#pragma unroll
    for (int ds = 0; ds < head_dim / 16; ++ds) w.q[ds] = wm::lds_v2i(to_smem(q8) + swizzle_xor8(row, ds, head_dim) + half);
    w.live = qscale[row] >= 0.f;
    w.qs = fmaxf(qscale[row], 0.f);
  }
  if (!__syncthreads_or(any_query) || p.tiles == 0) return;

  const int first = p.reverse_kv ? p.tiles - 1 : 0, dir = p.reverse_kv ? -1 : 1;
  Ring<threads> ring;
  ring.load(p, h, first, tid);
  ring.store(smem, 0, tid);
  if (p.tiles > 1) ring.load(p, h, first + dir, tid);
  for (int j = 0; j < p.tiles; ++j) {
    __syncthreads();
    if (j + 1 < p.tiles) ring.store(smem, (j + 1) & 1, tid);
    if (j + 2 < p.tiles) ring.load(p, h, first + dir * (j + 2), tid);
    const unsigned char* scales = smem + S::scales + (j & 1) * S::per_stage;
    softmax_pv_wmma(base + (j & 1) * S::stage, reinterpret_cast<const float2*>(scales),
                    reinterpret_cast<const float*>(scales + tile * 8), p.pv_tau, lane, w);
  }

  tela::kernels::pdl_launch_dependents();
  // Lane % 16 owns d = 16 dt + lane % 16 for queries 8 (lane / 16) + v.
  float inv_e[8];
  per_element(1.f / ((w.l[0] + w.l[1]) + (w.l[2] + w.l[3])), inv_e);
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const int r = row0 + half + v;
    const int e = r < p.rows ? (p.order ? p.order[std::size_t(h) * p.rows + r] : r) : -1;  // as store_dense_output
    if (e < 0 || e >= p.src.queries) continue;
    __nv_bfloat16* dst = p.out + std::size_t(e) * (p.out_heads * head_dim) + h * head_dim + row;
#pragma unroll
    for (int dt = 0; dt < head_dim / 16; ++dt) dst[16 * dt] = __float2bfloat16_rn(w.o[dt][v] * inv_e[v] * (1.f / 127.f));
  }
}
#endif  // TELA_HIP

template <class Pv, int warps, int stages>
void launch(Params p, cudaStream_t stream) {
  if constexpr (std::is_same_v<Pv, PvFp8> && warps == 4 && stages == 2) {
    if (tela::kernels::device_has_fp4() && detail::try_launch_dense_fp8_tma_120a(p, stream)) return;
  }
  constexpr int bytes = Smem<Pv, stages>::total_bytes;
#if defined(TELA_HIP)
  if constexpr (std::is_same_v<Pv, PvInt8>) {  // tela-rocm
    const dim3 grid((p.rows + warps * 16 - 1) / (warps * 16), p.heads);
    configure_smem<attend_dense_wmma<warps, stages>>(Smem<Pv, stages>::bytes);
    attend_dense_wmma<warps, stages><<<grid, warps * 32, Smem<Pv, stages>::bytes, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
    return;
  }
#endif
  configure_smem<attend_dense<Pv, warps, stages>>(bytes);
  p.q_blocks = div_up(p.rows, warps * 16);
  p.total_tiles = p.q_blocks * p.heads;
  p.q_blocks_div = tela::kernels::FastDiv::make(std::uint32_t(p.q_blocks));
  if (p.total_tiles <= 0) return;
  if constexpr (!std::is_same_v<Pv, PvFp8>) {
    const dim3 grid(std::uint32_t(p.q_blocks), std::uint32_t(p.heads));
    CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                         tela::kernels::device_supports_pdl(), p));
    return;
  }
  const int max_ctas = tela::kernels::device_sm_count() * min_ctas<Pv, warps, stages>;
  dim3 grid(std::uint32_t(p.total_tiles));
  if (p.ops.k_sum != nullptr && p.total_tiles > max_ctas) {
    p.tile_counter = reinterpret_cast<std::uint32_t*>(p.ops.k_sum);
    CUDA_CHECK(cudaMemsetAsync(p.tile_counter, 0, sizeof(std::uint32_t), stream));
    grid = dim3(std::uint32_t(max_ctas));
  } else {
    p.tile_counter = nullptr;
  }
  CUDA_CHECK(tela::kernels::pdl_launch(attend_dense<Pv, warps, stages>, grid, dim3(warps * 32), bytes, stream,
                                       tela::kernels::device_supports_pdl(), p));
}

}

#if !defined(TELA_HAVE_SM120_ARCH)
Shape pick_fp4_shape_120a(const Device&, Fp4PvMode) { return Shape{8, 3}; }
void prepare_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Fp4PvMode, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void run_dense_fp4_120a(const Source&, const std::int32_t*, int, int, const DenseOperands&, Shape, Fp4PvMode,
                        __nv_bfloat16*, cudaStream_t, int, int) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
void repack_dense_int8_to_fp4_120a(const DenseOperands&, int, int, cudaStream_t) {
  throw std::runtime_error("mma_fp4 requires a build with Blackwell sm_120/sm_121 support");
}
#endif

Shape pick_shape(Path path, const Device& device) {
  switch (path) {
    case Path::mma_int8_f16:
      return device.smem_per_sm >= Smem<PvF16, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp8:
      if (device.smem_per_sm >= 2 * (Smem<PvFp8, 2>::total_bytes + 1024)) return Shape{4, 2};
      return device.smem_per_sm >= Smem<PvFp8, 3>::total_bytes + 1024 ? Shape{8, 3} : Shape{4, 2};
    case Path::mma_int8:
      return device.smem_per_sm >= Smem<PvInt8, 3>::total_bytes + 1024 ? Shape{12, 3} : Shape{12, 2};
    case Path::mma_fp4:
      return pick_fp4_shape_120a(device, k_default_fp4_pv_mode);
  }
  return Shape{8, 3};
}

template <class Pv>
void dispatch(const Params& p, Shape shape, cudaStream_t stream) {
  switch (shape.warps * 10 + shape.stages) {
    case 42:
      if constexpr (!std::is_same_v<Pv, PvF16>) return launch<Pv, 4, 2>(p, stream);
      break;
    case 43: return launch<Pv, 4, 3>(p, stream);
    case 82: return launch<Pv, 8, 2>(p, stream);
    case 83: return launch<Pv, 8, 3>(p, stream);
    case 122:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 2>(p, stream);
      return launch<Pv, 4, 2>(p, stream);
    case 123:
      if constexpr (!Pv::has_f16_buf) return launch<Pv, 12, 3>(p, stream);
      return launch<Pv, 4, 2>(p, stream);
  }
  throw std::runtime_error("dense attention: no kernel for " + std::to_string(shape.warps) + " warps x " +
                           std::to_string(shape.stages) + " stages");
}

void run_dense(Path path, const Source& src, const std::int32_t* order, int rows, int heads, const DenseOperands& ops,
               Shape shape, __nv_bfloat16* out, cudaStream_t stream, int out_heads, int kv_rows) {
  const int eff_out_heads = out_heads > 0 ? out_heads : heads;
  const int eff_kv = kv_rows > 0 ? kv_rows : rows;
  auto make_params = [&](float pv_tau) {
    const float pv_eps = pv_tau > -120.f ? std::exp2(pv_tau) : 0.f;
    return Params{src, order, ops, rows, div_up(eff_kv, tile), heads, eff_out_heads, out, pv_tau, pv_eps, true,
                  nullptr, 0, 0, {}};
  };
  switch (path) {
    case Path::mma_int8_f16: return dispatch<PvF16>(make_params(PvF16::pv_tau), shape, stream);
    case Path::mma_fp8: return dispatch<PvFp8>(make_params(PvFp8::pv_tau), shape, stream);
    case Path::mma_int8: return dispatch<PvInt8>(make_params(PvInt8::pv_tau), shape, stream);
    case Path::mma_fp4:
      return run_dense_fp4_120a(src, order, rows, heads, ops, shape, k_default_fp4_pv_mode, out, stream, eff_out_heads,
                                eff_kv);
  }
}

}
