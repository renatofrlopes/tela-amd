// tela-rocm (new file): RDNA4 W4A8 GEMMs, replacing the mma.sync-shaped kernels of w4a8_gemm.cu and w4a8_swiglu.cu
// on HIP.
//
// The CUDA kernels give each of 8 warps a 64 x 64 output block: 128 fp32 accumulators per lane, held across the
// main loop (another 128 int32 WMMA accumulators and 64 half2 group sums) and the epilogue. That is more than the
// 256 VGPRs of a wave, so they spilled 1-4 KB per lane, and their low-rank (LoRA) terms ran through the shuffle
// emulation of mma.sync bf16. Here 16 waves share the same 128 x 256 tile, 32 x 64 each, and everything stays in the
// v_wmma 16 x 16 layout (lane l: column l % 16, rows 8 * (l / 16) + v):
//   - main loop: v_wmma_i32_16x16x16_iu8, K step 64, double-buffered LDS fed from registers; int4 weights are
//     unpacked to the high nibble of each byte (16 x the weight, three VALU ops per packed word), with A's bytes
//     permuted to the same K order;
//   - group rescale: acc_h += half(half(d / 64) * w_scale) * x_scale, the same half-precision ops as the CUDA loop,
//     element for element, so everything up to the low-rank terms is bit-identical to it;
//   - low-rank terms (fc1 SVD rank and any SwiGLU branches): v_wmma_f32_16x16x16_bf16 on operands read straight
//     from global memory, accumulated into the fp32 tile (fp32 sums in a different order than mma.sync);
//   - epilogues: plain/bias, gate (fmaf as norm::gate), SwiGLU, and the fused group-256 SwiGLU + int8 quantize,
//     which stages both 128-column SwiGLU halves in LDS, quantizes them with all 16 waves and takes fc2's rank-32
//     LoRA-down with bf16 WMMA.
#pragma once

#include "kernels/linear/int4_common.cuh"


namespace tela::linear::w4a8::wmma {

using namespace detail;

enum class Epi : std::uint8_t { plain, gate, swiglu, swiglu_quant };

constexpr int k_threads = 512;  // 16 waves: 4 (m) x 4 (n), 32 rows x 64 B rows each
constexpr int k_step = 64;      // K per main-loop step
constexpr int k_ld = k_step + 8;  // 72-byte LDS rows: 8-byte aligned, spread banks
constexpr int k_max_low_rank = 1 + k_max_swiglu_branches;

// smem layout: two stages of A (128 x 64) and unpacked B (256 x 64) int8, then two group-scale slots.
constexpr int k_a_bytes = kBM * k_ld, k_b_bytes = kBN * k_ld;
constexpr int k_scale_off = 2 * (k_a_bytes + k_b_bytes);
constexpr int k_main_smem = k_scale_off + 2 * (kBM + kBN) * int(sizeof(__half));
static_assert(k_main_smem <= 65536);

struct LowRank {
  const __nv_bfloat16* t;   // [M, rank]
  const __nv_bfloat16* up;  // [weight rows, rank]
  int rank;
};

struct Args {
  const std::int8_t* q_x;
  const __half* s_x;
  const std::uint8_t* q_w;
  const __half* w_scale;
  const __nv_bfloat16* bias;
  __nv_bfloat16* y;
  Gate gate;
  LowRank low_rank[k_max_low_rank];
  int low_rank_count;
  int M, N, K, s_x_stride;  // N = weight rows (2 x output columns for the SwiGLU epilogues)
  bool n_serpentine;
  // swiglu_quant only
  const __nv_bfloat16* fc2_smooth;
  const __nv_bfloat16* fc2_lora_down;
  std::int8_t* fc2_codes;
  __half* fc2_s_x;
  float* fc2_lora_t_f32;
  __nv_bfloat16* act_out;
  int fc2_s_stride;
};

using v8f = float __attribute__((ext_vector_type(8)));
using v8bf = __bf16 __attribute__((ext_vector_type(8)));
using v4u = unsigned __attribute__((ext_vector_type(4)));
using v2u = unsigned __attribute__((ext_vector_type(2)));

// B-tile layout: SwiGLU tiles hold 128 gate rows, then the 128 up rows of the same columns. A wave takes 32
// columns of each, so its n-tiles 0, 1 are gate and 2, 3 the matching up rows.
template <bool Dual>
__device__ __forceinline__ int tile_row(int wn, int ni) {
  if constexpr (Dual) return (ni < 2) ? (wn * 32 + ni * 16) : (128 + wn * 32 + (ni - 2) * 16);
  else return wn * 64 + ni * 16;
}

// Two WMMA register sums of 16 x int4 weights as half2(lo / 1024, hi / 1024), i.e. half(d / 64) of the CUDA loop:
// the fp32 quotients are exact (|lo|, |hi| < 2^24), so each rounds once to half.
__device__ __forceinline__ __half2 div1024(std::int32_t lo, std::int32_t hi) {
  return __floats2half2_rn(float(lo) * 0x1p-10f, float(hi) * 0x1p-10f);
}

// acc = 64 * sum over groups of half(half(d / 64) * w_scale) * x_scale; no fma, each product rounds to half.
// One register stage: step kt + 1 is loaded while step kt computes.
template <bool Dual, int Group>
__device__ __forceinline__ void run_mainloop(std::uint8_t* smem, const Args& a, int bm, int bn, v8f (&acc)[2][4]) {
  using tela_hip::wmma::v2i;
  using tela_hip::wmma::v8i;
  constexpr int steps_per_group = Group / k_step;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int lrow = lane & 15, lk = (lane >> 4) * 8;
  const int n_half = a.N >> 1, steps = a.K / k_step;
  std::int8_t* const as = reinterpret_cast<std::int8_t*>(smem);
  std::int8_t* const bs = as + 2 * k_a_bytes;
  __half* const sa = reinterpret_cast<__half*>(smem + k_scale_off);  // [2][kBM]
  __half* const sb = sa + 2 * kBM;                                   // [2][kBN]

  // Copy layout: thread t moves A row t / 4, chunk t % 4, and packed half t % 2 of B row t / 2. Rows past the
  // matrix edge read row 0 and are zeroed by a mask, so the loads stay unconditional.
  const int a_row = tid >> 2, a_chunk = tid & 3, b_row = tid >> 1, b_half = tid & 1;
  const unsigned a_mask = bm + a_row < a.M ? ~0u : 0u;
  const bool b_ok = valid_n_row<Dual>(bn, a.N, n_half, b_row);
  const unsigned b_mask = b_ok ? ~0u : 0u;
  const std::int8_t* a_src = a.q_x + std::size_t(a_mask ? bm + a_row : 0) * a.K + a_chunk * 16;
  const std::uint8_t* b_src =
      a.q_w + std::size_t(b_ok ? map_n_row<Dual>(bn, n_half, b_row) : 0) * (a.K >> 1) + b_half * 16;
  // smem scales: threads 0..127 copy row scales, 128..383 B-row scales; the rest reload s_x[0] and drop it.
  const bool sa_thread = tid < kBM, sb_thread = tid >= kBM && tid < kBM + kBN;
  const int s_row = sa_thread ? tid : tid - kBM;
  const bool s_ok = sa_thread ? bm + s_row < a.M : (sb_thread && valid_n_row<Dual>(bn, a.N, n_half, s_row));
  const unsigned short s_mask = s_ok ? 0xffffu : 0u;
  const unsigned short* s_src = reinterpret_cast<const unsigned short*>(
      sa_thread ? a.s_x + (s_ok ? bm + s_row : 0)
                : (sb_thread && s_ok ? a.w_scale + map_n_row<Dual>(bn, n_half, s_row) : a.s_x));
  const std::size_t s_stride = sa_thread ? std::size_t(a.s_x_stride) : (sb_thread ? std::size_t(a.N) : 0);
  __half* const s_dst = sa_thread ? sa + s_row : sb + (sb_thread ? s_row : 0);
  const int s_slot_stride = sa_thread ? kBM : kBN;

  struct Stage {
    v4u a, b;
    unsigned short s;
  } st;
  auto load = [&](int kt) {
    st.a = *reinterpret_cast<const v4u*>(a_src + std::size_t(kt) * k_step) & a_mask;
    st.b = *reinterpret_cast<const v4u*>(b_src + std::size_t(kt) * (k_step / 2)) & b_mask;
    if (kt % steps_per_group == 0) st.s = s_src[std::size_t(kt / steps_per_group) * s_stride] & s_mask;
  };
  // B's smem layout puts each int4 in the high nibble of a byte: (w << 4) & 0xf0f0f0f0 holds the even K of 8 as
  // 16 x int4, sign included, and w & 0xf0f0f0f0 the odd ones. A's 8-byte chunks get the same even/odd byte
  // permutation, so each WMMA sums the same products, 16 times larger.
  auto store = [&](int kt, int buf) {
    std::int8_t* ad = as + buf * k_a_bytes + a_row * k_ld + a_chunk * 16;
    *reinterpret_cast<v2u*>(ad) = v2u{__builtin_amdgcn_perm(st.a.y, st.a.x, 0x06040200u),
                                      __builtin_amdgcn_perm(st.a.y, st.a.x, 0x07050301u)};
    *reinterpret_cast<v2u*>(ad + 8) = v2u{__builtin_amdgcn_perm(st.a.w, st.a.z, 0x06040200u),
                                          __builtin_amdgcn_perm(st.a.w, st.a.z, 0x07050301u)};
    std::int8_t* bd = bs + buf * k_b_bytes + b_row * k_ld + b_half * 32;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      *reinterpret_cast<v2u*>(bd + 8 * i) = v2u{(st.b[i] << 4) & 0xf0f0f0f0u, st.b[i] & 0xf0f0f0f0u};
    if (kt % steps_per_group == 0 && (sa_thread || sb_thread)) {
      const int slot = (kt / steps_per_group) & 1;  // free: its last reader finished before the previous barrier
      s_dst[slot * s_slot_stride] = __ushort_as_half(st.s);
    }
  };

  __half2 acc_h[2][4][4];  // rows 8 * (lane / 16) + 2p, +1 of each 16 x 16 tile, column lane % 16
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int p = 0; p < 4; ++p) acc_h[mi][ni][p] = __floats2half2_rn(0.f, 0.f);
  v8i d[2][4];

  load(0);
  store(0, 0);
  __syncthreads();
  for (int kt = 0, buf = 0; kt < steps; ++kt, buf ^= 1) {
    const bool more = kt + 1 < steps;
    if (more) load(kt + 1);
    if (kt % steps_per_group == 0) {
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) d[mi][ni] = v8i{0, 0, 0, 0, 0, 0, 0, 0};
    }
    const std::int8_t* at = as + buf * k_a_bytes + (wm * 32 + lrow) * k_ld + lk;
    const std::int8_t* bt = bs + buf * k_b_bytes + lrow * k_ld + lk;
#pragma unroll
    for (int s = 0; s < k_step / 16; ++s) {
      v2i fa[2], fb[4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) fa[mi] = tela_hip::wmma::lds_v2i(at + mi * 16 * k_ld + s * 16);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) fb[ni] = tela_hip::wmma::lds_v2i(bt + tile_row<Dual>(wn, ni) * k_ld + s * 16);
#pragma unroll
      for (int ni = 0; ni < 4; ++ni)
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) d[mi][ni] = tela_hip::wmma::mma_s8(fa[mi], fb[ni], d[mi][ni]);
    }
    if (kt % steps_per_group == steps_per_group - 1) {
      const int slot = (kt / steps_per_group) & 1;
      __half2 sx[2][4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint4 v = *reinterpret_cast<const uint4*>(sa + slot * kBM + wm * 32 + mi * 16 + lk);
        __builtin_memcpy(&sx[mi][0], &v, sizeof v);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const __half2 sw = __half2half2(sb[slot * kBN + tile_row<Dual>(wn, ni) + lrow]);
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int p = 0; p < 4; ++p)
            acc_h[mi][ni][p] =
                __hfma2(__hmul2(div1024(d[mi][ni][2 * p], d[mi][ni][2 * p + 1]), sw), sx[mi][p], acc_h[mi][ni][p]);
      }
    }
    if (more) store(kt + 1, buf ^ 1);
    __syncthreads();
  }

#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int ni = 0; ni < 4; ++ni)
#pragma unroll
      for (int p = 0; p < 4; ++p) {
        acc[mi][ni][2 * p] = __low2float(acc_h[mi][ni][p]) * 64.f;
        acc[mi][ni][2 * p + 1] = __high2float(acc_h[mi][ni][p]) * 64.f;
      }
}

// acc[rows, B rows] += t[rows, :rank] * up[B rows, :rank]^T for each low-rank term, in k16 steps of bf16 WMMA.
// Operands come from global memory: 8 consecutive rank entries per lane, zero past the rank or the matrix edge.
template <bool Dual>
__device__ __forceinline__ void add_low_rank(const Args& a, int bm, int bn, v8f (&acc)[2][4]) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int lrow = lane & 15, lk = (lane >> 4) * 8;
  const int n_half = a.N >> 1;
  for (int t = 0; t < a.low_rank_count; ++t) {
    const LowRank lr = a.low_rank[t];
    const __nv_bfloat16* t_row[2];
    const __nv_bfloat16* u_row[4];
    bool t_ok[2], u_ok[4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
      const int r = bm + wm * 32 + mi * 16 + lrow;
      t_ok[mi] = r < a.M;
      t_row[mi] = lr.t + std::size_t(t_ok[mi] ? r : 0) * lr.rank;
    }
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const int r = tile_row<Dual>(wn, ni) + lrow;
      u_ok[ni] = valid_n_row<Dual>(bn, a.N, n_half, r);
      u_row[ni] = lr.up + std::size_t(u_ok[ni] ? map_n_row<Dual>(bn, n_half, r) : 0) * lr.rank;
    }
    for (int k0 = 0; k0 < lr.rank; k0 += 16) {
      const int k = k0 + lk;  // rank % 8 == 0: a lane's 8 entries are all in or all out
      v8bf fa[2], fb[4];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint4 v = (t_ok[mi] && k < lr.rank) ? __ldg(reinterpret_cast<const uint4*>(t_row[mi] + k)) : make_uint4(0, 0, 0, 0);
        __builtin_memcpy(&fa[mi], &v, sizeof v);
      }
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const uint4 v = (u_ok[ni] && k < lr.rank) ? __ldg(reinterpret_cast<const uint4*>(u_row[ni] + k)) : make_uint4(0, 0, 0, 0);
        __builtin_memcpy(&fb[ni], &v, sizeof v);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa[mi], fb[ni], acc[mi][ni]);
    }
  }
}

// SwiGLU of the wave's 32 rows x 32 columns: out[mi][c][v] for column tile c (0, 1), rows 8 * (lane / 16) + v.
__device__ __forceinline__ void swiglu_tile(const v8f (&acc)[2][4], __nv_bfloat16 (&out)[2][2][8]) {
#pragma unroll
  for (int mi = 0; mi < 2; ++mi)
#pragma unroll
    for (int c = 0; c < 2; ++c)
#pragma unroll
      for (int v = 0; v < 8; ++v) out[mi][c][v] = __float2bfloat16_rn(swiglu(acc[mi][c][v], acc[mi][c + 2][v]));
}

// fc2 input of one 128-row x 256-column group from the SwiGLU tiles in smem (columns 0..127 in s0, 128..255 in
// s1), with all 16 waves:
//   - each wave quantizes 8 rows to int8 exactly as quantize_and_lora_down_256 does (smooth, Hadamard, group scale);
//   - the rank-32 LoRA-down partial t[128 x 32] = X L^T is one 16 x 16 bf16 WMMA tile per wave over K = 256, X
//     from LDS and lora_down rows straight from global memory, stored into the group's fc2_lora_t_f32 slice.
template <bool EmitAct>
__device__ __forceinline__ void quantize_epilogue(std::uint8_t* smem, const Args& a, int bm, int bn_grp) {
  constexpr int k_rank = 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int lrow = lane & 15, lk = (lane >> 4) * 8;
  const int n_half = a.N >> 1;
  const auto* s0 = reinterpret_cast<const __nv_bfloat16*>(smem + kSwiGLU256StageBytes);
  const auto* s1 = reinterpret_cast<const __nv_bfloat16*>(smem);

  float inv_sm[8];
  load_inv_smooth(a.fc2_smooth, bn_grp + lane * 8, inv_sm);
  const __nv_bfloat16* sx_lane = lane < 16 ? s0 : s1;
  const int c_x = (lane & 15) << 3;
  const std::uint64_t st_pol = l2::policy<l2::Evict::first>();
#pragma unroll 1
  for (int ri = 0; ri < kBM / 16; ++ri) {
    const int lr = warp + ri * 16, g_row = bm + lr;
    const uint4 raw = *reinterpret_cast<const uint4*>(sx_lane + swz_bf16_128(lr, c_x));
    if constexpr (EmitAct) {
      if (g_row < a.M)
        l2::st16<l2::Evict::first>(a.act_out + std::size_t(g_row) * n_half + bn_grp + lane * 8, raw, st_pol);
    }
    float v[8];
    unpack_bf16(raw, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= inv_sm[j];
    walsh_hadamard_unscaled<256>(v, lane);
    __half s_h;
    const uint2 pk = quantize_group_s8_pack<256, true>(v, s_h);
    if (g_row < a.M)
      l2::st8<l2::Evict::first>(a.fc2_codes + std::size_t(g_row) * n_half + bn_grp + lane * 8, pk, st_pol);
    if (lane == 0 && g_row < a.fc2_s_stride)
      a.fc2_s_x[std::size_t(bn_grp >> 8) * a.fc2_s_stride + g_row] = g_row < a.M ? s_h : __float2half(0.f);
  }

  const int mt = warp & 7, nt = warp >> 3;
  const int x_row = mt * 16 + lrow;
  const __nv_bfloat16* l_row = a.fc2_lora_down + std::size_t(nt * 16 + lrow) * n_half + bn_grp + lk;
  v8f t = {};
#pragma unroll 4
  for (int k0 = 0; k0 < 256; k0 += 16) {
    const __nv_bfloat16* sx = k0 < 128 ? s0 : s1;
    v8bf fx, fl;
    const uint4 xv = *reinterpret_cast<const uint4*>(sx + swz_bf16_128(x_row, (k0 & 127) + lk));
    const uint4 lv = __ldg(reinterpret_cast<const uint4*>(l_row + k0));
    __builtin_memcpy(&fx, &xv, sizeof xv);
    __builtin_memcpy(&fl, &lv, sizeof lv);
    t = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fx, fl, t);
  }
  // One rows x 32 slice per column group, in the layout of epilogue_lora_down_r32: each element is written once
  // and reduce_lora_t_r32 sums the slices in a fixed order.
  float* part = a.fc2_lora_t_f32 + std::size_t(bn_grp >> 8) * std::size_t(a.M) * k_rank + nt * 16 + lrow;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    const int r = bm + mt * 16 + lk + v;
    if (r < a.M) part[std::size_t(r) * k_rank] = t[v];
  }
}

// 8 waves per SIMD (two 16-wave CTAs per WGP) caps VGPRs at 192. The swiglu_quant kernel would take 251, holding the
// first pass's SwiGLU half across the second main loop, and run one CTA per WGP; its few spills sit outside the loop.
template <Epi E, int Group, bool HasBias, bool EmitAct>
__global__ void __launch_bounds__(k_threads) __attribute__((amdgpu_waves_per_eu(8))) gemm_kernel(Args a) {
  extern __shared__ __align__(16) std::uint8_t smem[];
  constexpr bool dual = E == Epi::swiglu || E == Epi::swiglu_quant;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int wm = warp >> 2, wn = warp & 3;
  const int lrow = lane & 15, lk = (lane >> 4) * 8;
  const int n_half = a.N >> 1;
  const int m_tiles = (a.M + kBM - 1) / kBM;

  if constexpr (E == Epi::swiglu_quant) {
    // One CTA per 128 rows x 256 output columns (one int8 quantization group of fc2), in two 128-column passes.
    int tm = 0, tg = 0;
    map_cta(blockIdx.x, m_tiles, n_half / 256, a.n_serpentine, tm, tg);
    const int bm = tm * kBM, bn_grp = tg * 256;
    __nv_bfloat16 half0[2][2][8];
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
      v8f acc[2][4];
      run_mainloop<true, Group>(smem, a, bm, bn_grp + pass * 128, acc);
      add_low_rank<true>(a, bm, bn_grp + pass * 128, acc);
      if (pass == 0) {
        swiglu_tile(acc, half0);
        continue;
      }
      __nv_bfloat16 half1[2][2][8];
      swiglu_tile(acc, half1);
      // Both halves into the swizzled 128 x 128 bf16 tiles quantize_epilogue reads: columns 0..127 of the group at
      // byte 32768, 128..255 at 0. The main loop's last barrier freed the operand buffers.
      auto* s0 = reinterpret_cast<__nv_bfloat16*>(smem + kSwiGLU256StageBytes);
      auto* s1 = reinterpret_cast<__nv_bfloat16*>(smem);
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int c = 0; c < 2; ++c)
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int r = wm * 32 + mi * 16 + lk + v, col = wn * 32 + c * 16 + lrow;
            s0[swz_bf16_128(r, col) + (col & 7)] = half0[mi][c][v];
            s1[swz_bf16_128(r, col) + (col & 7)] = half1[mi][c][v];
          }
    }
    __syncthreads();
    quantize_epilogue<EmitAct>(smem, a, bm, bn_grp);
    return;
  } else {
    const int n_tiles = dual ? (n_half + 127) / 128 : (a.N + kBN - 1) / kBN;
    int tm = 0, tn = 0;
    map_cta(blockIdx.x, m_tiles, n_tiles, a.n_serpentine, tm, tn);
    const int bm = tm * kBM, bn = tn * (dual ? 128 : kBN);
    v8f acc[2][4];
    run_mainloop<dual, Group>(smem, a, bm, bn, acc);
    add_low_rank<dual>(a, bm, bn, acc);

    if constexpr (E == Epi::swiglu) {
      __nv_bfloat16 out[2][2][8];
      swiglu_tile(acc, out);
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const int col = bn + wn * 32 + c * 16 + lrow;
        if (col >= n_half) continue;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int r = bm + wm * 32 + mi * 16 + lk + v;
            if (r < a.M) a.y[std::size_t(r) * n_half + col] = out[mi][c][v];
          }
      }
    } else {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const int col = bn + tile_row<false>(wn, ni) + lrow;
        if (col >= a.N) continue;
        const float b = HasBias ? __bfloat162float(a.bias[col]) : 0.f;
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int r = bm + wm * 32 + mi * 16 + lk + v;
            if (r >= a.M) continue;
            const __nv_bfloat16 yv = __float2bfloat16_rn(acc[mi][ni][v] + b);
            if constexpr (E == Epi::plain) {
              a.y[std::size_t(r) * a.N + col] = yv;
            } else {
              const int h_row = a.gate.begin + r;
              const int mod = norm::find_mod(a.gate.ranges, a.gate.count, a.gate.row_mod, h_row);
              __nv_bfloat16* h = a.gate.h + std::size_t(h_row) * a.N + col;
              *h = __float2bfloat16_rn(
                  fmaf(__bfloat162float(yv), a.gate.table[std::size_t(mod) * a.gate.stride + col], __bfloat162float(*h)));
            }
          }
      }
    }
  }
}

template <Epi E, int Group, bool HasBias, bool EmitAct = false>
void launch(const Args& args, int grid, cudaStream_t stream) {
  constexpr int smem = E == Epi::swiglu_quant ? int(kSwiGLU256Smem) : k_main_smem;
  static_assert(smem >= k_main_smem && smem <= 65536);
  const int dev = configure_smem<gemm_kernel<E, Group, HasBias, EmitAct>>(smem);
  Args a = args;
  a.n_serpentine = use_n_serpentine_swizzle(dev);
  gemm_kernel<E, Group, HasBias, EmitAct><<<grid, k_threads, smem, stream>>>(a);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace tela::linear::w4a8::wmma
