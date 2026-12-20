#include "kernels/conv/conv3d_bf16.h"

#include "core/cast.cuh"
#include "core/check.h"
#include "core/math.h"
#include "kernels/common/convert.cuh"
#include "kernels/common/launch.cuh"
#include "kernels/common/mma.cuh"

#include <algorithm>
#include <cstdint>
#if defined(TELA_HIP)  // tela-rocm: std::conditional_t for the WMMA kernel's load chunks
#include <type_traits>
#endif

namespace tela::conv {
namespace {

constexpr int k_patch_channels = 12;
constexpr int k_im2col_threads = 256;

using kernels::is_aligned16;
using kernels::is_aligned8;

template <int BK>
__device__ __forceinline__ int smem_off(int row, int chunk) {
  if constexpr (BK == 32) return row * 32 + ((chunk ^ ((row >> 1) & 3)) << 3);
  else return row * 24 + (chunk << 3);
}

struct ConvKIter {
  int dt = 0;
  int kh = 0;
  int kw = 0;
  int c0 = 0;
  std::size_t w_off = 0;

  template <int BK, bool CIn12>
  __device__ __forceinline__ void advance(int c_in, std::size_t dt_stride) {
    if constexpr (CIn12) {
      if (++kw == 3) {
        kw = 0;
        if (++kh == 3) {
          kh = 0;
          ++dt;
          w_off = std::size_t(dt) * dt_stride;
          return;
        }
      }
      w_off += std::size_t(c_in);
    } else {
      c0 += BK;
      w_off += BK;
      if (c0 == c_in) {
        c0 = 0;
        if (++kw == 3) {
          kw = 0;
          if (++kh == 3) {
            kh = 0;
            ++dt;
            w_off = std::size_t(dt) * dt_stride;
          }
        }
      }
    }
  }
};

// Per-frame CTA tiling keeps frame pointers uniform and pins temporal input frames in L2.
template <int BM, int BN, int BK, int WarpsM, int WarpsN, int Stages, int MinBlocks, bool NearUp2x, bool CIn12 = false>
__global__ void __launch_bounds__(WarpsM* WarpsN * 32, MinBlocks)
    implicit_gemm_kernel(Conv3dParams p, int hw_out, int grid_hw, int grid_n, std::size_t in_frame,
                         std::size_t dt_stride, bool aligned_out16, int eff_pad_t, int eff_frames_in) {
  constexpr int k_warps = WarpsM * WarpsN;
  constexpr int k_threads = k_warps * 32;
  constexpr int k_wm = BM / WarpsM;
  constexpr int k_wn = BN / WarpsN;
  constexpr int k_mt = k_wm / 16;
  constexpr int k_nt = k_wn / 8;
  constexpr int k_chunks = CIn12 ? (BK / 4) : (BK / 8);
  constexpr int k_smem_stride = (BK == 32) ? 32 : 24;
  constexpr int k_stage_a = BM * k_smem_stride;
  constexpr int k_stage_b = BN * k_smem_stride;
  constexpr int k_stage_elems = k_stage_a + k_stage_b;
  constexpr int k_load_a = (BM * k_chunks) / k_threads;
  constexpr int k_load_b = (BN * k_chunks + k_threads - 1) / k_threads;
  constexpr int k_row_step = k_threads / k_chunks;
  constexpr int k_epi_stride = k_wn + 4;
  constexpr int k_vecs_per_row = k_wn / 8;

  static_assert((BM * k_chunks) % k_threads == 0);
  static_assert(Stages >= 3);
  static_assert(Stages * k_stage_elems * int(sizeof(__nv_bfloat16)) >=
                k_warps * 16 * k_epi_stride * int(sizeof(float)));

  extern __shared__ __align__(128) __nv_bfloat16 smem[];

  const int grid_m = grid_hw * p.frames;
  const int linear = int(blockIdx.x);
  constexpr int k_group_m = 8;
  const int blocks_per_group = k_group_m * grid_n;
  const int group_id = linear / blocks_per_group;
  const int first_m = group_id * k_group_m;
  const int rem = linear - group_id * blocks_per_group;
  const int cur_gm = min(k_group_m, grid_m - first_m);
  const int tile_m = first_m + (rem % cur_gm);
  const int tile_n = rem / cur_gm;

  const int tile_hw = tile_m / p.frames;
  const int to = tile_m - tile_hw * p.frames;
  const int hw0 = tile_hw * BM;
  const int n0 = tile_n * BN;
  const int tid = int(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int warp_m = warp / WarpsN;
  const int warp_n = warp - warp_m * WarpsN;
  const int warp_m0 = warp_m * k_wm;
  const int warp_n0 = warp_n * k_wn;

  const int chk = tid & (k_chunks - 1);
  const int row0 = tid / k_chunks;
  const int c_sub = CIn12 ? (chk * 4) : (chk * 8);

  int a_bh[k_load_a];
  int a_bw[k_load_a];
  std::uint32_t a_soff[k_load_a];
#pragma unroll
  for (int i = 0; i < k_load_a; ++i) {
    const int r = row0 + i * k_row_step;
    const int ghw = hw0 + r;
    if (ghw < hw_out) {
      const int oh = ghw / p.w_out;
      const int ow = ghw - oh * p.w_out;
      a_bh[i] = NearUp2x ? (oh - 1) : (oh * p.stride - p.pad_top);
      a_bw[i] = NearUp2x ? (ow - 1) : (ow * p.stride - p.pad_left);
    } else {
      a_bh[i] = -1000;
      a_bw[i] = -1000;
    }
    if constexpr (CIn12) {
      a_soff[i] = static_cast<std::uint32_t>((r * k_smem_stride + chk * 4) * int(sizeof(__nv_bfloat16)));
    } else {
      a_soff[i] = static_cast<std::uint32_t>(smem_off<BK>(r, chk) * int(sizeof(__nv_bfloat16)));
    }
  }

  std::size_t b_goff[k_load_b];
  std::uint32_t b_soff[k_load_b];
  bool b_valid[k_load_b];
  const std::size_t w_co_stride = std::size_t(9) * p.c_in;
#pragma unroll
  for (int i = 0; i < k_load_b; ++i) {
    const int r = row0 + i * k_row_step;
    const int gn = n0 + r;
    b_valid[i] = (r < BN) && (gn < p.c_out) && (!CIn12 || c_sub < k_patch_channels);
    b_goff[i] = b_valid[i] ? (std::size_t(gn) * w_co_stride + c_sub) : 0;
    if constexpr (CIn12) {
      b_soff[i] = (r < BN) ? static_cast<std::uint32_t>((k_stage_a + r * k_smem_stride + chk * 4) *
                                                        int(sizeof(__nv_bfloat16)))
                           : 0u;
    } else {
      b_soff[i] = (r < BN) ? static_cast<std::uint32_t>((k_stage_a + smem_off<BK>(r, chk)) *
                                                        int(sizeof(__nv_bfloat16)))
                           : 0u;
    }
  }

  auto resolve_frame = [&](int dt) -> const __nv_bfloat16* {
    if (dt >= p.kt) return nullptr;
    const int src_t = to * p.stride_t - eff_pad_t + dt;
    if (src_t >= 0 && src_t < eff_frames_in) return p.x + std::size_t(src_t) * in_frame;
    if (src_t >= eff_frames_in) return nullptr;
    if (src_t + p.c_len >= 0) return p.cache + std::size_t(src_t + p.c_len) * in_frame;
    if (p.replicate_first_frame) return p.x;
    return nullptr;
  };
  const __nv_bfloat16* const fp0 = resolve_frame(0);
  const __nv_bfloat16* const fp1 = resolve_frame(1);
  const __nv_bfloat16* const fp2 = resolve_frame(2);

  const std::uint32_t smem_base = kernels::smem_addr(smem);
  constexpr std::uint32_t k_stage_bytes = std::uint32_t(k_stage_elems * sizeof(__nv_bfloat16));
  const int h_lim = NearUp2x ? (p.h_in * 2) : p.h_in;
  const int w_lim = NearUp2x ? (p.w_in * 2) : p.w_in;

  auto issue_stage = [&](int stage_idx, const ConvKIter& ki) {
    const std::uint32_t st_addr = smem_base + std::uint32_t(stage_idx) * k_stage_bytes;
    const __nv_bfloat16* fptr = (ki.dt == 0) ? fp0 : ((ki.dt == 1) ? fp1 : fp2);
    const int c_off = ki.c0 + c_sub;
    const bool c_in_ok = !CIn12 || (c_sub < k_patch_channels);
#pragma unroll
    for (int i = 0; i < k_load_a; ++i) {
      const int ih = a_bh[i] + ki.kh;
      const int iw = a_bw[i] + ki.kw;
      const bool ok = (fptr != nullptr) && c_in_ok && (ih >= 0) && (ih < h_lim) && (iw >= 0) && (iw < w_lim);
      const int ih_src = NearUp2x ? (ih >> 1) : ih;
      const int iw_src = NearUp2x ? (iw >> 1) : iw;
      const __nv_bfloat16* gptr =
          ok ? (fptr + (std::size_t(ih_src) * p.w_in + iw_src) * p.c_in + c_off) : p.x;
      if constexpr (CIn12) kernels::cp_async8(st_addr + a_soff[i], gptr, ok ? 8 : 0);
      else kernels::cp_async16(st_addr + a_soff[i], gptr, ok ? 16 : 0);
    }
    const __nv_bfloat16* w_step = p.weight + ki.w_off;
#pragma unroll
    for (int i = 0; i < k_load_b; ++i) {
      if (row0 + i * k_row_step < BN) {
        const __nv_bfloat16* gptr = b_valid[i] ? (w_step + b_goff[i]) : p.weight;
        if constexpr (CIn12) kernels::cp_async8(st_addr + b_soff[i], gptr, b_valid[i] ? 8 : 0);
        else kernels::cp_async16(st_addr + b_soff[i], gptr, b_valid[i] ? 16 : 0);
      }
    }
  };

  const int k_c_steps = CIn12 ? 1 : (p.c_in / BK);
  const int total_k = p.kt * 9 * k_c_steps;
  ConvKIter ki{};
  auto issue_and_advance = [&](int stage_idx) {
    issue_stage(stage_idx, ki);
    ki.advance<BK, CIn12>(p.c_in, dt_stride);
  };
#pragma unroll
  for (int s = 0; s < Stages - 1; ++s) {
    if (s < total_k) issue_and_advance(s);
    kernels::cp_async_commit();
  }

  float acc[k_mt][k_nt][4];
#pragma unroll
  for (int mi = 0; mi < k_mt; ++mi) {
#pragma unroll
    for (int ni = 0; ni < k_nt; ++ni) acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;
  }

  const int a_lane_row = warp_m0 + (lane & 15);
  const int a_lane_chk_bit = lane >> 4;
  const int b_lane_row2 = warp_n0 + ((lane >> 4) << 3) + (lane & 7);
  const int b_lane_row1 = warp_n0 + (lane & 7);
  const int b_lane_chk_bit = (lane >> 3) & 1;

  int r_stage = 0;
  int w_stage = Stages - 1;

  auto load_a_frag = [&](std::uint32_t (&fa)[k_mt][4], std::uint32_t rd_base, int k_chk) {
#pragma unroll
    for (int mi = 0; mi < k_mt; ++mi) {
      const int r = a_lane_row + mi * 16;
      const std::uint32_t a_addr =
          rd_base + std::uint32_t(smem_off<BK>(r, k_chk + a_lane_chk_bit) * int(sizeof(__nv_bfloat16)));
      kernels::ldmatrix_x4(fa[mi], a_addr);
    }
  };

  auto load_b_pair = [&](std::uint32_t (&fb)[4], std::uint32_t rd_b_base, int k_chk, int ni) {
    const int br = b_lane_row2 + ni * 8;
    const std::uint32_t b_addr =
        rd_b_base + std::uint32_t(smem_off<BK>(br, k_chk + b_lane_chk_bit) * int(sizeof(__nv_bfloat16)));
    kernels::ldmatrix_x4(fb, b_addr);
  };

  auto load_b_odd = [&](std::uint32_t (&fb)[2], std::uint32_t rd_b_base, int k_chk) {
    constexpr int ni = k_nt - 1;
    const int br = b_lane_row1 + ni * 8;
    const std::uint32_t b_addr =
        rd_b_base + std::uint32_t(smem_off<BK>(br, k_chk + b_lane_chk_bit) * int(sizeof(__nv_bfloat16)));
    kernels::ldmatrix_x2(fb, b_addr);
  };

  auto mma_b_pair = [&](const std::uint32_t (&fa)[k_mt][4], const std::uint32_t (&fb)[4], int ni) {
#pragma unroll
    for (int mi = 0; mi < k_mt; ++mi) {
      kernels::mma_m16n8k16_bf16(acc[mi][ni], fa[mi], fb[0], fb[1]);
      kernels::mma_m16n8k16_bf16(acc[mi][ni + 1], fa[mi], fb[2], fb[3]);
    }
  };

  constexpr int k_sub_iters = BK / 16;
  constexpr int k_pairs = k_nt / 2;
  if (total_k > 0) {
    kernels::cp_async_wait<Stages - 2>();
    __syncthreads();
  }

  std::uint32_t fa[2][k_mt][4];
  std::uint32_t fb[2][4];
  std::uint32_t fb_odd[2];
  if (total_k > 0) {
    const std::uint32_t rd_base0 = smem_base;
    const std::uint32_t rd_b0 = rd_base0 + std::uint32_t(k_stage_a * sizeof(__nv_bfloat16));
    load_a_frag(fa[0], rd_base0, 0);
    if constexpr (k_pairs > 0) load_b_pair(fb[0], rd_b0, 0, 0);
  }

  for (int step = 0; step < total_k; ++step) {
    const std::uint32_t rd_base = smem_base + std::uint32_t(r_stage) * k_stage_bytes;
    const std::uint32_t rd_b_base = rd_base + std::uint32_t(k_stage_a * sizeof(__nv_bfloat16));

    auto run_ks = [&](int cur_buf, int cur_chk, bool load_next, int next_buf, int next_chk) {
#pragma unroll
      for (int p_idx = 0; p_idx < k_pairs; ++p_idx) {
        const int ni = p_idx * 2;
        if (p_idx + 1 < k_pairs) {
          load_b_pair(fb[(p_idx + 1) & 1], rd_b_base, cur_chk, ni + 2);
        } else if constexpr ((k_nt & 1) != 0) {
          load_b_odd(fb_odd, rd_b_base, cur_chk);
        }
        mma_b_pair(fa[cur_buf], fb[p_idx & 1], ni);
      }
      if (load_next) {
        load_a_frag(fa[next_buf], rd_base, next_chk);
        if constexpr (k_pairs > 0) load_b_pair(fb[0], rd_b_base, next_chk, 0);
      }
      if constexpr ((k_nt & 1) != 0) {
        constexpr int ni = k_nt - 1;
#pragma unroll
        for (int mi = 0; mi < k_mt; ++mi) {
          kernels::mma_m16n8k16_bf16(acc[mi][ni], fa[cur_buf][mi], fb_odd[0], fb_odd[1]);
        }
      }
    };

#pragma unroll
    for (int ks = 0; ks < k_sub_iters; ++ks) {
      if constexpr (k_sub_iters == 1) {
        if (step + (Stages - 1) < total_k) issue_and_advance(w_stage);
        kernels::cp_async_commit();
      }
      const bool has_next = (ks + 1 < k_sub_iters);
      run_ks(ks & 1, ks * 2, has_next, (ks + 1) & 1, (ks + 1) * 2);
      if constexpr (k_sub_iters >= 2) {
        if (ks == 0) {
          if (step + (Stages - 1) < total_k) issue_and_advance(w_stage);
          kernels::cp_async_commit();
        }
      }
    }

    if (++r_stage == Stages) r_stage = 0;
    if (++w_stage == Stages) w_stage = 0;

    if (step + 1 < total_k) {
      // Prevents ptxas from hoisting cp_async_wait above the trailing MMA instructions.
#if defined(TELA_HIP)  // tela-rocm: AMDGPU register constraint
      asm volatile("" :: "v"(acc[k_mt - 1][0][0]) : "memory");
#else
      asm volatile("" :: "f"(acc[k_mt - 1][0][0]) : "memory");
#endif
      kernels::cp_async_wait<Stages - 2>();
      __syncthreads();
      const std::uint32_t nxt_base = smem_base + std::uint32_t(r_stage) * k_stage_bytes;
      const std::uint32_t nxt_b = nxt_base + std::uint32_t(k_stage_a * sizeof(__nv_bfloat16));
      load_a_frag(fa[0], nxt_base, 0);
      if constexpr (k_pairs > 0) load_b_pair(fb[0], nxt_b, 0, 0);
    }
  }

  kernels::cp_async_wait<0>();
  __syncthreads();

  float* warp_smem = reinterpret_cast<float*>(smem) + warp * (16 * k_epi_stride);
  float bias_val[k_nt][2];
#pragma unroll
  for (int ni = 0; ni < k_nt; ++ni) {
    const int col = n0 + warp_n0 + ni * 8 + (lane & 3) * 2;
    bias_val[ni][0] = (p.bias != nullptr && col < p.c_out) ? p.bias[col] : 0.0f;
    bias_val[ni][1] = (p.bias != nullptr && col + 1 < p.c_out) ? p.bias[col + 1] : 0.0f;
  }

  const std::size_t out_frame_base = std::size_t(to) * hw_out * p.c_out;
  const int g_warp_hw0 = hw0 + warp_m0;
  const int g_warp_n0 = n0 + warp_n0;
  const int lane_r0 = lane >> 2;
  const int lane_c0 = (lane & 3) * 2;

#pragma unroll
  for (int mi = 0; mi < k_mt; ++mi) {
    const int m_hw0 = g_warp_hw0 + mi * 16;
#pragma unroll
    for (int ni = 0; ni < k_nt; ++ni) {
      const float2 top{acc[mi][ni][0] + bias_val[ni][0], acc[mi][ni][1] + bias_val[ni][1]};
      const float2 bot{acc[mi][ni][2] + bias_val[ni][0], acc[mi][ni][3] + bias_val[ni][1]};
      *reinterpret_cast<float2*>(&warp_smem[lane_r0 * k_epi_stride + ni * 8 + lane_c0]) = top;
      *reinterpret_cast<float2*>(&warp_smem[(lane_r0 + 8) * k_epi_stride + ni * 8 + lane_c0]) = bot;
    }
    __syncwarp();

#pragma unroll
    for (int idx = lane; idx < 16 * k_vecs_per_row; idx += 32) {
      const int local_r = idx / k_vecs_per_row;
      const int vec_c = idx - local_r * k_vecs_per_row;
      const int local_c = vec_c * 8;
      const int ghw = m_hw0 + local_r;
      const int gcol = g_warp_n0 + local_c;
      if (ghw < hw_out && gcol < p.c_out) {
        const float* src = &warp_smem[local_r * k_epi_stride + local_c];
        const std::size_t at = out_frame_base + std::size_t(ghw) * p.c_out + gcol;
        if (aligned_out16 && gcol + 8 <= p.c_out) {
          float v[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) v[k] = src[k];
          if (p.residual != nullptr) {
            float r[8];
            kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.residual + at), r);
#pragma unroll
            for (int k = 0; k < 8; ++k) v[k] += r[k];
          }
          *reinterpret_cast<uint4*>(p.out + at) = kernels::pack_bf16x8(v);
        } else {
          for (int k = 0; k < 8 && gcol + k < p.c_out; ++k) {
            float val = src[k];
            if (p.residual != nullptr) val += to_f32(p.residual[at + k]);
            p.out[at + k] = from_f32<__nv_bfloat16>(val);
          }
        }
      }
    }
    __syncwarp();
  }
}

#if defined(TELA_HIP)
// tela-rocm: RDNA4 implicit GEMM on v_wmma_f32_16x16x16_bf16. The kernel above emulates mma.sync, ldmatrix and
// cp.async with shuffles; on wave32 it needs more than 256 VGPRs and spilled 832 bytes per lane, and under GPU
// time-slicing it wrote stray bytes into its own LDS stages (seedvr2_vae re-encodes differed). Here 4 waves share a
// 64 x 64 tile, 32 x 32 each in the WMMA layout (lane l: column l % 16, rows 8 * (l / 16) + v), with
// double-buffered LDS fed from registers. K walks taps, then KC input channels per step (KC = BK of the CUDA
// dispatch; c_in == 12 uses one 16-channel step per tap with the last 4 channels zero). Results are fp32 sums in a
// different order than mma.sync, then bias, residual and bf16 rounding as the CUDA epilogue does.
namespace wmma_conv {

using v8f = float __attribute__((ext_vector_type(8)));
using v8bf = __bf16 __attribute__((ext_vector_type(8)));
// Native vectors for the staged loads: HIP's uint2 / uint4 wrap a union, which clang spills to scratch.
using u32x2 = unsigned __attribute__((ext_vector_type(2)));
using u32x4 = unsigned __attribute__((ext_vector_type(4)));

constexpr int k_threads = 128;
constexpr int k_tile = 64;
constexpr int k_epi_ld = 32 + 4;  // floats per row of a wave's 32 x 32 epilogue tile

template <int KC>
constexpr int lds_ld() { return KC + 8; }  // bf16 per LDS row: 16-byte aligned, spreads banks
template <int KC>
constexpr int lds_bytes() {
  constexpr int stages = 2 * 2 * k_tile * lds_ld<KC>() * int(sizeof(__nv_bfloat16));
  constexpr int epi = 4 * 32 * k_epi_ld * int(sizeof(float));
  return stages > epi ? stages : epi;
}

struct Geo {
  int hw_out, grid_n, eff_pad_t, eff_frames_in;
  std::size_t in_frame, dt_stride;
  bool aligned_out16;
};

template <int KC, bool NearUp2x, bool CIn12>
__global__ void __launch_bounds__(k_threads) kernel(Conv3dParams p, Geo g) {
  constexpr int ld = lds_ld<KC>();
  constexpr int stage = 2 * k_tile * ld;              // A then B, in bf16
  constexpr int units = CIn12 ? 4 : KC / 8;           // loads per row: 8 bytes (CIn12) or 16 bytes
  constexpr int per_thread = k_tile * units / k_threads;
  static_assert(!CIn12 || KC == 16);
  static_assert(per_thread >= 1 && k_tile * units % k_threads == 0);
  __shared__ __align__(16) unsigned char smem_raw[lds_bytes<KC>()];
  auto* smem = reinterpret_cast<__nv_bfloat16*>(smem_raw);

  const int tid = int(threadIdx.x), lane = tid & 31, wave = tid >> 5;
  const int wm = wave >> 1, wn = wave & 1;
  const int bid = int(blockIdx.x);
  const int tile_n = bid % g.grid_n;
  const int tile_m = bid / g.grid_n;
  const int to = tile_m % p.frames;
  const int hw0 = (tile_m / p.frames) * k_tile;
  const int n0 = tile_n * k_tile;

  auto frame = [&](int dt) -> const __nv_bfloat16* {
    if (dt >= p.kt) return nullptr;
    const int src_t = to * p.stride_t - g.eff_pad_t + dt;
    if (src_t >= 0 && src_t < g.eff_frames_in) return p.x + std::size_t(src_t) * g.in_frame;
    if (src_t >= g.eff_frames_in) return nullptr;
    if (src_t + p.c_len >= 0) return p.cache + std::size_t(src_t + p.c_len) * g.in_frame;
    return p.replicate_first_frame ? p.x : nullptr;
  };
  const __nv_bfloat16* const fp[3] = {frame(0), frame(1), frame(2)};
  const int h_lim = NearUp2x ? p.h_in * 2 : p.h_in;
  const int w_lim = NearUp2x ? p.w_in * 2 : p.w_in;

  // Load slot layout: row r, unit u (channels u * 4 or u * 8 of the step).
  int row[per_thread], unit[per_thread], a_bh[per_thread], a_bw[per_thread];
  bool b_ok[per_thread];
#pragma unroll
  for (int i = 0; i < per_thread; ++i) {
    const int s = tid + i * k_threads;
    row[i] = s / units;
    unit[i] = s % units;
    const int ghw = hw0 + row[i];
    if (ghw < g.hw_out) {
      const int oh = ghw / p.w_out, ow = ghw - (ghw / p.w_out) * p.w_out;
      a_bh[i] = NearUp2x ? oh - 1 : oh * p.stride - p.pad_top;
      a_bw[i] = NearUp2x ? ow - 1 : ow * p.stride - p.pad_left;
    } else {
      a_bh[i] = a_bw[i] = -1000;
    }
    b_ok[i] = n0 + row[i] < p.c_out && (!CIn12 || unit[i] < 3);
  }

  const int c_steps = CIn12 ? 1 : p.c_in / KC;
  const int total = p.kt * 9 * c_steps;
  using Chunk = std::conditional_t<CIn12, u32x2, u32x4>;
  Chunk ra[per_thread], rb[per_thread];

  auto load = [&](int k) {
    const int c0 = (k % c_steps) * KC;
    const int tap = (k / c_steps) % 9;
    const int dt = k / (c_steps * 9);
    const int kh = tap / 3, kw = tap - kh * 3;
    const __nv_bfloat16* f = dt == 0 ? fp[0] : (dt == 1 ? fp[1] : fp[2]);
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
      const int c = c0 + unit[i] * (CIn12 ? 4 : 8);
      const int ih = a_bh[i] + kh, iw = a_bw[i] + kw;
      const bool ok = f != nullptr && (!CIn12 || unit[i] < 3) && ih >= 0 && ih < h_lim && iw >= 0 && iw < w_lim;
      const int ih_s = NearUp2x ? ih >> 1 : ih, iw_s = NearUp2x ? iw >> 1 : iw;
      // Plain if/else: clang builds a select of two aggregates through scratch, as spills.
      ra[i] = Chunk{};
      if (ok) ra[i] = *reinterpret_cast<const Chunk*>(f + (std::size_t(ih_s) * p.w_in + iw_s) * p.c_in + c);
      const std::size_t w_at =
          std::size_t(dt) * g.dt_stride + std::size_t(n0 + row[i]) * 9 * p.c_in + std::size_t(tap) * p.c_in + c;
      rb[i] = Chunk{};
      if (b_ok[i]) rb[i] = *reinterpret_cast<const Chunk*>(p.weight + w_at);
    }
  };
  auto store = [&](int buf) {
    __nv_bfloat16* a = smem + buf * stage;
    __nv_bfloat16* b = a + k_tile * ld;
#pragma unroll
    for (int i = 0; i < per_thread; ++i) {
      const int col = unit[i] * (CIn12 ? 4 : 8);
      *reinterpret_cast<Chunk*>(a + row[i] * ld + col) = ra[i];
      *reinterpret_cast<Chunk*>(b + row[i] * ld + col) = rb[i];
    }
  };

  v8f acc[2][2] = {};
  const int lrow = lane & 15, lk = (lane >> 4) * 8;
  if (total > 0) {
    load(0);
    store(0);
  }
  __syncthreads();
  for (int k = 0; k < total; ++k) {
    const bool more = k + 1 < total;
    if (more) load(k + 1);
    const __nv_bfloat16* a = smem + (k & 1) * stage;
    const __nv_bfloat16* b = a + k_tile * ld;
#pragma unroll
    for (int s = 0; s < KC; s += 16) {
      v8bf fa[2], fb[2];
#pragma unroll
      for (int mi = 0; mi < 2; ++mi) {
        const uint4 v = *reinterpret_cast<const uint4*>(a + (wm * 32 + mi * 16 + lrow) * ld + s + lk);
        __builtin_memcpy(&fa[mi], &v, sizeof v);
      }
#pragma unroll
      for (int ni = 0; ni < 2; ++ni) {
        const uint4 v = *reinterpret_cast<const uint4*>(b + (wn * 32 + ni * 16 + lrow) * ld + s + lk);
        __builtin_memcpy(&fb[ni], &v, sizeof v);
      }
#pragma unroll
      for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
          acc[mi][ni] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa[mi], fb[ni], acc[mi][ni]);
    }
    if (more) store((k + 1) & 1);
    __syncthreads();
  }

  // Epilogue: each wave stages its 32 x 32 tile (+ bias) in smem, then each lane writes 8-channel rows.
  float* tile = reinterpret_cast<float*>(smem_raw) + wave * 32 * k_epi_ld;
#pragma unroll
  for (int ni = 0; ni < 2; ++ni) {
    const int col = ni * 16 + lrow;
    const int gcol = n0 + wn * 32 + col;
    const float bias = (p.bias != nullptr && gcol < p.c_out) ? p.bias[gcol] : 0.0f;
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
      for (int v = 0; v < 8; ++v) tile[(mi * 16 + lk + v) * k_epi_ld + col] = acc[mi][ni][v] + bias;
  }
  __syncthreads();
  const std::size_t out_base = std::size_t(to) * g.hw_out * p.c_out;
#pragma unroll
  for (int idx = lane; idx < 32 * 4; idx += 32) {
    const int r = idx >> 2, c = (idx & 3) * 8;
    const int ghw = hw0 + wm * 32 + r;
    const int gcol = n0 + wn * 32 + c;
    if (ghw >= g.hw_out || gcol >= p.c_out) continue;
    const float* src = tile + r * k_epi_ld + c;
    const std::size_t at = out_base + std::size_t(ghw) * p.c_out + gcol;
    if (g.aligned_out16 && gcol + 8 <= p.c_out) {
      float v[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) v[j] = src[j];
      if (p.residual != nullptr) {
        float rv[8];
        kernels::unpack_bf16x8(*reinterpret_cast<const uint4*>(p.residual + at), rv);
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] += rv[j];
      }
      *reinterpret_cast<uint4*>(p.out + at) = kernels::pack_bf16x8(v);
    } else {
      for (int j = 0; j < 8 && gcol + j < p.c_out; ++j) {
        float val = src[j];
        if (p.residual != nullptr) val += to_f32(p.residual[at + j]);
        p.out[at + j] = from_f32<__nv_bfloat16>(val);
      }
    }
  }
}

template <int KC, bool NearUp2x, bool CIn12>
void launch(const Conv3dParams& p, cudaStream_t stream) {
  Geo g{};
  g.hw_out = p.h_out * p.w_out;
  g.grid_n = (p.c_out + k_tile - 1) / k_tile;
  g.eff_pad_t = (p.pad_t >= 0) ? p.pad_t : (p.kt - 1);
  g.eff_frames_in = (p.frames_in > 0) ? p.frames_in : p.frames;
  g.in_frame = std::size_t(p.h_in) * p.w_in * p.c_in;
  g.dt_stride = std::size_t(p.c_out) * 9 * p.c_in;
  g.aligned_out16 = (p.c_out % 8 == 0) && is_aligned16(p.out) && (p.residual == nullptr || is_aligned16(p.residual));
  const std::size_t blocks =
      std::size_t((g.hw_out + k_tile - 1) / k_tile) * std::size_t(p.frames) * std::size_t(g.grid_n);
  TELA_CHECK(blocks > 0 && blocks <= 0xffffffffu, "conv3d_bf16: grid exceeds UINT_MAX");
  kernel<KC, NearUp2x, CIn12><<<static_cast<unsigned>(blocks), k_threads, 0, stream>>>(p, g);
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace wmma_conv
#endif

template <int BM, int BN, int BK, int WarpsM, int WarpsN, int Stages, int MinBlocks, bool NearUp2x, bool CIn12 = false>
void launch_implicit_gemm(const Conv3dParams& p, cudaStream_t stream) {
#if defined(TELA_HIP)
  // tela-rocm: every CUDA tile shape runs the RDNA4 WMMA kernel above; BK sets its K-step layout.
  wmma_conv::launch<BK, NearUp2x, CIn12>(p, stream);
#else
  constexpr int k_threads = WarpsM * WarpsN * 32;
  constexpr int k_smem_stride = (BK == 32) ? 32 : 24;
  constexpr int k_smem_bytes = Stages * (BM + BN) * k_smem_stride * int(sizeof(__nv_bfloat16));

  const int hw_out = p.h_out * p.w_out;
  const int grid_hw = (hw_out + BM - 1) / BM;
  const int grid_n = (p.c_out + BN - 1) / BN;
  const std::size_t in_frame = std::size_t(p.h_in) * p.w_in * p.c_in;
  const std::size_t dt_stride = std::size_t(p.c_out) * 9 * p.c_in;
  const bool aligned_out16 = (p.c_out % 8 == 0) && is_aligned16(p.out) &&
                             (p.residual == nullptr || is_aligned16(p.residual));

  const std::size_t blocks = std::size_t(grid_hw) * std::size_t(p.frames) * std::size_t(grid_n);
  TELA_CHECK(blocks > 0 && blocks <= 0xffffffffu, "conv3d_bf16: grid exceeds UINT_MAX");
  if constexpr (k_smem_bytes > 49152) {
    kernels::configure_smem<implicit_gemm_kernel<BM, BN, BK, WarpsM, WarpsN, Stages, MinBlocks, NearUp2x, CIn12>>(
        k_smem_bytes);
  }
  const int eff_frames_in = (p.frames_in > 0) ? p.frames_in : p.frames;
  const int eff_pad_t = (p.pad_t >= 0) ? p.pad_t : (p.kt - 1);
  implicit_gemm_kernel<BM, BN, BK, WarpsM, WarpsN, Stages, MinBlocks, NearUp2x, CIn12>
      <<<static_cast<unsigned>(blocks), k_threads, k_smem_bytes, stream>>>(p, hw_out, grid_hw, grid_n, in_frame,
                                                                           dt_stride, aligned_out16, eff_pad_t,
                                                                           eff_frames_in);
  CUDA_CHECK(cudaGetLastError());
#endif
}

__global__ void im2col_2d_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ col, int h_in,
                                 int w_in, int channels, int stride, int pad_top, int pad_left, int h_out, int w_out) {
  const std::size_t row_width = std::size_t(9) * channels;
  const std::size_t total = std::size_t(h_out) * w_out * row_width;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int tap = int(rem % 9);
  rem /= 9;
  const int ow = int(rem % w_out);
  const int oh = int(rem / w_out);

  const int kh = tap / 3;
  const int kw = tap - kh * 3;
  const int ih = oh * stride + kh - pad_top;
  const int iw = ow * stride + kw - pad_left;

  if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in) {
    col[idx] = src[(std::size_t(ih) * w_in + iw) * channels + c];
  } else {
    col[idx] = from_f32<__nv_bfloat16>(0.0f);
  }
}

__global__ void im2col_3d_kernel(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ cache,
                                 __nv_bfloat16* __restrict__ col, int frames_out, int c_len, int h_in, int w_in,
                                 int channels, int kt, int stride_t, int eff_pad_t, bool replicate_first_frame,
                                 int stride, int pad_top, int pad_left, int h_out, int w_out) {
  const std::size_t taps = std::size_t(kt) * 9;
  const std::size_t row_width = taps * channels;
  const std::size_t hw_out = std::size_t(h_out) * w_out;
  const std::size_t total = std::size_t(frames_out) * hw_out * row_width;
  const std::size_t idx = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;

  const int c = int(idx % channels);
  std::size_t rem = idx / channels;
  const int spatial_tap = int(rem % 9);
  rem /= 9;
  const int dt = int(rem % kt);
  rem /= kt;
  const int ow = int(rem % w_out);
  rem /= w_out;
  const int oh = int(rem % h_out);
  const int to = int(rem / h_out);

  const int kh = spatial_tap / 3;
  const int kw = spatial_tap - kh * 3;
  const int ih = oh * stride + kh - pad_top;
  const int iw = ow * stride + kw - pad_left;
  if (ih < 0 || ih >= h_in || iw < 0 || iw >= w_in) {
    col[idx] = from_f32<__nv_bfloat16>(0.0f);
    return;
  }

  const int src_t = to * stride_t - eff_pad_t + dt;
  const std::size_t in_frame = std::size_t(h_in) * w_in * channels;
  const __nv_bfloat16* fptr = nullptr;
  if (src_t >= 0) fptr = x + std::size_t(src_t) * in_frame;
  else if (src_t + c_len >= 0) fptr = cache + std::size_t(src_t + c_len) * in_frame;
  else if (replicate_first_frame) fptr = x;

  col[idx] = fptr ? fptr[(std::size_t(ih) * w_in + iw) * channels + c] : from_f32<__nv_bfloat16>(0.0f);
}

}

bool supports_bf16_3d(int c_in, int c_out) noexcept {
  return c_in > 0 && c_out > 0 && ((c_in % 16 == 0) || c_in == k_patch_channels);
}

void conv3d_bf16(const Conv3dParams& p, cudaStream_t stream) {
  TELA_CHECK(p.x != nullptr && p.weight != nullptr && p.out != nullptr && p.x != p.out, "conv3d_bf16: invalid pointer");
  TELA_CHECK(p.frames > 0 && p.h_in > 0 && p.w_in > 0 && p.h_out > 0 && p.w_out > 0 && p.c_in > 0 && p.c_out > 0 &&
               p.stride > 0 && p.c_len >= 0,
           "conv3d_bf16: invalid dimensions");
  TELA_CHECK(p.kt == 1 || p.kt == 3, "conv3d_bf16: kt must be 1 or 3");
  TELA_CHECK(p.stride_t == 1 || p.stride_t == 2, "conv3d_bf16: stride_t must be 1 or 2");
  const int eff_frames_in = (p.frames_in > 0) ? p.frames_in : p.frames;
  const int eff_pad_t = (p.pad_t >= 0) ? p.pad_t : (p.kt - 1);
  TELA_CHECK(eff_pad_t >= 0 && p.c_len <= eff_pad_t, "conv3d_bf16: invalid pad_t or c_len > pad_t");
  TELA_CHECK(p.pad_t_back >= 0, "conv3d_bf16: pad_t_back must be non-negative");
  TELA_CHECK((p.frames - 1) * p.stride_t - eff_pad_t + (p.kt - 1) < eff_frames_in + p.pad_t_back,
           "conv3d_bf16: temporal receptive field exceeds frames_in + pad_t_back");
  TELA_CHECK((p.c_in % 16 == 0) || p.c_in == k_patch_channels, "conv3d_bf16: c_in must be 12 or a multiple of 16");
  if (p.c_len > 0) TELA_CHECK(p.cache != nullptr, "conv3d_bf16: c_len > 0 requires non-null cache");
  if (p.nearest_up_2x) {
    TELA_CHECK(p.stride == 1 && p.pad_top == 1 && p.pad_left == 1 && p.h_out == p.h_in * 2 && p.w_out == p.w_in * 2,
             "conv3d_bf16: nearest_up_2x requires stride=1, pad=1, and 2x spatial output");
  }
  const std::size_t in_bytes = std::size_t(eff_frames_in) * p.h_in * p.w_in * p.c_in * sizeof(__nv_bfloat16);
  const std::size_t out_bytes = std::size_t(p.frames) * p.h_out * p.w_out * p.c_out * sizeof(__nv_bfloat16);
  TELA_CHECK(!overlaps(p.out, out_bytes, p.x, in_bytes), "conv3d_bf16: out overlaps x");
  if (p.c_len > 0) {
    const std::size_t cache_bytes = std::size_t(p.c_len) * p.h_in * p.w_in * p.c_in * sizeof(__nv_bfloat16);
    TELA_CHECK(!overlaps(p.out, out_bytes, p.cache, cache_bytes), "conv3d_bf16: out overlaps cache");
  }

  if (p.c_in == k_patch_channels) {
    TELA_CHECK(!p.nearest_up_2x, "conv3d_bf16: c_in==12 does not support nearest_up_2x");
    TELA_CHECK(is_aligned8(p.x) && is_aligned8(p.weight) && (p.cache == nullptr || is_aligned8(p.cache)),
             "conv3d_bf16: c_in==12 requires 8-byte alignment");
    if (p.c_out % 160 == 0) {
      launch_implicit_gemm<128, 160, 16, 2, 4, 4, 1, false, true>(p, stream);
    } else {
      launch_implicit_gemm<64, 64, 16, 2, 2, 4, 2, false, true>(p, stream);
    }
    return;
  }

  TELA_CHECK(is_aligned16(p.x) && is_aligned16(p.weight) && (p.cache == nullptr || is_aligned16(p.cache)),
           "conv3d_bf16: x, cache, and weight must be 16-byte aligned");

  const std::size_t total_m = std::size_t(p.frames) * std::size_t(p.h_out) * std::size_t(p.w_out);
  kernels::dispatch_bool(p.nearest_up_2x, [&](auto up_tag) {
    constexpr bool k_up = decltype(up_tag)::value;
    if (p.c_in % 32 == 0) {
      const int smem_optin = kernels::device_smem_per_block_optin();
      if (p.c_out % 160 == 0 && total_m >= 16384 && smem_optin >= 4 * (128 + 160) * 32 * int(sizeof(__nv_bfloat16))) {
        launch_implicit_gemm<128, 160, 32, 2, 4, 4, 1, k_up>(p, stream);
      } else if (p.c_out % 128 == 0 && total_m >= 16384 && smem_optin >= 4 * (128 + 128) * 32 * int(sizeof(__nv_bfloat16))) {
        launch_implicit_gemm<128, 128, 32, 2, 4, 4, 1, k_up>(p, stream);
      } else if ((p.c_out % 128 == 0 || p.c_out % 160 == 0) && total_m >= 4096) {
        bool pick_160 = (p.c_out % 160 == 0) && (p.c_out % 128 != 0);
        if (p.c_out % 160 == 0 && p.c_out % 128 == 0) {
          const int wave = std::max(1, kernels::device_sm_count() * 2);
          const int grid_m = ((p.h_out * p.w_out + 63) / 64) * p.frames;
          const int c160 = grid_m * (p.c_out / 160);
          const int c128 = grid_m * (p.c_out / 128);
          const int w160 = ((c160 + wave - 1) / wave) * wave;
          const int w128 = ((c128 + wave - 1) / wave) * wave;
          pick_160 = (std::int64_t(c160) * w128 >= std::int64_t(c128) * w160);
        }
        if (pick_160) {
          launch_implicit_gemm<64, 160, 32, 1, 4, 3, 2, k_up>(p, stream);
        } else {
          launch_implicit_gemm<64, 128, 32, 1, 4, 3, 2, k_up>(p, stream);
        }
      } else if (p.c_out <= 64 && total_m >= 4096) {
        launch_implicit_gemm<128, 64, 32, 2, 2, 3, 2, k_up>(p, stream);
      } else {
        launch_implicit_gemm<64, 64, 32, 2, 2, 4, 2, k_up>(p, stream);
      }
    } else {
      launch_implicit_gemm<64, 64, 16, 2, 2, 4, 2, k_up>(p, stream);
    }
  });
}

void im2col_2d(const __nv_bfloat16* src, __nv_bfloat16* col, int h_in, int w_in, int channels, int stride, int pad_top,
               int pad_left, int h_out, int w_out, cudaStream_t stream) {
  TELA_CHECK(src != nullptr && col != nullptr, "im2col_2d: null pointer");
  TELA_CHECK(h_in > 0 && w_in > 0 && channels > 0 && stride > 0 && h_out > 0 && w_out > 0,
           "im2col_2d: invalid dimensions");
  const std::size_t in_bytes = std::size_t(h_in) * w_in * channels * sizeof(__nv_bfloat16);
  const std::size_t total = std::size_t(h_out) * w_out * 9 * channels;
  TELA_CHECK(!overlaps(col, total * sizeof(__nv_bfloat16), src, in_bytes), "im2col_2d: col overlaps src");
  im2col_2d_kernel<<<blocks_for(total, k_im2col_threads), k_im2col_threads, 0, stream>>>(
      src, col, h_in, w_in, channels, stride, pad_top, pad_left, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

void im2col_3d(const __nv_bfloat16* x, const __nv_bfloat16* cache, __nv_bfloat16* col, int frames_out, int frames_in,
               int c_len, int h_in, int w_in, int channels, int kt, int stride_t, int pad_t,
               bool replicate_first_frame, int stride, int pad_top, int pad_left, int h_out, int w_out,
               cudaStream_t stream) {
  TELA_CHECK(x != nullptr && col != nullptr, "im2col_3d: null pointer");
  TELA_CHECK(frames_out > 0 && frames_in > 0 && c_len >= 0 && h_in > 0 && w_in > 0 && channels > 0 &&
               (kt == 1 || kt == 3) && (stride_t == 1 || stride_t == 2) && stride > 0 && h_out > 0 && w_out > 0,
           "im2col_3d: invalid dimensions");
  const int eff_pad_t = (pad_t >= 0) ? pad_t : (kt - 1);
  TELA_CHECK(eff_pad_t >= 0 && c_len <= eff_pad_t, "im2col_3d: invalid pad_t or c_len > pad_t");
  TELA_CHECK((frames_out - 1) * stride_t - eff_pad_t + (kt - 1) < frames_in, "im2col_3d: exceeds frames_in");
  if (c_len > 0) TELA_CHECK(cache != nullptr, "im2col_3d: c_len > 0 requires cache");
  const std::size_t in_bytes = std::size_t(frames_in) * h_in * w_in * channels * sizeof(__nv_bfloat16);
  const std::size_t total = std::size_t(frames_out) * h_out * w_out * kt * 9 * channels;
  TELA_CHECK(!overlaps(col, total * sizeof(__nv_bfloat16), x, in_bytes), "im2col_3d: col overlaps x");
  if (c_len > 0) {
    const std::size_t cache_bytes = std::size_t(c_len) * h_in * w_in * channels * sizeof(__nv_bfloat16);
    TELA_CHECK(!overlaps(col, total * sizeof(__nv_bfloat16), cache, cache_bytes), "im2col_3d: col overlaps cache");
  }
  im2col_3d_kernel<<<blocks_for(total, k_im2col_threads), k_im2col_threads, 0, stream>>>(
      x, cache, col, frames_out, c_len, h_in, w_in, channels, kt, stride_t, eff_pad_t, replicate_first_frame, stride,
      pad_top, pad_left, h_out, w_out);
  CUDA_CHECK(cudaGetLastError());
}

}
