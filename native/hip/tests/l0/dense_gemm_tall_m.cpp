// tela-rocm (new file): linear::dense_gemm with m past hipBLASLt's 65536-workgroup cap along m, every row checked
// against FP64. hipBLASLt on gfx1201 silently wrote wrong rows past 2^20 here (n = 8, 16-row tiles), which put a
// seam two thirds down 2244 x 2804 SeedVR2 upscales: the VAE encoder's conv_in is one GEMM over all pixels.
#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/linear/blas.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

constexpr int k_m = (1 << 20) + (1 << 16) + 5;  // past the cap for 16-row tiles, plus a ragged last chunk
constexpr int k_n = 8;
constexpr int k_k = 16;

// y (row-major m x n) = x (m x k) * w^T (w: n x k) + bias + beta * y0. trans_x: x is passed as m x k in
// column-major order (ldx = m) instead of k x m.
void run_case(bool trans_x, Rng& rng, cudaStream_t stream) {
  const auto w_h = test_gpu::rand_bf16_g4(rng, sz(k_n, k_k), 0.5);
  const auto x_rm = test_gpu::rand_bf16_g4(rng, sz(k_m, k_k), 0.5);  // row-major m x k
  const auto y0_h = test_gpu::rand_bf16_g4(rng, sz(k_m, k_n), 0.25);
  const auto b_h = test_gpu::rand_bf16_g4(rng, sz(k_n), 0.5);
  std::vector<__nv_bfloat16> x_h = x_rm;
  if (trans_x) {
    for (int r = 0; r < k_m; ++r)
      for (int i = 0; i < k_k; ++i) x_h[sz(i) * sz(k_m) + sz(r)] = x_rm[sz(r, k_k) + sz(i)];
  }
  const DeviceBuf<__nv_bfloat16> w_d(w_h), x_d(x_h), b_d(b_h);
  DeviceBuf<__nv_bfloat16> y_d(y0_h);
  DeviceBuf<std::uint8_t> ws_d(sz(32) << 20);

  linear::DenseGemm g{};
  g.w = w_d.ptr;
  g.x = x_d.ptr;
  g.y = y_d.ptr;
  g.bias = b_d.ptr;
  g.m = k_m;
  g.n = k_n;
  g.k = k_k;
  g.ab_type = CUDA_R_16BF;
  g.cd_type = CUDA_R_16BF;
  g.compute = CUBLAS_COMPUTE_32F;
  g.beta = 1.0f;
  g.trans_w = true;
  g.trans_x = trans_x;
  g.workspace = ws_d.ptr;
  g.workspace_bytes = ws_d.count;
  linear::dense_gemm(g, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto got = y_d.download(stream);

  int bad = 0, first_bad = -1;
  for (int r = 0; r < k_m; ++r) {
    for (int c = 0; c < k_n; ++c) {
      double ref = check::scalar_f64(b_h[sz(c)]) + check::scalar_f64(y0_h[sz(r, k_n) + sz(c)]);
      for (int i = 0; i < k_k; ++i)
        ref += check::scalar_f64(x_rm[sz(r, k_k) + sz(i)]) * check::scalar_f64(w_h[sz(c, k_k) + sz(i)]);
      const double v = check::scalar_f64(got[sz(r, k_n) + sz(c)]);
      if (!(std::abs(v - ref) <= std::abs(ref) * 0.008 + 0.01)) {
        if (first_bad < 0) first_bad = r;
        ++bad;
      }
    }
  }
  require(bad == 0, std::string("dense_gemm m=") + std::to_string(k_m) + (trans_x ? " trans_x" : "") + ": " +
                        std::to_string(bad) + " wrong values, first at row " + std::to_string(first_bad));
}

}  // namespace

int main() {
  return test_gpu::run("dense_gemm_tall_m", [] {
    const auto run_cases = [](cudaStream_t stream) {
      Rng rng{0x54414c4c4d31ULL};
      run_case(false, rng, stream);
      run_case(true, rng, stream);
    };
    // hipBLASLt keeps the code objects it loads for the process's life, so one warm pass runs before the VRAM
    // baseline, as in video_vae_patch_and_conv3d.
    const gpu::Stream stream = gpu::Stream::create(true);
    run_cases(stream.get());
    test_gpu::VramScope vram;
    run_cases(stream.get());
    vram.check_clean("dense_gemm_tall_m");
    std::printf("PASS dense_gemm_tall_m: %d-row dense_gemm matches FP64 on every row\n", k_m);
  });
}
