// tela-rocm (new file): conv3d_bf16 against an FP64 oracle over the parameter space its callers use, and repeat
// determinism. Each case runs three times and every run must match the first bit for bit; the HIP build once ran an
// mma.sync emulation here whose output changed between identical runs while other processes used the GPU.
#include "check.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "kernels/conv/conv3d_bf16.h"
#include "test_gpu_utils.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;
using test_gpu::DeviceBuf;
using test_gpu::Rng;
using test_gpu::sz;

struct Case {
  const char* name;
  int frames, frames_in, c_len, h_in, w_in, c_in, c_out, kt, stride, stride_t, pad_t, pad_t_back;
  bool up2x, replicate, residual, bias;
};

// out[to][oh][ow][co] = bias + residual + sum over dt, kh, kw, ci of x[src frame][ih][iw][ci] * w[dt][co][kh][kw][ci]
std::vector<double> oracle(const Case& c, const conv::Conv3dParams& p, const std::vector<__nv_bfloat16>& x,
                           const std::vector<__nv_bfloat16>& cache, const std::vector<__nv_bfloat16>& w,
                           const std::vector<float>& bias, const std::vector<__nv_bfloat16>& res) {
  const int eff_pad_t = c.pad_t >= 0 ? c.pad_t : c.kt - 1;
  const std::size_t in_frame = sz(c.h_in * c.w_in, c.c_in);
  std::vector<double> ref(sz(c.frames * p.h_out * p.w_out, c.c_out));
  for (int to = 0; to < c.frames; ++to) {
    for (int oh = 0; oh < p.h_out; ++oh) {
      for (int ow = 0; ow < p.w_out; ++ow) {
        for (int co = 0; co < c.c_out; ++co) {
          const std::size_t o = ((sz(to) * p.h_out + sz(oh)) * p.w_out + sz(ow)) * sz(c.c_out) + sz(co);
          double acc = (c.bias ? double(bias[sz(co)]) : 0.0) + (c.residual ? check::scalar_f64(res[o]) : 0.0);
          for (int dt = 0; dt < c.kt; ++dt) {
            const int src_t = to * c.stride_t - eff_pad_t + dt;
            const __nv_bfloat16* f = nullptr;
            if (src_t >= 0 && src_t < c.frames_in) f = x.data() + sz(src_t) * in_frame;
            else if (src_t < 0 && src_t + c.c_len >= 0) f = cache.data() + sz(src_t + c.c_len) * in_frame;
            else if (src_t < 0 && c.replicate) f = x.data();
            if (f == nullptr) continue;
            for (int kh = 0; kh < 3; ++kh) {
              for (int kw = 0; kw < 3; ++kw) {
                int ih = 0, iw = 0;
                if (c.up2x) {
                  const int uh = oh - 1 + kh, uw = ow - 1 + kw;
                  if (uh < 0 || uh >= 2 * c.h_in || uw < 0 || uw >= 2 * c.w_in) continue;
                  ih = uh / 2;
                  iw = uw / 2;
                } else {
                  ih = oh * c.stride - 1 + kh;
                  iw = ow * c.stride - 1 + kw;
                  if (ih < 0 || ih >= c.h_in || iw < 0 || iw >= c.w_in) continue;
                }
                const std::size_t xb = (sz(ih) * sz(c.w_in) + sz(iw)) * sz(c.c_in);
                const std::size_t wb = ((sz(dt) * sz(c.c_out) + sz(co)) * 9 + sz(kh * 3 + kw)) * sz(c.c_in);
                for (int ci = 0; ci < c.c_in; ++ci)
                  acc += check::scalar_f64(f[xb + sz(ci)]) * check::scalar_f64(w[wb + sz(ci)]);
              }
            }
          }
          ref[o] = acc;
        }
      }
    }
  }
  return ref;
}

void run_case(const Case& c, Rng& rng, cudaStream_t stream) {
  require(conv::supports_bf16_3d(c.c_in, c.c_out), std::string(c.name) + ": unsupported channels");
  const int h_out = c.up2x ? 2 * c.h_in : (c.h_in - 1) / c.stride + 1;
  const int w_out = c.up2x ? 2 * c.w_in : (c.w_in - 1) / c.stride + 1;
  const auto x_h = test_gpu::rand_bf16_g4(rng, sz(c.frames_in * c.h_in * c.w_in, c.c_in), 0.5);
  const auto cache_h = test_gpu::rand_bf16_g4(rng, sz(std::max(c.c_len, 1) * c.h_in * c.w_in, c.c_in), 0.5);
  const auto w_h = test_gpu::rand_bf16_g4(rng, sz(c.kt * c.c_out * 9, c.c_in), 0.2);
  const auto res_h = test_gpu::rand_bf16_g4(rng, sz(c.frames * h_out * w_out, c.c_out), 0.25);
  std::vector<float> bias_h(sz(c.c_out));
  for (float& v : bias_h) v = static_cast<float>(rng.uniform() * 0.2 - 0.1);

  const DeviceBuf<__nv_bfloat16> x_d(x_h), cache_d(cache_h), w_d(w_h), res_d(res_h);
  const DeviceBuf<float> b_d(bias_h);
  DeviceBuf<__nv_bfloat16> out_d(res_h.size());

  conv::Conv3dParams p{};
  p.x = x_d.ptr;
  p.cache = c.c_len > 0 ? cache_d.ptr : nullptr;
  p.weight = w_d.ptr;
  p.bias = c.bias ? b_d.ptr : nullptr;
  p.residual = c.residual ? res_d.ptr : nullptr;
  p.out = out_d.ptr;
  p.frames = c.frames;
  p.c_len = c.c_len;
  p.h_in = c.h_in;
  p.w_in = c.w_in;
  p.h_out = h_out;
  p.w_out = w_out;
  p.c_in = c.c_in;
  p.c_out = c.c_out;
  p.kt = c.kt;
  p.stride = c.stride;
  p.pad_top = 1;
  p.pad_left = 1;
  p.nearest_up_2x = c.up2x;
  p.stride_t = c.stride_t;
  p.frames_in = c.frames_in;
  p.replicate_first_frame = c.replicate;
  p.pad_t = c.pad_t;
  p.pad_t_back = c.pad_t_back;

  std::vector<__nv_bfloat16> first;
  for (int rep = 0; rep < 3; ++rep) {
    out_d.poison_nan(stream);
    conv::conv3d_bf16(p, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto got = out_d.download(stream);
    if (rep == 0) {
      first = got;
      continue;
    }
    require(std::memcmp(got.data(), first.data(), got.size() * sizeof(__nv_bfloat16)) == 0,
            std::string(c.name) + ": output changed between identical runs");
  }

  const auto ref = oracle(c, p, x_h, cache_h, w_h, bias_h, res_h);
  double worst = 0.0;
  for (std::size_t i = 0; i < ref.size(); ++i) {
    const double g = check::scalar_f64(first[i]);
    require(std::isfinite(g), std::string(c.name) + ": non-finite output at " + std::to_string(i));
    // bf16 output rounding is 2^-9 relative; fp32 sums of bf16 products add far less at these sizes.
    const double err = std::abs(g - ref[i]) / (std::abs(ref[i]) * 0.008 + 0.004);
    worst = std::max(worst, err);
  }
  require(worst <= 1.0, std::string(c.name) + ": FP64 mismatch, worst error/tolerance=" + std::to_string(worst));
  std::printf("  %-28s ok (worst error %.2f of tolerance)\n", c.name, worst);
}

}  // namespace

int main() {
  return test_gpu::run("conv3d_bf16_matrix", [] {
    // name, frames, frames_in, c_len, h_in, w_in, c_in, c_out, kt, stride, stride_t, pad_t, pad_t_back,
    // up2x, replicate, residual, bias
    const Case cases[] = {
        {"causal_cache_residual", 3, 3, 2, 9, 7, 32, 64, 3, 1, 1, -1, 0, false, false, true, true},
        {"replicate_first_frame", 2, 2, 0, 4, 4, 64, 96, 3, 1, 1, 2, 0, false, true, false, true},
        {"c16_stride2_odd_cout", 2, 2, 0, 10, 7, 48, 40, 3, 2, 1, 2, 0, false, true, true, false},
        {"c16_unaligned_cout", 1, 1, 0, 6, 5, 16, 20, 1, 1, 1, 0, 0, false, false, true, true},
        {"patch_c12", 2, 2, 0, 9, 11, 12, 96, 3, 1, 1, 2, 0, false, true, false, true},
        {"patch_c12_c160", 1, 1, 0, 8, 8, 12, 160, 1, 1, 1, 0, 0, false, false, false, true},
        {"nearest_up2x", 2, 2, 0, 4, 5, 32, 32, 3, 1, 1, 2, 0, true, true, true, true},
        {"stride_t2_tail_pad", 3, 5, 0, 5, 6, 32, 64, 3, 1, 2, 1, 1, false, false, false, true},
        {"wide_m_c128", 1, 1, 0, 64, 64, 32, 128, 3, 1, 1, 2, 0, false, true, false, true},
        {"wide_m_c160", 4, 4, 0, 32, 32, 32, 160, 1, 1, 1, 0, 0, false, false, true, true},
        {"tall_cout_c64", 1, 1, 0, 64, 64, 32, 64, 1, 1, 1, 0, 0, false, false, false, true},
    };
    const auto run_cases = [&](cudaStream_t stream) {
      Rng rng{0x434f4e5633444dULL};
      for (const Case& c : cases) run_case(c, rng, stream);
    };
    test_gpu::VramScope vram;
    const gpu::Stream stream = gpu::Stream::create(true);
    run_cases(stream.get());
    vram.check_clean("conv3d_bf16_matrix");
    std::printf("PASS conv3d_bf16_matrix: conv3d_bf16 matches FP64 and repeats bit for bit\n");
  });
}
