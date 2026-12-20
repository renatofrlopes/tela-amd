// tela-rocm (new file): HIP build replacement for blas.cpp (cuBLASLt). Same interface (blas.h).
//
// Dense GEMMs go through hipBLASLt; when hipBLASLt has no solution for a problem on this GPU (it ships
// few kernels for gfx12 outside f16/bf16), they fall back to hipBLAS GemmStridedBatchedEx plus a small
// bias-add kernel. Algorithm choices are cached per problem shape, like the CUDA path.
#include "kernels/linear/blas.h"

#include "core/check.h"

#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace tela::linear {
namespace {

void check_lt(hipblasStatus_t status, const char* what) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(what) + " failed with status " + std::to_string(int(status)));
}

struct Descs {
  hipblasLtMatmulDesc_t op = nullptr;
  hipblasLtMatrixLayout_t w = nullptr, x = nullptr, y = nullptr;

  ~Descs() {
    if (y) hipblasLtMatrixLayoutDestroy(y);
    if (x) hipblasLtMatrixLayoutDestroy(x);
    if (w) hipblasLtMatrixLayoutDestroy(w);
    if (op) hipblasLtMatmulDescDestroy(op);
  }
  Descs() = default;
  Descs(const Descs&) = delete;
  Descs& operator=(const Descs&) = delete;
};

struct PrefGuard {
  hipblasLtMatmulPreference_t pref = nullptr;
  ~PrefGuard() {
    if (pref) hipblasLtMatmulPreferenceDestroy(pref);
  }
  PrefGuard() = default;
  PrefGuard(const PrefGuard&) = delete;
  PrefGuard& operator=(const PrefGuard&) = delete;
};

struct AlgoKey {
  int device, m, n, k, batches;
  std::int64_t ldw, ldx, ldy, stride_w, stride_x, stride_y;
  int ab_type, cd_type, compute;
  std::size_t ws_bytes;
  bool trans_w, trans_x, has_bias, has_beta;
  bool operator==(const AlgoKey&) const = default;
};

struct AlgoKeyHash {
  std::size_t operator()(const AlgoKey& a) const noexcept {
    std::size_t h = 14695981039346656037ull;
    auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ull; };
    mix(std::uint64_t(a.device));
    mix(std::uint64_t(a.m) | (std::uint64_t(a.n) << 32));
    mix(std::uint64_t(a.k) | (std::uint64_t(a.batches) << 32));
    mix(std::uint64_t(a.ldw));
    mix(std::uint64_t(a.ldx));
    mix(std::uint64_t(a.ldy));
    mix(std::uint64_t(a.stride_w));
    mix(std::uint64_t(a.stride_x));
    mix(std::uint64_t(a.stride_y));
    mix((std::uint64_t(a.ab_type) << 16) | (std::uint64_t(a.cd_type) << 8) | std::uint64_t(a.compute));
    mix((std::uint64_t(a.trans_w) << 3) | (std::uint64_t(a.trans_x) << 2) | (std::uint64_t(a.has_bias) << 1) |
        std::uint64_t(a.has_beta));
    mix(std::uint64_t(a.ws_bytes));
    return h;
  }
};

enum class Backend : std::uint8_t { lt, blas };

struct CachedEntry {
  Descs d;
  Backend backend = Backend::blas;
  hipblasLtMatmulAlgo_t algo{};
};

constexpr std::size_t k_max_cached_algos = 1024;
constexpr int k_max_heuristics = 16;

// RDNA has no TF32; FAST_TF32 requests run in full FP32.
hipblasComputeType_t effective_compute(hipblasComputeType_t c) {
  return c == HIPBLAS_COMPUTE_32F_FAST_TF32 ? HIPBLAS_COMPUTE_32F : c;
}

hipblasLtHandle_t lt_handle() {
  struct Handle {
    hipblasLtHandle_t value = nullptr;
    Handle() { check_lt(hipblasLtCreate(&value), "hipblasLtCreate"); }
    ~Handle() {
      if (value) hipblasLtDestroy(value);
    }
  };
  static const Handle shared;
  return shared.value;
}

hipblasHandle_t blas_handle() {
  thread_local struct Handle {
    hipblasHandle_t value = nullptr;
    Handle() { check_lt(hipblasCreate(&value), "hipblasCreate"); }
    ~Handle() {
      if (value) hipblasDestroy(value);
    }
  } shared;
  return shared.value;
}

bool select_algo(hipblasLtHandle_t lt, const Descs& d, std::size_t ws_bytes, hipblasLtMatmulAlgo_t& out) {
  PrefGuard pg;
  if (hipblasLtMatmulPreferenceCreate(&pg.pref) != HIPBLAS_STATUS_SUCCESS) return false;
  std::uint64_t ws = ws_bytes;
  hipblasLtMatmulPreferenceSetAttribute(pg.pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  hipblasLtMatmulHeuristicResult_t heur[k_max_heuristics]{};
  int found = 0;
  const hipblasStatus_t st =
      hipblasLtMatmulAlgoGetHeuristic(lt, d.op, d.w, d.x, d.y, d.y, pg.pref, k_max_heuristics, heur, &found);
  if (st != HIPBLAS_STATUS_SUCCESS || found <= 0) return false;
  for (int i = 0; i < found; ++i) {
    if (heur[i].state == HIPBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ws_bytes) {
      out = heur[i].algo;
      return true;
    }
  }
  return false;
}

bool build_lt(const DenseGemm& g, int w_rows, int w_cols, int x_rows, int x_cols, std::int64_t ldw, std::int64_t ldx,
              std::int64_t ldy, std::size_t ws_bytes, CachedEntry& e) {
  Descs& d = e.d;
  const hipblasComputeType_t compute = effective_compute(g.compute);
  const hipDataType scale_type = (compute == HIPBLAS_COMPUTE_16F) ? HIP_R_16F : HIP_R_32F;
  if (hipblasLtMatmulDescCreate(&d.op, compute, scale_type) != HIPBLAS_STATUS_SUCCESS) return false;
  const hipblasOperation_t op_w = g.trans_w ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const hipblasOperation_t op_x = g.trans_x ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  check_lt(hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_TRANSA, &op_w, sizeof(op_w)), "TRANSA");
  check_lt(hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_TRANSB, &op_x, sizeof(op_x)), "TRANSB");
  if (g.bias != nullptr) {
    const hipblasLtEpilogue_t epilogue = HIPBLASLT_EPILOGUE_BIAS;
    if (hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)) !=
            HIPBLAS_STATUS_SUCCESS ||
        hipblasLtMatmulDescSetAttribute(d.op, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &g.cd_type, sizeof(g.cd_type)) !=
            HIPBLAS_STATUS_SUCCESS)
      return false;
  }
  const auto make_layout = [&](hipblasLtMatrixLayout_t* out, hipDataType dtype, int rows, int cols, std::int64_t ld,
                               std::int64_t stride) {
    check_lt(hipblasLtMatrixLayoutCreate(out, dtype, rows, cols, ld), "hipblasLtMatrixLayoutCreate");
    if (g.batches > 1) {
      const int batches = g.batches;
      check_lt(hipblasLtMatrixLayoutSetAttribute(*out, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batches, sizeof(batches)),
               "BATCH_COUNT");
      check_lt(hipblasLtMatrixLayoutSetAttribute(*out, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride,
                                                 sizeof(stride)),
               "BATCH_OFFSET");
    }
  };
  make_layout(&d.w, g.ab_type, w_rows, w_cols, ldw, g.stride_w);
  make_layout(&d.x, g.ab_type, x_rows, x_cols, ldx, g.stride_x);
  make_layout(&d.y, g.cd_type, g.n, g.m, ldy, g.stride_y);
  return select_algo(lt_handle(), d, ws_bytes, e.algo);
}

// y[col j of n rows] += bias[row]; y is column-major n x m (ldy), batched by stride_y.
template <class T>
__global__ void add_bias_kernel(T* y, const T* bias, int n, int m, std::int64_t ldy, std::int64_t stride_y) {
  const std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= std::int64_t(n) * m) return;
  const int row = int(i % n), col = int(i / n);
  T* p = y + std::int64_t(blockIdx.y) * stride_y + std::int64_t(col) * ldy + row;
  *p = T(float(*p) + float(bias[row]));
}

void add_bias(const DenseGemm& g, std::int64_t ldy, hipStream_t stream) {
  const std::int64_t total = std::int64_t(g.n) * g.m;
  const dim3 grid(unsigned((total + 255) / 256), unsigned(g.batches));
  switch (g.cd_type) {
    case HIP_R_32F:
      add_bias_kernel<<<grid, 256, 0, stream>>>(static_cast<float*>(g.y), static_cast<const float*>(g.bias), g.n, g.m,
                                                ldy, g.stride_y);
      break;
    case HIP_R_16F:
      add_bias_kernel<<<grid, 256, 0, stream>>>(static_cast<__half*>(g.y), static_cast<const __half*>(g.bias), g.n,
                                                g.m, ldy, g.stride_y);
      break;
    case HIP_R_16BF:
      add_bias_kernel<<<grid, 256, 0, stream>>>(static_cast<__hip_bfloat16*>(g.y),
                                                static_cast<const __hip_bfloat16*>(g.bias), g.n, g.m, ldy, g.stride_y);
      break;
    default:
      throw std::runtime_error("dense_gemm: unsupported bias type on the hipBLAS fallback");
  }
  CUDA_CHECK(hipGetLastError());
}

bool run_blas(const DenseGemm& g, std::int64_t ldw, std::int64_t ldx, std::int64_t ldy, hipStream_t stream) {
  hipblasHandle_t h = blas_handle();
  if (hipblasSetStream(h, stream) != HIPBLAS_STATUS_SUCCESS) return false;
  const hipblasComputeType_t compute = effective_compute(g.compute);
  const __half alpha_h = __float2half_rn(g.alpha), beta_h = __float2half_rn(g.beta);
  const void* alpha = compute == HIPBLAS_COMPUTE_16F ? static_cast<const void*>(&alpha_h) : &g.alpha;
  const void* beta = compute == HIPBLAS_COMPUTE_16F ? static_cast<const void*>(&beta_h) : &g.beta;
  const hipblasStatus_t st = hipblasGemmStridedBatchedEx(
      h, g.trans_w ? HIPBLAS_OP_T : HIPBLAS_OP_N, g.trans_x ? HIPBLAS_OP_T : HIPBLAS_OP_N, g.n, g.m, g.k, alpha, g.w,
      g.ab_type, int(ldw), g.stride_w, g.x, g.ab_type, int(ldx), g.stride_x, beta, g.y, g.cd_type, int(ldy), g.stride_y,
      g.batches, compute, HIPBLAS_GEMM_DEFAULT);
  if (st != HIPBLAS_STATUS_SUCCESS) return false;
  if (g.bias != nullptr) add_bias(g, ldy, stream);
  return true;
}

}

std::size_t device_l2_bytes(int dev) {
  if (dev < 0 && hipGetDevice(&dev) != hipSuccess) { (void)hipGetLastError(); return 0; }
  static std::atomic<std::size_t> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const std::size_t hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int l2 = 0;
  if (hipDeviceGetAttribute(&l2, hipDeviceAttributeL2CacheSize, dev) != hipSuccess) {
    (void)hipGetLastError();
    return 0;
  }
  const std::size_t bytes = l2 > 0 ? std::size_t(l2) : 0;
  if (dev >= 0 && dev < 64) cache[dev].store(bytes, std::memory_order_relaxed);
  return bytes;
}

// The compute capability through tela_hip_device_attribute (reported as 8.6, see tela_hip/runtime.h), as blas.cpp.
int device_sm(int dev) {
  if (dev < 0) CUDA_CHECK(hipGetDevice(&dev));
  static std::atomic<int> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const int hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int major = 0, minor = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  const int sm = major * 10 + minor;
  if (dev >= 0 && dev < 64) cache[dev].store(sm, std::memory_order_relaxed);
  return sm;
}

// LDS per workgroup (64 KB on RDNA), as blas.cpp.
int device_smem_optin_bytes(int dev) {
  if (dev < 0) CUDA_CHECK(hipGetDevice(&dev));
  static std::atomic<int> cache[64]{};
  if (dev >= 0 && dev < 64) {
    const int hit = cache[dev].load(std::memory_order_relaxed);
    if (hit != 0) return hit;
  }
  int bytes = 0;
  CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  if (dev >= 0 && dev < 64) cache[dev].store(bytes, std::memory_order_relaxed);
  return bytes;
}

namespace {

// hipBLASLt (ROCm 7.2, gfx1201) tiles m, its N dimension, into at most 65536 workgroups: rows past 65536 x the
// macro tile come out wrong (2^20 for n <= 16 with 16-row tiles, 2^22 for n = 128 with 64-row tiles), with no
// error. cuBLASLt has no such cap, so try_dense_gemm splits m into chunks of 65536 rows, within the cap for any
// tile height; each chunk is a separate call on the same stream, and rows are independent.
constexpr int k_max_gemm_rows = 1 << 16;

std::size_t dtype_bytes(hipDataType t) {
  switch (t) {
    case HIP_R_8I:
    case HIP_R_8U:
      return 1;
    case HIP_R_16F:
    case HIP_R_16BF:
      return 2;
    case HIP_R_32F:
    case HIP_R_32I:
      return 4;
    case HIP_R_64F:
      return 8;
    default:
      throw std::runtime_error("dense_gemm: unsupported data type " + std::to_string(int(t)));
  }
}

bool try_dense_gemm_rows(const DenseGemm& g, hipStream_t stream) {
  if (g.m == 0 || g.n == 0 || g.k == 0) return true;

  const int w_rows = g.trans_w ? g.k : g.n;
  const int w_cols = g.trans_w ? g.n : g.k;
  const int x_rows = g.trans_x ? g.m : g.k;
  const int x_cols = g.trans_x ? g.k : g.m;
  const std::int64_t ldw = g.ldw > 0 ? g.ldw : w_rows;
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : x_rows;
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;

  int device = 0;
  CUDA_CHECK(hipGetDevice(&device));
  const std::size_t ws_bytes = g.workspace != nullptr ? g.workspace_bytes : 0;
  const AlgoKey key{device,         g.m,       g.n,       g.k,      g.batches,        ldw,
                    ldx,            ldy,       g.stride_w, g.stride_x, g.stride_y, int(g.ab_type), int(g.cd_type),
                    int(g.compute), ws_bytes,  g.trans_w, g.trans_x, g.bias != nullptr, g.beta != 0.f};

  thread_local std::unordered_map<AlgoKey, std::unique_ptr<CachedEntry>, AlgoKeyHash> algo_cache;
  CachedEntry* entry = nullptr;
  if (const auto it = algo_cache.find(key); it != algo_cache.end()) {
    entry = it->second.get();
  } else {
    auto created = std::make_unique<CachedEntry>();
    created->backend =
        build_lt(g, w_rows, w_cols, x_rows, x_cols, ldw, ldx, ldy, ws_bytes, *created) ? Backend::lt : Backend::blas;
    if (algo_cache.size() >= k_max_cached_algos) algo_cache.clear();
    entry = created.get();
    algo_cache.emplace(key, std::move(created));
  }

  if (entry->backend == Backend::blas) return run_blas(g, ldw, ldx, ldy, stream);

  if (g.bias != nullptr) {
    check_lt(hipblasLtMatmulDescSetAttribute(entry->d.op, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &g.bias, sizeof(g.bias)),
             "BIAS_POINTER");
  }
  const hipblasComputeType_t compute = effective_compute(g.compute);
  const __half alpha_h = __float2half_rn(g.alpha);
  const __half beta_h = __float2half_rn(g.beta);
  const void* alpha_ptr =
      (compute == HIPBLAS_COMPUTE_16F) ? static_cast<const void*>(&alpha_h) : static_cast<const void*>(&g.alpha);
  const void* beta_ptr =
      (compute == HIPBLAS_COMPUTE_16F) ? static_cast<const void*>(&beta_h) : static_cast<const void*>(&g.beta);
  check_lt(hipblasLtMatmul(lt_handle(), entry->d.op, alpha_ptr, g.w, entry->d.w, g.x, entry->d.x, beta_ptr, g.y,
                           entry->d.y, g.y, entry->d.y, &entry->algo, g.workspace, ws_bytes, stream),
           "hipblasLtMatmul");
  return true;
}

}

bool try_dense_gemm(const DenseGemm& g, hipStream_t stream) {
  if (g.m <= k_max_gemm_rows) return try_dense_gemm_rows(g, stream);
  // Row r of x starts r elements in (trans_x: x is m x k) or r * ldx (x is k x m); row r of y starts r * ldy.
  const std::int64_t ldx = g.ldx > 0 ? g.ldx : (g.trans_x ? g.m : g.k);
  const std::int64_t ldy = g.ldy > 0 ? g.ldy : g.n;
  const std::size_t x_row = (g.trans_x ? 1 : std::size_t(ldx)) * dtype_bytes(g.ab_type);
  const std::size_t y_row = std::size_t(ldy) * dtype_bytes(g.cd_type);
  for (int r0 = 0; r0 < g.m; r0 += k_max_gemm_rows) {
    DenseGemm c = g;
    c.m = std::min(k_max_gemm_rows, g.m - r0);
    c.ldx = ldx;
    c.ldy = ldy;
    c.x = static_cast<const char*>(g.x) + std::size_t(r0) * x_row;
    c.y = static_cast<char*>(g.y) + std::size_t(r0) * y_row;
    if (!try_dense_gemm_rows(c, stream)) {
      if (r0 == 0) return false;
      throw std::runtime_error("dense_gemm: no algorithm for a row chunk after earlier chunks ran");
    }
  }
  return true;
}

void dense_gemm(const DenseGemm& g, hipStream_t stream) {
  if (!try_dense_gemm(g, stream))
    throw std::runtime_error("dense_gemm: no hipBLASLt/hipBLAS algorithm for " + std::to_string(g.m) + " x " +
                             std::to_string(g.n) + " x " + std::to_string(g.k) + " (ab " +
                             std::to_string(int(g.ab_type)) + ", cd " + std::to_string(int(g.cd_type)) +
                             ", compute " + std::to_string(int(g.compute)) + ", ld " + std::to_string(g.ldw) +
                             "/" + std::to_string(g.ldx) + "/" + std::to_string(g.ldy) + ", trans " +
                             std::to_string(int(g.trans_w)) + std::to_string(int(g.trans_x)) + ", batches " +
                             std::to_string(g.batches) + ", align " + std::to_string(g.min_align) + ", bias " +
                             std::to_string(g.bias != nullptr) + ", beta " + std::to_string(g.beta) + ")");
}

void sgemm_rm(bool trans_a, bool trans_b, int m, int n, int k, float alpha, const float* a, int lda, const float* b,
              int ldb, float beta, float* c, int ldc, bool use_tf32, void* ws, std::size_t ws_bytes,
              hipStream_t stream) {
  dense_gemm(DenseGemm{.w = b,
                       .x = a,
                       .y = c,
                       .m = m,
                       .n = n,
                       .k = k,
                       .ab_type = HIP_R_32F,
                       .cd_type = HIP_R_32F,
                       .compute = use_tf32 ? HIPBLAS_COMPUTE_32F_FAST_TF32 : HIPBLAS_COMPUTE_32F,
                       .ldx = lda,
                       .ldy = ldc,
                       .alpha = alpha,
                       .beta = beta,
                       .workspace = ws,
                       .workspace_bytes = ws_bytes,
                       .ldw = ldb,
                       .trans_w = trans_b,
                       .trans_x = trans_a},
             stream);
}

}
