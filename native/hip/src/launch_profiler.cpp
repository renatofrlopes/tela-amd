// tela-rocm (new file): opt-in per-kernel GPU timer for the HIP build.
//
// The Windows HIP SDK ships no command-line profiler (no rocprof), so this replaces hipLaunchKernel, which
// every tela <<<>>> launch calls, with a version that brackets the launch with GPU events when
// TELA_HIP_PROFILE=<file> is set. With the variable unset, the only cost is one branch per launch.
// At exit it writes one TSV row per kernel (total ms, launches, mean us, mangled name), sorted by total time.
// Kernels launched inside hipBLASLt/hipBLAS go through hipModuleLaunchKernel and are not counted; the report
// header gives wall time and counted GPU time so that gap is visible.
#include <hip/hip_runtime.h>

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using LaunchFn = hipError_t (*)(const void*, dim3, dim3, void**, std::size_t, hipStream_t);

using NameFn = const char* (*)(const void*, hipStream_t);

HMODULE hip_dll() {
  static const HMODULE dll = LoadLibraryW(L"amdhip64_7.dll");
  return dll;
}

LaunchFn real_launch() {
  static const LaunchFn fn = reinterpret_cast<LaunchFn>(GetProcAddress(hip_dll(), "hipLaunchKernel"));
  return fn;
}

// amdhip64_7.dll exports hipKernelNameRefByPtr, but the SDK's import library does not list it.
const char* kernel_name(const void* fn, hipStream_t stream) {
  static const NameFn name_of = reinterpret_cast<NameFn>(GetProcAddress(hip_dll(), "hipKernelNameRefByPtr"));
  const char* name = name_of != nullptr ? name_of(fn, stream) : nullptr;
  return name != nullptr ? name : "?";
}

class Profiler {
 public:
  Profiler() {
    const char* path = std::getenv("TELA_HIP_PROFILE");
    if (path != nullptr && path[0] != '\0') path_ = path;
    t0_ = std::chrono::steady_clock::now();
  }
  Profiler(const Profiler&) = delete;
  Profiler& operator=(const Profiler&) = delete;
  ~Profiler() { report(); }

  bool on() const { return !path_.empty(); }

  hipError_t launch(const void* fn, dim3 grid, dim3 block, void** args, std::size_t smem, hipStream_t stream) {
    hipStreamCaptureStatus capture = hipStreamCaptureStatusNone;
    if (hipStreamIsCapturing(stream, &capture) != hipSuccess || capture != hipStreamCaptureStatusNone)
      return real_launch()(fn, grid, block, args, smem, stream);
    std::lock_guard lock(mu_);
    Stat& st = stats_[fn];
    if (st.name.empty()) {
      st.name = kernel_name(fn, stream);
    }
    const hipEvent_t a = take(), b = take();
    hipEventRecord(a, stream);
    const hipError_t err = real_launch()(fn, grid, block, args, smem, stream);
    hipEventRecord(b, stream);
    pending_.push_back({fn, a, b});
    if (pending_.size() > kMaxPending) drain(kMaxPending / 2);
    return err;
  }

 private:
  struct Stat {
    std::string name;
    double ms = 0.0;
    std::uint64_t launches = 0;
  };
  struct Pending {
    const void* fn;
    hipEvent_t a, b;
  };
  static constexpr std::size_t kMaxPending = 4096;

  hipEvent_t take() {
    if (!free_.empty()) {
      const hipEvent_t e = free_.back();
      free_.pop_back();
      return e;
    }
    hipEvent_t e = nullptr;
    hipEventCreate(&e);
    return e;
  }

  void drain(std::size_t keep) {
    while (pending_.size() > keep) {
      const Pending p = pending_.front();
      pending_.pop_front();
      float ms = 0.0f;
      if (hipEventSynchronize(p.b) == hipSuccess && hipEventElapsedTime(&ms, p.a, p.b) == hipSuccess) {
        Stat& st = stats_[p.fn];
        st.ms += ms;
        ++st.launches;
      }
      free_.push_back(p.a);
      free_.push_back(p.b);
    }
  }

  void report() {
    if (!on()) return;
    std::lock_guard lock(mu_);
    drain(0);
    const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    std::vector<const Stat*> rows;
    double total_ms = 0.0;
    std::uint64_t launches = 0;
    for (const auto& [fn, st] : stats_) {
      if (st.launches == 0) continue;
      rows.push_back(&st);
      total_ms += st.ms;
      launches += st.launches;
    }
    std::sort(rows.begin(), rows.end(), [](const Stat* x, const Stat* y) { return x->ms > y->ms; });
    std::FILE* f = std::fopen(path_.c_str(), "w");
    if (f == nullptr) return;
    std::fprintf(f, "# wall_s=%.3f kernel_s=%.3f launches=%llu kernels=%zu\n", wall_s, total_ms / 1000.0,
                 static_cast<unsigned long long>(launches), rows.size());
    std::fprintf(f, "total_ms\tlaunches\tmean_us\tpct\tname\n");
    for (const Stat* st : rows)
      std::fprintf(f, "%.3f\t%llu\t%.2f\t%.2f\t%s\n", st->ms, static_cast<unsigned long long>(st->launches),
                   1000.0 * st->ms / double(st->launches), 100.0 * st->ms / total_ms, st->name.c_str());
    std::fclose(f);
  }

  std::string path_;
  std::chrono::steady_clock::time_point t0_;
  std::mutex mu_;
  std::vector<hipEvent_t> free_;
  std::deque<Pending> pending_;
  std::unordered_map<const void*, Stat> stats_;
};

Profiler& profiler() {
  static Profiler p;
  return p;
}

}  // namespace

extern "C" hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks, dim3 dimBlocks, void** args,
                                      std::size_t sharedMemBytes, hipStream_t stream) {
  Profiler& p = profiler();
  if (!p.on()) return real_launch()(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
  return p.launch(function_address, numBlocks, dimBlocks, args, sharedMemBytes, stream);
}
