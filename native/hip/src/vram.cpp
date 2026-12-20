// tela-rocm (new file): free device memory as CUDA reports it, net of every process's VRAM.
//
// hipMemGetInfo on Windows counts only this process's allocations. The desktop and other apps can hold
// gigabytes of the same card, and WDDM places an allocation that does not fit in VRAM in system memory
// without an error. GPU reads of it then run at PCIe speed (~55 GB/s on an RX 9070 against ~600 GB/s).
// cudaMemGetInfo includes other processes, so tela's VRAM planner relies on that. Here free is capped
// by the device's local (non-aperture) WDDM segments: commit limit minus bytes resident, all processes.
#include "tela_hip/runtime.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <mutex>

#if defined(_WIN32)
#include <windows.h>
#include <winternl.h>  // NTSTATUS, which WIN32_LEAN_AND_MEAN leaves out
#include <d3dkmthk.h>
#endif

namespace tela_hip {
namespace {

#if defined(_WIN32)
constexpr int k_max_devices = 16;

struct Adapter {
  LUID luid{};
  bool has_luid = false;
};

// The LUID of a device never changes; hipGetDeviceProperties is too slow to repeat on every query.
const Adapter& adapter(int device) {
  static std::array<Adapter, k_max_devices> adapters{};
  static std::array<std::once_flag, k_max_devices> once{};
  std::call_once(once[device], [device] {
    hipDeviceProp_t prop{};
    if (hipGetDeviceProperties(&prop, device) != hipSuccess) return;
    std::memcpy(&adapters[device].luid, prop.luid, sizeof(LUID));
    adapters[device].has_luid = adapters[device].luid.LowPart != 0 || adapters[device].luid.HighPart != 0;
  });
  return adapters[device];
}

// ROCclr keeps freed device allocations (about 2 GB) in a reuse cache that stays resident in VRAM, and a
// new allocation of a different size does not draw from it: after tela parks weights to make room, the
// room is not there and the next allocation lands in system memory. Turn the cache off unless the user
// set it. This runs before main, ahead of the first HIP call, which is when ROCclr reads its flags.
[[maybe_unused]] const bool resource_cache_off = [] {
  if (std::getenv("GPU_RESOURCE_CACHE_SIZE") == nullptr) _putenv_s("GPU_RESOURCE_CACHE_SIZE", "0");
  return true;
}();

// Bytes of the adapter's local segments that no process holds resident; false if WDDM cannot say.
bool local_free_bytes(LUID luid, std::size_t& free_bytes) {
  D3DKMT_QUERYSTATISTICS query{};
  query.Type = D3DKMT_QUERYSTATISTICS_ADAPTER;
  query.AdapterLuid = luid;
  if (D3DKMTQueryStatistics(&query) != 0) return false;
  unsigned long long limit = 0, resident = 0;
  for (ULONG id = 0; id < query.QueryResult.AdapterInformation.NbSegments; ++id) {
    D3DKMT_QUERYSTATISTICS segment{};
    segment.Type = D3DKMT_QUERYSTATISTICS_SEGMENT;
    segment.AdapterLuid = luid;
    segment.QuerySegment.SegmentId = id;
    if (D3DKMTQueryStatistics(&segment) != 0) return false;
    const auto& info = segment.QueryResult.SegmentInformation;
    if (info.Aperture) continue;  // system-memory segments
    limit += info.CommitLimit;
    resident += info.BytesResident;
  }
  if (limit == 0) return false;
  free_bytes = std::size_t(limit > resident ? limit - resident : 0);
  return true;
}
#endif

}  // namespace

hipError_t mem_get_info(std::size_t* free, std::size_t* total) {
  const hipError_t error = hipMemGetInfo(free, total);
  if (error != hipSuccess) return error;
#if defined(_WIN32)
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= k_max_devices) return hipSuccess;
  const Adapter& a = adapter(device);
  std::size_t local_free = 0;
  if (a.has_luid && local_free_bytes(a.luid, local_free)) *free = std::min(*free, local_free);
#endif
  return hipSuccess;
}

}  // namespace tela_hip
