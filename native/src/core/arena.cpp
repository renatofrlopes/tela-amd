#include "core/arena.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

#include "core/check.h"
#include "core/math.h"

namespace tela {
namespace {

bool is_overlapping(const Slot& a, const Slot& b) { return a.first <= b.last && b.first <= a.last; }

}

namespace arena {

Placement pack_slots(std::span<const Slot> slots, std::size_t align_bytes) {
  if (!is_pow2(align_bytes))
    throw std::invalid_argument("arena::pack_slots: alignment must be a power of two");
  for (const Slot& slot : slots)
    if (slot.first > slot.last) throw std::invalid_argument("arena::pack_slots: a slot ends before it starts");

  auto align_checked = [&](std::size_t value) {
    if (value > std::numeric_limits<std::size_t>::max() - (align_bytes - 1))
      throw std::overflow_error("arena::pack_slots: offset overflow");
    return (value + (align_bytes - 1)) & ~(align_bytes - 1);
  };

  std::vector<std::size_t> order(slots.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) {
    return slots[a].bytes != slots[b].bytes ? slots[a].bytes > slots[b].bytes : slots[a].first < slots[b].first;
  });

  Placement result;
  result.offsets.assign(slots.size(), 0);
  std::vector<std::size_t> placed;
  placed.reserve(slots.size());
  std::vector<std::size_t> rivals;
  rivals.reserve(slots.size());
  for (std::size_t i : order) {
    rivals.clear();
    for (std::size_t j : placed)
      if (is_overlapping(slots[i], slots[j])) rivals.push_back(j);
    std::sort(rivals.begin(), rivals.end(), [&](std::size_t a, std::size_t b) { return result.offsets[a] < result.offsets[b]; });
    std::size_t offset = 0;
    for (std::size_t j : rivals) {
      const std::size_t aligned = align_checked(offset);
      if (slots[i].bytes <= result.offsets[j] && aligned <= result.offsets[j] - slots[i].bytes) break;
      offset = std::max(offset, result.offsets[j] + slots[j].bytes);
    }
    offset = align_checked(offset);
    if (slots[i].bytes > std::numeric_limits<std::size_t>::max() - offset)
      throw std::overflow_error("arena::pack_slots: size overflow");
    result.offsets[i] = offset;
    result.peak = std::max(result.peak, offset + slots[i].bytes);
    placed.push_back(i);
  }
  return result;
}

}

Arena::~Arena() noexcept { release(); }

void Arena::resize(std::size_t bytes) {
  if (!try_resize(bytes)) CUDA_CHECK(cudaErrorMemoryAllocation);
}

#if defined(TELA_HIP)
// tela-rocm: under WDDM, one hipMalloc of a few GB lands in system memory once VRAM fragments, and kernels then
// read it at PCIe speed. The arena reserves one virtual range and backs it with 64 MiB pieces that fit VRAM holes.
namespace {
constexpr std::size_t k_piece_bytes = std::size_t(64) << 20;
}

bool Arena::try_resize(std::size_t bytes) {
  if (bytes == capacity_) return true;
  release();
  if (bytes == 0) return true;
  int device = 0;
  CUDA_CHECK(hipGetDevice(&device));
  hipMemAllocationProp prop{};
  prop.type = hipMemAllocationTypePinned;
  prop.location.type = hipMemLocationTypeDevice;
  prop.location.id = device;
  const std::size_t reserved = round_up(bytes, k_piece_bytes);
  void* va = nullptr;
  CUDA_CHECK(hipMemAddressReserve(&va, reserved, k_piece_bytes, nullptr, 0));
  base_ = static_cast<std::byte*>(va);
  pieces_.reserve(reserved / k_piece_bytes);
  for (std::size_t off = 0; off < reserved; off += k_piece_bytes) {
    hipMemGenericAllocationHandle_t piece = nullptr;
    hipError_t err = hipMemCreate(&piece, k_piece_bytes, &prop, 0);
    if (err == hipErrorOutOfMemory) {
      (void)hipGetLastError();
      capacity_ = reserved;
      release();
      return false;
    }
    if (err == hipSuccess) {
      err = hipMemMap(base_ + off, k_piece_bytes, 0, piece, 0);
      if (err != hipSuccess) (void)hipMemRelease(piece);
    }
    if (err != hipSuccess) {
      capacity_ = reserved;
      release();
      CUDA_CHECK(err);
    }
    pieces_.push_back(piece);
  }
  hipMemAccessDesc access{};
  access.location = prop.location;
  access.flags = hipMemAccessFlagsProtReadWrite;
  CUDA_CHECK(hipMemSetAccess(base_, reserved, &access, 1));
  capacity_ = bytes;
  return true;
}

void Arena::release() noexcept {
  if (base_ != nullptr) {
    (void)hipDeviceSynchronize();  // teardown only: unmapping does not wait for in-flight kernels
    for (std::size_t i = 0; i < pieces_.size(); ++i) {
      (void)hipMemUnmap(base_ + i * k_piece_bytes, k_piece_bytes);
      (void)hipMemRelease(static_cast<hipMemGenericAllocationHandle_t>(pieces_[i]));
    }
    (void)hipMemAddressFree(base_, round_up(capacity_, k_piece_bytes));
  }
  pieces_.clear();
  base_ = nullptr;
  capacity_ = 0;
}
#else
bool Arena::try_resize(std::size_t bytes) {
  if (bytes == capacity_) return true;
  release();
  if (bytes == 0) return true;
  void* memory = nullptr;
  const cudaError_t err = cudaMalloc(&memory, bytes);
  if (err != cudaSuccess) {
    if (err == cudaErrorMemoryAllocation) {
      (void)cudaGetLastError();
      return false;
    }
    CUDA_CHECK(err);
  }
  base_ = static_cast<std::byte*>(memory);
  capacity_ = bytes;
  return true;
}

void Arena::release() noexcept {
  if (base_ != nullptr) (void)cudaFree(base_);
  base_ = nullptr;
  capacity_ = 0;
}
#endif

}
