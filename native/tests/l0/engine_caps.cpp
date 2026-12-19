#include "check.h"
#include "gpu/profile.h"
#include "tela/engine.h"
#include "test_gpu_utils.h"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

using namespace tela;

namespace {

std::vector<tela_cap> read_caps(const tela_engine* e) {
  const int total = tela_caps(e, nullptr, 0);
  std::vector<tela_cap> caps(static_cast<std::size_t>(total));
  check::require(tela_caps(e, caps.data(), total) == total, "tela_caps total changed between calls");
  return caps;
}

std::filesystem::path checkpoint_path() {
  return std::filesystem::path(tela::os::env_var("TELA_MODELS")) / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors";
}

const tela_cap* find(const std::vector<tela_cap>& caps, const char* part, const char* value) {
  for (const tela_cap& c : caps)
    if (!std::strcmp(c.part, part) && !std::strcmp(c.value, value)) return &c;
  return nullptr;
}

void test_caps_cover_all_parts(const tela_engine* e) {
  const std::vector<tela_cap> caps = read_caps(e);
  std::set<std::string> parts;
  for (const tela_cap& c : caps) parts.insert(c.part);
  for (const char* part : {"dit", "text", "vae-video-dec", "attn-dense", "attn-sparse"})
    check::require(parts.count(part) == 1, std::string("no capability entry for part ") + part);
  const tela_cap* w4a8 = find(caps, "dit", "w4a8");
  check::require(w4a8 && w4a8->supported, "dit=w4a8 must be supported");
}

void test_caps_reason_when_unsupported(const tela_engine* e) {
  const std::vector<tela_cap> caps = read_caps(e);
  for (const tela_cap& c : caps) {
    check::require(c.reason != nullptr, "reason must not be NULL");
    check::require(c.supported || *c.reason, std::string(c.part) + "=" + c.value + " unsupported without a reason");
    check::require(!c.supported || !*c.reason, std::string(c.part) + "=" + c.value + " supported with a reason");
  }
  if (gpu::read(0).cc < 120) {
    const tela_cap* nv = find(caps, "dit", "nvfp4");
    const tela_cap* fp4 = find(caps, "attn-dense", "fp4");
    check::require(nv && !nv->supported, "dit=nvfp4 must be unsupported below sm_120");
    check::require(fp4 && !fp4->supported, "attn-dense=fp4 must be unsupported below sm_120");
  }
}

void test_vram_held_nonzero_after_open(const tela_engine* e) {
  const std::size_t held = tela_vram_held(e);
  std::size_t free_bytes = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total));
  check::require(held > 0, "tela_vram_held is zero after open");
  const std::size_t dit_file = std::filesystem::file_size(checkpoint_path());
  std::fprintf(stderr, "held=%zu dit_file=%zu\n", held, dit_file);
  check::require(held >= dit_file / 10 * 8, "tela_vram_held is below the DiT checkpoint's resident size");
  check::require(held < total, "tela_vram_held exceeds device total");
  check::require(tela_vram_held(nullptr) == 0, "tela_vram_held(NULL) must be 0");
}

void test_preload_codecs_held() {
  const char* options[] = {"checkpoint=minimax-h3-ref2va-int4.safetensors", "preload-codecs=on"};
  std::size_t free_before = 0, total = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
  tela_engine* e = tela_open(options, 2);
  if (!e) throw check::Skip{std::string("cannot open engine: ") + tela_error(nullptr)};
  std::size_t free_after = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
  const std::size_t held = tela_vram_held(e);
  std::fprintf(stderr, "preload held=%zu device_used_delta=%zu\n", held, free_before - free_after);
  tela_close(e);
  // The text encoder (about 14.7 GB) and VAEs stay in pinned host RAM and borrow device memory per call, so
  // preloading them must not hide device bytes outside the count: the card's own delta must match held.
  const std::size_t gap = free_before - free_after > held ? free_before - free_after - held : 0;
  check::require(gap < (std::size_t(1) << 30), "device memory used after preload is not accounted for by tela_vram_held");
}

}

int main() {
  return test_gpu::run("engine_caps", [] {
    // The engine loads weights on open, so it needs a checkpoint; skip when none is installed.
    const char* options[] = {"checkpoint=minimax-h3-ref2va-int4.safetensors"};
    tela_engine* e = tela_open(options, 1);
    if (!e) throw check::Skip{std::string("cannot open engine: ") + tela_error(nullptr)};
    try {
      test_caps_cover_all_parts(e);
      test_caps_reason_when_unsupported(e);
      test_vram_held_nonzero_after_open(e);
    } catch (...) {
      tela_close(e);
      throw;
    }
    tela_close(e);
    test_preload_codecs_held();
  });
}
