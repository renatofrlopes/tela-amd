#include "studio_hub.h"

#include "core/check.h"
#include "preview.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace tela::cli::studio {
namespace {

const char* phase_name(Phase p) {
  switch (p) {
    case Phase::idle: return "idle";
    case Phase::starting: return "starting";
    case Phase::waiting: return "waiting";
    case Phase::encoding: return "encoding";
    case Phase::sampling: return "sampling";
    case Phase::decoding: return "decoding";
    case Phase::done: return "done";
    case Phase::failed: return "failed";
  }
  return "idle";
}

std::uint64_t to_mb(std::size_t bytes) { return std::uint64_t(bytes) >> 20; }

void place_tile(const std::uint8_t* src, int src_w, int src_h, int tile_w, int tile_h, int col, int count,
                std::vector<std::uint8_t>& strip) {
  std::vector<std::uint8_t> tile(std::size_t(tile_w) * tile_h * 3);
  resize_rgb(src, src_w, src_h, tile.data(), tile_w, tile_h);
  const std::size_t row_bytes = std::size_t(tile_w) * 3, strip_row = row_bytes * std::size_t(count);
  for (int y = 0; y < tile_h; ++y)
    std::memcpy(strip.data() + std::size_t(y) * strip_row + std::size_t(col) * row_bytes,
                tile.data() + std::size_t(y) * row_bytes, row_bytes);
}

}

Hub::Hub(std::chrono::milliseconds watch_window) : window_(watch_window) {}

void Hub::touch() {
  std::lock_guard<std::mutex> lock(mu_);
  touched_ = Clock::now(), has_touched_ = true;
}

bool Hub::watching() const {
  std::lock_guard<std::mutex> lock(mu_);
  return has_touched_ && Clock::now() - touched_ < window_;
}

void Hub::begin(std::string output_name) {
  std::lock_guard<std::mutex> lock(mu_);
  phase_ = Phase::starting, is_studio_ = true;
  output_ = std::move(output_name), error_.clear();
  peak_bytes_ = 0;
  step_ = steps_ = block_ = blocks_ = 0;
  stage_ms_ = 0.0, encode_ms_ = dit_ms_ = decode_ms_ = -1.0;
}

void Hub::finish(const std::string& out_path) {
  std::lock_guard<std::mutex> lock(mu_);
  phase_ = Phase::done, is_studio_ = false;
  if (!out_path.empty()) output_ = out_path;
}

void Hub::fail(std::string message) {
  std::lock_guard<std::mutex> lock(mu_);
  phase_ = Phase::failed, is_studio_ = false;
  error_ = std::move(message);
}

void Hub::reloading(bool on) {
  std::lock_guard<std::mutex> lock(mu_);
  is_reloading_ = on;
}

void Hub::wait() {
  std::lock_guard<std::mutex> lock(mu_);
  if (is_studio_) phase_ = Phase::waiting;
}

void Hub::run(bool is_studio) {
  std::lock_guard<std::mutex> lock(mu_);
  owner_ = is_studio ? Owner::studio : Owner::agent;
  agent_phase_ = Phase::idle;
  if (is_studio && is_studio_) phase_ = Phase::starting;
  step_ = steps_ = block_ = blocks_ = 0;
  resident_blocks_ = total_blocks_ = 0;  // the page's "this render" box must not show the previous render's
  stage_ms_ = 0.0, encode_ms_ = dit_ms_ = decode_ms_ = -1.0;
  peak_bytes_ = 0;
}

void Hub::release() {
  std::lock_guard<std::mutex> lock(mu_);
  owner_ = Owner::none;
}

void Hub::peak(std::size_t bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  peak_bytes_ = bytes;
}

void Hub::sample(std::size_t held) {
  std::lock_guard<std::mutex> lock(mu_);
  peak_bytes_ = std::max(peak_bytes_, held);
}

Turn::Turn(std::mutex& render_mu, Hub* hub, bool is_studio) : lock_(render_mu, std::try_to_lock), hub_(hub) {
  if (!lock_.owns_lock()) {
    if (hub_ && is_studio) hub_->wait();
    lock_.lock();
  }
  if (hub_) hub_->run(is_studio);
}

Turn::~Turn() {
  if (hub_) hub_->release();
}

void Hub::store_tiles(int tile_w, int tile_h, int count, std::vector<std::uint8_t> rgb) {
  std::lock_guard<std::mutex> lock(mu_);
  frame_.seq += 1;
  frame_.width = tile_w, frame_.height = tile_h, frame_.count = count;
  frame_.rgb = std::move(rgb);
}

void Hub::preview_latent(const tela_progress_event& ev) {
  const std::vector<int> keys = select_keyframe_indices(ev.video_t);
  const int count = int(keys.size());
  const std::size_t hw = std::size_t(ev.video_h) * std::size_t(ev.video_w), slice = 24u * hw;
  std::vector<float> host;
  if (ev.is_device) {
    if (!watching()) return;
    host.resize(std::size_t(count) * slice);
    const auto stream = static_cast<cudaStream_t>(ev.cuda_stream);
    const std::size_t hw_bytes = hw * sizeof(float);
    for (int i = 0; i < count; ++i)
      CUDA_CHECK(cudaMemcpy2DAsync(host.data() + std::size_t(i) * slice, hw_bytes,
                                   ev.denoised + std::size_t(keys[std::size_t(i)]) * hw,
                                   std::size_t(ev.video_t) * hw_bytes, hw_bytes, 24, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  const auto [tile_w, tile_h] = kitty_preview_size(ev.video_w, ev.video_h);  // 256 px long edge
  std::vector<std::uint8_t> strip(std::size_t(tile_w) * tile_h * 3 * std::size_t(count));
  std::vector<std::uint8_t> full(hw * 3);
  const std::size_t stride = std::size_t(ev.video_t) * hw;
  std::vector<float> gather;
  for (int i = 0; i < count; ++i) {
    const float* z = nullptr;
    if (ev.is_device) {
      z = host.data() + std::size_t(i) * slice;
    } else {
      gather.resize(slice);
      for (int c = 0; c < 24; ++c)
        std::memcpy(gather.data() + std::size_t(c) * hw, ev.denoised + std::size_t(c) * stride + std::size_t(keys[std::size_t(i)]) * hw,
                    hw * sizeof(float));
      z = gather.data();
    }
    project_latent_rgb(z, ev.video_h, ev.video_w, full.data());
    place_tile(full.data(), ev.video_w, ev.video_h, tile_w, tile_h, i, count, strip);
  }
  store_tiles(tile_w, tile_h, count, std::move(strip));
}

void Hub::observe(const tela_progress_event& ev) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    const bool is_agent = owner_ == Owner::agent;
    Phase next = Phase::idle;
    switch (ev.stage) {
      case TELA_STAGE_ENCODE_START: next = Phase::encoding; break;
      case TELA_STAGE_SAMPLE_START: next = Phase::sampling; break;
      case TELA_STAGE_DECODE_START: next = Phase::decoding; break;
      case TELA_STAGE_DONE: if (is_agent || !is_studio_) next = Phase::done; break;  // studio: finish() once on disk
      default: break;
    }
    if (next != Phase::idle) {
      if (is_agent) agent_phase_ = next;
      if (!(is_agent && is_studio_)) phase_ = next;  // an agent's events never move a pending studio render
    }
    if (ev.steps > 0) step_ = ev.step, steps_ = ev.steps;
    if (ev.blocks > 0) block_ = ev.block, blocks_ = ev.blocks;
    if (ev.total_blocks > 0) resident_blocks_ = ev.resident_blocks, total_blocks_ = ev.total_blocks;
    if (ev.gpu_name) gpu_name_ = ev.gpu_name;
    if (ev.quant) quant_ = ev.quant;
    cc_ = ev.cc ? ev.cc : cc_;
    if (ev.stage == TELA_STAGE_SAMPLE_START || ev.stage == TELA_STAGE_BLOCK || ev.stage == TELA_STAGE_STEP_X0)
      is_spark_ = ev.is_spark != 0, spark_topk_ = ev.spark_topk;
    stage_ms_ = ev.stage_ms;
    if (ev.encode_ms >= 0.0) encode_ms_ = ev.encode_ms;
    if (ev.dit_ms >= 0.0) dit_ms_ = ev.dit_ms;
    if (ev.decode_ms >= 0.0) decode_ms_ = ev.decode_ms;
  }
  if (ev.stage == TELA_STAGE_STEP_X0 && ev.denoised && ev.video_t > 0 && ev.video_h > 0 && ev.video_w > 0) {
    preview_latent(ev);
  } else if (ev.stage == TELA_STAGE_DECODE_DONE && ev.decoded_rgb && ev.decoded_w > 0 && ev.decoded_h > 0) {
    const auto [tile_w, tile_h] = kitty_preview_size(ev.decoded_w, ev.decoded_h);
    std::vector<std::uint8_t> strip(std::size_t(tile_w) * tile_h * 3);
    place_tile(ev.decoded_rgb, ev.decoded_w, ev.decoded_h, tile_w, tile_h, 0, 1, strip);
    store_tiles(tile_w, tile_h, 1, std::move(strip));
  }
}

nlohmann::json Hub::state(std::uint64_t vram_free_mb, std::uint64_t vram_total_mb, std::size_t held_bytes) const {
  std::lock_guard<std::mutex> lock(mu_);
  const std::uint64_t used = vram_total_mb > vram_free_mb ? vram_total_mb - vram_free_mb : 0;
  const std::uint64_t held = to_mb(held_bytes);
  return {
      {"phase", phase_name(phase_)},
      {"owner", owner_ == Owner::studio ? "studio" : owner_ == Owner::agent ? "agent" : ""},
      {"agent_phase", owner_ == Owner::agent ? phase_name(agent_phase_) : ""},
      {"peak_mb", to_mb(peak_bytes_)},
      {"step", step_},
      {"steps", steps_},
      {"block", block_},
      {"blocks", blocks_},
      {"stage_ms", stage_ms_},
      {"encode_ms", encode_ms_},
      {"dit_ms", dit_ms_},
      {"decode_ms", decode_ms_},
      {"resident_blocks", resident_blocks_},
      {"total_blocks", total_blocks_},
      {"streaming", total_blocks_ > 0 && resident_blocks_ < total_blocks_},
      {"spark", is_spark_},
      {"spark_topk", spark_topk_},
      {"quant", quant_},
      {"gpu_name", gpu_name_},
      {"cc", cc_},
      {"frame_seq", frame_.seq},
      {"output", output_},
      {"error", error_},
      {"reloading", is_reloading_},
      {"vram", {{"total_mb", vram_total_mb}, {"used_mb", used}, {"held_mb", held}, {"other_mb", used > held ? used - held : 0}}},
  };
}

Frame Hub::frame() const {
  std::lock_guard<std::mutex> lock(mu_);
  return frame_;
}

}
