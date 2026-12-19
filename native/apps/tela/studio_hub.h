#pragma once


#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <utility>
#include <string>
#include <vector>

namespace tela::cli::studio {

enum class Phase : std::uint8_t {
  idle,
  starting,  // a studio render is accepted and has not reported a stage yet
  waiting,   // it found the render lock held by another render
  encoding,
  sampling,
  decoding,
  done,
  failed,
};
enum class Owner : std::uint8_t { none, studio, agent };  // whose render holds the engine's render lock

struct Frame {
  std::uint64_t seq = 0;
  int width = 0, height = 0, count = 0;
  std::vector<std::uint8_t> rgb;
};

class Hub {
 public:
  explicit Hub(std::chrono::milliseconds watch_window = std::chrono::seconds(5));

  void touch();
  bool watching() const;

  void begin(std::string output_name);
  void observe(const tela_progress_event& ev);
  void finish(const std::string& out_path);
  void fail(std::string message);
  void reloading(bool on);
  void wait();                    // the pending studio render found the render lock held
  void run(bool is_studio);       // a render took the lock: events now describe it
  void release();                 // the render lock is free again
  void peak(std::size_t bytes);   // the engine's peak device bytes for the render that just ended
  void sample(std::size_t held);  // a held-bytes reading mid-render: the peak so far, until peak() lands

  nlohmann::json state(std::uint64_t vram_free_mb, std::uint64_t vram_total_mb, std::size_t held_bytes) const;
  Frame frame() const;

 private:
  using Clock = std::chrono::steady_clock;

  void store_tiles(int tile_w, int tile_h, int count, std::vector<std::uint8_t> rgb);
  void preview_latent(const tela_progress_event& ev);

  mutable std::mutex mu_;
  std::chrono::milliseconds window_;
  Clock::time_point touched_{};
  bool has_touched_ = false;

  Phase phase_ = Phase::idle;
  Phase agent_phase_ = Phase::idle;  // an agent render's own phase, kept apart from a pending studio render's
  Owner owner_ = Owner::none;
  std::size_t peak_bytes_ = 0;
  int step_ = 0, steps_ = 0, block_ = 0, blocks_ = 0, resident_blocks_ = 0, total_blocks_ = 0, cc_ = 0;
  bool is_spark_ = false, is_reloading_ = false;
  bool is_studio_ = false;  // between begin() and finish()/fail()
  float spark_topk_ = 0.0f;
  double stage_ms_ = 0.0, encode_ms_ = -1.0, dit_ms_ = -1.0, decode_ms_ = -1.0;
  std::string quant_, gpu_name_, output_, error_;
  Frame frame_;
};

class Turn {  // holds the engine's render lock for one render and tells the hub whose render it is
 public:
  Turn(std::mutex& render_mu, Hub* hub, bool is_studio);
  ~Turn();
  Turn(const Turn&) = delete;
  Turn& operator=(const Turn&) = delete;

 private:
  std::unique_lock<std::mutex> lock_;
  Hub* hub_;
};

}
