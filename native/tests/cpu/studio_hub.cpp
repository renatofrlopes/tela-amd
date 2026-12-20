#include "check.h"
#include "preview.h"
#include "studio_hub.h"

#include <atomic>
#include <chrono>
#include <mutex>
#include <cstring>
#include <thread>
#include <vector>

using namespace tela;
using namespace tela::cli::studio;

namespace {

tela_progress_event event_of(tela_stage stage) {
  tela_progress_event ev;
  std::memset(&ev, 0, sizeof(ev));
  ev.stage = stage;
  ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0;
  return ev;
}

// Planar [24, t, h, w] latent with a ramp so the projection is not constant.
std::vector<float> latent_of(int t, int h, int w) {
  std::vector<float> z(std::size_t(24) * t * h * w);
  for (std::size_t i = 0; i < z.size(); ++i) z[i] = float(i % 17) * 0.05f - 0.4f;
  return z;
}

tela_progress_event x0_of(const std::vector<float>& z, int t, int h, int w, int step) {
  tela_progress_event ev = event_of(TELA_STAGE_STEP_X0);
  ev.denoised = z.data();
  ev.is_device = 0;
  ev.video_t = t, ev.video_h = h, ev.video_w = w;
  ev.step = step, ev.steps = 6;
  return ev;
}

void test_watch_window() {
  Hub hub(std::chrono::milliseconds(50));
  check::require(!hub.watching(), "not watching before any touch");
  hub.touch();
  check::require(hub.watching(), "watching right after touch");
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  check::require(!hub.watching(), "watching lapses after the window");
}

void test_step_x0_makes_frame() {
  Hub hub;
  const auto z = latent_of(1, 4, 4);
  hub.observe(x0_of(z, 1, 4, 4, 0));
  const Frame f = hub.frame();
  check::require(f.seq == 1, "first step bumps seq to 1");
  check::require(f.count == 1, "a still has one tile");
  check::require(f.width > 0 && f.height > 0, "frame has a size");
  check::require(std::size_t(f.width) * f.height * 3 * f.count == f.rgb.size(), "rgb size matches width*height*3*count");
  check::require(f.width <= 256 && f.height <= 256, "tile edge capped at 256");
}

void test_big_tile_is_capped() {
  Hub hub;
  const auto z = latent_of(1, 200, 300);
  hub.observe(x0_of(z, 1, 200, 300, 0));
  const Frame f = hub.frame();
  check::require(f.width == 256 && f.height == 171, "300x200 tile scales so the long edge is 256");
  check::require(std::size_t(f.width) * f.height * 3 == f.rgb.size(), "rgb size after scaling");
}

void test_video_keyframes() {
  Hub hub;
  const auto z = latent_of(19, 4, 4);
  hub.observe(x0_of(z, 19, 4, 4, 0));
  const Frame f = hub.frame();
  check::require(f.count == int(cli::select_keyframe_indices(19).size()), "one tile per selected keyframe");
  check::require(f.count > 1, "video has several tiles");
  check::require(std::size_t(f.width) * f.height * 3 * f.count == f.rgb.size(), "tiles sit side by side");
}

void test_latest_only() {
  Hub hub;
  const auto z = latent_of(1, 4, 4);
  hub.observe(x0_of(z, 1, 4, 4, 0));
  hub.observe(x0_of(z, 1, 4, 4, 1));
  const Frame f = hub.frame();
  check::require(f.seq == 2, "second step bumps seq to 2");
  check::require(f.count == 1, "only the latest frame is kept");
  check::require(f.rgb.size() == std::size_t(f.width) * f.height * 3, "no stale tiles left over");
}

void test_decode_done_replaces_frame() {
  Hub hub;
  const std::vector<std::uint8_t> rgb(std::size_t(512) * 256 * 3, 90);
  tela_progress_event ev = event_of(TELA_STAGE_DECODE_DONE);
  ev.decoded_rgb = rgb.data(), ev.decoded_w = 512, ev.decoded_h = 256;
  hub.observe(ev);
  const Frame f = hub.frame();
  check::require(f.seq == 1 && f.count == 1, "decoded frame is stored");
  check::require(f.width == 256 && f.height == 128, "decoded frame capped at 256");
}

void test_phases() {
  Hub hub;
  check::require(hub.state(0, 0, 0)["phase"] == "idle", "idle at start");
  hub.begin("clip.mp4");
  check::require(hub.state(0, 0, 0)["phase"] == "starting", "begin -> starting, not waiting: no agent holds the lock");
  check::require(hub.state(0, 0, 0)["output"] == "clip.mp4", "output name kept");
  hub.observe(event_of(TELA_STAGE_ENCODE_START));
  check::require(hub.state(0, 0, 0)["phase"] == "encoding", "ENCODE_START -> encoding");
  hub.observe(event_of(TELA_STAGE_SAMPLE_START));
  check::require(hub.state(0, 0, 0)["phase"] == "sampling", "SAMPLE_START -> sampling");
  hub.observe(event_of(TELA_STAGE_DECODE_START));
  check::require(hub.state(0, 0, 0)["phase"] == "decoding", "DECODE_START -> decoding");
  hub.finish("out/clip.mp4");
  check::require(hub.state(0, 0, 0)["phase"] == "done", "finish -> done");

  Hub agent;  // an agent render: no begin(), so only engine events move the phase
  agent.observe(event_of(TELA_STAGE_SAMPLE_START));
  agent.observe(event_of(TELA_STAGE_DECODE_START));
  agent.observe(event_of(TELA_STAGE_DONE));
  check::require(agent.state(0, 0, 0)["phase"] == "done", "agent render: DONE -> done");

  Hub studio;  // a studio render is done only once finish() has the file and sidecar on disk
  studio.begin("s.mp4");
  studio.observe(event_of(TELA_STAGE_DECODE_START));
  studio.observe(event_of(TELA_STAGE_DONE));
  check::require(studio.state(0, 0, 0)["phase"] == "decoding", "studio render: DONE waits for finish()");
  studio.finish("out/s.mp4");
  check::require(studio.state(0, 0, 0)["phase"] == "done", "studio render: finish -> done");
  studio.observe(event_of(TELA_STAGE_SAMPLE_START));
  studio.observe(event_of(TELA_STAGE_DONE));
  check::require(studio.state(0, 0, 0)["phase"] == "done", "a later agent render: DONE -> done");

  Hub bad;
  bad.begin("x.mp4");
  bad.fail("oom");
  const auto s = bad.state(0, 0, 0);
  check::require(s["phase"] == "failed" && s["error"] == "oom", "fail records the message");
}

void test_turns() {
  {  // the studio render gets the lock straight away: its own phases, never "waiting"
    std::mutex engine;
    Hub hub;
    hub.begin("a.png");
    {
      const Turn turn(engine, &hub, true);
      const auto s = hub.state(0, 0, 0);
      check::require(s["phase"] == "starting" && s["owner"] == "studio", "uncontended studio render: starting, owned by studio");
      hub.observe(event_of(TELA_STAGE_ENCODE_START));
      check::require(hub.state(0, 0, 0)["phase"] == "encoding", "uncontended studio render: its own encoding");
    }
    check::require(hub.state(0, 0, 0)["owner"] == "", "the lock is free after the turn");
  }
  {  // an agent render holds the lock: the studio waits, and the agent's events never move the studio phase
    std::mutex engine;
    Hub hub;
    std::atomic<bool> is_agent_in{false}, is_agent_go{false};
    std::thread agent([&] {
      const Turn turn(engine, &hub, false);
      is_agent_in = true;
      while (!is_agent_go) std::this_thread::sleep_for(std::chrono::milliseconds(1));
      tela_progress_event sample = event_of(TELA_STAGE_SAMPLE_START);
      sample.step = 2, sample.steps = 6;
      hub.observe(event_of(TELA_STAGE_ENCODE_START));
      hub.observe(sample);
      hub.observe(event_of(TELA_STAGE_DONE));
    });
    while (!is_agent_in) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    hub.begin("b.mp4");
    std::thread studio([&] {
      const Turn turn(engine, &hub, true);
      hub.observe(event_of(TELA_STAGE_ENCODE_START));
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (hub.state(0, 0, 0)["phase"] != "waiting" && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto s = hub.state(0, 0, 0);
    check::require(s["phase"] == "waiting" && s["owner"] == "agent", "contended studio render: waiting, agent owns the lock");
    is_agent_go = true;
    agent.join();
    studio.join();
    s = hub.state(0, 0, 0);
    check::require(s["phase"] == "encoding" && s["owner"] == "", "agent events never moved the studio phase; then the studio ran");
  }
  {  // agent events while a studio render waits go to agent_phase
    Hub hub;
    hub.begin("c.mp4");
    hub.wait();
    hub.run(false);
    tela_progress_event sample = event_of(TELA_STAGE_SAMPLE_START);
    sample.step = 3, sample.steps = 6;
    hub.observe(sample);
    auto s = hub.state(0, 0, 0);
    check::require(s["phase"] == "waiting" && s["agent_phase"] == "sampling" && s["step"] == 3,
                   "agent progress shows as agent_phase while the studio waits");
    hub.observe(event_of(TELA_STAGE_DONE));
    check::require(hub.state(0, 0, 0)["phase"] == "waiting", "the agent's DONE does not finish the studio render");
    hub.release();
    hub.run(true);
    s = hub.state(0, 0, 0);
    check::require(s["phase"] == "starting" && s["step"] == 0 && s["owner"] == "studio" && s["agent_phase"] == "",
                   "the studio's turn starts clean");
  }
  {  // no studio render: an agent render moves the phase and is labelled as the agent's
    Hub hub;
    hub.run(false);
    hub.observe(event_of(TELA_STAGE_ENCODE_START));
    const auto s = hub.state(0, 0, 0);
    check::require(s["phase"] == "encoding" && s["owner"] == "agent" && s["agent_phase"] == "encoding", "lone agent render");
  }
}

void test_peak() {
  Hub hub;
  check::require(hub.state(0, 0, 0)["peak_mb"] == 0, "no peak before a render");
  hub.begin("p.png");
  hub.peak(std::size_t(3) << 30);
  check::require(hub.state(0, 0, 0)["peak_mb"] == 3072, "peak_mb from the engine's peak bytes");
  hub.begin("q.png");
  check::require(hub.state(0, 0, 0)["peak_mb"] == 0, "begin resets the peak");
  hub.peak(std::size_t(2) << 30);
  hub.run(false);
  check::require(hub.state(0, 0, 0)["peak_mb"] == 0, "a new render resets the peak");
  hub.sample(std::size_t(5) << 30);
  hub.sample(std::size_t(4) << 30);
  check::require(hub.state(0, 0, 0)["peak_mb"] == 5120, "mid-render samples keep the highest reading");
  hub.peak(std::size_t(6) << 30);
  check::require(hub.state(0, 0, 0)["peak_mb"] == 6144, "the engine's own peak replaces the samples");
}

void test_run_clears_blocks() {  // the page's "this render" box shows nothing stale from the last render
  Hub hub;
  tela_progress_event ev = event_of(TELA_STAGE_SAMPLE_START);
  ev.resident_blocks = 40, ev.total_blocks = 50;
  hub.observe(ev);
  check::require(hub.state(0, 0, 0)["total_blocks"] == 50, "blocks from the render's events");
  hub.release();
  check::require(hub.state(0, 0, 0)["total_blocks"] == 50, "the last render's blocks stay after it ends");
  hub.run(true);
  const auto s = hub.state(0, 0, 0);
  check::require(s["total_blocks"] == 0 && s["streaming"] == false, "a new render starts with no blocks");
}

void test_event_fields() {
  Hub hub;
  tela_progress_event ev = event_of(TELA_STAGE_BLOCK);
  ev.step = 2, ev.steps = 6, ev.block = 7, ev.blocks = 50;
  ev.resident_blocks = 40, ev.total_blocks = 50, ev.is_spark = 1, ev.spark_topk = 0.2f, ev.cc = 120;
  ev.gpu_name = "RX 9070", ev.quant = "W4A8", ev.stage_ms = 12.5;
  hub.observe(ev);
  const auto s = hub.state(0, 0, 0);
  check::require(s["step"] == 2 && s["steps"] == 6 && s["block"] == 7 && s["blocks"] == 50, "progress counters");
  check::require(s["streaming"] == true, "streaming when resident < total");
  check::require(s["spark"] == true && s["cc"] == 120, "spark and cc");
  check::require(s["gpu_name"] == "RX 9070" && s["quant"] == "W4A8", "gpu and quant");
  const Hub fresh;
  const auto f = fresh.state(0, 0, 0);
  check::require(f["gpu_name"] == "" && f["cc"] == 0 && f["spark"] == false, "defaults before any event");
}

void test_vram_split() {
  Hub hub;
  const auto s = hub.state(4000, 16000, 10ull << 30);
  check::require(s["vram"]["total_mb"] == 16000, "total_mb");
  check::require(s["vram"]["used_mb"] == 12000, "used_mb = total - free");
  check::require(s["vram"]["held_mb"] == 10240, "held_mb");
  check::require(s["vram"]["other_mb"] == 1760, "other_mb = used - held");
  const auto c = hub.state(4000, 16000, 20ull << 30);
  check::require(c["vram"]["other_mb"] == 0, "other_mb clamps at 0");
}

void test_spark_sticky() {
  Hub hub;
  tela_progress_event on = event_of(TELA_STAGE_SAMPLE_START);
  on.is_spark = 1, on.spark_topk = 0.2f;
  hub.observe(on);
  hub.observe(event_of(TELA_STAGE_CALIBRATE));
  const auto s = hub.state(0, 0, 0);
  check::require(s["spark"] == true, "calibrate event keeps spark on");
  check::require(s["spark_topk"] == 0.2f, "calibrate event keeps spark_topk");
}

void test_reloading() {
  Hub hub;
  check::require(hub.state(0, 0, 0)["reloading"] == false, "not reloading at start");
  hub.reloading(true);
  check::require(hub.state(0, 0, 0)["reloading"] == true, "reloading(true)");
  hub.reloading(false);
  check::require(hub.state(0, 0, 0)["reloading"] == false, "reloading(false)");
}

}

int main() {
  return check::run("studio_hub", [] {
    test_watch_window();
    test_step_x0_makes_frame();
    test_big_tile_is_capped();
    test_video_keyframes();
    test_latest_only();
    test_decode_done_replaces_frame();
    test_phases();
    test_turns();
    test_peak();
    test_run_clears_blocks();
    test_event_fields();
    test_vram_split();
    test_spark_sticky();
    test_reloading();
  });
}
