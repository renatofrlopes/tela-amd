// tela-rocm: tela studio on the httplib server: the routes, the loopback fence, the streamed upload and its limits.
#include "check.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "render_spec.h"
#include "serve.h"
#include "studio_hub.h"
#include "studio_serve.h"
#include "studio_store.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using nlohmann::json;

namespace {

struct TempDir {
  fs::path dir;
  explicit TempDir(const std::string& tag)
      : dir(fs::temp_directory_path() /
            (tag + "_" + std::to_string(os::process_id()) + "_" + std::to_string(cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_bytes(const fs::path& p, std::string_view data) {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open_file_write failed for " + p.string());
  const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
  const int rc = std::fclose(fp);
  require(ok && rc == 0, "fwrite/fclose failed for " + p.string());
}

void write_stub_checkpoint(const fs::path& path) {  // a header the model scan recognizes as H3
  std::vector<std::uint16_t> w(4, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  const std::vector<std::pair<std::string, TensorView>> tensors{{"blocks.0.attn.qkv_proj.weight", tv},
                                                                {"audio_patch_proj.weight", tv}};
  write_safetensors(path, tensors);
}

class RawSocket {  // for what httplib::Client will not send: no Host, a body cut short, a length past the limit
 public:
  explicit RawSocket(int port) {
    httplib::Error err = httplib::Error::Success;
    fd_ = httplib::detail::create_client_socket("127.0.0.1", "", port, AF_INET, false, false, nullptr, 10, 0, 10, 0, 10,
                                                0, "", err);
    require(fd_ != INVALID_SOCKET, "raw connect");
  }
  ~RawSocket() noexcept { httplib::detail::close_socket(fd_); }
  RawSocket(const RawSocket&) = delete;
  RawSocket& operator=(const RawSocket&) = delete;

  bool send(std::string_view bytes) const {  // false once the server stops reading
    while (!bytes.empty()) {
      const auto n = ::send(fd_, bytes.data(), int(std::min<std::size_t>(bytes.size(), 1u << 16)), 0);
      if (n <= 0) return false;
      bytes.remove_prefix(std::size_t(n));
    }
    return true;
  }
  void end_writes() const noexcept {
#ifdef _WIN32
    ::shutdown(fd_, SD_SEND);
#else
    ::shutdown(fd_, SHUT_WR);
#endif
  }
  std::string response() const {  // every request here says Connection: close
    std::string out;
    char buf[4096];
    while (true) {
      const auto n = ::recv(fd_, buf, int(sizeof buf), 0);
      if (n <= 0) break;
      out.append(buf, std::size_t(n));
    }
    return out;
  }

 private:
  socket_t fd_ = INVALID_SOCKET;
};

json get_json(httplib::Client& c, const std::string& path, const std::string& label) {
  const auto res = c.Get(path);
  require(res && res->status == 200, label + ": GET " + path + " 200");
  return json::parse(res->body);
}

json poll_state(httplib::Client& c, const std::string& phase, const std::string& label) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (true) {
    const json st = get_json(c, "/studio/state", label);
    if (st["phase"] == phase) return st;
    require(std::chrono::steady_clock::now() < deadline, label + ": timed out in phase " + st["phase"].dump());
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

int post_render(httplib::Client& c, const json& page, const httplib::Headers& headers = {},
                const char* type = "application/json") {
  const auto res = c.Post("/studio/render", headers, page.dump(), type);
  require(res != nullptr, "POST /studio/render answered");
  return res->status;
}

void test_studio_off() {
  TempDir tmp("tela_studio_off");
  cli::RenderBackend off;
  off.work_dir = tmp.dir / "work";
  cli::HttpServer server(std::move(off), "127.0.0.1", 0, 4);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  for (const char* path : {"/studio", "/studio/state", "/studio/frame", "/studio/history"}) {
    const auto res = c.Get(path);
    require(res && res->status == 404, std::string("studio disabled: 404 for ") + path);
  }
  require(post_render(c, json::object()) == 404, "studio disabled: render 404");
  server.stop();
}

void test_studio_routes() {
  TempDir tmp("tela_studio_routes");
  const fs::path out_dir = tmp.dir / "out";
  const fs::path models = tmp.dir / "models";
  write_stub_checkpoint(models / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors");
  write_bytes(models / "loras" / "pika.safetensors", "l1");
  write_bytes(models / "loras" / "style" / "Ink.SafeTensors", "l2");
  write_bytes(models / "loras" / "readme.txt", "no");

  {
    cli::HeldSnapshot held;
    require(held.bytes() == 0, "held snapshot starts at 0");
    held.refresh(nullptr);
    require(held.bytes() == 0, "held snapshot of no engine is 0");
  }

  std::mutex engine_mu;  // stands in for ServerState::render_mu
  std::atomic<bool> fail_next{false};
  std::atomic<int> delay_ms{50};
  std::atomic<std::size_t> held_bytes{std::size_t(3000) << 20};  // stands in for ServerState::held
  auto hub = std::make_shared<cli::studio::Hub>(std::chrono::milliseconds(300));
  auto store = std::make_shared<cli::studio::Store>(out_dir);

  cli::RenderBackend backend;
  backend.work_dir = tmp.dir / "work";
  backend.model_roots = {{models, "tela"}};
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.max_body_mb = 64;
  backend.vram_mb = [] { return std::pair<std::uint64_t, std::uint64_t>{12000, 16000}; };
  backend.vram_held = [&] { return held_bytes.load(); };
  backend.caps = [] {
    return json{{"gpu", "Test GPU"}, {"cc", 120}, {"arch", "gfx1201"}, {"vram_total_mb", 16000},
                {"caps", {{{"part", "dit"}, {"value", "int8"}, {"supported", true}, {"reason", ""}}}}};
  };
  backend.hub = hub;
  backend.store = store;
  backend.render = [&](const cli::RenderSpec& spec, const cli::ProgressFn&) -> cli::RenderResult {
    const cli::studio::Turn turn(engine_mu, hub.get(), spec.is_studio);  // as execute_render takes render_mu
    std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms.load()));
    held_bytes = std::size_t(4321) << 20;  // the real backend refreshes its snapshot under the lock
    if (fail_next.exchange(false)) throw std::runtime_error("out of memory");
    write_bytes(spec.out, "R");
    cli::RenderResult res;
    res.out = spec.out;
    res.frames = 1;
    return res;
  };
  cli::HttpServer server(std::move(backend), "127.0.0.1", 0, 8);
  server.start();
  httplib::Client c("127.0.0.1", server.port());
  c.set_read_timeout(30, 0);
  c.set_write_timeout(30, 0);
  const auto history_size = [&] { return get_json(c, "/studio/history", "history").size(); };

  require(!hub->watching(), "hub not watching before any studio request");
  {
    const json st = get_json(c, "/studio/state", "state");
    require(st["phase"] == "idle", "GET /studio/state idle");
    require(st["vram"]["total_mb"] == 16000 && st["vram"]["held_mb"] == 3000, "state carries vram and held bytes");
    require(hub->watching(), "GET /studio/state marks the page as watching");
  }
  {
    const auto html = c.Get("/studio");
    require(html && html->status == 200 && html->get_header_value("Content-Type").starts_with("text/html"), "GET /studio html");
    for (const char* id : {"id=\"render\"", "id=\"prompt\"", "id=\"refs\"", "id=\"preview\"", "id=\"memory\""})
      require(html->body.find(id) != std::string::npos, std::string("studio page has ") + id);
    require(html->body.find("http://") == std::string::npos && html->body.find("https://") == std::string::npos,
            "studio page has no absolute URL, so it works offline");
    const auto js = c.Get("/studio/studio.js");
    require(js && js->get_header_value("Content-Type").starts_with("text/javascript") &&
                js->body.find("/studio/state") != std::string::npos,
            "GET /studio/studio.js polls /studio/state");
    const auto css = c.Get("/studio/studio.css");
    require(css && css->get_header_value("Content-Type").starts_with("text/css") && css->body.find("#preview") != std::string::npos,
            "GET /studio/studio.css with the preview rule");
    const auto frame = c.Get("/studio/frame");
    require(frame && frame->status == 204, "no preview frame yet: 204");
    const json cj = get_json(c, "/studio/caps", "caps");
    require(cj["gpu"] == "Test GPU" && cj["caps"].size() == 1 && cj.value("arch", std::string{}) == "gfx1201",
            "GET /studio/caps body");
    require(cj.value("active_checkpoint", std::string{}) == "minimax-h3-ref2va-int4.safetensors",
            "/studio/caps names the engine's active checkpoint");
    const json mj = get_json(c, "/studio/models", "models");
    require(mj["checkpoints"] == json::array({"minimax-h3-ref2va-int4.safetensors"}), "GET /studio/models checkpoints: " + mj.dump());
    require(mj["loras"] == json::array({"pika.safetensors", "style/Ink.SafeTensors"}),
            "GET /studio/models loras are relative, forward-slashed, recursive: " + mj.dump());
  }

  const json page = {{"prompt", "a red apple"}, {"frames", 1}, {"seed", 7}, {"size", "64x64"}};
  std::string first_name;
  {
    const auto res = c.Post("/studio/render", page.dump(), "application/json");
    require(res && res->status == 202, "POST /studio/render 202");
    first_name = json::parse(res->body)["output"].get<std::string>();
    require(!first_name.empty() && first_name.find('/') == std::string::npos, "202 names a bare output file");
    const json st = poll_state(c, "done", "first render");
    require(st["vram"]["held_mb"] == 4321, "state reads the held snapshot the render refreshed");
    const json hist = get_json(c, "/studio/history", "history");
    require(hist.size() == 1 && hist[0]["state"]["prompt"] == "a red apple" && hist[0]["name"] == first_name,
            "history lists the studio render");
    require(get_json(c, "/v1/videos", "videos")["data"].empty(), "studio renders stay out of /v1/videos");
  }
  {
    // A page re-enables Render the moment it reads done or failed; the very next POST must not get 409.
    delay_ms = 2;
    for (int i = 0; i < 20; ++i) {
      const bool is_failing = i % 2 == 0;
      fail_next = is_failing;
      require(post_render(c, page) == 202, "POST right after done/failed is 202 (round " + std::to_string(i) + ")");
      const json st = poll_state(c, is_failing ? "failed" : "done", "round " + std::to_string(i));
      if (is_failing)
        require(st["error"].get<std::string>().find("out of memory") != std::string::npos, "failure message reaches state");
    }
    require(post_render(c, page) == 202, "POST after the last done 202");
    poll_state(c, "done", "render after the rounds");
    delay_ms = 50;
    require(history_size() == 12, "failed renders leave no history entry");
  }
  {
    delay_ms = 600;  // longer than the hub's 300 ms watch window
    const auto res = c.Post("/studio/render", page.dump(), "application/json");
    require(res && res->status == 202, "unwatched render 202");
    const fs::path out = out_dir / json::parse(res->body)["output"].get<std::string>();
    const fs::path sidecar(out.string() + ".studio.json");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fs::exists(sidecar) && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(!hub->watching(), "page stopped polling mid-render");
    require(fs::exists(sidecar) && fs::file_size(out) == 1, "render finishes and writes its sidecar with nobody watching");
    delay_ms = 50;
    poll_state(c, "done", "unwatched render");
  }
  {
    std::unique_lock<std::mutex> busy(engine_mu);
    require(post_render(c, page) == 202, "render while busy 202");
    require(post_render(c, page) == 409, "a second studio render while one is pending: 409");
    poll_state(c, "waiting", "render behind a held lock");  // "starting" until the worker reaches the lock
    for (int i = 0; i < 5; ++i) {
      require(get_json(c, "/studio/state", "waiting")["phase"] == "waiting", "state shows waiting behind the engine lock");
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    busy.unlock();
    poll_state(c, "done", "render after busy");
  }
  {
    for (const char* bad : {"/studio/output/..%5Csecret", "/studio/output/..", "/studio/output/a%2Fb.png"}) {
      const auto r = c.Get(bad);
      require(r && r->status == 400, std::string("bad output name 400: ") + bad);
    }
    const auto missing = c.Get("/studio/output/missing.png");
    require(missing && missing->status == 404, "missing output 404");
    const auto got = c.Get("/studio/output/" + first_name);
    require(got && got->status == 200 && got->get_header_value("Content-Type") == "image/png" && got->body == "R",
            "GET /studio/output serves the finished render");
  }
  {
    const auto bad_json = c.Post("/studio/render", "{bad", "application/json");
    require(bad_json && bad_json->status == 400, "bad page JSON 400");
    const json bad_ref = {{"prompt", "x"}, {"frames", 1}, {"refs", {{{"id", "deadbeefdeadbeef"}, {"kind", "picture"}}}}};
    const auto r = c.Post("/studio/render", bad_ref.dump(), "application/json");
    require(r && r->status == 400 && r->body.find("deadbeefdeadbeef") != std::string::npos, "missing ref: synchronous 400");
    std::size_t files = 0;
    for (const auto& e : fs::directory_iterator(out_dir)) files += e.is_regular_file() ? 1 : 0;
    require(files == 28, "a rejected render leaves no empty output behind");  // 14 outputs + 14 sidecars
  }
  {  // loopback is the studio's only fence, against DNS rebinding and cross-site writes
    const std::size_t before = history_size();
    for (const char* host : {"evil.example", "evil.example:8765", "127.0.0.1.evil.example", "127.0.0.1:80x", "[::2]:8765"}) {
      const auto r = c.Get("/studio/history", httplib::Headers{{"Host", host}});
      require(r && r->status == 403, std::string("foreign Host '") + host + "': 403");
    }
    const auto page_403 = c.Get("/studio", httplib::Headers{{"Host", "evil.example"}});
    require(page_403 && page_403->status == 403, "foreign Host: the page itself 403");
    {
      RawSocket raw(server.port());
      raw.send("GET /studio/history HTTP/1.1\r\nConnection: close\r\n\r\n");
      const std::string res = raw.response();
      require(res.starts_with("HTTP/1.1 403"), "no Host: 403: " + res.substr(0, 120));
    }
    const auto del_host = c.Delete("/studio/history/" + first_name, httplib::Headers{{"Host", "evil.example"}});
    require(del_host && del_host->status == 403, "foreign Host: DELETE 403");
    for (const char* host : {"127.0.0.1:8765", "127.0.0.2:9000", "localhost:8765", "LOCALHOST", "[::1]:8765", "127.0.0.1"}) {
      const auto r = c.Get("/studio/history", httplib::Headers{{"Host", host}});
      require(r && r->status == 200, std::string("loopback Host '") + host + "': 200");
    }
    const std::string self = "127.0.0.1:" + std::to_string(server.port());
    for (const char* origin : {"http://evil.example", "http://127.0.0.1:9999", "https://127.0.0.1:8765", "null"}) {
      const httplib::Headers h{{"Origin", origin}};
      require(post_render(c, page, h) == 403, std::string("foreign Origin '") + origin + "' on render: 403");
      const auto del = c.Delete("/studio/history/" + first_name, h);
      require(del && del->status == 403, std::string("foreign Origin '") + origin + "' on DELETE: 403");
      httplib::Headers up = h;
      up.emplace("X-Filename", "o.png");
      const auto r = c.Post("/studio/upload", up, "PNGDATA", "application/octet-stream");
      require(r && r->status == 403, std::string("foreign Origin '") + origin + "' on upload: 403");
    }
    const auto cross_read = c.Get("/studio/history", httplib::Headers{{"Origin", "http://evil.example"}});
    require(cross_read && cross_read->status == 200, "Origin is checked on writes only");

    for (const char* type : {"text/plain", "text/plain;charset=UTF-8", "application/x-www-form-urlencoded"})
      require(post_render(c, page, {}, type) == 415, std::string("render as '") + type + "': 415");
    require(history_size() == before, "refused requests leave no trace");

    require(post_render(c, page, {{"Origin", "http://" + self}}, "application/json; charset=utf-8") == 202,
            "loopback Host and same Origin: render 202");
    poll_state(c, "done", "guarded render");
    require(post_render(c, page) == 202, "no Origin (curl, the CLI): render 202");
    poll_state(c, "done", "render without Origin");
    require(history_size() == before + 2, "both accepted renders land in history");
  }
  {
    const auto del = c.Delete("/studio/history/" + first_name);
    require(del && del->status == 204, "DELETE history 204");
    require(!fs::exists(out_dir / first_name), "DELETE removes the output");
    const auto unknown = c.Delete("/studio/history/nope.png");
    require(unknown && unknown->status == 400, "DELETE unknown 400");
  }
  {
    const auto no_name = c.Post("/studio/upload", "PNGDATA", "application/octet-stream");
    require(no_name && no_name->status == 400, "upload without X-Filename: 400");
    const auto ok = c.Post("/studio/upload", httplib::Headers{{"X-Filename", "my%20pic.png"}}, "PNGDATA", "application/octet-stream");
    require(ok && ok->status == 200, "upload 200: " + (ok ? ok->body : std::string()));
    const json j = json::parse(ok->body);
    require(j["kind"] == "picture" && !store->ref_path(j["id"].get<std::string>()).empty(), "upload stores the ref");
  }
  {
    constexpr std::size_t k_big = std::size_t(70) << 20;  // above the 64 MiB body limit of every other route
    std::string body(k_big, '\0');
    for (std::size_t i = 0; i < body.size(); ++i) body[i] = char((i * 2654435761u) >> 13);
    const auto res = c.Post("/studio/upload", httplib::Headers{{"X-Filename", "big.mp4"}}, body, "application/octet-stream");
    require(res && res->status == 200, "70 MiB streamed upload 200");
    const json j = json::parse(res->body);
    const fs::path stored = store->ref_path(j["id"].get<std::string>());
    require(j["kind"] == "video" && !stored.empty() && fs::file_size(stored) == k_big, "streamed upload stored whole");
  }
  {  // a rejected upload leaves its body unread; the client must still read the 400
    constexpr std::size_t k_body = std::size_t(4) << 20;
    RawSocket raw(server.port());
    raw.send("POST /studio/upload HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nX-Filename: bad.exe\r\nContent-Length: " +
             std::to_string(k_body) + "\r\n\r\n");
    (void)raw.send(std::string(k_body, 'x'));  // tolerant: the server may stop reading after it answers
    raw.end_writes();
    const std::string res = raw.response();
    require(res.starts_with("HTTP/1.1 400"), "rejected upload: the client reads the 400: " + res.substr(0, 200));
    const std::size_t at = res.find("\r\n\r\n");
    const json j = json::parse(at == std::string::npos ? std::string("null") : res.substr(at + 4), nullptr, false);
    require(j.is_object() && j["error"]["message"].get<std::string>().find("unsupported file type") != std::string::npos,
            "rejected upload: the client reads the whole JSON body: " + res.substr(0, 300));
  }
  {
    RawSocket raw(server.port());
    raw.send("POST /studio/upload HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nX-Filename: huge.mp4\r\nContent-Length: " +
             std::to_string(cli::k_studio_max_upload + 1) + "\r\n\r\n");
    require(raw.response().starts_with("HTTP/1.1 413"), "upload above 2 GiB: 413 before the body");
  }
  {
    RawSocket raw(server.port());
    raw.send("POST /v1/videos HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\n"
             "Content-Length: " + std::to_string((std::uint64_t(64) << 20) + 1) + "\r\n\r\n");
    require(raw.response().starts_with("HTTP/1.1 413"), "other routes keep the --max-body-mb limit");
  }
  server.stop();
}

void test_studio_cli() {
  for (const char* host : {"127.0.0.1", "127.0.0.2", "127.255.255.254", "localhost", "LocalHost", "::1", "[::1]"})
    require(cli::is_loopback(host), std::string("loopback: ") + host);
  for (const char* host :
       {"0.0.0.0", "", "192.168.1.5", "128.0.0.1", "127.0.0", "127.0.0.1.5", "127.0.0.256", "::", "example.com", "localhost.evil.com"})
    require(!cli::is_loopback(host), std::string("not loopback: '") + host + "'");

  cli::ServeConfig cfg;
  cli::enable_studio(cfg, true);
  require(cfg.studio && cfg.open_browser, "studio command sets studio and open_browser");
  require(cfg.host == "127.0.0.1" && cfg.port == 8765, "studio command defaults to 127.0.0.1:8765");
  cli::ServeConfig flag;
  cli::enable_studio(flag, false);
  require(flag.studio && !flag.open_browser, "--studio does not open a browser");

  cli::ServeConfig open_bind;
  open_bind.host = "0.0.0.0";
  require(check::error_of([&] { cli::enable_studio(open_bind, false); }).find("loopback") != std::string::npos,
          "--studio on 0.0.0.0 throws mentioning loopback");
  cli::ServeConfig lan;
  lan.host = "192.168.1.5";
  require(!check::error_of([&] { cli::enable_studio(lan, true); }).empty(), "tela studio on a LAN address throws");
  require(cli::studio_url("localhost", 8766) == "http://127.0.0.1:8766/studio", "localhost opens as 127.0.0.1");
  require(cli::studio_url("127.0.0.2", 8767) == "http://127.0.0.2:8767/studio", "the URL names the listen address");
  require(cli::studio_url("::1", 8765) == "http://[::1]:8765/studio", "an IPv6 listen address is bracketed");

  for (const char* a : {"127.0.0.1", "127.0.0.1:8765", "localhost:1", "[::1]", "[::1]:8765", "127.9.9.9:65535"})
    require(cli::is_loopback_authority(a), std::string("loopback authority: ") + a);
  for (const char* a : {"", ":8765", "127.0.0.1:", "127.0.0.1:x", "[::1", "evil.example", "localhost.:80", "::1", "10.0.0.1:8765"})
    require(!cli::is_loopback_authority(a), std::string("not a loopback authority: '") + a + "'");
}

}

int main() {
  return check::run("studio_serve", [] {
    test_studio_cli();
    test_studio_off();
    test_studio_routes();
  });
}
