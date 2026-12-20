#pragma once

// tela-rocm: what `tela serve --studio` adds to the HTTP server: the loopback fence, the held-bytes snapshot that
// /studio/state reads, the capability list and the browser launch. The routes live in serve/studio.cpp.

#include "tela/engine.h"
#include "serve.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace tela::cli {

inline constexpr std::uint64_t k_studio_max_upload = std::uint64_t(2) << 30;  // the one body past --max-body-mb

inline bool is_loopback(std::string_view host) {  // the studio has no auth, so it binds only here
  if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
  if (host == "::1" || ascii_lower(std::string(host)) == "localhost") return true;
  int octet[4] = {};
  std::size_t at = 0;
  for (int i = 0; i < 4; ++i) {
    const std::size_t end = i < 3 ? host.find('.', at) : host.size();
    if (end == std::string_view::npos || end == at || end - at > 3) return false;
    for (std::size_t k = at; k < end; ++k) {
      if (host[k] < '0' || host[k] > '9') return false;
      octet[i] = octet[i] * 10 + (host[k] - '0');
    }
    if (octet[i] > 255) return false;
    at = end + 1;
  }
  return octet[0] == 127;
}

inline bool is_loopback_authority(std::string_view authority) {  // host[:port], as in Host or an origin
  std::string_view name = authority, port;
  if (authority.starts_with('[')) {
    const std::size_t close = authority.find(']');
    if (close == std::string_view::npos) return false;
    name = authority.substr(0, close + 1), port = authority.substr(close + 1);
  } else if (const std::size_t colon = authority.rfind(':'); colon != std::string_view::npos) {
    name = authority.substr(0, colon), port = authority.substr(colon);
  }
  if (!port.empty() && (port.size() < 2 || port.front() != ':' ||
                        port.find_first_not_of("0123456789", 1) != std::string_view::npos))
    return false;
  return is_loopback(name);
}

inline void enable_studio(ServeConfig& cfg, bool open_browser) {  // after the flags are parsed, for both entry points
  if (!is_loopback(cfg.host))
    throw std::runtime_error("--studio needs a loopback bind (127.0.0.0/8, ::1 or localhost), got '" + cfg.host + "'");
  cfg.studio = true;
  cfg.open_browser = open_browser;
}

inline std::string studio_url(std::string_view host, int port) {  // 127.0.0.1 for `localhost`: no IPv6 detour
  std::string name = ascii_lower(std::string(host)) == "localhost" ? "127.0.0.1" : std::string(host);
  if (name.find(':') != std::string::npos && !name.starts_with('[')) name = "[" + name + "]";
  return "http://" + name + ":" + std::to_string(port) + "/studio";
}

class HeldSnapshot {  // /studio/state reads this, never the engine, so a reload cannot race it
 public:
  void refresh(const tela_engine* engine) noexcept {  // call only while holding render_mu
    bytes_.store(engine ? tela_vram_held(engine) : 0, std::memory_order_relaxed);
  }
  std::size_t bytes() const noexcept { return bytes_.load(std::memory_order_relaxed); }

 private:
  std::atomic<std::size_t> bytes_{0};
};

// GET /studio/caps body
nlohmann::json gpu_caps(const tela_engine* engine, const std::string& gpu, int device, std::uint64_t total_mb);
void open_browser(const std::string& host, int port);  // failure is a warning: the logged URL serves a headless user

}
