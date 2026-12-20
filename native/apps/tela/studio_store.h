#pragma once

// tela-rocm: studio store

#include "output_name.h"
#include "serve.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace tela::cli::studio {

class Store {  // uploaded refs (deduplicated by content hash), render sidecars and the history built from them
 public:
  explicit Store(std::filesystem::path output_dir);

  using Sink = std::function<bool(const char*, std::size_t)>;  // false stops the feed
  using Feed = std::function<bool(const Sink&)>;  // pushes the body into the sink, as httplib's ContentReader does

  std::pair<std::string, std::string> put_ref(  // streams `size` bytes into refs/<sha256-16hex>.<ext>
      std::string_view filename, std::uint64_t size, const Feed& feed);  // {id, kind}, kind: picture|video|audio
  std::filesystem::path ref_path(std::string_view id) const;  // empty if missing
  output_name::ReservedPath reserve_output(const nlohmann::json& page_state) const;
  void write_sidecar(const std::filesystem::path& output, const nlohmann::json& page_state) const;
  nlohmann::json history(int limit = 200) const;  // newest first: [{name, output, thumb_frame, state, missing_refs}]
  void remove(std::string_view output_name) const;  // output + sidecar, never refs
  const std::filesystem::path& dir() const noexcept { return dir_; }

 private:
  std::filesystem::path dir_, refs_;
  mutable std::mutex index_mu_;
};

RenderSpec to_spec(const nlohmann::json& page_state, const Store& store,  // BadRequest names the bad field or ref
                   const std::filesystem::path& out);

}
