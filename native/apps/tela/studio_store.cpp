#include "studio_store.h"  // tela-rocm

#include "core/os.h"
#include "core/sha256.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <functional>
#include <thread>
#include <vector>

namespace tela::cli::studio {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr std::string_view k_sidecar_ext = ".studio.json";

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

bool in(const std::string& ext, std::initializer_list<std::string_view> list) {
  return std::find(list.begin(), list.end(), ext) != list.end();
}

std::string ref_kind(const std::string& ext) {  // ext lowercase, no dot; empty when unsupported
  if (in(ext, {"png", "jpg", "jpeg", "webp"})) return "picture";
  if (in(ext, {"mp4", "mov", "webm", "mkv"})) return "video";
  if (in(ext, {"wav", "mp3", "flac", "ogg", "m4a"})) return "audio";
  return {};
}

std::string num(double v) {  // shortest round-trip form: 1.0 -> "1", 0.75 -> "0.75"
  char buf[40];
  const auto r = std::to_chars(buf, buf + sizeof(buf), v);
  return std::string(buf, r.ptr);
}

bool is_id(std::string_view id) {  // lowercase hex only, so ref_path cannot walk out of refs/
  return id.size() == 16 && std::all_of(id.begin(), id.end(), [](unsigned char c) { return std::isxdigit(c) && !std::isupper(c); });
}

fs::path sidecar_of(const fs::path& output) { return fs::path(output.string() + std::string(k_sidecar_ext)); }

constexpr std::string_view k_advanced[] = {  // the page's box only: never device, reset or models, never a path
    "sampler", "shift", "step-cache", "window-frames", "window-overlap", "window-rope", "window-blend", "crf"};

std::string advanced_key(std::string key) {  // `_` and `-` spell the same option, as in serve.h's parse_options
  key = lower(std::move(key));
  std::replace(key.begin(), key.end(), '_', '-');
  if (std::find(std::begin(k_advanced), std::end(k_advanced), key) == std::end(k_advanced))
    throw BadRequest("advanced option '" + key + "' cannot be set from the studio; allowed: sampler, shift, "
                     "step-cache, window-frames, window-overlap, window-rope, window-blend, crf", "advanced");
  return key;
}

const std::string& lora_file(const std::string& file) {  // relative to loras/, as /studio/models lists them
  const fs::path p(file);
  if (p.has_root_name() || p.has_root_directory() || file.find("..") != std::string::npos ||
      file.find_first_of(":\\") != std::string::npos)
    throw BadRequest("LoRA '" + file + "' must be a path relative to loras/ without traversal", "loras");
  return file;
}

const std::string& checkpoint_name(const std::string& name) {  // as /v1/videos checks 'model'
  bool is_bare = name.find(':') == std::string::npos;  // no drive prefix or alternate stream
  try {
    validate_model_id(name);
  } catch (const BadRequest&) {
    is_bare = false;
  }
  if (!is_bare) throw BadRequest("checkpoint '" + name + "' must be a bare file name under diffusion_models/", "checkpoint");
  return name;
}

struct File {  // os::open_file_write takes wide paths on Windows; closes on every exit path
  std::FILE* fp;
  explicit File(const fs::path& path) : fp(os::open_file_write(path)) {}
  ~File() { if (fp) std::fclose(fp); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  bool write(const char* p, std::size_t n) { return fp && std::fwrite(p, 1, n, fp) == n; }
  bool close() {
    const bool is_ok = fp && std::fclose(fp) == 0;
    fp = nullptr;
    return is_ok;
  }
};

void write_atomic(const fs::path& path, const std::string& text) {
  const fs::path part = fs::path(path.string() + ".part");
  {
    File f(part);
    if (!f.write(text.data(), text.size()) || !f.close()) throw std::runtime_error("cannot write " + part.string());
  }
  os::atomic_replace(part, path);
}

json read_json(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return json();
  return json::parse(f, nullptr, false);
}

}

Store::Store(fs::path output_dir) : dir_(std::move(output_dir)), refs_(dir_ / ".studio" / "refs") {
  fs::create_directories(refs_);
}

std::pair<std::string, std::string> Store::put_ref(std::string_view filename, std::uint64_t size, const Feed& feed) {
  const fs::path name(std::string{filename});
  std::string ext = lower(name.extension().string());
  if (!ext.empty()) ext.erase(0, 1);
  const std::string kind = ref_kind(ext);
  if (kind.empty()) throw BadRequest("unsupported file type '" + std::string(filename) + "'", "filename");

  static std::atomic<std::uint64_t> seq{0};  // one temp file per call: uploads run one thread per connection
  const fs::path part = refs_ / ("upload-" + std::to_string(seq.fetch_add(1)) + "-" +
                                 std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id())) + ".part");
  struct Drop {  // removes the temp file on every exit path, including a throwing feed
    const fs::path& path;
    ~Drop() { std::error_code ec; fs::remove(path, ec); }
  } drop{part};
  Sha256 hash;
  {
    File out(part);
    if (!out.fp) throw std::runtime_error("cannot write " + part.string());
    std::uint64_t left = size;
    bool is_written = true;
    const bool is_fed = feed([&](const char* data, std::size_t n) {
      if (n > left) return false;  // more than the declared size
      hash.update(data, n);
      is_written = out.write(data, n) && is_written;
      left -= n;
      return true;
    });
    if (!is_fed || left != 0 || !out.close() || !is_written)
      throw BadRequest("upload did not deliver exactly " + std::to_string(size) + " bytes", "file");
  }
  const std::string id = hash.hex16();
  std::string out_kind = kind;  // identical bytes under another extension reuse the stored file and kind
  if (const fs::path have = ref_path(id); !have.empty()) {
    std::string have_ext = lower(have.extension().string());
    if (!have_ext.empty()) have_ext.erase(0, 1);
    out_kind = ref_kind(have_ext);
  } else {
    os::atomic_replace(part, refs_ / (id + "." + ext), true);
  }

  const std::lock_guard<std::mutex> lock(index_mu_);
  json index = read_json(refs_ / "index.json");
  if (!index.is_object()) index = json::object();
  index[id] = name.filename().string();
  write_atomic(refs_ / "index.json", index.dump());
  return {id, out_kind};
}

fs::path Store::ref_path(std::string_view id) const {
  if (!is_id(id)) return {};
  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(refs_, ec))
    if (e.path().stem().string() == id) return e.path();
  return {};
}

output_name::ReservedPath Store::reserve_output(const json& s) const {
  output_name::Fields f;
  f.prompt = s.value("prompt", std::string{});
  f.seed = s.value("seed", std::uint64_t{0});
  f.frames = s.value("frames", 0);
  const std::string size = s.value("size", std::string{});
  if (const std::size_t x = size.find('x'); x != std::string::npos) {
    std::from_chars(size.data(), size.data() + x, f.width);
    std::from_chars(size.data() + x + 1, size.data() + size.size(), f.height);
  }
  f.model = fs::path(s.value("checkpoint", std::string{})).stem().string();
  if (s.contains("quant") && s["quant"].is_object()) f.quant = s["quant"].value("dit", std::string{});
  if (s.contains("refs") && s["refs"].is_array()) {
    const json index = read_json(refs_ / "index.json");
    for (const json& r : s["refs"]) {
      if (r.value("kind", std::string{}) != "video") continue;
      const std::string id = r.value("id", std::string{});
      if (index.is_object() && index.contains(id) && index[id].is_string()) f.guide = fs::path(index[id].get<std::string>()).stem().string();
      break;
    }
  }
  return output_name::reserve(output_name::Spec{.output = dir_}, f);  // a directory: auto-name, .png when frames == 1
}

void Store::write_sidecar(const fs::path& output, const json& page_state) const {
  write_atomic(sidecar_of(output), page_state.dump(2));
}

json Store::history(int limit) const {
  std::vector<std::pair<fs::file_time_type, fs::path>> found;
  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(dir_, ec)) {
    if (!e.is_regular_file(ec) || e.path().string().ends_with(k_sidecar_ext)) continue;
    if (!fs::exists(sidecar_of(e.path()), ec)) continue;
    found.emplace_back(e.last_write_time(ec), e.path());
  }
  std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  json out = json::array();
  for (const auto& [time, path] : found) {
    if (int(out.size()) >= limit) break;
    json state = read_json(sidecar_of(path));
    if (!state.is_object()) continue;  // corrupt sidecar: not listed
    json missing = json::array();
    const auto check = [&](const std::string& id) {
      if (!id.empty() && ref_path(id).empty() && std::find(missing.begin(), missing.end(), id) == missing.end()) missing.push_back(id);
    };
    if (state.contains("refs") && state["refs"].is_array())
      for (const json& r : state["refs"]) check(r.value("id", std::string{}));
    check(state.value("first_frame", std::string{}));
    check(state.value("last_frame", std::string{}));
    out.push_back({{"name", path.filename().string()}, {"output", path.string()},
                   {"thumb_frame", path.filename().string()}, {"state", std::move(state)}, {"missing_refs", std::move(missing)}});
  }
  return out;
}

void Store::remove(std::string_view output_name) const {
  const fs::path name{std::string(output_name)};
  if (name.empty() || name.filename() != name || name == "." || name == "..") throw BadRequest("invalid output name", "name");
  const fs::path out = dir_ / name;
  std::error_code ec;
  if (name.string().ends_with(k_sidecar_ext) || !fs::is_regular_file(out, ec) || !fs::is_regular_file(sidecar_of(out), ec))
    throw BadRequest("not a studio output: " + name.string(), "name");  // only files with a sidecar, never a sidecar
  fs::remove(out, ec);
  fs::remove(sidecar_of(out), ec);
}

RenderSpec to_spec(const json& s, const Store& store, const fs::path& out) {
  RenderSpec job;
  job.out = out.string();
  job.is_studio = true;
  const auto text = [&](const char* key) { return s.contains(key) && s[key].is_string() ? s[key].get<std::string>() : std::string{}; };
  const auto ref = [&](const std::string& id, const char* field) {
    const fs::path p = store.ref_path(id);
    if (p.empty()) throw BadRequest("unknown reference '" + id + "'", field);
    return p.string();
  };
  const char* current = "state";
  try {
    if (!s.is_object()) throw BadRequest("page state must be an object", "state");
    job.prompt = text("prompt");
    job.prompt_neg = text("prompt_neg");
    current = "size", job.size = text("size");
    if (!job.size.empty()) apply_size_spec(job.size, job.width, job.height, job.options, "size");
    if (const std::string audio = text("audio"); !audio.empty()) {
      if (!is_audio_mode_word(audio)) throw BadRequest("audio must be forced, generate or none, got '" + audio + "'", "audio");
      job.options.push_back("audio=" + audio);
    }
    current = "frames", job.frames = s.value("frames", 0);
    if (job.frames == 0 && is_image_output_ext(out)) job.frames = 1;
    current = "seed", job.seed = s.value("seed", std::uint64_t{0});
    current = "cfg", job.cfg = s.value("cfg", 0.0f);

    current = "refs";
    if (s.contains("refs"))
      for (const json& r : s.at("refs")) {
        std::string spec = ref(r.at("id").get<std::string>(), "refs");
        if (const std::string size = r.value("size", std::string{}); !size.empty()) spec += ":" + size;
        job.refs.push_back(std::move(spec));
      }
    if (const std::string id = text("first_frame"); !id.empty()) job.options.push_back("first-frame=" + ref(id, "first_frame"));
    if (const std::string id = text("last_frame"); !id.empty()) job.options.push_back("last-frame=" + ref(id, "last_frame"));

    if (const std::string ck = text("checkpoint"); !ck.empty()) job.options.push_back("checkpoint=" + checkpoint_name(ck));
    current = "quant";
    if (s.contains("quant"))
      for (const auto& [part, v] : s["quant"].items())
        if (v.is_string() && !v.get<std::string>().empty()) job.options.push_back("quant=" + part + "=" + v.get<std::string>());

    current = "loras";
    job.options.push_back("lora=none");  // first, so the server's own --lora defaults do not stack with the page's
    if (s.contains("loras"))
      for (const json& l : s["loras"]) {
        const std::string file = l.value("file", std::string{});
        if (file.empty()) continue;
        job.options.push_back("lora=" + lora_file(file) + ":" + num(l.value("strength", 1.0)) + ":" + l.value("mode", std::string("fold")));
      }

    current = "spark";
    if (s.contains("spark")) {
      const json& sp = s["spark"];
      job.options.push_back(std::string("spark=") + (sp.value("on", false) ? "on" : "off"));
      if (sp.contains("topk")) job.options.push_back("spark-topk=" + num(sp["topk"].get<double>()));
      if (sp.contains("warmup")) job.options.push_back("spark-warmup=" + num(sp["warmup"].get<double>()));
    }
    current = "steps";
    if (const int steps = s.value("steps", 0); steps > 0) job.options.push_back("steps=" + std::to_string(steps));
    current = "advanced";
    if (s.contains("advanced"))
      for (const auto& [raw, v] : s["advanced"].items()) {
        const std::string k = advanced_key(raw);
        if (k == "crf") {  // the encoder's setting, not an engine option
          const std::string text = v.is_string() ? v.get<std::string>() : v.dump();
          int crf = -1;
          const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), crf);
          if (ec != std::errc{} || end != text.data() + text.size() || crf < 0 || crf > 51)
            throw BadRequest("crf must be an integer 0-51, got '" + text + "'", "crf");
          job.video_encode.crf = crf;
          job.video_flags.has_crf = true;
          continue;
        }
        job.options.push_back(k + "=" + (v.is_string() ? v.get<std::string>() : v.dump()));
      }
  } catch (const json::exception& e) {
    throw BadRequest(std::string(current) + ": " + e.what(), current);
  }
  return job;
}

}
