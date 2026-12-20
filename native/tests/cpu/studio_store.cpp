#include "check.h"
#include "core/sha256.h"
#include "engine/options.h"
#include "studio_store.h"

#include <fstream>
#include <thread>
#include <string>
#include <vector>

using namespace tela;
using namespace tela::cli::studio;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::pair<std::string, std::string> put(Store& store, std::string_view name, const std::string& bytes) {
  return store.put_ref(name, bytes.size(), [&](const Store::Sink& sink) {  // pushed in 1 MiB pieces, as httplib does
    for (std::size_t pos = 0; pos < bytes.size(); pos += 1 << 20)
      if (!sink(bytes.data() + pos, std::min<std::size_t>(1 << 20, bytes.size() - pos))) return false;
    return true;
  });
}

std::size_t count_files(const fs::path& dir) {
  std::size_t n = 0;
  for (const auto& e : fs::directory_iterator(dir))
    if (e.is_regular_file() && e.path().extension() != ".json") ++n;
  return n;
}

void touch(const fs::path& p) { std::ofstream(p, std::ios::binary) << "x"; }

json state_with(const std::vector<std::string>& ids = {}) {
  json refs = json::array();
  for (const std::string& id : ids) refs.push_back({{"id", id}, {"kind", "picture"}, {"size", "0.92mp"}});
  return {{"prompt", "a red apple"}, {"prompt_neg", ""}, {"refs", refs}, {"first_frame", ""}, {"last_frame", ""},
          {"checkpoint", "minimax-h3-ref2va-int4.safetensors"},
          {"quant", {{"dit", "w4a8"}, {"text", ""}, {"vae-video-dec", ""}, {"attn-dense", ""}, {"attn-sparse", ""}}},
          {"loras", json::array({{{"file", "pika_h3_flex_ref2va_v1_bf16.safetensors"}, {"strength", 1.0}, {"mode", "branch"}}})},
          {"spark", {{"on", true}, {"topk", 0.2}, {"warmup", 0.2}}},
          {"size", "736x1024"}, {"frames", 73}, {"seed", 1489}, {"steps", 0}, {"cfg", 1.0}, {"audio", "forced"},
          {"advanced", json::object()}};
}

bool has(const std::vector<std::string>& v, const std::string& s) { return std::find(v.begin(), v.end(), s) != v.end(); }

void test_sha_known_answer() {
  check::require(Sha256::hex_of("abc", 3).starts_with("ba7816bf8f01cfea"), "SHA-256(abc) known answer");
}

void test_put_ref_dedup(const fs::path& root) {
  Store store(root / "dedup");
  const auto a = put(store, "a.png", "same bytes");
  const auto b = put(store, "b.png", "same bytes");
  check::require(a.first == b.first && a.first.size() == 16, "same bytes -> same id");
  check::require(count_files(root / "dedup/.studio/refs") == 1, "one file in refs/");
  const auto c = put(store, "a.png", "other bytes");
  check::require(c.first != a.first, "different bytes under the same name -> second id");
  check::require(count_files(root / "dedup/.studio/refs") == 2, "two files in refs/");
  check::require(!store.ref_path(a.first).empty() && store.ref_path("0123456789abcdef").empty(), "ref_path");
  check::require(store.ref_path("../x").empty(), "ref_path rejects non-ids");
}

void test_put_ref_kind(const fs::path& root) {
  Store store(root / "kind");
  check::require(put(store, "a.PNG", "1").second == "picture", "png");
  check::require(put(store, "a.mp4", "2").second == "video", "mp4");
  check::require(put(store, "a.wav", "3").second == "audio", "wav");
  check::require(!check::error_of([&] { put(store, "a.exe", "4"); }).empty(), "exe throws");
  bool param_ok = false;
  try { put(store, "a.exe", "4"); } catch (const cli::BadRequest& e) { param_ok = e.param == "filename"; }
  check::require(param_ok, "exe BadRequest param is filename");
  check::require(!check::error_of([&] {
    store.put_ref("s.png", 100, [](const Store::Sink& sink) { return sink("abc", 3); });
  }).empty(), "short upload throws");
  check::require(!check::error_of([&] {
    store.put_ref("s.png", 2, [](const Store::Sink& sink) { return sink("abc", 3); });
  }).empty(), "an upload longer than its declared size throws");
  check::require(!check::error_of([&] {
    store.put_ref("s.png", 3, [](const Store::Sink&) { return false; });
  }).empty(), "a cut feed throws");
}

void test_put_ref_threads(const fs::path& root) {
  Store store(root / "threads");
  std::vector<std::string> bytes(4), ids(4);
  for (int i = 0; i < 4; ++i) bytes[i] = std::string(3 << 20, char('a' + i)) + std::to_string(i);
  std::vector<std::thread> pool;
  for (int i = 0; i < 4; ++i) pool.emplace_back([&, i] { ids[i] = put(store, "t" + std::to_string(i) + ".png", bytes[i]).first; });
  for (std::thread& t : pool) t.join();
  for (int i = 0; i < 4; ++i) {
    std::ifstream f(store.ref_path(ids[i]), std::ios::binary);
    const std::string got((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    check::require(Sha256::hex_of(got.data(), got.size()).starts_with(ids[i]), "stored bytes hash to id " + std::to_string(i));
  }
  check::require(count_files(root / "threads/.studio/refs") == 4, "no stray temp files");
}

void test_put_ref_throwing_reader(const fs::path& root) {
  Store store(root / "throw");
  check::require(!check::error_of([&] {
    const std::string chunk(1 << 20, 'x');
    store.put_ref("a.png", 3 << 20, [&](const Store::Sink& sink) {
      (void)sink(chunk.data(), chunk.size());
      throw std::runtime_error("disconnect");
      return true;
    });
  }).empty(), "feed exception propagates");
  check::require(count_files(root / "throw/.studio/refs") == 0, "no .part left behind");
}

void test_put_ref_other_extension(const fs::path& root) {
  Store store(root / "ext");
  const auto a = put(store, "a.png", "same");
  const auto b = put(store, "a.jpg", "same");
  const auto c = put(store, "a.wav", "same");
  check::require(a.first == b.first && a.first == c.first, "same id");
  check::require(count_files(root / "ext/.studio/refs") == 1, "one file");
  check::require(store.ref_path(a.first).extension() == ".png", "first extension wins");
  check::require(b.second == "picture" && c.second == "picture", "kind follows the stored file");
}

void test_to_spec_options(const fs::path& root) {
  Store store(root / "job");
  const std::string id = put(store, "r.png", "pic").first;
  json s = state_with({id});
  s["loras"].push_back({{"file", "b.safetensors"}, {"strength", 0.75}, {"mode", "fold"}});
  const cli::RenderSpec job = to_spec(s, store, root / "job/out.mp4");
  for (const char* want : {"checkpoint=minimax-h3-ref2va-int4.safetensors", "quant=dit=w4a8", "lora=none",
                           "lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch", "lora=b.safetensors:0.75:fold", "spark=on"})
    check::require(has(job.options, want), std::string("missing option ") + want);
  check::require(job.refs.size() == 1 && job.refs[0].ends_with(":0.92mp"), "ref spec path:size");
  check::require(job.is_studio, "a studio job is marked, so the render lock reports whose turn it is");
  check::require(job.width == 736 && job.height == 1024, "size becomes the spec's width and height");
  check::require(has(job.options, "audio=forced"), "audio becomes an engine option");
  check::require(job.size == "736x1024" && job.frames == 73 && job.seed == 1489 && job.out == (root / "job/out.mp4").string(), "plain fields");
  std::vector<std::string_view> views(job.options.begin(), job.options.end());
  (void)engine::parse(views);

  json adv = state_with();
  adv["steps"] = 8;
  adv["advanced"] = {{"sampler", "euler"}, {"crf", "18"}};
  adv["first_frame"] = id;
  const cli::RenderSpec j2 = to_spec(adv, store, "o.mp4");
  check::require(has(j2.options, "steps=8") && has(j2.options, "sampler=euler"), "steps + advanced");
  check::require(j2.video_flags.has_crf && j2.video_encode.crf == 18 && !has(j2.options, "crf=18"), "advanced crf is an encode setting, not an engine option");
  json bad_crf = state_with();
  bad_crf["advanced"] = {{"crf", "x"}};
  check::require(check::error_of([&] { (void)to_spec(bad_crf, store, "o.mp4"); }).find("crf") != std::string::npos,
                 "a non-numeric crf names the field");
  check::require(has(j2.options, "first-frame=" + store.ref_path(id).string()), "first-frame option");
  std::vector<std::string_view> v2(j2.options.begin(), j2.options.end());
  (void)engine::parse(v2);
}

void test_to_spec_policy(const fs::path& root) {  // tela-rocm: the page's own settings, nothing the agent path refuses
  Store store(root / "policy");
  const auto error = [&](const json& s) { return check::error_of([&] { (void)to_spec(s, store, "o.mp4"); }); };
  for (const char* key : {"device", "reset", "models", "Device", "first-frame", "first_frame", "image-vae", "lora",
                          "checkpoint", "steps", "bogus", ""}) {
    json s = state_with();
    s["advanced"] = {{key, "1"}};
    const std::string msg = error(s);
    check::require(msg.find("cannot be set from the studio") != std::string::npos,
                   std::string("advanced '") + key + "' is refused: " + msg);
  }
  json ok = state_with();
  ok["advanced"] = {{"window_frames", "56"}, {"Step-Cache", "reuse"}, {"shift", "3/3"}, {"window-rope", "global"},
                    {"window-overlap", 8}, {"window-blend", "pin"}, {"sampler", "lcm"}};
  const cli::RenderSpec job = to_spec(ok, store, "o.mp4");
  for (const char* want : {"window-frames=56", "step-cache=reuse", "shift=3/3", "window-rope=global", "window-overlap=8",
                           "window-blend=pin", "sampler=lcm"})
    check::require(has(job.options, want), std::string("allowed advanced option ") + want);
  std::vector<std::string_view> views(job.options.begin(), job.options.end());
  (void)engine::parse(views);

  for (const char* mode : {"forced", "generate", "none", "NONE", ""}) {
    json s = state_with();
    s["audio"] = mode;
    check::require(error(s).empty(), std::string("audio '") + mode + "' is accepted");
  }
  for (const char* mode : {"loud", "forced=1", "none,device=1"}) {
    json s = state_with();
    s["audio"] = mode;
    check::require(error(s).find("audio") != std::string::npos, std::string("audio '") + mode + "' is refused");
  }
  for (const char* ck : {"C:/models/x.safetensors", "../x.safetensors", "sub/x.safetensors", "sub\\x.safetensors", "x:y"}) {
    json s = state_with();
    s["checkpoint"] = ck;
    check::require(error(s).find("checkpoint") != std::string::npos, std::string("checkpoint '") + ck + "' is refused");
  }
  for (const char* file : {"C:/x.safetensors", "/etc/x.safetensors", "../x.safetensors", "style\\..\\x", "c:x"}) {
    json s = state_with();
    s["loras"] = json::array({{{"file", file}, {"strength", 1.0}, {"mode", "fold"}}});
    check::require(error(s).find("LoRA") != std::string::npos, std::string("LoRA '") + file + "' is refused");
  }
  json sub = state_with();
  sub["loras"] = json::array({{{"file", "style/Ink.safetensors"}, {"strength", 1.0}, {"mode", "fold"}}});
  check::require(has(to_spec(sub, store, "o.mp4").options, "lora=style/Ink.safetensors:1:fold"),
                 "a LoRA in a loras/ subfolder is accepted, as /studio/models lists it");
}

void test_to_spec_missing_ref(const fs::path& root) {
  Store store(root / "missing");
  const std::string msg = check::error_of([&] { to_spec(state_with({"deadbeefdeadbeef"}), store, "o.mp4"); });
  check::require(msg.find("deadbeefdeadbeef") != std::string::npos, "missing ref message names the id: " + msg);
  json bad = state_with();
  bad["frames"] = "many";
  check::require(!check::error_of([&] { to_spec(bad, store, "o.mp4"); }).empty(), "wrong type throws");
}

void test_sidecar_and_history(const fs::path& root) {
  Store store(root / "hist");
  const std::string id = put(store, "r.png", "pic").first;
  const json s = state_with({id});
  touch(root / "hist/a.mp4");
  store.write_sidecar(root / "hist/a.mp4", s);
  touch(root / "hist/nosidecar.mp4");
  json h = store.history();
  check::require(h.size() == 1, "only outputs with sidecars are listed");
  check::require(h[0]["state"] == s && h[0]["missing_refs"].empty() && h[0]["name"] == "a.mp4", "roundtrip");

  fs::remove(store.ref_path(id));
  h = store.history();
  check::require(h[0]["missing_refs"] == json::array({id}) && h[0]["state"] == s, "missing ref reported, state kept");

  touch(root / "hist/b.mp4");
  store.write_sidecar(root / "hist/b.mp4", s);
  fs::last_write_time(root / "hist/a.mp4", fs::last_write_time(root / "hist/b.mp4") - std::chrono::hours(1));
  check::require(store.history()[0]["name"] == "b.mp4", "newest first");
  check::require(store.history(1).size() == 1, "limit");
}

void test_remove_keeps_refs(const fs::path& root) {
  Store store(root / "rm");
  put(store, "r.png", "pic");
  touch(root / "rm/a.mp4");
  store.write_sidecar(root / "rm/a.mp4", state_with());
  store.remove("a.mp4");
  check::require(!fs::exists(root / "rm/a.mp4") && !fs::exists(root / "rm/a.mp4.studio.json"), "output and sidecar removed");
  check::require(count_files(root / "rm/.studio/refs") == 1, "refs untouched");
  check::require(!check::error_of([&] { store.remove("../x"); }).empty(), "traversal rejected");
  touch(root / "rm/notes.txt");
  bool param_ok = false;
  try { store.remove("notes.txt"); } catch (const cli::BadRequest& e) { param_ok = e.param == "name"; }
  check::require(param_ok && fs::exists(root / "rm/notes.txt"), "unrelated file rejected and kept");
  touch(root / "rm/b.mp4");
  store.write_sidecar(root / "rm/b.mp4", state_with());
  check::require(!check::error_of([&] { store.remove("b.mp4.studio.json"); }).empty(), "sidecar name rejected");
  check::require(fs::exists(root / "rm/b.mp4") && fs::exists(root / "rm/b.mp4.studio.json"), "output and sidecar kept");
}

void test_reserve_output(const fs::path& root) {
  Store store(root / "res");
  json s = state_with();
  s["frames"] = 1;
  const auto png = store.reserve_output(s);
  check::require(png.path().extension() == ".png" && png.path().parent_path() == root / "res", "image output");
  s["frames"] = 73;
  const auto mp4 = store.reserve_output(s);
  check::require(mp4.path().extension() == ".mp4" && mp4.path() != png.path(), "video output");
}

}

int main() {
  return check::run("studio_store", [] {
    const fs::path root = check::scratch("studio_store");
    fs::remove_all(root);
    fs::create_directories(root);
    test_sha_known_answer();
    test_put_ref_dedup(root);
    test_put_ref_kind(root);
    test_put_ref_threads(root);
    test_put_ref_throwing_reader(root);
    test_put_ref_other_extension(root);
    test_to_spec_options(root);
    test_to_spec_policy(root);
    test_to_spec_missing_ref(root);
    test_sidecar_and_history(root);
    test_remove_keeps_refs(root);
    test_reserve_output(root);
  });
}
