# tela studio Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `tela studio`, a browser page served by `tela serve`. You type a prompt, drop in references, pick weights, LoRAs and attention, watch the render form live with memory in view, and recall past renders.

**Architecture:**
- The page (plain HTML/CSS/JS, embedded into `tela.exe` at build time) polls new `/studio/*` routes on the existing `ApiRouter`.
- A `StudioHub` owned by the server turns the engine's `tela_progress_event`s into a small JSON state and a raw RGB preview frame. It is registered only while a page has polled in the last 5 s.
- A `StudioStore` keeps uploaded references, per-render sidecars and the history list under `TELA_OUTPUT_DIR`.
- Two additive ABI exports report GPU capabilities and this engine's own VRAM.

**Tech Stack:**
- C++20 (`apps/h3`, `src/engine`) and `nlohmann::json` (already vendored).
- Plain ES2020 JS, no framework, CDN, or bundler.
- CMake generates an embedded asset header.
- Tests: tela's `check.h` harness, with `tests/cpu` for the server and store, and `tests/l0` for the GPU export.

**Spec:** `docs/superpowers/specs/2026-12-07-tela-studio-design.md`

## Global Constraints

- **Zero new runtimes:** no Python, Node, or Electron, and no download step. The page ships inside `tela.exe` and works offline.
- **Loopback only:** studio binds to loopback only, and a non-loopback `--listen` with studio enabled is refused. Default address `127.0.0.1:8765`.
- **No cost when no page is open:** with no page polling in the last **5 s**, no preview hook is registered and renders run exactly as today.
- **Sampling never waits on the page:** only the newest preview frame is kept, and preview frames have an edge of at most **256 px**.
- **One render at a time:** a studio render takes the same `ServerState::render_mu` as agent requests and waits its turn. It is never refused for being busy, and it is never added to `/v1/videos`.
- **Outputs:** written to `TELA_OUTPUT_DIR` with CLI auto-naming (`apps/h3/output_name.h`).
- **Uploads:** copied once to `TELA_OUTPUT_DIR/.studio/refs/<content-hash>.<ext>`.
- **Sidecars:** `<output>.studio.json`.
- **Unsupported options:** greyed out with a reason taken from the engine's capability export, never from a hard-coded list.
- **GPU panel:** information-only (name, memory, cc). There is no device switching from the page.
- **Fork discipline:**
  - both the CUDA and HIP builds compile;
  - upstream files are changed only by addition, marked `tela-rocm`;
  - existing routes and their responses are unchanged;
  - `python scripts/perf_lint.py` and `python scripts/style_scan.py . --strict` pass;
  - follow `docs/CODING_STYLE.md`.
- **Build and test (HIP, Windows):**
  - build with `native\hip\build.cmd -DTELA_TESTS=ON`, or for one target, `cmake --build build\hip --target <t>` from a VS x64 prompt;
  - run tests with `ctest --test-dir build\hip -R <name> --output-on-failure`.

## Review Focus

1. **A guide video larger than 64 MiB is dropped.** The existing body limit is 64 MiB. The upload must stream to disk and accept files up to 2 GiB. Above that it returns 413 with a message the page shows on the chip. Covered by a test in Task 4.
2. **The browser tab is closed or reloaded mid-render.** The render finishes, the output and sidecar are written, and a reopened page shows it in History along with the current state. Covered by a test in Task 4.
3. **The engine fails mid-render (OOM, bad option, missing file).** The state goes to `failed` with the engine's message, Render is enabled again, and the next render succeeds. Covered by a test in Task 4.
4. **The same file is dropped twice, or two files share a name.** Uploads are deduplicated by content hash, so the same content gives one stored ref. Different content with the same name gives two refs. Covered by a test in Task 3.
5. **A history entry's reference file was deleted from `.studio/refs`.** Restoring it still loads the prompt and settings, and that chip shows as missing. Rendering is blocked until the chip is removed or replaced. Covered by a test in Task 3 and a page check in Task 6.

---

## File Map

| File | Responsibility |
|---|---|
| `include/tela/engine.h`, `src/engine/c_api.cpp` (modify) | `tela_caps`, `tela_vram_held` exports |
| `apps/h3/studio_hub.h/.cpp` (create) | watch heartbeat, event → state JSON, latest preview frame |
| `apps/h3/studio_store.h/.cpp` (create) | ref uploads, sidecars, history list/delete, page state → `RenderJob` |
| `apps/h3/serve.h`, `apps/h3/serve.cpp` (modify) | `/studio/*` routes, streamed upload, hub relay in `execute_render` |
| `apps/h3/main.cpp` (modify) | `tela studio` subcommand, `--studio` flag, browser open |
| `apps/h3/studio/index.html`, `studio.css`, `studio.js` (create) | the page (layout A · Studio) |
| `cmake/embed_assets.cmake` (create), `CMakeLists.txt` (modify) | generate `studio_assets.h` |
| `tests/l0/engine_caps.cpp`, `tests/cpu/studio_hub.cpp`, `tests/cpu/studio_store.cpp`, `tests/cpu/engine_serve.cpp` (create/modify) | tests |
| `docs/studio.md` (create), `skills/tela/SKILL.md` (modify) | docs |

---

### Task 1: Engine exports for capabilities and own VRAM

**Files:**
- Modify: `include/tela/engine.h` (after `tela_free_vram`), `src/engine/c_api.cpp`, `src/engine/engine.cpp`
- Test: `tests/l0/engine_caps.cpp`, registered in `native/hip/hip.cmake` **and** `CMakeLists.txt` next to the other `tela_add_test(l0 ...)` lines

**Interfaces:**
- Produces:
  ```c
  typedef struct h3_cap { const char* part; const char* value; int supported; const char* reason; } h3_cap;
  // Fills up to `capacity` entries; returns the total count. part ∈ {"dit","text","vae-video-dec","attn-dense","attn-sparse"}.
  TELA_API int tela_caps(const tela_engine* engine, h3_cap* out, int capacity);
  // Device bytes this engine holds (arena + heap + resident weights), not the whole process or other processes.
  TELA_API size_t tela_vram_held(const tela_engine* engine);
  ```
- `reason` is a static string, for example `"needs sm_120/sm_121"`, and is `""` when supported. Values cover every `--quant` value per part listed in the skill's flag table. Decide support with `gpu::supported(...)` against the engine's `gpu::Facts`.

- [ ] **Step 1: Write the failing test `tests/l0/engine_caps.cpp`.**
  - `test_caps_cover_all_parts`: open an engine with `tela_open` (no checkpoint needed, so skip with exit 77 if no GPU). Call `tela_caps(e, nullptr, 0)` for the count, then fill a vector. Require at least one entry for each of the 5 parts, and require that `w4a8` for `dit` is supported.
  - `test_caps_reason_when_unsupported`: require that every entry with `supported == 0` has a non-empty `reason`. When `cc < 120` (read from `gpu::Facts`), require that `dit=nvfp4` and `attn-dense=fp4` are unsupported.
  - `test_vram_held_nonzero_after_open`: require `tela_vram_held(e) > 0` and `< total` from `cudaMemGetInfo`.
- [ ] **Step 2: Run it and confirm it fails to link.** Run `cmake --build build\hip --target test_engine_caps`. Expected: unresolved `tela_caps`.
- [ ] **Step 3: Implement the two exports.** `tela_caps` iterates a static table of (part, value) pairs. `tela_vram_held` sums the engine's arena and heap reservations plus resident weight bytes, using the counters the engine already keeps for `peak_bytes` and residency. Bump nothing in `tela_abi_version`; these are additive like the other v2 exports. Mark the header lines `tela-rocm`.
- [ ] **Step 4: Run it and confirm it passes.** Run `ctest --test-dir build\hip -R engine_caps --output-on-failure`. Expected: PASS on the RX 9070.
- [ ] **Step 5: Commit.** Message: `engine: add tela_caps and tela_vram_held exports`.

---

### Task 2: StudioHub — watch heartbeat, live state, preview frame

**Files:**
- Create: `apps/h3/studio_hub.h`, `apps/h3/studio_hub.cpp`, and add the `.cpp` to `h3-cli` in `CMakeLists.txt:314`
- Test: `tests/cpu/studio_hub.cpp`, registered with `tela_add_test(cpu studio_hub tests/cpu/studio_hub.cpp tela_engine)` plus the `apps/h3` include and the hub source

**Interfaces:**
- Consumes: `project_latent_rgb`, `select_keyframe_indices`, `resize_rgb` from `apps/h3/preview.h`.
- Produces (`namespace tela::cli::studio`):
  ```cpp
  enum class Phase : std::uint8_t { idle, waiting, encoding, sampling, decoding, done, failed };
  struct Frame { std::uint64_t seq = 0; int width = 0, height = 0, count = 0; std::vector<std::uint8_t> rgb; };  // count frames side by side
  class Hub {
   public:
    explicit Hub(std::chrono::milliseconds watch_window = std::chrono::seconds(5));
    void touch();                                   // called by every /studio/* request
    bool watching() const;                          // touched within watch_window
    void begin(std::string output_name);            // phase = waiting (queued on render lock)
    void observe(const tela_progress_event& ev);      // updates state; on STEP_X0 / DECODE_DONE replaces frame
    void finish(const std::string& out_path);       // phase = done
    void fail(std::string message);                 // phase = failed
    void reloading(bool on);                        // state.reloading: weights reload in tela_set
    nlohmann::json state(std::uint64_t vram_free_mb, std::uint64_t vram_total_mb, std::size_t held_bytes) const;
    Frame frame() const;                            // copy of latest
  };
  ```
- `state()` JSON keys are fixed for Task 6: `phase, step, steps, block, blocks, stage_ms, encode_ms, dit_ms, decode_ms, resident_blocks, total_blocks, streaming, spark, spark_topk, quant, gpu_name, cc, frame_seq, output, error, reloading, vram {total_mb, used_mb, held_mb, other_mb}`. Compute `other_mb` as `used_mb - held_mb`, clamped at 0.

- [ ] **Step 1: Write the failing tests.**
  - `test_watch_window`: build `Hub h(50ms)`. Require `!h.watching()`, then `touch()` makes `watching()` true, then after sleeping 80 ms it is false.
  - `test_step_x0_makes_frame`: send a synthetic `STEP_X0` event with a host `denoised` buffer `[24,1,4,4]` and `is_device=0`. Require `frame().seq == 1`, `width*height*3*count == rgb.size()`, and an edge of at most 256.
  - `test_video_keyframes`: with `video_t = 19`, require `frame().count == select_keyframe_indices(19).size()`.
  - `test_latest_only`: send two STEP_X0 events and require `seq == 2` with only one frame stored.
  - `test_phases`: in order, `begin`→`waiting`, `ENCODE_START`→`encoding`, `SAMPLE_START`→`sampling`, `DECODE_START`→`decoding`, `finish`→`done`. Separately, `fail("oom")` gives `phase == "failed"` and `error == "oom"`.
  - `test_vram_split`: `state(free=4000,total=16000,held=10ull<<30)` gives `used_mb == 12000`, `held_mb == 10240` and `other_mb == 1760`.
- [ ] **Step 2: Run them and confirm they fail.** Run `cmake --build build\hip --target test_studio_hub`. Expected: missing header.
- [ ] **Step 3: Implement `Hub`.** Guard all members with one `std::mutex`. For a device `denoised`, copy only the keyframe slices to host with `cudaMemcpyAsync` on `ev.cuda_stream`, then `cudaStreamSynchronize` on that stream. Annotate it `// perf-lint-ok: preview only while a studio page is watching`. Downscale to an edge of at most 256 with `resize_rgb`.
- [ ] **Step 4: Run the tests and confirm they pass.** Run `ctest --test-dir build\hip -R studio_hub --output-on-failure`. Expected: PASS.
- [ ] **Step 5: Commit.** Message: `studio: add StudioHub live state and preview frames`.

---

### Task 3: StudioStore — refs, sidecars, history, page state to RenderJob

**Files:**
- Create: `apps/h3/studio_store.h`, `apps/h3/studio_store.cpp`, and add them to `h3-cli`
- Test: `tests/cpu/studio_store.cpp`, registered with `tela_add_test(cpu studio_store ...)`

**Interfaces:**
- Consumes: `cli::RenderJob` (`serve.h:79`), `output_name::reserve/Spec/Fields` (`output_name.h:44-86,508`).
- Produces (`namespace tela::cli::studio`):
  ```cpp
  class Store {
   public:
    explicit Store(std::filesystem::path output_dir);          // creates output_dir/.studio/refs
    // Streams `size` bytes from `read` into refs/<sha256-16hex>.<ext>; returns {id, kind} where kind ∈ picture|video|audio.
    std::pair<std::string, std::string> put_ref(std::string_view filename, std::uint64_t size,
                                                const std::function<std::size_t(char*, std::size_t)>& read);
    std::filesystem::path ref_path(std::string_view id) const;  // empty if missing
    output_name::ReservedPath reserve_output(const nlohmann::json& page_state) const;
    void write_sidecar(const std::filesystem::path& output, const nlohmann::json& page_state) const;
    nlohmann::json history(int limit = 200) const;              // newest first: [{name, output, thumb_frame, state, missing_refs:[ids]}]
    void remove(std::string_view output_name) const;            // output + sidecar, never refs
  };
  // Page state (JSON, schema below) -> RenderJob; throws BadRequest naming the field on bad input or a missing ref.
  RenderJob to_job(const nlohmann::json& page_state, const Store& store, const std::filesystem::path& out);
  ```
- Page state schema, shared with Task 6 (exact keys):
  ```json
  {"prompt":"", "prompt_neg":"", "refs":[{"id":"","kind":"picture|video|audio","size":"0.92mp|WxH|"}],
   "first_frame":"<id>|", "last_frame":"<id>|", "checkpoint":"<file>",
   "quant":{"dit":"","text":"","vae-video-dec":"","attn-dense":"","attn-sparse":""},
   "loras":[{"file":"","strength":1.0,"mode":"fold|branch|ref"}],
   "spark":{"on":true,"topk":0.2,"warmup":0.2}, "size":"736x1024|0.92mp", "frames":73, "seed":1489,
   "steps":0, "cfg":1.0, "audio":"forced|generate|none|", "advanced":{"<option>":"<value>"}}
  ```
- `to_job` maps each field as follows:
  - `refs` → `job.refs` as `path[:size]`, in order;
  - `checkpoint` → `checkpoint=<file>`;
  - each non-empty `quant` entry → `quant=<part>=<v>`;
  - `loras` → `lora=none` first, then `lora=<file>:<strength>:<mode>`;
  - `spark` → `spark=on|off`, `spark-topk=`, `spark-warmup=`;
  - `steps > 0` → `steps=N`;
  - each `advanced` pair → `k=v`;
  - `first_frame` and `last_frame` → `first-frame=<path>` and `last-frame=<path>`.
  - Every produced option must parse with `engine::parse`.

- [ ] **Step 1: Write the failing tests.**
  - `test_put_ref_dedup`: put the same bytes twice under different names and require the same id with one file in `refs/`. Put different bytes under the same name and require two ids.
  - `test_put_ref_kind`: `.png`→picture, `.mp4`→video, `.wav`→audio, and `.exe` throws `BadRequest`.
  - `test_to_job_options`: build a full page state with the values above and require `job.options` to contain exactly `"checkpoint=minimax-h3-ref2va-int4.safetensors"`, `"quant=dit=w4a8"`, `"lora=none"`, `"lora=pika_h3_flex_ref2va_v1_bf16.safetensors:1:branch"` and `"spark=on"`. Also require that `engine::parse(views)` does not throw.
  - `test_to_job_missing_ref`: an unknown ref id throws `BadRequest` whose message contains the id.
  - `test_sidecar_roundtrip`: `write_sidecar(out, s)`, then `history()[0]["state"] == s` with `missing_refs` empty.
  - `test_history_missing_ref`: delete the ref file, then require that `history()[0]["missing_refs"]` holds its id and `state` is still present.
  - `test_history_only_sidecars`: an output without a sidecar is not listed.
  - `test_remove_keeps_refs`: `remove(name)` deletes the output and sidecar, and `refs/` is unchanged.
- [ ] **Step 2: Run them and confirm they fail.** Run `cmake --build build\hip --target test_studio_store`. Expected: missing header.
- [ ] **Step 3: Implement `Store` and `to_job`.** Hash with a small streaming SHA-256 (or the hash the encode cache uses in `src/engine/cache.*`, if exposed), truncated to 16 hex characters. Write to a `.part` temp file, then rename. Name outputs through `output_name::reserve` with `Spec{.output = output_dir}` and `Fields` filled from the page state.
- [ ] **Step 4: Run the tests and confirm they pass.** Run `ctest --test-dir build\hip -R studio_store --output-on-failure`. Expected: PASS.
- [ ] **Step 5: Commit.** Message: `studio: add StudioStore for refs, sidecars and history`.

---

### Task 4: Server routes, streamed upload, hub relay

**Files:**
- Modify: `apps/h3/serve.h`:
  - `RenderBackend`, adding `std::shared_ptr<studio::Hub> hub; std::shared_ptr<studio::Store> store; std::function<nlohmann::json()> caps; std::function<std::size_t()> vram_held;`;
  - `ApiRouter::dispatch`, adding `/studio/*` before the 404.
- Modify: `apps/h3/serve.cpp`:
  - `handle_client` streams the body for `POST /studio/upload` before the 64 MiB check;
  - `relay_progress` also feeds `hub->observe` when `hub && hub->watching()`;
  - `execute_render` registers the relay when `on_progress || hub watching`.
- Test: `tests/cpu/engine_serve.cpp`, adding `test_studio_routes()` and calling it from `main`.

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces these routes (all JSON unless stated; every `/studio/*` request calls `hub->touch()`; 404 when `hub` is null, meaning studio is disabled):

| Method, path | Behaviour |
|---|---|
| `GET /studio`, `/studio/studio.js`, `/studio/studio.css` | embedded assets (Task 6), `text/html`, `text/javascript`, `text/css` |
| `GET /studio/state` | `hub->state(vram..., vram_held())` |
| `GET /studio/frame` | raw RGB body, `application/octet-stream`, headers `X-Frame-Seq`, `X-Frame-Width`, `X-Frame-Height`, `X-Frame-Count`; 204 when no frame |
| `GET /studio/caps` | `{"gpu":name,"cc":N,"vram_total_mb":N,"caps":[{part,value,supported,reason}]}` |
| `GET /studio/models` | `backend.list_models()` filtered to checkpoints plus `loras/` files: `{"checkpoints":[...],"loras":[...]}` |
| `POST /studio/upload` | header `X-Filename`, raw body ≤ **2 GiB**, streamed into `store->put_ref` → `{"id","kind"}`; 413 above 2 GiB |
| `POST /studio/render` | body = page state; returns `202 {"output": name}` at once; runs on a detached worker: `hub->begin` → `backend.render(to_job(...))` (waits on `render_mu`) → `write_sidecar` → `hub->finish`; on exception `hub->fail(what)` |
| `GET /studio/history` | `store->history()` |
| `DELETE /studio/history/<name>` | `store->remove(name)` → 204 |
| `GET /studio/output/<name>` | the output file from `TELA_OUTPUT_DIR` by bare name (content type by extension); 400 for names with `/`, `\` or `..` |

- [ ] **Step 1: Write the failing tests in `test_studio_routes()`.** Use the existing `make_req` and a fake `RenderBackend` whose `render` sleeps 50 ms and writes a 1-byte file.
  - Requests to `/studio/state` with `hub == nullptr` return 404.
  - `GET /studio/state` returns `phase == "idle"`, and afterwards `hub->watching()` is true.
  - `POST /studio/render` returns 202. Poll `/studio/state` until `phase == "done"`, then `/studio/history` has 1 entry whose `state.prompt` matches.
  - A fake render that throws `"out of memory"` gives `phase == "failed"`, with `error` containing it. A second render then succeeds. This is Review Focus 3.
  - Mid-render, stop polling; the render still finishes and the sidecar exists. This is Review Focus 2.
  - Busy: hold the fake backend's lock in a thread; `/studio/render` still returns 202 and the state shows `"waiting"` until the lock is released.
  - `/v1/videos` lists 0 jobs after a studio render.
  - `GET /studio/output/..%5Csecret` and `GET /studio/output/a/b.mp4` return 400; the finished render's name returns 200 with its bytes.
  - For the streaming upload, call `handle_client` over a socketpair (or the existing socket test helper) with a 70 MiB body and require 200 and the stored size to match. A declared `Content-Length` of `2 GiB + 1` gets 413. This is Review Focus 1.
- [ ] **Step 2: Run them and confirm they fail.** Run `cmake --build build\hip --target test_engine_serve && ctest --test-dir build\hip -R engine_serve`. Expected: the new asserts fail.
- [ ] **Step 3: Implement the routes and the relay.** In `serve.cpp`'s `main`:
  - when studio is enabled, create the hub and store with `output_name::default_dir()`;
  - set `backend.caps` from `tela_caps`, and `backend.vram_held` from `tela_vram_held`.
  - The relay must not take `render_mu`, which the render thread already holds.
  - In `execute_render`, wrap the `tela_set` call (options changed) in `hub->reloading(true/false)` when the hub is watching, so the page can show "reloading weights".
- [ ] **Step 4: Run and confirm everything passes.** Run `ctest --test-dir build\hip -R "engine_serve|studio" --output-on-failure`. Expected: PASS, with existing serve tests unchanged.
- [ ] **Step 5: Commit.** Message: `serve: add /studio routes, streamed uploads and live relay`.

---

### Task 5: `tela studio` command

**Files:**
- Modify: `apps/h3/main.cpp`:
  - the `studio` subcommand next to `serve`;
  - a `--studio` flag in `parse_serve` (`main.cpp:260`);
  - the help text at `main.cpp:83`.
- Modify: `apps/h3/serve.h`: `ServeConfig` gains `bool studio = false, open_browser = false;`.
- Test: `tests/cpu/engine_serve.cpp`, adding `test_studio_cli()` (this test already links `h3-cli` objects; follow the existing `parse_serve` tests).

**Interfaces:**
- Produces:
  - `tela studio [serve flags]` is `parse_serve` with `studio = open_browser = true`;
  - `tela serve --studio` sets `studio = true`;
  - `bool is_loopback(std::string_view host)` accepts `127.0.0.0/8`, `::1` and `localhost`.

- [ ] **Step 1: Write the failing tests.**
  - `parse_serve({"--studio"}).studio` is true.
  - The studio subcommand's config has `open_browser` true and host `127.0.0.1`, port `8765`.
  - `--studio --listen 0.0.0.0:8765` throws, with a message containing `loopback`.
  - `is_loopback("127.0.0.2")` is true, `is_loopback("::1")` is true, and `is_loopback("192.168.1.5")` is false.
- [ ] **Step 2: Run them and confirm they fail.**
- [ ] **Step 3: Implement.** After the listener is up and the engine is ready, open the browser:
  - on Windows, `ShellExecuteW(nullptr, L"open", L"http://127.0.0.1:8765/studio", ...)`;
  - elsewhere, `xdg-open` or `open` via `posix_spawn`;
  - log the URL either way.
- [ ] **Step 4: Run the tests and confirm they pass.** Then run `build\hip\tela.exe studio` by hand and confirm the browser opens on `/studio` and the page loads; until Task 6 a placeholder page is fine.
- [ ] **Step 5: Commit.** Message: `cli: add tela studio command`.

---

### Task 6: The page (layout A · Studio)

**Files:**
- Create: `apps/h3/studio/index.html`, `apps/h3/studio/studio.css`, `apps/h3/studio/studio.js`
- Create: `cmake/embed_assets.cmake`, which reads each file with `file(READ ... HEX)` into `${CMAKE_BINARY_DIR}/generated/studio_assets.h` as `inline constexpr unsigned char k_studio_<name>[] = {...}; inline constexpr std::size_t k_studio_<name>_size`. Byte arrays avoid MSVC's string-literal length limit.
- Modify: `CMakeLists.txt` to run it as a custom command that `h3-cli` depends on. Re-run when assets change.
- Test: `tests/cpu/engine_serve.cpp`, adding `test_studio_assets()`.

**Interfaces:**
- Consumes: the Task 4 routes and the Task 3 page-state schema, exactly.
- The visual reference is the mockup "A · Studio", copied into `docs/superpowers/specs/2026-12-07-tela-studio-layout.html` in Step 0. Use a dark monospace theme that matches the CLI HUD.

- [ ] **Step 0: Copy the approved mockup.** Copy `layout.html` from the brainstorm session into `docs/superpowers/specs/2026-12-07-tela-studio-layout.html` as the visual reference.
- [ ] **Step 1: Write the failing test `test_studio_assets`.**
  - `GET /studio` returns 200 `text/html`, and the body contains `id="render"`, `id="prompt"`, `id="refs"`, `id="preview"` and `id="memory"`.
  - `GET /studio/studio.js` returns 200 `text/javascript`.
  - The HTML has no `http://` or `https://` URL other than relative ones, so it works offline.
- [ ] **Step 2: Run it and confirm it fails.**
- [ ] **Step 3: Implement the page.** `studio.js` behaviour, with fixed IDs:
  - On load, fetch `/studio/caps`, `/studio/models` and `/studio/history`.
    - Fill `#checkpoint`. On change, preselect quant the way the CLI does (`*-int4`→`dit=w4a8`, `*-nvfp4`→`nvfp4`).
    - Disable each `<option>` the caps mark unsupported, with `title = reason`.
    - Show FL2VA first and last frame slots only when the checkpoint name contains `fl2va`. Filling a slot disables image and video chips.
  - Poll `/studio/state` every **250 ms**. When `frame_seq` changes, fetch `/studio/frame` and paint `count` tiles into `#preview` with `ImageData`. Update the stage bars, `step/steps`, s/step and `#memory` (`held`, `other`, `free` segments; `resident/total`; a "streaming" badge).
  - On `done`, swap `#preview` for `<img>` or `<video controls>` pointing at `/studio/output/<name>`.
  - Show "reloading weights" over the preview while `state.reloading` is true.
  - A collapsed `#advanced` section holds sampler, shift, cfg, step cache, window options and CRF. Each filled field goes into `advanced` as `option: value`.
  - Drag-drop onto `#refs` uploads each file with `fetch('/studio/upload', {method:'POST', headers:{'X-Filename':name}, body:file})`. Each upload becomes a chip `<Picture N>`, `<Video N>` or audio, with a size field. Clicking a chip inserts its tag at the `#prompt` caret. A 413 shows on the chip.
  - `#insert-template` inserts the six-section skeleton from `skills/tela/SKILL.md` (Prompting Rules), with the current chip tags filled in.
  - `#render` POSTs the page state. It is disabled while `phase ∈ {waiting, encoding, sampling, decoding}` or when any chip is missing (Review Focus 5). It shows `"waiting for agent job"` in phase `waiting`.
  - The history strip shows thumbnails of each output. Clicking one restores its page state, shows missing refs as struck-through chips, and offers delete (×) through `DELETE`.
  - On `failed`, `#error` shows the message above Render.
- [ ] **Step 4: Run the test and confirm it passes.** Then open `tela studio` by hand and run a 512x512, 25-frame Ref2VA render with a face sheet and a guide video. Check:
  - the preview updates during sampling;
  - the memory bar moves;
  - the video plays when done;
  - a reload during the render reattaches;
  - History restores the render, and a re-render with the same seed produces an identical file.
  - Use the built-in browser and take a screenshot for the PR.
- [ ] **Step 5: Commit.** Message: `studio: add the studio page`.

---

### Task 7: Parity check, docs, lint

**Files:**
- Create: `docs/studio.md`
- Modify: `skills/tela/SKILL.md`, adding one line to the AMD section: *"For hand-driven experiments, run `tela studio` and use the page at http://127.0.0.1:8765/studio; agents keep using the CLI or the HTTP API."*
- Modify: `native/hip/README.md`, adding one bullet under Status.

- [ ] **Step 1: Run the end-to-end parity check.** Render the same job twice:
  - through `/studio/render`;
  - with the equivalent `tela render` CLI line (same checkpoint, LoRA, refs, size, frames 25, seed 1489).

  Compare the outputs with `ffmpeg -i a.mp4 -i b.mp4 -lavfi psnr -f null -`. Expected: identical frames (`psnr ... inf`) or byte-identical files. Record the command and the result in the PR.
- [ ] **Step 2: Measure overhead with no page open.** Run the same CLI render with no studio page and with studio enabled but no page open. Sampling times must match within run-to-run noise (±1%).
- [ ] **Step 3: Write `docs/studio.md`.** Cover the launch, a screenshot, the loopback-only rule, where files go, and how History works.
- [ ] **Step 4: Run the lints.** Run `python scripts/perf_lint.py` and `python scripts/style_scan.py . --strict`. Expected: 0 violations and clean.
- [ ] **Step 5: Run the full suite.** Run `ctest --test-dir build\hip --output-on-failure`. Expected: all pass, with GPU-data tests skipping as before.
- [ ] **Step 6: Commit.** Message: `docs: add tela studio guide`.
