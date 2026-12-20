# tela studio: a browser UI for hand-driven renders

Status: design, awaiting approval (2026-12-07).

## Intent

The CLI and `skills/tela/SKILL.md` are how agents drive tela. For a person experimenting by hand, a CLI with 60+ flags is the wrong tool. tela studio is a local web page where you:
1. type a prompt;
2. drop in reference pictures, videos or audio;
3. pick the weights, LoRAs and attention, and see which GPU is in use;
4. press Render and watch the picture form step by step, with memory use visible throughout.

It is the CLI's live HUD (`docs/assets/cli-hud-live.gif`) turned into an interactive screen.

Success: a render that today needs a hand-written `tela render ...` line can be set up and run from the page alone. The picture forms live. The result plays in place, and a past render can be recalled, tweaked and rerun.

## Goals

- One command (`tela studio`) starts the engine, serves the page on `127.0.0.1:8765` and opens the browser.
- Prompt and references are first-class from day one:
  - images, video and audio as `--ref`, each with an optional `:size`;
  - first and last frame for FL2VA checkpoints.
- The GPU is shown (name, memory, compute capability), not switched: it is chosen when studio starts (`--device`, `HIP_VISIBLE_DEVICES`). Settings cover weights (checkpoint + per-part `--quant`), LoRAs (file, strength, `fold|branch|ref`), and attention (Spark on/off, top-k, warmup, dense/sparse precision).
- Quick knobs: size, frames, seed, steps. Every other render option sits in a collapsed "advanced" section.
- A live preview of the denoised latent at every step: one image for stills, a keyframe strip for video. The decoded result plays when done.
- Live memory: VRAM in use against total, split into this process and other processes; resident DiT blocks, and whether streaming is active.
- A history strip of past renders. Clicking one restores its prompt, references and settings.

## Non-goals

- Switching GPUs from the page (user's decision). A second capable GPU is picked at launch with `--device`.

- Replacing the CLI, the skill, or the HTTP API agents use. All three stay unchanged.
- Remote or multi-user access. The page binds to loopback only, with no authentication.
- A job queue UI. One render runs at a time; an agent's job submitted to the same server simply shows as busy.
- Editing masks, painting inpaint regions, or building storyboards (`--shots`) in the page. These can come later.
- `tela quantize` and `tela refmod` workflows.

## Anti-goals (failure even if it works)

- **Adding a Python, Node or Electron runtime, or any download step.** The page ships inside `tela.exe`, and tela stays zero-Python.
- **Slowing down agent or CLI renders.** With no browser connected, a render takes the same time as today: the preview hook stays unregistered (`tela_set_progress` is zero-overhead when NULL).
- **Letting the UI offer settings the GPU cannot run.** Examples are FP8 or FP4 attention, or NVFP4 weights, on the RX 9070 (cc 8.6 under HIP). These show greyed out, with the reason.
- **A preview that stalls sampling.** Preview frames are made from the step's x0 on a side path and dropped when the browser is slow. Sampling never waits on the page.

## Constraints

- **Fork discipline:**
  - Works in both the CUDA and HIP builds.
  - Upstream files touched are guarded or marked `tela-rocm` where the change is HIP-specific. Studio itself is platform-neutral.
  - Must pass `python scripts/perf_lint.py` and `python scripts/style_scan.py . --strict`.
  - Code follows `docs/CODING_STYLE.md`.
- **Server model:** `apps/h3/serve.cpp` runs a thread per connection (capped by `k_max_workers`). Each request returns a whole `HttpResponse`; there is no streaming response today. Multipart upload parsing and base64 already exist in `serve.h`.
- **The engine ABI already provides what the preview and HUD need** (`include/tela/engine.h`, `tela_progress_event`):
  - stage events: encode, sample, block, step x0, decode, done;
  - `denoised` latent per step;
  - `decoded_rgb` at the end;
  - `resident_blocks/total_blocks` and `stream_bytes`;
  - `quant`, `gpu_name`, and `cc`.
  - `apps/h3/preview.cpp` already turns a latent into RGB (`project_latent_rgb`) and picks keyframes (`select_keyframe_indices`).
- **GPU choice:** the `device` option is rejected per request. The user chose an information-only GPU panel: no live switching, no engine reopen path.
- **Files:**
  - models are found in `TELA_MODELS`;
  - outputs go to `TELA_OUTPUT_DIR`;
  - uploads go to the server's existing work dir.
- **Windows VRAM:** on Windows, "other processes" memory comes from the WDDM figure that `tela_hip::mem_get_info` already reads. Under CUDA it comes from `cudaMemGetInfo` minus this process's own usage.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A (chosen)** | A web page embedded in `tela serve`, with new `/studio/*` endpoints. | One binary, nothing to install, shares the warm engine with agents. Lives in a browser tab. |
| B | Electron or Tauri desktop app talking to `tela serve`. | Own window and native pickers, but a second project, toolchain and installer, and it needs the same server changes as A anyway. |
| C | Native C++ window (Dear ImGui) linked to the engine. | Fastest preview, but a large new dependency, hand-built file pickers and video playback, no sharing with agents, and the biggest drift from upstream. |

The user picked A. Of the two mockups shown, the user picked layout **A · Studio**: settings column left, main column right.

## Decided design

### Launch

`tela studio [serve flags]` is `tela serve` with the page enabled, defaults to `--listen 127.0.0.1:8765`, and opens the default browser once `/health` is ready. `tela serve --studio` gives the same page without opening a browser. A non-loopback `--listen` with studio enabled is refused.

### Layout (A · Studio)

```
┌ settings (fixed ~220 px) ─┐┌ main ─────────────────────────────────────────────┐
│ Engine   RX 9070 · 16 GB  ││ References  [Pic 1][Vid 1][♪ 1][+ drop]           │
│ Weights  checkpoint ▾     ││             first/last frame slots (FL2VA only)    │
│          dit/text/vae ▾   ││ Prompt      large box · [insert template]          │
│ LoRAs    file · str · mode││ size · frames · seed · steps        [ Render ▸ ]   │
│          + add            ││ ▸ advanced (sampler, shift, cfg, step cache, …)    │
│ Attention spark · top-k   ││ ┌ preview ─────────┐  step 4/6 · 2.1 s/step · TOPS │
│          dense/sparse ▾   ││ │ live x0 / video  │  encode ███ 3.4 s             │
│ Memory   ███▓▓░  13.1/15.9││ │                  │  sample ██░ 8.6 s             │
│          50/50 resident   ││ └──────────────────┘  decode ··· --   → file name  │
└───────────────────────────┘│ History  [thumb][thumb][thumb] …                    │
                             └─────────────────────────────────────────────────────┘
```

The dark monospace look matches the CLI HUD (see the mockup `layout.html`).

### Behaviour

- **Weights dropdown:** lists checkpoints present under `diffusion_models/` (via the existing model listing). Picking one fills in the automatic precision the CLI would choose (for example `w4a8` for `*-int4`); it can be overridden per part.
- **Options the GPU can't run:** they come from the engine's own checks (cc, sm-gated quant types), not a hard-coded list, and show disabled with the reason.
- **Reference chips:**
  - each dropped file is uploaded once and becomes a numbered chip (`<Picture N>`, `<Video N>`, audio);
  - a chip can carry `:WxH` or `:Xmp`;
  - clicking a chip inserts its tag at the prompt cursor.
- **First and last frame slots:** they appear only for FL2VA checkpoints, and using them disables image and video chips, matching the CLI's exclusivity rule.
- **"Insert template":** drops in the six-section Ref2VA prompt skeleton from the skill.
- **Render:** sends one request built from the page state. Settings that require a reload (checkpoint, fold LoRAs, weight format) go through `tela_set`. The page shows "reloading weights" while that happens.
- **Live preview and HUD:** they update from progress events.
  - On `STEP_X0` the server projects the latent to RGB with the existing `preview.cpp` helpers: one image for a still, up to the keyframe count for video.
  - It keeps only the newest frame set; a slow browser simply misses intermediate steps.
  - On `DONE` the page swaps to the output file: an `<img>` or a `<video controls>`.
- **Memory panel:**
  - shows VRAM total, this process's usage and other processes' usage;
  - shows `resident_blocks/total_blocks`, and a "streaming" flag when `stream_bytes > 0`;
  - shows peak bytes from the last render;
  - polls `/health` and the render state, so it stays live when idle too.
- **Errors:** an engine error (bad option, OOM, missing file) shows inline above the Render button with the engine's message; the page stays usable.
- **History:**
  - each finished render writes a sidecar `<output>.studio.json` next to the file, holding the exact page state (prompt, reference paths and sizes, settings, seed);
  - the strip lists outputs in `TELA_OUTPUT_DIR` that have a sidecar, newest first;
  - clicking one restores that state.
  - Renders made outside the studio have no sidecar and are not listed.
- **Busy:** if an agent's render is running, the Render button shows "engine busy" and the HUD shows that job's progress if it is available.

### Calls made after the builder review (author's calls, open to correction)

- **Files:**
  - Studio outputs use the CLI's auto-naming (`apps/h3/output_name.h`) in `TELA_OUTPUT_DIR`, not `tela serve`'s `work_dir_`.
  - Uploaded references are copied once into `TELA_OUTPUT_DIR/.studio/refs/<content-hash>.<ext>`. Sidecars point there, so History survives restarts.
  - There is no automatic cleanup: deleting the output folder removes everything. A "delete" action on a history item removes the output and its sidecar, but not the shared refs.
- **Sharing the engine with agents:**
  - Studio renders take the same render lock as agent requests: one render at a time.
  - If an agent job is running or queued, Render waits its turn and the page shows "waiting for agent job". It is not refused.
  - Studio renders are not added to `/v1/videos` and do not appear in agents' job lists.
- **When the browser counts as connected:** the page counts as connected while a studio poll or stream request arrived in the last 5 s. Only then is the preview hook registered.
  - An agent render that runs while the page is open pays the small preview cost and is shown in the HUD.
  - With the page closed, renders run exactly as today.
- **Capabilities:** add one additive export to `include/tela/engine.h`, alongside the existing ABI v2 additive exports. It reports which quant and attention types this GPU supports, with a reason for each that it does not. It reads `src/gpu` inside the engine, so the app layer still depends only on the ABI. Trial-and-error through `tela_set` is not used.
- **Upstream files:** `serve.h` and `serve.cpp` may be changed additively:
  - a studio render path;
  - a progress callback that carries the full `tela_progress_event`;
  - the `/studio/*` routes.
  - Existing routes and their behaviour stay as they are. Changes are marked `tela-rocm`.

## Left to the builder

- **How live state reaches the page:** polling a small JSON state plus a frame URL with a sequence number at 4–5 Hz, or a server-sent events stream. Polling fits the current whole-response server with no new connection handling; SSE needs a streaming path in `handle_client`. Either is acceptable if the anti-goals hold.
- **Preview frame encoding:** PNG via the existing media code, or a raw RGB blob painted into a canvas. Keep frames small: the CLI's ≤256 px edge.
- **Page source:** HTML, CSS and JS in one or a few files under `apps/h3/studio/`, embedded into the binary at build time. No framework, bundler or CDN, so it works offline.
- **Measuring this process's VRAM use** separately from other processes, per build (CUDA and HIP).
- **Tests:**
  - unit tests for the new endpoints: request building, upload handling, the sidecar round-trip, rejecting non-loopback binds, and refusing unsupported settings;
  - an end-to-end check that a studio-built render produces the same file as the equivalent CLI line with the same seed.
- **Docs:** a `docs/studio.md` page, and one line in the skill's AMD section pointing a human user at `tela studio`.
