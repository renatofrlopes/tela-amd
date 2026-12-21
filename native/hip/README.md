# tela-rocm: ROCm/HIP backend

This fork adds an AMD ROCm/HIP backend to [sfumato-ai/tela](https://github.com/sfumato-ai/tela).
The target is **RDNA4 (gfx1201, Radeon RX 9070 series) on Windows** with the AMD HIP SDK.
The CUDA build is unchanged: every HIP difference is either in `native/hip/` or behind `#if defined(TELA_HIP)`.

## Build (Windows)

You need:
- the AMD HIP SDK 7.2 for Windows, which sets `HIP_PATH`;
- Visual Studio 2022 Build Tools with the C++ workload;
- CMake 3.28 or later.

```bat
native\hip\build.cmd            :: configures build\hip with Ninja + ROCm clang, builds tela.exe and the tests
```

## Run

A system with an AMD iGPU lists it as HIP device 0. Point tela at the discrete card:

```bat
set HIP_VISIBLE_DEVICES=1
set PATH=%HIP_PATH%bin;%PATH%
native\build\hip\tela.exe doctor
```

### Kernel timing

The Windows HIP SDK has no command-line profiler. `hip/src/launch_profiler.cpp` replaces `hipLaunchKernel` in
`tela.exe` and, when `TELA_HIP_PROFILE` names a file, brackets every tela kernel launch with GPU events and
writes per-kernel totals (TSV, mangled names, sorted by time) at exit:

```bat
set TELA_HIP_PROFILE=C:\temp\profile.tsv
native\build\hip\tela.exe render ...
```

Timing every launch stops kernels overlapping, so absolute times run high; use the shares. Kernels launched
inside hipBLASLt/hipBLAS are not counted (the header's `kernel_s` against `wall_s` shows that gap).

## How the port works

| Layer | CUDA build | HIP build |
|---|---|---|
| Runtime API (`cudaMalloc`, streams, events, graphs) | CUDA runtime | `hip/include/cuda_runtime.h` and friends: shim headers that map names onto HIP (`tela_hip/runtime.h`) |
| Warp intrinsics (`__shfl_*_sync`, `__ballot_sync`, …) | native | mapped to wave32 HIP intrinsics (RDNA runs wave32: one CUDA warp is one AMD wave) |
| Tensor-core PTX (`mma.sync`, `ldmatrix`, `cp.async`) | inline PTX (`kernels/common/mma.cuh`, `attn/common/ptx.cuh`) | `tela_hip/ptx_emu.h`: the same register-fragment semantics, emulated with wave32 shuffles and scalar math |
| cuBLASLt dense GEMMs | `kernels/linear/blas.cpp` | `hip/src/blas_hip.cu`: hipBLASLt, falling back to hipBLAS; GEMMs over 65536 rows run in 65536-row chunks |
| CUTLASS INT8 GEMM (`int8.cu`) | CUTLASS | RDNA4 INT8 WMMA GEMM with the same plain, gate, SwiGLU and Ideogram 4 QKV + RoPE epilogues |
| CUTLASS conv3d (`convolve.cu`) | CUTLASS | WMMA implicit GEMM with the same epilogue (INT8 bit-exact vs. a direct convolution, fp16 within 1 ulp); a 512x512 reference picture encodes in about 80 ms instead of 11 s |
| BF16 conv3d implicit GEMM (`conv3d_bf16.cu`) | `mma.sync` | its own WMMA kernel (`wmma_conv`); `hip/tests/l0/conv3d_bf16_matrix.cpp` checks it against FP64 |
| CUB radix sort (SeedVR2 colour fix) | CUB | hipCUB, through `hip/include/cub/` |
| VMM heap (`cuMem*`) | driver API | `hipMem*` VMM API |
| FP8 E4M3 conversions | `cuda_fp8.h` | software, bit-exact (`tela_hip/fp8.h`) |
| NVFP4 (`*_120a.cu`) | Blackwell only | not built |
| Turing fallbacks (`int8_sm75.cu`, `blas_sm75.cu`) | compute capability 7.5 only | not built: the GPU reports 8.6 |

`tela_hip/runtime.h` makes the GPU report compute capability **8.6**. tela's existing feature gates then select the RTX 3090 code paths: INT8 Sage attention, no FP8, no NVFP4. It also keeps `__fadd_rn`, `__fsub_rn` and `__fmul_rn` from being contracted into FMAs, as nvcc does; tela uses them to pin FP32 rounding order (the MoE combine's scatter path is bit-exact only with them).
It also reports the per-SM shared memory as the 64 KB per-workgroup limit. An RDNA WGP has 128 KB, but tela sizes single-CTA kernel shapes from the per-SM figure.

## Status

- **Upstream `1e3c35d` merge (December 2026):** five commits past v0.5.26: lossless latent `--extend`, `tela decode`, `--prefix-noise-aug`, the `_quantization_metadata` fallback, and a driver check before CUDA runtime queries. That check loads the fork's `cuda_driver_library_name()`, which is the HIP runtime, so it finds AMD GPUs unchanged. The shim maps `cudaErrorInsufficientDriver`, and `hip.cmake` builds the 3 new sources and 3 new tests.
- **Upstream v0.5.26 merge (December 2026):** the fork now tracks upstream `main` at v0.5.26 plus `08b4d78`: `tela pull`, streaming video I/O, live previews in `tela serve`, `--start-free` and `--idle-unload-seconds`, LoRA branches fused into the INT8 SwiGLU-quantize, and the FP8 dense attention split into `dense_fp8.cuh`. `hip.cmake` builds the new sources and their 8 new tests. On the RX 9070 every `cpu` test passes and every `l0` test except `seedvr2_color_fix` (below). HIP changes for this merge:
  - The INT8 WMMA SwiGLU GEMM adds fc1's LoRA branches in its epilogue, in fp32 before SiLU. A separate kernel instance does this, so the branchless kernel is unchanged. It rounds each gate and up value to bf16 before adding the branch, as the unfused path does, to free the accumulators' registers. It has no spills.
  - `attend_dec_wmma` quantizes each query row to INT8 itself, as upstream's attention kernel now does, since the separate query buffer is gone.
  - `dense_fp8.cuh`'s query staging is split into `stage_queries`, which `attend_dense_wmma` shares, and its `ld.shared.v4` is plain HIP code.
- **Upstream v0.5.25 merge (December 2026):** the fork now tracks upstream `main` at v0.5.25: the h3 → tela rename, the shared `mma.cuh` PTX wrappers, and the new SeedVR2, RelayVSR, Ideogram 4, Wan VAE and latent-upscaler models. `hip.cmake` builds every new library and their `cpu` and `l0` tests. The HIP sources pass a clang syntax check for gfx1201 against ROCm headers, and the CUDA sources against CUDA 12.8 headers for sm_75 and sm_86. The merge now builds with the HIP SDK 7.2 and runs its `cpu` and `l0` tests on the RX 9070 (see the PR for the current counts); the timings below predate it. Still open: `seedvr2_color_fix` misses its 2e-3 bound by 2.5e-4 where two Lab values tie below FP32 resolution; see [Known test failure](#known-test-failure-seedvr2_color_fix). `seedvr2_vae`'s encoder was intermittently not bit-reproducible; the WMMA `conv3d_bf16` below fixed that.
- **Step 1 (this branch):** everything builds for gfx1201 and the CLI runs on the RX 9070. Kernels run through the PTX emulation, so results should match but the code is slow. The `l0` parity tests are the oracle: all 14 that need no extra data pass on the RX 9070, and 5 skip without `H3_DATA` or model files.
- **tela studio:** a browser page for hand-driven renders (`tela studio`, see [`docs/studio.md`](../../docs/studio.md)).
- **Native WMMA (in progress):** these kernels run on `v_wmma_i32_16x16x16_iu8` (`tela_hip/wmma.h`):
  - the W4A8 GEMMs: plain, gate, SwiGLU and the fused group-256 SwiGLU + int8 quantize (`w4a8_wmma.cuh`, see below);
  - the INT8 GEMM that replaces CUTLASS (`int8.cu`, the video VAE's linear layers): 128 x 256 tiles with double-buffered LDS, 245 VGPRs and no spills. A second instantiation handles K that is not a multiple of 64. In a second pass:
    - The epilogue rounds each wave's results to bf16 in the LDS the K loop has freed and writes them out as 16-byte row chunks, instead of 2-byte stores with a row-scale load each. The gate epilogue reads h and its table in the same chunks.
    - In the K loop, the LDS stores of the next tile stay after the WMMAs. The compiler had hoisted them above, so their wait on the global loads stalled every K step. The loop barrier orders LDS only, which drops the `global_inv` that `__syncthreads` adds. In-range tiles load with no row checks.
    - At the decoder's shapes (M = 35,940 rows), one layer's four GEMMs take 31.1 ms instead of 36.2: qkv 7.20 → 5.83 ms, out 2.40 → 1.96, w2 9.31 → 8.1, SwiGLU w1 17.3 → 15.2. That is 150–160 TOPS, and the output is bit-identical. In back-to-back 736x1024, 73-frame renders, decode takes 9.7 s instead of 11.0 s, and the video is byte-identical.
    - A single LDS buffer, 128 x 128 tiles (three CTAs per WGP) and 256 x 256 tiles (more than the 64 KB LDS limit) were no faster;
  - the DiT's INT8 Sage attention (`attend_dense_wmma`, the `mma_int8` path). It computes O = P·V rather than O^T, so a lane needs one V unit per 16 columns, and each half-wave shares its key scales with DPP `row_share` instead of every lane reading all of them; tiles reach LDS through a register ring. On a 736x1024, 73-frame render a launch (16,459 rows × 258 key tiles × 56 heads) takes 82.5 ms instead of 99.8 ms, and sampling takes 66.7 s instead of 69.8 s, with an identical video. The kernel is limited by LDS reads, WMMA and VALU together: on this GPU they add up rather than overlap;
  - the video decoder's INT8 attention (`attend_dec_wmma`, both the bf16 and the int4 output).

  Each wave of the attention kernels computes S^T = K·Q^T, so the u8 probabilities a lane quantizes are already a WMMA operand of the PV product. All of them match the emulation path bit for bit (the DiT attention up to subnormal results, which its exponentials flush like `ex2.approx.ftz`): identical frames and audio on a 512x512 Ref2VA render (also with `--quant vae-video-dec=int4`), and identical pixels on a still.

  The 512x512 Ref2VA render (`--frames 25`, 1.6 s of video, Pika LoRA as a branch, 6 steps) went from 85 s (DiT 38.8 s, decode 28.2 s) to 50 s (DiT 20.6 s, decode 19.0 s).
- **W4A8 kernels for RDNA4 (`w4a8_wmma.cuh`):** the CUDA W4A8 kernels give each of 8 warps a 64 x 64 output block. On a wave32 GPU that needs more than 256 VGPRs, so they spilled 1–4 KB per lane, and their LoRA terms ran through the shuffle emulation of `mma.sync` bf16. The HIP build now runs its own family: 16 waves of 32 x 64 on the same 128 x 256 tiles, double-buffered LDS, results kept in the WMMA layout, LoRA terms on `v_wmma_f32_16x16x16_bf16`, and two 16-wave CTAs per WGP (at most 192 VGPRs).
  - Up to the LoRA terms the output is bit-identical to the old kernels (same int32 group sums and half-precision rescale). The LoRA sums run in a different fp32 order, so outputs differ by rounding: rel_l2 about 1e-5 against the old kernels in a render, with no element more than 5% off.
  - Ref2VA renders amplify any rounding-level change: the new kernel in the text encoder alone (per-launch difference about 1e-5) moves the 6-step 512x512 render to 24.5 dB PSNR against the old frames. Whole-render PSNR therefore does not validate kernel changes here; per-launch comparisons and the FP64 oracle tests do. Renders stay deterministic run to run.
  - Per launch in the Ref2VA render: fused SwiGLU 23.5 → 10.8 ms, plain GEMM 9.1 → 3.7 ms, gate GEMM 6.1 → 3.1 ms. DiT time went from 17.6 s to 7.7–9.7 s and the whole render from 29 s to 20–21 s.
  - Second pass, from a profile of the 736x1024, 73-frame Ref2VA render, where these GEMMs took half of each DiT step:
    - The main loop unpacks int4 weights into the high nibble of each byte (16 × the weight, three VALU ops per packed word instead of about fifteen) and permutes A's bytes to the same K order; the group rescale divides by 1024 instead of 64, which gives the same half values. Global loads no longer branch, and the scale pointers are set up once per tile.
    - The fused SwiGLU + int8 quantize kernel quantizes with all 16 waves instead of 8, takes fc2's rank-32 LoRA-down with bf16 WMMA instead of the `mma.sync` emulation, and is held to 192 VGPRs (from 251, which fit one CTA per WGP); its few spills are outside the main loop.
    - Per launch at the render's shapes: fused SwiGLU (8192 × 28672 × 5376) 28.3 → 19.6 ms, fc2 gate (8192 × 5376 × 14336) 9.5 → 8.3 ms, attention output (16459 × 5376 × 7168) 9.7 → 8.5 ms. Sampling went from 64.2 s to 57.8–58.0 s and the render from 80.2 s to 73.9 s.
    - Codes, scales, activations and plain/gate outputs are bit-identical to the previous kernels; only the order of fc2's LoRA-down fp32 sums changed.
- **BF16 3D convolution for RDNA4 (`conv3d_bf16.cu`):** the CUDA implicit GEMM, used by the SeedVR2, RelayVSR, Ideogram 4 and Wan VAEs and the latent upscaler, ran its `mma.sync`, `ldmatrix` and `cp.async` through the shuffle emulation. On wave32 it needed all 256 VGPRs plus 832 bytes of scratch per lane. When other processes shared the GPU, it sometimes wrote stray bytes into its own LDS stages, so `seedvr2_vae` failed about 11 of 24 concurrent runs with a different re-encode. Pinning down the exact hardware or compiler cause failed: extra barriers, zero wait counts and stripped cache hints all still failed, while every small probe of scratch, LDS and FLAT access stayed clean.
  - The HIP build now runs its own kernel on `v_wmma_f32_16x16x16_bf16`: 4 waves share a 64 x 64 output tile, 32 x 32 each, with double-buffered LDS fed from registers. It takes 32 channels per K step when `c_in` is a multiple of 32, 16 otherwise, and one zero-padded 16-channel step per tap for the 12-channel patch input. It keeps the CUDA kernel's cache, causal padding, frame replication, temporal stride, nearest 2x upsampling, bias, residual and unaligned-output paths.
  - All five instantiations use 72–105 VGPRs and no scratch. Staged loads use native vector types, since HIP's `uint2`/`uint4` are unions that clang copied through scratch.
  - The fp32 sums run in a different order than `mma.sync`, so outputs differ from the old kernel by rounding. `conv3d_bf16_matrix` checks 11 shapes against an FP64 oracle and requires three runs of each to match bit for bit. `seedvr2_vae` passed 64 of 64 runs, four at a time.
- **Tall GEMMs (`hip/src/blas_hip.cu`):** hipBLASLt on gfx1201 tiles a GEMM's row count into at most 65536 workgroups. Past that (2^20 rows for narrow outputs with 16-row tiles, 2^22 rows at 128 columns), the extra workgroups wrap around and overwrite the first rows, with no error. The SeedVR2 VAE encoder's first layer is one GEMM over every pixel, so 2x upscales of large inputs broke: a 1122x1402 photo (6.35M rows) came out with a mosaic seam two thirds down and wrong detail above it. `dense_gemm` now splits any GEMM over 65536 rows into 65536-row calls. `dense_gemm_tall_m` checks a 1.1M-row GEMM against FP64 on every row for both input layouts (it found 1,039,439 wrong values before the change). The full-size upscale is now clean, bit-identical run to run, and matches upstream's CUDA render in structure.
- **VRAM placement (Windows):** WDDM puts an allocation that does not fit in VRAM into system memory without an error, and GPU reads of it then run at PCIe speed (~55 GB/s). Three things pushed tela's buffers there:
  - `hipMemGetInfo` ignores other processes' VRAM (the desktop alone holds 2.4 GB of the RX 9070), so the planner overcommitted. `cudaMemGetInfo` now maps to `tela_hip::mem_get_info` (`hip/src/vram.cpp`), which caps free memory by what WDDM reports resident across all processes.
  - One `hipMalloc` of a few GB spills even when enough VRAM is free. The `Arena` now backs one virtual range with 64 MiB `hipMemCreate` pieces.
  - The runtime keeps about 2 GB of freed allocations resident in a cache that later allocations of other sizes do not reuse, so parking weights did not make room. `vram.cpp` sets `GPU_RESOURCE_CACHE_SIZE=0` before the first HIP call unless it is already set.

  With these, the 512x512 Ref2VA render went from 50 s to 31–36 s (decode 19 s to 5–11 s), with identical frames.
- **Known issue (open):** on the RX 9070, about 1 in 5–8 Ref2VA video renders (512x512, 39 frames, Pika LoRA as a branch) gives slightly different latents from the same inputs (48 dB PSNR, so the frames look the same). Per-block hashes put the first difference at a random step and block, in either the attention or the MLP half. The emulation build showed it once too. Ruled out: inputs (text, noise), hipBLASLt (bit-stable over 50 runs per LoRA shape), pageable async copies (HIP stages them like CUDA), and the card (stock clocks). 20 of 20 one-step stills without a LoRA were identical.
- **Next:**
  1. Native WMMA for the remaining hot kernels (FlashAttention, INT4 GEMM), checked against the emulation path. The INT8 and W4A8 GEMMs now take about 75% of kernel time.
  2. FP8 attention on RDNA4.
  3. Tuning.

### Known test failure: `seedvr2_color_fix`

This `l0` test fails on the RX 9070, and it is left failing on purpose. The kernel is correct; the test's reference is stricter than 32-bit floats allow.

The LAB colour fix sorts pixels by their L, a and b values and gives each pixel the style image's value of the same rank. The kernel computes and sorts those values as FP32, like the upstream PyTorch code. The test's reference computes them as FP64.

In the test's random 48x64 image, pixels 2555 and 2853 have b values of 45.0176343 and 45.0176358. They are 1.5e-6 apart, and one FP32 step at that magnitude is about 3.8e-6. So FP32 cannot order them, the pair swaps ranks, and three output values miss the 2e-3 bound:

| Check | Result |
| --- | --- |
| Largest error | 2.25e-3, at pixel 2555, blue channel |
| Values above 5e-4 | 3 of 9,216 |
| Median error | 1.2e-7 |
| `wavelet` and `adain` checks in the same test | pass, max error below 1e-6 |

The CUDA build presumably passes because its rounding keeps the two pixels in the double-precision order. Fixing the test would mean letting pixels closer than FP32 resolution swap. That would change an upstream test file, so it stays as it is for now.

## Modified upstream files

The license (BUSL-1.1) covers modified copies too. Every changed upstream file is marked `tela-rocm`, and every GPU or runtime change is also guarded by `TELA_HIP`, so the CUDA build compiles what upstream ships:
- `native/CMakeLists.txt`: hook into `hip/hip.cmake`; the studio sources, assets and tests.
- `native/src/core/heap.cpp`: HIP VMM driver table.
- `native/src/kernels/common/l2.cuh`: synchronous `cp_async16`, and the `TELA_SCHED_BARRIER` macros.
- `native/src/kernels/common/mma.cuh`, `native/src/kernels/attn/common/ptx.cuh` and `native/src/kernels/linear/int4_common.cuh`: PTX wrappers routed to `ptx_emu.h`. `int4_common.cuh` also stages bf16 tiles unconverted, as on sm_80, since the emulated MMA takes bf16.
- `native/src/kernels/linear/w4a8_gemm.cu` and `w4a8_swiglu.cu`: the HIP build launches the kernels of the new `w4a8_wmma.cuh`; the CUDA kernels and `int4_common.cuh`'s W4A8 `run_mainloop` compile for CUDA only.
- `native/src/kernels/attn/spark/layout.cuh` and `native/src/kernels/attn/spark/reblock.cu`: `cp.async` and `div.full` replaced.
- `native/src/kernels/linear/int4_gemm.cu`, `int4_swiglu.cu` and `int8.cu`: empty-asm barriers moved to a macro. `int8.cu` also gets the HIP INT8 WMMA GEMM.
- 64 KB LDS re-tiling (RDNA allows 64 KB per workgroup; NVIDIA kernels here use up to 99 KB). The numerics are unchanged:
  - `native/src/kernels/linear/int4_gemm.cu`: the group-256 GEMM uses one pipeline stage and a two-pass Plain/Gate epilogue (99,840 B → 49,920 B).
  - `native/src/kernels/linear/int4_swiglu.cu` and `w4a8_swiglu.cu`: the fused group-256 SwiGLU+quantize kernels keep the first SwiGLU half in registers during the second mainloop, and the INT4 kernel uses one A stage (99,584 B and 92,672 B → 65,536 B).
  - `native/src/kernels/linear/int4_common.cuh`: `quantize_and_lora_down_256` reads `lora_down` from global memory and stores the row scales directly. `pack_swiglu` uses `fast_swiglu`, as `store_swiglu_smem` does.
  - `native/src/kernels/linear/int4_quant.cu`: under HIP, `fused_q256_lora_down_r32_kernel` sums `lora_down` per 256-column group and then across groups, the order of the fused SwiGLU epilogue. The emulated MMA rounds each step, so this keeps the split and fused paths bit-exact.
  - `native/src/kernels/linear/linear.h`: under HIP the fused SwiGLU + quantize kernels report their 65,536 B of LDS, so `linear.cpp` keeps the fused path.
  - Spark: upstream's `spark/reblock_project.cu` now stores only the Gram matrix's lower triangle itself (50,688 B), which the fork used to patch in, so `--spark on` runs unmodified. The exact kernels in `spark/exact.cu` (`exact_sparse_wmma`, `exact_dense_wmma`) use native WMMA in the layout of `attend_dense_wmma`: bit-identical to the `mma.sync` emulation on all 200 launches of a 736×1024, 73-frame render, 22 ms instead of 602 ms per launch. That render samples in 60.1 s with `--spark on` against 69.8 s dense (previously 169 s).
- `native/src/kernels/common/launch.cuh`: `configure_smem` names the requested size when it is above 64 KB, and `is_aligned8`, `is_aligned16` and `FastDiv` are defined under hipcc too.
- `native/src/kernels/linear/int8.cu`: the HIP `multiply_swiglu` and `multiply_gate` enforce the same argument contract as the CUDA kernels. The HIP build also implements `multiply_qkv_rope_d256_f16` (Ideogram 4) as a fourth epilogue of the INT8 WMMA GEMM, op for op as the CUDA `direct_gemm_qkv_rope_f16_kernel`. The HIP `multiply_swiglu_quantize` quantizes the SwiGLU output as the CUDA fused kernel does: each 256-column group at its own peak, then rescaled to the row peak.
- Tests (`native/tests/l0/`):
  - `core_heap.cu`: under HIP the free-memory checks read `hipMemGetInfo` (this process only) and allow for Windows drift and for AMD's driver charging re-created VMM chunks more than their size.
  - `gpu_read.cpp`: uses the raw HIP device properties instead of `nvidia-smi` as its independent source.
  - `kernels_linear_norm.cpp`: clears both output buffers, because the scale padding is never written.
  - `kernels_linear_int8.cpp`: the `quantize_norm_emit` case clears both output buffers for the same reason.
  - `kernels_flash.cpp`, `kernels_linear_bf16.cu`, `kernels_linear_int8.cpp`, `kernels_norm.cpp` and `kernels_conv_prepare.cpp`: each has a gfx1201 bit lock in place of the NVIDIA one. Other AMD GPUs are unlocked.
- `native/src/kernels/conv/convolve.cu`: HIP WMMA implicit-GEMM convolution.
- `native/src/kernels/conv/conv3d_bf16.cu`: under HIP, `launch_implicit_gemm` runs the WMMA kernel in `wmma_conv` for every tile shape. The dispatch and its precondition checks are unchanged.
- `native/src/kernels/attn/dense.cu`: the query staging and the K/V tile feed move into `stage_queries` and `Feed` (shared by both kernels), and the HIP build launches `attend_dense_wmma` for `PvInt8`. Its epilogue treats a null `order` as the identity, as `store_dense_output` does.
- `native/src/models/h3/kernels/video_vae_attn.cu`: the int4 output epilogue moves into `store_quant_rows`, and the HIP build launches `attend_dec_wmma` for the INT8 path. That kernel norms, ropes and quantizes its own query rows.
- `native/src/kernels/attn/dense_fp8.cuh`: the query staging moves into `stage_queries`, and the `ld.shared.v4` becomes plain HIP code. `native/src/kernels/attn/common/ptx.cuh` adds `ex2_pinned` for HIP.
- `native/src/kernels/linear/w4a8_wmma.cuh`: follows upstream's rename of the branch limit to `k_max_swiglu_branches`.
- `native/src/core/arena.h` and `arena.cpp`: the HIP `Arena` maps 64 MiB VMM pieces into one virtual range.
- `native/src/kernels/linear/convrot.cuh`, `nvfp4_format.h` and `native/src/models/h3/kernels/audio_vae_kernels.cuh`: include and macro guards.
- `native/src/kernels/common/pdl.cuh`: programmatic dependent launch becomes a plain launch.
- `native/src/kernels/linear/int4_common.cuh` and `native/src/kernels/conv/conv1d.cu`: `rcp.approx` becomes `v_rcp_f32`.
- `native/src/kernels/common/convert.cuh`, `native/src/kernels/linear/int8_groupwise.cu` and `native/src/kernels/attn/dense.cu`: `ex2.approx`, the `.cs` global loads and stores, and an `ld.shared.v4` become plain HIP code.
- `native/src/kernels/conv/conv3d_bf16.cu`, `native/src/kernels/linear/int8_groupwise.cu` and `native/src/models/ideogram4/kernels/ops.cu`: the empty-asm scheduling barriers use the AMDGPU `v` register constraint.
- `native/src/kernels/attn/window2d.cu`: the `__launch_bounds__` argument is parenthesized, because HIP's macro splits the template argument's comma.
- `native/src/kernels/attn/spark/exact.cu`: the epilogue's `%tid.x`/`%ctaid.x` reads become `threadIdx.x`/`blockIdx.x`.
- `native/src/kernels/linear/int4_swiglu.cu`: one of two stacked `#pragma unroll 1` lines removed (clang rejects the pair).
- `native/src/lora/branch.cu`, `native/src/models/h3/kernels/tae.cu` and `native/src/kernels/linear/int8_groupwise.cu`: `alignas` moved before `__shared__`, which clang requires and nvcc accepts.
- `native/src/core/cast.cuh`: the casts are `__host__ __device__` under hipcc too.
- Tests: `native/tests/l0/core_heap_lifecycle.cpp` destroys its stream before the final VRAM check (an AMD stream holds about 73 MiB until it is destroyed); `native/tests/test_gpu_utils.h`'s `VramScope` adds one stream's VRAM (measured, 12.75 MiB on gfx1201) to upstream's 4 MiB leak slack, since the code under test keeps a stream alive across its checks (the engine's from `tela_open` to `tela_close`); under HIP it reads `hipMemGetInfo` (this process only, where the shim's `cudaMemGetInfo` counts every process on the card) and creates the null stream before its baseline; `kernels_gqa_flash.cu`, `kernels_int8_rope.cu`, `kernels_w4a8_moe.cu`, `audio_vae_conv1d.cpp` and `video_vae_patch_and_conv3d.cpp` run their cases once before the VRAM baseline under HIP, as `residency_and_graph_parity` does for cuBLASLt. The HIP runtime keeps the scratch it grows for spilling kernels for the life of the process, per stream queue, and hipBLASLt keeps the code objects it loads; `native/tests/l0/liteca_kernels.cu`'s streamed-basis test gives its `Model` a GPU profile, since `estimate_fit` read the uninitialized weight format; and `native/tests/l0/core_io.cu` faults its fixture's mapping in before the Win32 lock tests, so `is_cached()`'s timed probe picks the cached path they expect.
- `native/src/lora/branch.cu`: the HIP build never picks the LoRA branch's `mma.sync` paths (`lora_down_multi_kernel`, `lora_up_epilogue_kernel`, `kron_w1_tc_kernel`), which run emulated on RDNA; it runs the BLAS GEMMs and the scalar Kronecker kernels, as before the December 2026 merge. With the Pika rank-128 branch this takes the `crush` Spark DiT from `143.7 s` to `121.8 s`.
- `native/src/core/os/proc.cpp`: the driver library is `amdhip64_7.dll` (`libamdhip64.so`), so the VRAM probe finds a driver.
- Engine ABI (`tela_caps`, `tela_vram_held`), for tela studio: `native/include/tela/engine.h`, `native/src/engine/c_api.cpp`, `engine.cpp`, `engine_internal.h` and `pipeline.h` (`Pipeline::held_bytes`), `native/src/models/h3/pipeline.cpp`, `stages.h` and `codecs.cpp` (which reads the text encoder's size from upstream's `text_encoder::vram_bytes`).
- tela studio on the HTTP server: `native/apps/tela/cli.h` and `main.cpp` (`tela studio`, `--studio`), `serve.h` (`ServeConfig::studio`, the `RenderBackend` hub, store, caps and held bytes), `render_spec.h` (`is_studio`), `serve/internal.h`, `serve/routes.cpp` (the `/studio` routes and the streamed `/studio/upload`) and `serve/http.cpp` (the hub's render turn, progress and held-bytes snapshot). The studio itself is new code: `apps/tela/serve/studio.cpp`, `studio_serve.h`, `studio_hub.*`, `studio_store.*`, `apps/tela/studio/` and `tests/cpu/studio_*.cpp`.
- `.github/workflows/cla.yml`: the CLA check runs only in `sfumato-ai/tela`, because the CLA is Sfumato AI's; in this fork it is skipped.
- `skills/tela/SKILL.md`: the AMD build section. `README.md`: the fork note. `.gitignore`: local model, output and cache roots.
