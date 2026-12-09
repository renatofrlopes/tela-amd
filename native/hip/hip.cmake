# tela-amd (new file): ROCm/HIP build of tela for AMD RDNA4 (gfx1201, RX 9070 series).
#
# Entered from the top of native/CMakeLists.txt when -DTELA_HIP=ON; the CUDA build below it is skipped.
# Same targets and sources as the CUDA build, except:
#   * every .cu file is compiled as HIP, with native/hip/include first on the include path so the CUDA
#     headers resolve to the HIP mapping (tela_hip/runtime.h);
#   * NVFP4 Blackwell kernels (*_120a.cu) are not built (no AMD equivalent);
#   * blas.cpp (cuBLASLt) is replaced by hip/src/blas_hip.cu (hipBLASLt + hipBLAS fallback);
#   * CUTLASS paths in int8.cu / convolve.cu take their TELA_HIP branches;
#   * no h3 / tela_w4a4 shared libraries, no codec_gazer and no h3-bench (NVML).

if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
  set(CMAKE_HIP_ARCHITECTURES gfx1201)
endif()
if(NOT DEFINED ROCM_PATH)
  if(DEFINED ENV{HIP_PATH})
    file(TO_CMAKE_PATH "$ENV{HIP_PATH}" ROCM_PATH)
  elseif(DEFINED ENV{ROCM_PATH})
    file(TO_CMAKE_PATH "$ENV{ROCM_PATH}" ROCM_PATH)
  endif()
endif()
if(ROCM_PATH)
  list(APPEND CMAKE_PREFIX_PATH "${ROCM_PATH}")
endif()

project(h3 LANGUAGES CXX HIP)

option(H3_TESTS "Build the tests" ON)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_HIP_STANDARD 20)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(hip REQUIRED CONFIG)
find_package(hipblas REQUIRED CONFIG)
find_package(hipblaslt REQUIRED CONFIG)
find_package(Threads REQUIRED)

set(TELA_HIP_INCLUDE "${PROJECT_SOURCE_DIR}/hip/include")
add_compile_definitions(TELA_HIP=1 __HIP_PLATFORM_AMD__=1)
include_directories(BEFORE SYSTEM "${TELA_HIP_INCLUDE}")
if(WIN32)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
# RDNA wave32: a CUDA warp maps 1:1 onto an AMD wave (tela's kernels assume 32 lanes throughout).
# (wave32 is the RDNA default; tela_hip/runtime.h #errors if a build ever targets wave64.)
add_compile_options("-Wno-unused-result" "-Wno-unused-value"
                    "$<$<COMPILE_LANGUAGE:HIP>:-Wno-ignored-attributes>"
                    "$<$<COMPILE_LANGUAGE:HIP>:-Wno-pass-failed>")

# Compile every .cu as HIP.
function(tela_hip_sources)
  foreach(_src IN LISTS ARGN)
    if(_src MATCHES "\\.cu$")
      set_source_files_properties(${_src} PROPERTIES LANGUAGE HIP)
    endif()
  endforeach()
endfunction()

function(h3_library name)
  file(GLOB_RECURSE _sources CONFIGURE_DEPENDS ${ARGN})
  tela_hip_sources(${_sources})
  add_library(${name} STATIC ${_sources})
endfunction()

set(_h3_os_sources
  src/core/os/mem.cpp
  src/core/os/proc.cpp
  src/core/os/term.cpp
  src/core/os/fs.cpp
)

add_library(h3_core STATIC
  src/core/arena.cpp
  src/core/check.cpp
  src/core/heap.cpp
  src/core/log.cpp
  ${_h3_os_sources}
  src/core/perf.cpp
  src/core/pinned_uploader.cpp
  src/core/ring.cpp
  src/core/safetensors.cpp
  src/core/spill_file.cpp
  # vram.cpp: cudaMemGetInfo net of other processes' VRAM (D3DKMT segment statistics on Windows).
  ${PROJECT_SOURCE_DIR}/hip/src/vram.cpp
)
target_include_directories(h3_core PUBLIC src include)
target_include_directories(h3_core SYSTEM PRIVATE third_party)
target_link_libraries(h3_core PUBLIC hip::host Threads::Threads)
if(WIN32)
  target_link_libraries(h3_core PUBLIC gdi32 shell32)
endif()

file(GLOB_RECURSE _h3_kernel_sources CONFIGURE_DEPENDS src/kernels/*.cpp src/kernels/*.cu)
list(FILTER _h3_kernel_sources EXCLUDE REGEX "(^|/)w4a4_c\\.cu$")
list(FILTER _h3_kernel_sources EXCLUDE REGEX "_120a\\.cu$")
list(FILTER _h3_kernel_sources EXCLUDE REGEX "(^|/)kernels/linear/blas\\.cpp$")
list(APPEND _h3_kernel_sources "${PROJECT_SOURCE_DIR}/hip/src/blas_hip.cu")
tela_hip_sources(${_h3_kernel_sources})
add_library(h3_kernels STATIC ${_h3_kernel_sources})
target_link_libraries(h3_kernels PUBLIC h3_core roc::hipblaslt roc::hipblas)

h3_library(h3_gpu src/gpu/*.cpp)
target_link_libraries(h3_gpu PUBLIC h3_kernels)

h3_library(h3_plan src/plan/*.cpp src/plan/*.cu)
target_link_libraries(h3_plan PUBLIC h3_kernels)

h3_library(h3_lora src/lora/*.cpp src/lora/*.cu)
target_link_libraries(h3_lora PUBLIC h3_kernels)
target_include_directories(h3_lora SYSTEM PRIVATE third_party)

add_library(h3_nn STATIC src/nn/norm.cpp src/nn/linear.cpp src/nn/mlp.cpp)
target_link_libraries(h3_nn PUBLIC h3_kernels h3_lora)

add_library(h3_vram STATIC src/models/common/vram.cpp)
target_include_directories(h3_vram PUBLIC src)
target_link_libraries(h3_vram PUBLIC h3_core)

set(_h3_common_sources
  src/models/common/blob_store.cpp
  src/models/common/graph.cpp
  src/models/common/horizon_basis.cu
  src/models/common/plato_key.cpp
  src/models/common/sampler.cu
  src/models/common/quantize.cpp
  src/models/common/hessian.cu
  src/models/common/tokenizer.cpp
  src/models/common/fit.cpp
  src/models/common/tile.cpp
  src/models/common/resample.cpp
)
tela_hip_sources(${_h3_common_sources})
add_library(h3_common STATIC ${_h3_common_sources})
target_link_libraries(h3_common PUBLIC h3_vram h3_nn h3_gpu h3_plan)
target_include_directories(h3_common SYSTEM PRIVATE third_party)
target_compile_definitions(h3_common PRIVATE H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")

add_library(h3_engine_util STATIC
  src/engine/options.cpp
  src/engine/banner.cpp
  src/engine/media.cpp
  src/engine/inpaint.cpp
)
target_link_libraries(h3_engine_util PUBLIC h3_common)
target_include_directories(h3_engine_util SYSTEM PRIVATE third_party)
target_compile_definitions(h3_engine_util PRIVATE H3_STATIC H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")

set(_h3_dit_sources
  src/models/h3/layout.cpp
  src/models/h3/lora_policy.cpp
  src/models/h3/step_head.cpp
  src/models/h3/dit.cpp
  src/models/h3/dit_graph.cpp
  src/models/h3/dit_quantize.cpp
  src/models/h3/dit_weights.cpp
  src/models/h3/dit_sampler.cpp
  src/models/h3/dit_windowed.cpp
  src/models/h3/dwd_head.cpp
  src/models/h3/refmod.cpp
  src/models/h3/kernels/dit_embed.cu
  src/models/h3/kernels/dwd_kernels.cu
)
tela_hip_sources(${_h3_dit_sources})
add_library(h3_dit STATIC ${_h3_dit_sources})
target_link_libraries(h3_dit PUBLIC h3_common)
target_include_directories(h3_dit SYSTEM PRIVATE third_party)

set(_h3_video_vae_sources
  src/models/h3/video_vae.cpp
  src/models/h3/video_vae_encode.cpp
  src/models/h3/image_vae.cpp
  src/models/h3/kernels/video_vae_attn.cu
  src/models/h3/kernels/video_vae_patch.cu
  src/models/h3/kernels/video_vae_quant.cu
  src/models/h3/kernels/video_vae_w4a4.cu
  src/models/h3/kernels/image_vae_kernels.cu
)
tela_hip_sources(${_h3_video_vae_sources})
add_library(h3_video_vae STATIC ${_h3_video_vae_sources})
target_link_libraries(h3_video_vae PUBLIC h3_common)

set(_h3_audio_vae_sources
  src/models/h3/audio_vae.cpp
  src/models/h3/audio_vae_weights.cpp
  src/models/h3/kernels/audio_vae_kernels.cu
)
tela_hip_sources(${_h3_audio_vae_sources})
add_library(h3_audio_vae STATIC ${_h3_audio_vae_sources})
target_link_libraries(h3_audio_vae PUBLIC h3_common)

set(_h3_qwen3vl_sources
  src/models/qwen3vl/qwen3vl.cpp
  src/models/qwen3vl/qwen3vl_weights.cpp
  src/models/qwen3vl/qwen3vl_tokens.cpp
  src/models/qwen3vl/kernels/qwen3vl_kernels.cu
)
tela_hip_sources(${_h3_qwen3vl_sources})
add_library(h3_qwen3vl STATIC ${_h3_qwen3vl_sources})
target_link_libraries(h3_qwen3vl PUBLIC h3_common)
target_include_directories(h3_qwen3vl SYSTEM PRIVATE third_party)

# No codec_gazer (patched FFmpeg) on this build: the pipeline takes its plain ffmpeg path.
add_library(h3_h3_pipeline STATIC
  src/models/h3/options.cpp
  src/models/h3/geometry.cpp
  src/models/h3/pack.cpp
  src/models/h3/request.cpp
  src/models/h3/cache.cpp
  src/models/h3/codecs.cpp
  src/models/h3/codecopsd.cpp
  src/models/h3/prompt_format.cpp
  src/models/h3/refmod_build.cpp
  src/models/h3/pipeline.cpp
  src/models/h3/pipeline/encode.cpp
  src/models/h3/pipeline/inpaint.cpp
)
target_link_libraries(h3_h3_pipeline PUBLIC h3_dit h3_video_vae h3_audio_vae h3_qwen3vl h3_engine_util)
target_include_directories(h3_h3_pipeline SYSTEM PRIVATE third_party)
target_compile_definitions(h3_h3_pipeline PRIVATE H3_STATIC H3_ASSETS_DIR="${PROJECT_SOURCE_DIR}/assets")

add_library(h3_engine_core_obj OBJECT src/engine/engine.cpp)
target_link_libraries(h3_engine_core_obj PUBLIC h3_engine_util)
target_compile_definitions(h3_engine_core_obj PRIVATE H3_STATIC)

add_library(h3_engine_core STATIC $<TARGET_OBJECTS:h3_engine_core_obj> src/engine/c_api.cpp)
target_link_libraries(h3_engine_core PUBLIC h3_engine_util)
target_compile_definitions(h3_engine_core PUBLIC H3_STATIC)

add_library(h3_engine_deps INTERFACE)
target_link_libraries(h3_engine_deps INTERFACE h3_h3_pipeline h3_engine_util)

add_library(h3_engine STATIC $<TARGET_OBJECTS:h3_engine_core_obj> src/engine/registry.cpp src/engine/c_api.cpp)
target_link_libraries(h3_engine PUBLIC h3_engine_deps)
target_compile_definitions(h3_engine PUBLIC H3_STATIC)

add_library(tela_httplib INTERFACE)
target_include_directories(tela_httplib SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party/cpp-httplib)
target_link_libraries(tela_httplib INTERFACE Threads::Threads)
if(WIN32)
  target_link_libraries(tela_httplib INTERFACE ws2_32 crypt32)
endif()
add_library(httplib::httplib ALIAS tela_httplib)

# serve/studio.cpp and studio_*.cpp are tela studio: its /studio/* routes, hub and store.
set(_h3_serve_sources
  apps/tela/serve/jobs.cpp
  apps/tela/serve/routes.cpp
  apps/tela/serve/http.cpp
  apps/tela/serve/studio.cpp
  apps/tela/studio_hub.cpp
  apps/tela/studio_store.cpp
)

# hip/src/launch_profiler.cpp replaces hipLaunchKernel (TELA_HIP_PROFILE=<file>); it must be an object of the
# executable itself so the linker takes it ahead of amdhip64's import library.
add_executable(h3-cli
  apps/tela/main.cpp
  apps/tela/render_spec.cpp
  apps/tela/render.cpp
  apps/tela/quantize.cpp
  apps/tela/refmod.cpp
  ${_h3_serve_sources}
  apps/tela/preview.cpp
  hip/src/launch_profiler.cpp
)
set_target_properties(h3-cli PROPERTIES OUTPUT_NAME tela)
target_include_directories(h3-cli PRIVATE apps/tela)
target_include_directories(h3-cli SYSTEM PRIVATE third_party)
target_link_libraries(h3-cli PRIVATE h3_engine httplib::httplib)
if(WIN32)
  target_sources(h3-cli PRIVATE apps/tela/tela.manifest)  # UTF-8 code page, long paths
endif()

# The studio page, embedded in tela.exe as byte arrays (generated/studio_assets.h).
set(_studio_assets ${PROJECT_SOURCE_DIR}/apps/tela/studio/index.html ${PROJECT_SOURCE_DIR}/apps/tela/studio/studio.css
                   ${PROJECT_SOURCE_DIR}/apps/tela/studio/studio.js)
set(_studio_header ${CMAKE_BINARY_DIR}/generated/studio_assets.h)
add_custom_command(OUTPUT ${_studio_header}
  COMMAND ${CMAKE_COMMAND} -DOUT=${_studio_header} "-DASSETS=${_studio_assets}" -P ${PROJECT_SOURCE_DIR}/cmake/embed_assets.cmake
  DEPENDS ${_studio_assets} ${PROJECT_SOURCE_DIR}/cmake/embed_assets.cmake
  COMMENT "Embedding the studio page" VERBATIM)
add_custom_target(studio_assets DEPENDS ${_studio_header})
# Every target that compiles serve/studio.cpp (tela and the serve tests) builds the header first.
set_source_files_properties(apps/tela/serve/studio.cpp PROPERTIES
  OBJECT_DEPENDS ${_studio_header} INCLUDE_DIRECTORIES ${CMAKE_BINARY_DIR}/generated)

add_executable(h3-validate apps/validate/main.cpp)
target_link_libraries(h3-validate PRIVATE h3_engine)

if(H3_TESTS)
  enable_testing()
  add_library(h3_test_support INTERFACE)
  target_include_directories(h3_test_support INTERFACE
    ${PROJECT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/apps/tela ${PROJECT_SOURCE_DIR}/apps/bench)
  target_include_directories(h3_test_support SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/third_party)
  target_link_libraries(h3_test_support INTERFACE h3_gpu)

  function(h3_add_test label name rel_src)
    set(_full_src "${PROJECT_SOURCE_DIR}/${rel_src}")
    if(NOT EXISTS "${_full_src}")
      message(FATAL_ERROR "Missing test source: ${_full_src}")
    endif()
    tela_hip_sources(${_full_src})
    add_executable(test_${name} "${_full_src}")
    target_link_libraries(test_${name} PRIVATE h3_test_support ${ARGN})
    add_test(NAME ${name} COMMAND test_${name})
    set_tests_properties(${name} PROPERTIES LABELS "${label}" SKIP_RETURN_CODE 77)
    if(label STREQUAL "l0" OR label STREQUAL "l1")
      set_tests_properties(${name} PROPERTIES RESOURCE_LOCK gpu)
    endif()
  endfunction()

  # CPU tests: the CUDA build's list, without kernels_w4a4_c (tela_w4a4 is not built here).
  h3_add_test(cpu audio_vae_resample tests/cpu/audio_vae_resample.cpp h3_audio_vae)
  h3_add_test(cpu bench_samples tests/cpu/bench_samples.cpp)
  h3_add_test(cpu cli_combinations tests/cpu/cli_combinations.cpp h3_engine httplib::httplib)
  target_sources(test_cli_combinations PRIVATE apps/tela/render_spec.cpp ${_h3_serve_sources} apps/tela/preview.cpp)
  add_dependencies(test_cli_combinations h3-cli)
  h3_add_test(cpu concurrency tests/cpu/concurrency.cpp h3_engine httplib::httplib)
  target_sources(test_concurrency PRIVATE apps/tela/render_spec.cpp ${_h3_serve_sources} apps/tela/preview.cpp)
  h3_add_test(cpu core_arena tests/cpu/core_arena.cpp h3_core)
  h3_add_test(cpu core_duty tests/cpu/core_duty.cpp h3_core)
  h3_add_test(cpu core_oom_report tests/cpu/core_oom_report.cpp h3_core)
  h3_add_test(cpu core_os tests/cpu/core_os.cpp h3_core)
  h3_add_test(cpu core_safetensors tests/cpu/core_safetensors.cpp h3_core)
  h3_add_test(cpu engine_banner tests/cpu/engine_banner.cpp h3_engine_util)
  h3_add_test(cpu engine_cache tests/cpu/engine_cache.cpp h3_engine)
  h3_add_test(cpu engine_codecopsd tests/cpu/engine_codecopsd.cpp h3_engine)
  h3_add_test(cpu engine_failfast_guards tests/cpu/engine_failfast_guards.cpp h3_engine)
  add_dependencies(test_engine_failfast_guards h3-cli)
  h3_add_test(cpu engine_geometry tests/cpu/engine_geometry.cpp h3_engine)
  h3_add_test(cpu engine_inpaint tests/cpu/engine_inpaint.cpp h3_engine)
  h3_add_test(cpu engine_interactions tests/cpu/engine_interactions.cpp h3_engine httplib::httplib)
  target_sources(test_engine_interactions PRIVATE apps/tela/render_spec.cpp ${_h3_serve_sources} apps/tela/preview.cpp)
  h3_add_test(cpu engine_media tests/cpu/engine_media.cpp h3_engine_util)
  h3_add_test(cpu engine_modalities_samplers tests/cpu/engine_modalities_samplers.cpp h3_engine)
  h3_add_test(cpu engine_options tests/cpu/engine_options.cpp h3_engine)
  target_sources(test_engine_options PRIVATE apps/tela/render_spec.cpp)
  add_dependencies(test_engine_options h3-cli)
  h3_add_test(cpu engine_output_name tests/cpu/engine_output_name.cpp h3_engine)
  target_sources(test_engine_output_name PRIVATE apps/tela/render_spec.cpp)
  h3_add_test(cpu engine_pack tests/cpu/engine_pack.cpp h3_engine)
  h3_add_test(cpu engine_preview tests/cpu/engine_preview.cpp h3_engine)
  target_sources(test_engine_preview PRIVATE apps/tela/preview.cpp)
  h3_add_test(cpu engine_registry tests/cpu/engine_registry.cpp h3_engine)
  h3_add_test(cpu engine_request tests/cpu/engine_request.cpp h3_engine)
  h3_add_test(cpu engine_serve tests/cpu/engine_serve.cpp h3_engine httplib::httplib)
  target_sources(test_engine_serve PRIVATE apps/tela/render_spec.cpp ${_h3_serve_sources} apps/tela/preview.cpp)
  h3_add_test(cpu engine_switch_cpu tests/cpu/engine_switch_cpu.cpp h3_engine_util)
  h3_add_test(cpu studio_hub tests/cpu/studio_hub.cpp h3_engine)
  target_sources(test_studio_hub PRIVATE ${PROJECT_SOURCE_DIR}/apps/tela/studio_hub.cpp ${PROJECT_SOURCE_DIR}/apps/tela/preview.cpp)
  h3_add_test(cpu studio_store tests/cpu/studio_store.cpp h3_engine)
  target_sources(test_studio_store PRIVATE ${PROJECT_SOURCE_DIR}/apps/tela/studio_store.cpp ${PROJECT_SOURCE_DIR}/apps/tela/render_spec.cpp)
  h3_add_test(cpu studio_serve tests/cpu/studio_serve.cpp h3_engine httplib::httplib)  # tela-amd
  target_sources(test_studio_serve PRIVATE apps/tela/render_spec.cpp ${_h3_serve_sources} apps/tela/preview.cpp)
  h3_add_test(cpu gpu_pick tests/cpu/gpu_pick.cpp h3_gpu h3_engine)
  h3_add_test(cpu kernels_linear_int4_hsvd tests/cpu/kernels_linear_int4_hsvd.cpp h3_kernels)
  h3_add_test(cpu kernels_nvfp4_format tests/cpu/kernels_nvfp4_format.cpp h3_kernels h3_engine)
  h3_add_test(cpu layout_regroup tests/cpu/layout_regroup.cpp h3_dit)
  h3_add_test(cpu lora_kohya tests/cpu/lora_kohya.cpp h3_lora h3_dit)
  h3_add_test(cpu model_anyflow2 tests/cpu/model_anyflow2.cpp h3_dit h3_engine)
  h3_add_test(cpu model_blob_store tests/cpu/model_blob_store.cpp h3_common h3_h3_pipeline)
  h3_add_test(cpu model_linears tests/cpu/model_linears.cpp h3_dit)
  h3_add_test(cpu model_modulation tests/cpu/model_modulation.cpp h3_dit h3_engine)
  h3_add_test(cpu model_nvfp4_cache tests/cpu/model_nvfp4_cache.cpp h3_dit h3_engine)
  h3_add_test(cpu model_pdd tests/cpu/model_pdd.cpp h3_dit h3_engine h3_qwen3vl)
  h3_add_test(cpu model_pih3_adapter tests/cpu/model_pih3_adapter.cpp h3_dit h3_engine)
  h3_add_test(cpu model_refmod tests/cpu/model_refmod.cpp h3_dit h3_engine)
  h3_add_test(cpu model_w4a4_checkpoint tests/cpu/model_w4a4_checkpoint.cpp h3_dit)
  h3_add_test(cpu plan_make tests/cpu/plan_make.cpp h3_plan h3_engine)
  h3_add_test(cpu plan_ratios tests/cpu/plan_ratios.cpp h3_plan)
  h3_add_test(cpu plato_key tests/cpu/plato_key.cpp h3_common h3_qwen3vl h3_engine)
  h3_add_test(cpu text_encoder_nvfp4 tests/cpu/text_encoder_nvfp4.cpp h3_qwen3vl h3_engine)
  h3_add_test(cpu text_encoder_tokenizer tests/cpu/text_encoder_tokenizer.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(cpu text_encoder_tokens tests/cpu/text_encoder_tokens.cpp h3_h3_pipeline h3_qwen3vl)
  h3_add_test(cpu text_encoder_w4a8 tests/cpu/text_encoder_w4a8.cpp h3_qwen3vl h3_engine)
  h3_add_test(cpu vae_fit tests/cpu/vae_fit.cpp h3_video_vae)
  h3_add_test(cpu vae_image tests/cpu/vae_image.cpp h3_video_vae h3_engine)
  target_sources(test_vae_image PRIVATE apps/tela/render_spec.cpp)
  h3_add_test(cpu vram_pick tests/cpu/vram_pick.cpp h3_vram)
  h3_add_test(cpu spill_file_lifecycle_and_stale_sweep tests/cpu/spill_file.cpp h3_core)
  h3_add_test(cpu regressions_v0518 tests/cpu/regressions_v0518.cpp h3_qwen3vl h3_engine httplib::httplib)
  target_sources(test_regressions_v0518 PRIVATE apps/tela/render_spec.cpp ${_h3_serve_sources} apps/tela/preview.cpp)
  add_dependencies(test_regressions_v0518 h3-cli)

  # GPU kernel parity tests: the oracle for the port (each compares a kernel against a reference).
  h3_add_test(l0 basis_head tests/l0/basis_head.cu h3_dit)
  h3_add_test(l0 core_heap tests/l0/core_heap.cu h3_core)
  h3_add_test(l0 core_heap_alloc tests/l0/core_heap_alloc.cpp h3_core)
  h3_add_test(l0 core_heap_lifecycle tests/l0/core_heap_lifecycle.cpp h3_engine)
  h3_add_test(l0 core_io tests/l0/core_io.cu h3_core)
  h3_add_test(l0 engine_caps tests/l0/engine_caps.cpp h3_engine)
  h3_add_test(l0 engine_switch_lifecycle tests/l0/engine_switch_lifecycle.cpp h3_engine_core)
  h3_add_test(l0 gpu_read tests/l0/gpu_read.cpp h3_gpu)
  h3_add_test(l0 kernels_attn_dense tests/l0/kernels_attn_dense.cpp h3_kernels)
  h3_add_test(l0 kernels_attn_oracle tests/l0/kernels_attn_oracle.cpp h3_kernels)
  h3_add_test(l0 kernels_attn_quad_overflow tests/l0/kernels_attn_quad_overflow.cpp h3_kernels)
  h3_add_test(l0 kernels_attn_spark tests/l0/kernels_attn_spark.cpp h3_kernels)
  h3_add_test(l0 kernels_conv_convolve tests/l0/kernels_conv_convolve.cpp h3_kernels)
  h3_add_test(l0 kernels_conv_prepare tests/l0/kernels_conv_prepare.cpp h3_kernels)
  h3_add_test(l0 kernels_embed tests/l0/kernels_embed.cpp h3_kernels h3_dit)
  h3_add_test(l0 kernels_flash tests/l0/kernels_flash.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_bf16 tests/l0/kernels_linear_bf16.cu h3_kernels)
  h3_add_test(l0 kernels_linear_int4 tests/l0/kernels_linear_int4.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_int8 tests/l0/kernels_linear_int8.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_norm tests/l0/kernels_linear_norm.cpp h3_kernels)
  h3_add_test(l0 kernels_linear_w4a8 tests/l0/kernels_linear_w4a8.cu h3_kernels)
  h3_add_test(l0 kernels_norm tests/l0/kernels_norm.cpp h3_kernels)
  h3_add_test(l0 model_branch_heap tests/l0/model_branch_heap.cpp h3_dit)
  h3_add_test(l0 nn_primitives tests/l0/nn_primitives.cpp h3_nn)
  h3_add_test(l0 plato_key_gpu tests/l0/plato_key_gpu.cpp h3_common)
  h3_add_test(l0 vae_dec_attn tests/l0/vae_dec_attn.cpp h3_video_vae)
endif()
