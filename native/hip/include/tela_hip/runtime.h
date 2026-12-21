#pragma once
// tela-rocm: CUDA runtime -> HIP mapping for the HIP (ROCm) build.
//
// Only used by the HIP build: native/hip/include is put first on the include path, so
// `#include <cuda_runtime.h>` etc. in unmodified tela sources land here. The CUDA build never sees it.
// Modification notice (LICENSE section 4b): this file is new in the tela-rocm port.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstring>

// ---- types ---------------------------------------------------------------------------------------------
#define cudaStream_t hipStream_t
#define cudaEvent_t hipEvent_t
#define cudaError_t hipError_t
#define cudaGraph_t hipGraph_t
#define cudaGraphExec_t hipGraphExec_t
#define cudaDeviceProp hipDeviceProp_t
#define cudaFuncAttributes hipFuncAttributes
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaMemcpyKind hipMemcpyKind

// ---- enums / constants ---------------------------------------------------------------------------------
#define cudaSuccess hipSuccess
#define cudaErrorMemoryAllocation hipErrorOutOfMemory
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaErrorInsufficientDriver hipErrorInsufficientDriver
#define cudaErrorNoKernelImageForDevice hipErrorNoBinaryForGpu
#define cudaErrorInvalidPtx hipErrorInvalidKernelFile
#define cudaErrorUnsupportedPtxVersion hipErrorInvalidImage  // no HIP twin: the nearest "code object unusable" error
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToHost hipMemcpyHostToHost
#define cudaMemcpyDefault hipMemcpyDefault
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaEventDefault hipEventDefault
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaHostRegisterDefault hipHostRegisterDefault
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#define cudaStreamCaptureStatusInvalidated hipStreamCaptureStatusInvalidated
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxShared 100

// Device attributes. Compute capability has no AMD meaning; tela_hip_device_attribute() reports a fake
// "8.6" so tela's existing feature gates pick the sm_86 paths (INT8 Sage attention, no FP8, no NVFP4).
#define cudaDeviceAttr hipDeviceAttribute_t
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrClockRate hipDeviceAttributeClockRate
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor

// ---- functions -----------------------------------------------------------------------------------------
#define cudaGetLastError hipGetLastError
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetErrorString hipGetErrorString
#define cudaGetErrorName hipGetErrorName
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost(ptr, bytes) hipHostMalloc((ptr), (bytes), hipHostMallocDefault)
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpy2DAsync hipMemcpy2DAsync
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaMemGetInfo tela_hip::mem_get_info  // net of other processes' VRAM (hip/src/vram.cpp)
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties tela_hip_device_properties
#define cudaDeviceGetAttribute tela_hip_device_attribute
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaStreamGetCaptureInfo hipStreamGetCaptureInfo
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraphInstantiate(exec, graph, ...) hipGraphInstantiate((exec), (graph), nullptr, nullptr, 0)
#define cudaGraphLaunch hipGraphLaunch
#define cudaGraphGetNodes hipGraphGetNodes
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaFuncSetAttribute(fn, attr, value) hipFuncSetAttribute(reinterpret_cast<const void*>(fn), (attr), (value))
#define cudaFuncGetAttributes(attr, fn) hipFuncGetAttributes((attr), reinterpret_cast<const void*>(fn))
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor

#define CUDART_VERSION 12080  // tela gates a few host paths on the runtime version; claim the 12.8 baseline.

namespace tela_hip {
// hipMemGetInfo with free capped by the VRAM no process holds, like cudaMemGetInfo (hip/src/vram.cpp).
hipError_t mem_get_info(std::size_t* free, std::size_t* total);
}  // namespace tela_hip

inline hipError_t tela_hip_device_properties(hipDeviceProp_t* prop, int device) {
  const hipError_t err = hipGetDeviceProperties(prop, device);
  if (err == hipSuccess) {
    prop->major = 8, prop->minor = 6;  // see tela_hip_device_attribute
    prop->sharedMemPerMultiprocessor = prop->sharedMemPerBlockOptin;
  }
  return err;
}

// True when `device` is the gfx target `arch` (gcnArchName without its ":feature" suffixes). The fake compute
// capability is the same on every AMD GPU, so per-architecture bit locks in the tests key on this instead.
inline bool tela_hip_is_arch(const char* arch, int device = 0) {
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, device) != hipSuccess) return false;
  const std::size_t n = std::strlen(arch);
  return std::strncmp(prop.gcnArchName, arch, n) == 0 && (prop.gcnArchName[n] == '\0' || prop.gcnArchName[n] == ':');
}

inline hipError_t tela_hip_device_attribute(int* value, hipDeviceAttribute_t attr, int device) {
  if (attr == hipDeviceAttributeComputeCapabilityMajor) { *value = 8; return hipSuccess; }
  if (attr == hipDeviceAttributeComputeCapabilityMinor) { *value = 6; return hipSuccess; }
  // An RDNA WGP has 128 KB of LDS, but one workgroup can use at most 64 KB. tela sizes single-CTA kernel shapes
  // from the per-SM figure (on NVIDIA the two are close), so report the per-block limit there.
  if (attr == hipDeviceAttributeMaxSharedMemoryPerMultiprocessor) attr = hipDeviceAttributeSharedMemPerBlockOptin;
  return hipDeviceGetAttribute(value, attr, device);
}

// ---- bf16 / fp16 type names and conversions -------------------------------------------------------------
#define __nv_bfloat16 __hip_bfloat16
#define __nv_bfloat162 __hip_bfloat162
#define __nv_bfloat16_raw __hip_bfloat16_raw
#define __float2bfloat16_rn __float2bfloat16  // HIP's __float2bfloat16 already rounds to nearest even
__host__ __device__ inline __hip_bfloat162 __floats2bfloat162_rn(float a, float b) {
  return __hip_bfloat162{__float2bfloat16(a), __float2bfloat16(b)};
}

// ---- device intrinsics ---------------------------------------------------------------------------------
#if defined(__HIP__)

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
#error "tela-rocm requires wave32 (RDNA). A CUDA warp is mapped 1:1 onto an AMD wave."
#endif

// RDNA runs wave32 (-mwavefrontsize32 is forced by the build), so a CUDA warp maps 1:1 onto an AMD wave.
// The *_sync masks tela passes are always full-warp masks; HIP's own *_sync builtins insist on 64-bit
// masks, so route to the unmasked forms.
#define __shfl_sync(mask, var, ...) __shfl((var), __VA_ARGS__)
#define __shfl_xor_sync(mask, var, ...) __shfl_xor((var), __VA_ARGS__)
#define __shfl_up_sync(mask, var, ...) __shfl_up((var), __VA_ARGS__)
#define __shfl_down_sync(mask, var, ...) __shfl_down((var), __VA_ARGS__)
#define __any_sync(mask, pred) __any(pred)
#define __all_sync(mask, pred) __all(pred)
#define __ballot_sync(mask, pred) static_cast<unsigned>(__ballot(pred))
#define __activemask() static_cast<unsigned>(__ballot(1))
#define __syncwarp(...) __builtin_amdgcn_wave_barrier()

#define __trap() __builtin_trap()

// CUDA's 4-way byte dot products (signed and unsigned overloads, as in CUDA): v_dot4 on gfx11/gfx12, wrapping (no
// clamp) like dp4a.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx11__) || defined(__gfx12__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) c += int(static_cast<signed char>(a >> (8 * i))) * int(static_cast<signed char>(b >> (8 * i)));
  return c;
#endif
}
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
#if defined(__gfx11__) || defined(__gfx12__)
  return __builtin_amdgcn_udot4(a, b, c, false);
#else
#pragma unroll
  for (int i = 0; i < 4; ++i) c += ((a >> (8 * i)) & 0xFFu) * ((b >> (8 * i)) & 0xFFu);
  return c;
#endif
}

// Generic -> LDS (address space 3) 32-bit offset, the value PTX's cvta.to.shared produces.
__device__ __forceinline__ std::uint32_t __cvta_generic_to_shared(const void* p) {
  return static_cast<std::uint32_t>(
      reinterpret_cast<std::uintptr_t>((__attribute__((address_space(3))) const void*)p));
}
__device__ __forceinline__ void* tela_hip_shared_ptr(std::uint32_t addr) {
  return (void*)(__attribute__((address_space(3))) char*)(std::uintptr_t)addr;
}


// HIP has __hmax2 for bf16 pairs only; CUDA also has the __half2 overload (no NaN propagation, as __hmax).
__device__ __forceinline__ __half2 __hmax2(const __half2 a, const __half2 b) {
  return __halves2half2(__hmax(__low2half(a), __low2half(b)), __hmax(__high2half(a), __high2half(b)));
}

// clang's HIP __fadd_rn/__fsub_rn/__fmul_rn are plain operators, so -ffp-contract fuses __fadd_rn(c, __fmul_rn(a, b))
// into an FMA; nvcc never contracts them, and tela uses them to pin FP32 rounding order. The pragma keeps each
// operation rounded on its own after inlining (the HIP default, fast-honor-pragmas, respects it).
__device__ __forceinline__ float tela_hip_fadd_rn(float a, float b) {
#pragma clang fp contract(off)
  return a + b;
}
__device__ __forceinline__ float tela_hip_fsub_rn(float a, float b) {
#pragma clang fp contract(off)
  return a - b;
}
__device__ __forceinline__ float tela_hip_fmul_rn(float a, float b) {
#pragma clang fp contract(off)
  return a * b;
}
#define __fadd_rn tela_hip_fadd_rn
#define __fsub_rn tela_hip_fsub_rn
#define __fmul_rn tela_hip_fmul_rn
#endif
