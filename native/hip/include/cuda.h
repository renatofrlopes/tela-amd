#pragma once
// tela-rocm HIP build shim (new file): CUDA driver-API names used by core/heap.cpp (VMM heap), mapped to
// their HIP virtual-memory equivalents. CUdeviceptr stays an integer, as in CUDA.
#include "tela_hip/runtime.h"

#include <cstdint>

#define CUDAAPI
using CUresult = hipError_t;
using CUdeviceptr = std::uintptr_t;
using CUmemGenericAllocationHandle = unsigned long long;  // CUDA: integer handle; HIP: opaque pointer
using CUmemAllocationProp = hipMemAllocationProp;
using CUmemAccessDesc = hipMemAccessDesc;
using CUmemAllocationGranularity_flags = hipMemAllocationGranularity_flags;

#define CUDA_SUCCESS hipSuccess
#define CUDA_ERROR_OUT_OF_MEMORY hipErrorOutOfMemory
#define CU_MEM_ALLOCATION_TYPE_PINNED hipMemAllocationTypePinned
#define CU_MEM_LOCATION_TYPE_DEVICE hipMemLocationTypeDevice
#define CU_MEM_ACCESS_FLAGS_PROT_READWRITE hipMemAccessFlagsProtReadWrite
#define CU_MEM_ALLOC_GRANULARITY_MINIMUM hipMemAllocationGranularityMinimum
