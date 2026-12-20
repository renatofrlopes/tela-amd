#pragma once
// tela-rocm (new file): cuBLASLt type/enum names used by tela's public headers, mapped to hipBLASLt.
// The GEMM wrapper itself is reimplemented in src/kernels/linear/blas_hip.cpp (HIP build only).
#include "tela_hip/runtime.h"

#include <hipblaslt/hipblaslt.h>

#define cudaDataType hipDataType
#define cudaDataType_t hipDataType
#define cublasComputeType_t hipblasComputeType_t
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS

#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_8I HIP_R_8I
#define CUDA_R_32I HIP_R_32I
#define CUDA_R_8F_E4M3 HIP_R_8F_E4M3
#define CUDA_R_8F_E5M2 HIP_R_8F_E5M2

#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F_FAST_TF32
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32I HIPBLAS_COMPUTE_32I
