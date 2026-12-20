#pragma once
// tela-rocm HIP build shim (new file): CUB's radix sort is hipCUB's on ROCm (same API, namespace hipcub).
#include "tela_hip/runtime.h"

#include <hipcub/device/device_radix_sort.hpp>

namespace cub = hipcub;
