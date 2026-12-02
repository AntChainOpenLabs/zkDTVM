#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#define DEVICE_FORCEINLINE __device__ __forceinline__

#define EXTERN extern "C" [[maybe_unused]]

#define RETURN_IF_CUDA_ERROR(call)                                                                           \
    do                                                                                                       \
    {                                                                                                        \
        const cudaError_t status = (call);                                                                   \
        if (status != cudaSuccess)                                                                           \
            return status;                                                                                   \
    } while (false)
