#pragma once
#include <stddef.h>
#include "field.cuh"
using field::Field;

struct DeviceCompressedMatrixRef_
{
    Field *ptr;
    uint32_t log_n;
    uint32_t num_poly;
    uint32_t truly_height;
    uint32_t gpu_mem_height;
    bool no_pad;
};
static_assert(sizeof(DeviceCompressedMatrixRef_) == 32 && alignof(DeviceCompressedMatrixRef_) == 8);
static_assert(offsetof(DeviceCompressedMatrixRef_, log_n) == 8 &&
              offsetof(DeviceCompressedMatrixRef_, num_poly) == 12 &&
              offsetof(DeviceCompressedMatrixRef_, truly_height) == 16 &&
              offsetof(DeviceCompressedMatrixRef_, gpu_mem_height) == 20 &&
              offsetof(DeviceCompressedMatrixRef_, no_pad) == 24);
