#pragma once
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
