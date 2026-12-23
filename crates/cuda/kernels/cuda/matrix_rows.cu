// Bounded staging of original/working compressed polynomial rows.
#include "matrix.cuh"
#include <cstdint>
#include <cuda_runtime.h>

struct PackedColumn
{
    const unsigned char *ptr;
    unsigned bytes, kind;
};
static_assert(sizeof(PackedColumn) == 16 && alignof(PackedColumn) == 8 &&
              offsetof(PackedColumn, bytes) == 8 && offsetof(PackedColumn, kind) == 12);
__global__ void stage_packed_kernel(const PackedColumn *columns, unsigned width, unsigned start,
                                    unsigned active, unsigned count, Field *output)
{
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < size_t(width) * count;
         i += size_t(blockDim.x) * gridDim.x)
    {
        const auto c = columns[i / count];
        const unsigned row = min(start + unsigned(i % count), active);
        if (!c.bytes)
        {
            const unsigned bit = row + c.kind;
            output[i] = Field::from_u32_dynamic(
                (reinterpret_cast<const unsigned *>(c.ptr)[bit >> 5] >> (bit & 31)) & 1);
            continue;
        }
        const auto p = c.ptr + size_t(row) * c.bytes;
        output[i] = c.bytes == 1   ? Field::from_u32_dynamic(*p)
                    : c.bytes == 2 ? Field::from_u32_dynamic(*reinterpret_cast<const uint16_t *>(p))
                                   : *reinterpret_cast<const Field *>(p);
    }
}

extern "C" cudaError_t stage_packed_rows(const PackedColumn *columns, unsigned width, unsigned start,
                                         unsigned active, unsigned count, Field *output,
                                         cudaStream_t stream)
{
    stage_packed_kernel<<<256, 256, 0, stream>>>(columns, width, start, active, count, output);
    return cudaGetLastError();
}

__global__ void stage_rows_kernel(DeviceCompressedMatrixRef_ source, unsigned start, unsigned height,
                                  unsigned char *output, unsigned element_size)
{
    const size_t bytes = size_t(source.num_poly) * height * element_size;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes;
         i += size_t(blockDim.x) * gridDim.x)
    {
        const size_t element = i / element_size;
        const unsigned row = start + element % height;
        const unsigned physical = source.no_pad || row < source.truly_height ? row : source.truly_height;
        output[i] = reinterpret_cast<const unsigned char *>(
            source.ptr)[(size_t(element / height) * source.gpu_mem_height + physical) * element_size +
                        i % element_size];
    }
}

extern "C" cudaError_t stage_matrix_rows(DeviceCompressedMatrixRef_ source, unsigned start, unsigned height,
                                         void *output, unsigned element_size, cudaStream_t stream)
{
    stage_rows_kernel<<<256, 256, 0, stream>>>(source, start, height, static_cast<unsigned char *>(output),
                                               element_size);
    return cudaGetLastError();
}
