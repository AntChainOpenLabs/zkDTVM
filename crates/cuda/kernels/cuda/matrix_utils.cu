#include "common.cuh"
#include "field.cuh"
#include "matrix.cuh"

using field::Field;

__global__ void batch_repeat_outplace_kernel(DeviceCompressedMatrixRef_ input, Field *output,
                                             const unsigned repeat_times)
{
    const unsigned degree_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t poly_gap = size_t(repeat_times) << input.log_n;

    for (unsigned poly_idx = 0; poly_idx < input.num_poly; poly_idx++)
    {
        Field value;
        if (degree_idx < input.truly_height)
            value = input.ptr[degree_idx + size_t(poly_idx) * input.gpu_mem_height];
        else
            value = input.ptr[input.truly_height + size_t(poly_idx) * input.gpu_mem_height];

        for (unsigned j = 0; j < repeat_times; j++)
            output[degree_idx + (size_t(j) << input.log_n) + size_t(poly_idx) * poly_gap] = value;
    }
}

EXTERN cudaError_t batch_repeat_outplace_cuda(DeviceCompressedMatrixRef_ input, Field *output,
                                              const unsigned repeat_times, cudaStream_t stream)
{
    const unsigned MAX_BLOCK_DIM = 256;
    const unsigned n = 1 << input.log_n;
    const unsigned thread_per_block = n < MAX_BLOCK_DIM ? n : MAX_BLOCK_DIM;
    const unsigned block_per_gird = n < MAX_BLOCK_DIM ? 1 : n >> 8;
    batch_repeat_outplace_kernel<<<block_per_gird, thread_per_block, 0, stream>>>(input, output,
                                                                                  repeat_times);
    return cudaGetLastError();
}
