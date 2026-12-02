#include "common.cuh"
#include "field.cuh"
#include "matrix.cuh"

using field::Field;

__global__ void transpose_smem(const Field *input, Field *output, size_t num_poly, size_t n)
{
    constexpr unsigned BLOCK_DIM = 32;
    constexpr unsigned HALF_BLOCK_DIM = BLOCK_DIM / 2;
    const size_t updated_blockIdx_y = blockIdx.y + size_t(gridDim.y) * blockIdx.z;

    __shared__ Field block[BLOCK_DIM][BLOCK_DIM + 1];
    size_t xIndex = size_t(blockIdx.x) * BLOCK_DIM + threadIdx.x;
    size_t yIndex1 = updated_blockIdx_y * BLOCK_DIM + threadIdx.y;
    size_t yIndex2 = updated_blockIdx_y * BLOCK_DIM + threadIdx.y + HALF_BLOCK_DIM;

    if ((xIndex < n) && (yIndex1 < num_poly))
    {
        const size_t index_in = yIndex1 * n + xIndex;
        block[threadIdx.y][threadIdx.x] = input[index_in];
    }
    if ((xIndex < n) && (yIndex2 < num_poly))
    {
        const size_t index_in = yIndex2 * n + xIndex;
        block[threadIdx.y + HALF_BLOCK_DIM][threadIdx.x] = input[index_in];
    }
    __syncthreads();
    xIndex = updated_blockIdx_y * BLOCK_DIM + threadIdx.x;
    yIndex1 = size_t(blockIdx.x) * BLOCK_DIM + threadIdx.y;
    yIndex2 = size_t(blockIdx.x) * BLOCK_DIM + threadIdx.y + HALF_BLOCK_DIM;

    if ((xIndex < num_poly) && (yIndex1 < n))
    {
        const size_t index_out = yIndex1 * num_poly + xIndex;
        output[index_out] = block[threadIdx.x][threadIdx.y];
    }
    if ((xIndex < num_poly) && (yIndex2 < n))
    {
        const size_t index_out = yIndex2 * num_poly + xIndex;
        output[index_out] = block[threadIdx.x][threadIdx.y + HALF_BLOCK_DIM];
    }
}
EXTERN cudaError_t transpose_outplace_cuda(const Field *input, Field *output, size_t num_rows,
                                           size_t num_cols, cudaStream_t stream)
{
    if (num_rows == 0 || num_cols == 0) return cudaSuccess;
    constexpr unsigned max_y = 32768;
    dim3 block_per_gird, thread_per_block;
    block_per_gird.x = (num_cols + 31) / 32;
    block_per_gird.y = (num_rows + 31) / 32;
    if (block_per_gird.y > max_y)
    {
        block_per_gird.z = (block_per_gird.y + max_y - 1) / max_y;
        block_per_gird.y = max_y;
    }
    thread_per_block.x = 32;
    thread_per_block.y = 16;
    transpose_smem<<<block_per_gird, thread_per_block, 0, stream>>>(input, output, num_rows, num_cols);
    return cudaGetLastError();
}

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
