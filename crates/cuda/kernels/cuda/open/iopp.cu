// Batched IOPP leaf and Merkle-path queries over base-field storage.
// Rust FFI: src/ops/iopp.rs.
#include "../field.cuh"
using field::Field;

static constexpr unsigned DIGEST_ELEMS = 8;

__global__ void open_matrix_kernel(const Field *matrix, unsigned width, unsigned log_n,
                                   const unsigned *queries, unsigned query_log, Field *output)
{
    const unsigned q = blockIdx.x;
    const unsigned row = queries[q] >> (query_log - log_n);
    for (size_t col = threadIdx.x; col < width; col += blockDim.x)
        output[size_t(q) * width + col] = matrix[row + (col << log_n)];
}

extern "C" cudaError_t open_matrix(const Field *matrix, unsigned width, unsigned log_n,
                                    const unsigned *queries, unsigned count, unsigned query_log,
                                    Field *output, cudaStream_t stream)
{
    if (!count || !width) return cudaSuccess;
    open_matrix_kernel<<<count, min(width, 256u), 0, stream>>>(
        matrix, width, log_n, queries, query_log, output);
    return cudaGetLastError();
}

__global__ void open_merkle_kernel(const unsigned *digests, unsigned depth, const unsigned *queries,
                                   unsigned query_log, unsigned *output)
{
    const unsigned q = blockIdx.x;
    const unsigned row = queries[q] >> (query_log - depth);
    const size_t stride = size_t(2) << depth;
    const unsigned level = threadIdx.x;
    const size_t sibling = (size_t(1) << (depth - level)) + ((row >> level) ^ 1);
    for (unsigned j = 0; j < DIGEST_ELEMS; ++j)
        output[(size_t(q) * depth + level) * DIGEST_ELEMS + j] = digests[sibling + j * stride];
}

extern "C" cudaError_t open_merkle(const unsigned *digests, unsigned depth, const unsigned *queries,
                                    unsigned count, unsigned query_log, unsigned *output, cudaStream_t stream)
{
    if (!count || !depth) return cudaSuccess;
    open_merkle_kernel<<<count, depth, 0, stream>>>(digests, depth, queries, query_log, output);
    return cudaGetLastError();
}
