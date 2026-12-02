#include "field.cuh"
using field::Field;
using field::QuinticExt;

enum Operator
{
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
};

namespace
{
static inline void compute_launch_config(unsigned length, unsigned &thread_per_block,
                                         unsigned &block_per_grid)
{
    thread_per_block = length < 256 ? length : 256;
    block_per_grid = (length + thread_per_block - 1) / thread_per_block;
}

template <class T> __device__ __forceinline__ T apply_operator(const T &lhs, const T &rhs, Operator op)
{
    switch (op)
    {
    case OP_ADD:
        return lhs + rhs;
    case OP_SUB:
        return lhs - rhs;
    case OP_MUL:
        return lhs * rhs;
    case OP_DIV:
        return lhs / rhs;
    default:
        return lhs;
    }
}

template <class T>
__global__ void binary_operation_kernel(const T *a, const T *b, T *c, unsigned length, Operator op)
{
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= length)
        return;
    c[gid] = apply_operator(a[gid], b[gid], op);
}
} // namespace

EXTERN cudaError_t test_field_operation(const Field *a, const Field *b, Field *c, unsigned length,
                                        Operator op, cudaStream_t stream)
{
    if (length == 0)
        return cudaSuccess;

    unsigned thread_per_block;
    unsigned block_per_grid;
    compute_launch_config(length, thread_per_block, block_per_grid);
    binary_operation_kernel<Field><<<block_per_grid, thread_per_block, 0, stream>>>(a, b, c, length, op);
    return cudaGetLastError();
}

EXTERN cudaError_t test_quintic_operation(const QuinticExt *a, const QuinticExt *b, QuinticExt *c,
                                          unsigned length, Operator op, cudaStream_t stream)
{
    if (length == 0)
        return cudaSuccess;

    unsigned thread_per_block;
    unsigned block_per_grid;
    compute_launch_config(length, thread_per_block, block_per_grid);
    binary_operation_kernel<QuinticExt><<<block_per_grid, thread_per_block, 0, stream>>>(a, b, c, length, op);
    return cudaGetLastError();
}
