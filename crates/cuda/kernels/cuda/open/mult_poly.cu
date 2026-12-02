// Ext5 polynomial evaluation, encoding, reduction and variable-binding kernels.
// Rust FFI: src/ops/{common,ntt}.rs.
#include "../common.cuh"
#include "../field.cuh"
#include <cub/cub.cuh>
#include <cuda/atomic>

using field::Field;
using field::QuinticExt;

struct QuinticExtAdd
{
    __device__ __forceinline__ QuinticExt operator()(const QuinticExt &a, const QuinticExt &b) const
    {
        return a + b;
    }
};

struct QuinticExtPair
{
    QuinticExt eval_0;
    QuinticExt eval_2;
};

static_assert(sizeof(QuinticExtPair) == 2 * sizeof(QuinticExt),
              "pair-product partial ABI must be two adjacent extension elements");

struct QuinticExtPairAdd
{
    __device__ __forceinline__ QuinticExtPair operator()(const QuinticExtPair &a,
                                                         const QuinticExtPair &b) const
    {
        return {a.eval_0 + b.eval_0, a.eval_2 + b.eval_2};
    }
};

static constexpr unsigned PAIR_PRODUCT_REDUCE_THREADS = 256;

// Evaluate the equality multilinear polynomial over all Boolean points.
__global__ void get_evals_parallel_ext_kernel(const unsigned height, const unsigned log_n,
                                              const unsigned opening_point_bias,
                                              const QuinticExt *opening_point, QuinticExt *output)
{
    __shared__ QuinticExt s_op[32];
    __shared__ QuinticExt s_one_minus_op[32];

    for (unsigned t = threadIdx.x; t < log_n; t += blockDim.x)
    {
        QuinticExt op = opening_point[t + opening_point_bias];
        s_op[t] = op;
        s_one_minus_op[t] = QuinticExt::one() - op;
    }
    __syncthreads();

    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= height)
        return;

    QuinticExt result = QuinticExt::one();
    for (unsigned j = 0; j < log_n; j++)
    {
        unsigned bit = (gid >> (log_n - 1 - j)) & 1;
        result = result * (bit ? s_op[j] : s_one_minus_op[j]);
    }
    output[gid] = result;
}

// Both tables follow the original highest-coordinate/row-bit correspondence.
// The trailing coordinates form the low row bits, including the empty product.
__global__ void eq_factors_kernel(unsigned log_n, unsigned low_bits, unsigned bias, const QuinticExt *point,
                                  QuinticExt *factors)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned low_size = 1u << low_bits;
    const unsigned high_bits = log_n - low_bits;
    if (i >= low_size + (1u << high_bits))
        return;
    const bool low = i < low_size;
    const unsigned row = low ? i : i - low_size;
    const unsigned bits = low ? low_bits : high_bits;
    const unsigned start = bias + (low ? high_bits : 0);
    QuinticExt value = QuinticExt::one();
    for (unsigned j = 0; j < bits; ++j)
    {
        const QuinticExt z = point[start + j];
        value = value * (((row >> (bits - 1 - j)) & 1) ? z : QuinticExt::one() - z);
    }
    factors[i] = value;
}

extern "C" cudaError_t eq_factors_cuda(unsigned log_n, unsigned low_bits, unsigned bias,
                                       const QuinticExt *point, QuinticExt *factors, cudaStream_t stream)
{
    const unsigned size = (1u << low_bits) + (1u << (log_n - low_bits));
    eq_factors_kernel<<<(size + 255) / 256, 256, 0, stream>>>(log_n, low_bits, bias, point, factors);
    return cudaGetLastError();
}

__device__ __forceinline__ QuinticExt eq_from_factors(const QuinticExt *factors, unsigned low_bits,
                                                      unsigned row)
{
    const unsigned low_size = 1u << low_bits;
    return factors[row & (low_size - 1)] * factors[low_size + (row >> low_bits)];
}

__global__ void eq_materialize_kernel(unsigned height, unsigned low_bits, const QuinticExt *factors,
                                      QuinticExt *output)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < height)
        output[i] = eq_from_factors(factors, low_bits, i);
}

extern "C" cudaError_t eq_materialize_cuda(unsigned height, unsigned low_bits, const QuinticExt *factors,
                                           QuinticExt *output, cudaStream_t stream)
{
    eq_materialize_kernel<<<(height + 255) / 256, 256, 0, stream>>>(height, low_bits, factors, output);
    return cudaGetLastError();
}

extern "C" cudaError_t eq_small_cuda(unsigned height, unsigned log_n, unsigned bias, const QuinticExt *point,
                                     QuinticExt *output, cudaStream_t stream)
{
    get_evals_parallel_ext_kernel<<<1, 256, 0, stream>>>(height, log_n, bias, point, output);
    return cudaGetLastError();
}

__global__ void eq_weighted_partials_kernel(unsigned height, unsigned low_bits, const QuinticExt *factors,
                                            const QuinticExt *values, QuinticExt *partials)
{
    using Reduce = cub::BlockReduce<QuinticExt, 256>;
    __shared__ typename Reduce::TempStorage scratch;
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const QuinticExt value =
        i < height ? values[i] * eq_from_factors(factors, low_bits, i) : QuinticExt::zero();
    const QuinticExt sum = Reduce(scratch).Reduce(value, QuinticExtAdd{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = sum;
}

extern "C" cudaError_t eq_weighted_partials_cuda(unsigned height, unsigned low_bits,
                                                 const QuinticExt *factors, const QuinticExt *values,
                                                 QuinticExt *partials, cudaStream_t stream)
{
    eq_weighted_partials_kernel<<<(height + 255) / 256, 256, 0, stream>>>(height, low_bits, factors, values,
                                                                          partials);
    return cudaGetLastError();
}

__global__ void eq_accumulate_batch_kernel(
    unsigned height, unsigned low_bits, unsigned stride, unsigned count,
    const QuinticExt *factors, QuinticExt *target) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height) return;
    QuinticExt value = target[row];
    for (unsigned point = 0; point < count; ++point)
        value = value + eq_from_factors(factors + size_t(point) * stride, low_bits, row);
    target[row] = value;
}

extern "C" cudaError_t eq_accumulate_batch_cuda(
    unsigned height, unsigned low_bits, unsigned stride, unsigned count,
    const QuinticExt *factors, QuinticExt *target, cudaStream_t stream) {
    eq_accumulate_batch_kernel<<<(height + 255) / 256, 256, 0, stream>>>(
        height, low_bits, stride, count, factors, target);
    return cudaGetLastError();
}

// Flatten extension values into base-field columns.
__global__ void flatten_ext_columns_kernel(const QuinticExt *src, Field *output, unsigned height)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= height)
        return;

    const QuinticExt value = src[row];
#pragma unroll
    for (unsigned limb = 0; limb < 5; ++limb)
        output[size_t(limb) * height + row] = value.bases[limb];
}

extern "C" cudaError_t flatten_ext_columns_cuda(const QuinticExt *src, Field *output, unsigned height,
                                                cudaStream_t stream)
{
    if (height == 0)
        return cudaSuccess;
    const unsigned threads = min(height, 256u);
    const unsigned blocks = (height + threads - 1) / threads;
    flatten_ext_columns_kernel<<<blocks, threads, 0, stream>>>(src, output, height);
    return cudaGetLastError();
}

// Transpose each component's row/lane tile directly into Merkle columns.
// Loads and stores are contiguous within their respective tiles; padding the
// shared stride keeps the transposed warp reads free of bank conflicts.
__global__ void encoded_ext5_leaves_kernel(const Field *input, Field *leaves, unsigned n, unsigned width)
{
    __shared__ Field tile[32][33];
    const unsigned rows = n / width;
    const unsigned lane_base = blockIdx.z * 32;
    const unsigned lanes = min(32u, width - lane_base);
    for (unsigned q = threadIdx.x; q < 32 * lanes; q += blockDim.x)
    {
        const unsigned row = blockIdx.x * 32 + q / lanes;
        const unsigned lane = lane_base + q % lanes;
        if (row < rows)
            tile[q % lanes][q / lanes] = input[size_t(blockIdx.y) * n + size_t(row) * width + lane];
    }
    __syncthreads();
    for (unsigned q = threadIdx.x; q < 32 * lanes; q += blockDim.x)
    {
        const unsigned row = blockIdx.x * 32 + q % 32;
        const unsigned lane = lane_base + q / 32;
        if (row < rows)
            leaves[size_t(lane * 5 + blockIdx.y) * rows + row] = tile[q / 32][q % 32];
    }
}

extern "C" cudaError_t encoded_ext5_leaves_cuda(const Field *input, Field *leaves, unsigned log_n,
                                                unsigned log_width, cudaStream_t cuda_stream)
{
    const unsigned n = 1u << log_n, width = 1u << log_width;
    encoded_ext5_leaves_kernel<<<dim3(((n / width) + 31) / 32, 5, (width + 31) / 32), 256, 0, cuda_stream>>>(
        input, leaves, n, width);
    return cudaGetLastError();
}

// Bind the least-significant variable using adjacent Boolean rows.
// output[i] = input[2i] + r*(input[2i+1] - input[2i])
__global__ void bound_poly_var_bottom_kernel(unsigned mle_half, QuinticExt r, const QuinticExt *input,
                                             QuinticExt *output)
{
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= mle_half)
        return;

    QuinticExt even = input[2 * gid];
    QuinticExt odd = input[2 * gid + 1];
    output[gid] = even + r * (odd - even);
}

extern "C" cudaError_t bound_poly_var_bottom_cuda(unsigned mle_half, const QuinticExt *r_ptr,
                                                  const QuinticExt *input, QuinticExt *output,
                                                  cudaStream_t cuda_stream)
{
    QuinticExt r = *r_ptr;
    const unsigned thread_per_block = min(mle_half, 256u);
    const unsigned block_per_grid = (mle_half + thread_per_block - 1) / thread_per_block;

    bound_poly_var_bottom_kernel<<<block_per_grid, thread_per_block, 0, cuda_stream>>>(mle_half, r, input,
                                                                                       output);
    return cudaGetLastError();
}

// ===== fused stacked base SOA lift + row dot Q(u) =====
// Each thread owns one row; batches accumulate in stream order without atomic operations.
__global__ void stacked_base_soa_q_row_accumulate_kernel(const Field *__restrict__ base_soa,
                                                         const QuinticExt *__restrict__ q,
                                                         QuinticExt *__restrict__ combined,
                                                         unsigned stack_height, unsigned width)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= stack_height)
        return;

    QuinticExt acc(Field::zero());
    for (unsigned col = 0; col < width; ++col)
    {
        acc = acc + q[col].mul_base(base_soa[row + size_t(col) * stack_height]);
    }
    combined[row] = combined[row] + acc;
}

extern "C" cudaError_t stacked_base_soa_q_row_accumulate_cuda(const Field *base_soa,
                                                              const QuinticExt *q,
                                                              QuinticExt *combined, unsigned stack_height,
                                                              unsigned width, cudaStream_t cuda_stream)
{
    const unsigned thread_per_block = min(stack_height, 256u);
    const unsigned block_per_grid = (stack_height + thread_per_block - 1) / thread_per_block;
    stacked_base_soa_q_row_accumulate_kernel<<<block_per_grid, thread_per_block, 0, cuda_stream>>>(
        base_soa, q, combined, stack_height, width);
    return cudaGetLastError();
}

// Emit one adjacent `(g0, g2)` partial per block. The generic device-sum
// module owns the final pair reduction, so this file does not create another
// CUB/workspace owner.
__global__ void pair_product_round_fused_kernel(unsigned mle_half, unsigned width,
                                                const QuinticExt *__restrict__ f,
                                                const QuinticExt *__restrict__ q,
                                                QuinticExtPair *__restrict__ partials)
{
    using BlockReduce = cub::BlockReduce<QuinticExtPair, PAIR_PRODUCT_REDUCE_THREADS>;
    __shared__ typename BlockReduce::TempStorage reduction;

    const size_t cell = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t cell_count = size_t(mle_half) * width;
    const QuinticExt zero = QuinticExt::zero();
    QuinticExtPair contribution{zero, zero};
    if (cell < cell_count)
    {
        const size_t even_idx = 2 * cell;
        const size_t odd_idx = even_idx + 1;
        const QuinticExt f_even = f[even_idx];
        const QuinticExt f_odd = f[odd_idx];
        const QuinticExt q_even = q[even_idx];
        const QuinticExt q_odd = q[odd_idx];
        contribution.eval_0 = f_even * q_even;
        contribution.eval_2 = (f_odd + f_odd - f_even) * (q_odd + q_odd - q_even);
    }
    const QuinticExtPair aggregate = BlockReduce(reduction).Reduce(contribution, QuinticExtPairAdd{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = aggregate;
}

extern "C" cudaError_t pair_product_round_fused_cuda(unsigned mle_half, unsigned width, const QuinticExt *f,
                                                     const QuinticExt *q, QuinticExtPair *partials,
                                                     cudaStream_t cuda_stream)
{
    const size_t cell_count = size_t(mle_half) * width;
    const unsigned partial_count =
        (cell_count + PAIR_PRODUCT_REDUCE_THREADS - 1) / PAIR_PRODUCT_REDUCE_THREADS;
    pair_product_round_fused_kernel<<<partial_count, PAIR_PRODUCT_REDUCE_THREADS, 0, cuda_stream>>>(
        mle_half, width, f, q, partials);
    return cudaGetLastError();
}

// Each block publishes its pair and joins a device-scope release sequence.
// The last block sees all partials and reduces them before the host reads g0/g2.
__global__ void scalar_pair_round_kernel(
    unsigned half, const QuinticExt *f, const QuinticExt *eq,
    QuinticExtPair *partials, QuinticExtPair *result, unsigned *arrivals) {
    using BlockReduce = cub::BlockReduce<QuinticExtPair, PAIR_PRODUCT_REDUCE_THREADS>;
    __shared__ typename BlockReduce::TempStorage reduction;
    __shared__ bool last;
    const QuinticExt zero = QuinticExt::zero();
    const unsigned step = gridDim.x * blockDim.x;
    QuinticExtPair pair{zero, zero};
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < half; i += step) {
        const QuinticExt f0 = f[2 * i];
        const QuinticExt f1 = f[2 * i + 1];
        const QuinticExt e0 = eq[2 * i];
        const QuinticExt e1 = eq[2 * i + 1];
        pair.eval_0 = pair.eval_0 + f0 * e0;
        pair.eval_2 = pair.eval_2 + (f1 + f1 - f0) * (e1 + e1 - e0);
    }
    const QuinticExtPair block = BlockReduce(reduction).Reduce(pair, QuinticExtPairAdd{});
    if (threadIdx.x == 0) {
        if (gridDim.x == 1) {
            *result = block;
        } else {
            partials[blockIdx.x] = block;
            cuda::atomic_ref<unsigned, cuda::thread_scope_device> counter(*arrivals);
            last = counter.fetch_add(1, cuda::memory_order_acq_rel) + 1 == gridDim.x;
        }
    }
    if (gridDim.x == 1) return;
    __syncthreads();
    if (!last) return;
    QuinticExtPair total{zero, zero};
    for (unsigned i = threadIdx.x; i < gridDim.x; i += blockDim.x)
        total = QuinticExtPairAdd{}(total, partials[i]);
    const QuinticExtPair sum = BlockReduce(reduction).Reduce(total, QuinticExtPairAdd{});
    if (threadIdx.x == 0) {
        *result = sum;
        cuda::atomic_ref<unsigned, cuda::thread_scope_device>(*arrivals)
            .store(0, cuda::memory_order_relaxed);
    }
}

extern "C" cudaError_t scalar_pair_round_cuda(
    unsigned half, unsigned blocks, const QuinticExt *f, const QuinticExt *eq,
    QuinticExtPair *partials, QuinticExtPair *result, unsigned *arrivals, cudaStream_t stream) {
    scalar_pair_round_kernel<<<blocks, PAIR_PRODUCT_REDUCE_THREADS, 0, stream>>>(
        half, f, eq, partials, result, arrivals);
    return cudaGetLastError();
}

// Round zero reads the retained committed matrix in base-field SOA form.
__global__ void pair_product_base_round_fused_kernel(unsigned mle_half, unsigned width, unsigned stack_height,
                                                     const Field *__restrict__ f_base_soa,
                                                     const QuinticExt *__restrict__ q,
                                                     QuinticExtPair *__restrict__ partials)
{
    using BlockReduce = cub::BlockReduce<QuinticExtPair, PAIR_PRODUCT_REDUCE_THREADS>;
    __shared__ typename BlockReduce::TempStorage reduction;

    const size_t cell = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t cell_count = size_t(mle_half) * width;
    const QuinticExt zero = QuinticExt::zero();
    QuinticExtPair contribution{zero, zero};
    if (cell < cell_count)
    {
        const unsigned col = cell / mle_half;
        const unsigned row = cell % mle_half;
        const unsigned even_row = 2 * row;
        const unsigned odd_row = even_row + 1;

        const Field f_even = f_base_soa[even_row + size_t(col) * stack_height];
        const Field f_odd = f_base_soa[odd_row + size_t(col) * stack_height];
        const QuinticExt q_even = q[2 * cell];
        const QuinticExt q_odd = q[2 * cell + 1];
        contribution.eval_0 = q_even * f_even;
        contribution.eval_2 = (q_odd + q_odd - q_even) * (f_odd + f_odd - f_even);
    }
    const QuinticExtPair aggregate = BlockReduce(reduction).Reduce(contribution, QuinticExtPairAdd{});
    if (threadIdx.x == 0)
        partials[blockIdx.x] = aggregate;
}

extern "C" cudaError_t pair_product_base_round_fused_cuda(unsigned mle_half, unsigned width,
                                                          unsigned stack_height, const Field *f_base_soa,
                                                          const QuinticExt *q,
                                                          QuinticExtPair *partials, cudaStream_t cuda_stream)
{
    const size_t cell_count = size_t(mle_half) * width;
    const unsigned partial_count =
        (cell_count + PAIR_PRODUCT_REDUCE_THREADS - 1) / PAIR_PRODUCT_REDUCE_THREADS;
    pair_product_base_round_fused_kernel<<<partial_count, PAIR_PRODUCT_REDUCE_THREADS, 0, cuda_stream>>>(
        mle_half, width, stack_height, f_base_soa, q, partials);
    return cudaGetLastError();
}

// Fold adjacent rows in each column of the F/Q reduction matrices.
// out[row][col] = in[2row][col] + r*(in[2row+1][col]-in[2row][col]).
// Each column is stored contiguously at its current fold height.
__global__ void bound_matrix_var_bottom_kernel(unsigned mle_half, QuinticExt r,
                                               const QuinticExt *__restrict__ input,
                                               QuinticExt *__restrict__ output)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = blockIdx.y;
    if (row >= mle_half)
        return;

    const size_t cell = size_t(col) * mle_half + row;
    const size_t even_idx = 2 * cell;
    const size_t odd_idx = even_idx + 1;
    QuinticExt even = input[even_idx];
    QuinticExt odd = input[odd_idx];
    output[cell] = even + r * (odd - even);
}

extern "C" cudaError_t bound_matrix_var_bottom_cuda(unsigned mle_half, unsigned width,
                                                    const QuinticExt *r_ptr, const QuinticExt *input,
                                                    QuinticExt *output, cudaStream_t cuda_stream)
{
    QuinticExt r = *r_ptr;
    dim3 thread_per_block;
    thread_per_block.x = min(mle_half, 256u);
    thread_per_block.y = 1;
    dim3 block_per_grid;
    block_per_grid.x = (mle_half + thread_per_block.x - 1) / thread_per_block.x;
    block_per_grid.y = width;
    bound_matrix_var_bottom_kernel<<<block_per_grid, thread_per_block, 0, cuda_stream>>>(mle_half, r,
                                                                                         input, output);
    return cudaGetLastError();
}

__global__ void bound_scalar_pair_kernel(
    unsigned half, QuinticExt r,
    const QuinticExt *f, const QuinticExt *eq, QuinticExt *out_f, QuinticExt *out_eq) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= half) return;
    const QuinticExt f0 = f[2 * i];
    const QuinticExt eq0 = eq[2 * i];
    out_f[i] = f0 + r * (f[2 * i + 1] - f0);
    out_eq[i] = eq0 + r * (eq[2 * i + 1] - eq0);
}

extern "C" cudaError_t bound_scalar_pair_cuda(
    unsigned half, const QuinticExt *r, const QuinticExt *f, const QuinticExt *eq,
    QuinticExt *out_f, QuinticExt *out_eq, cudaStream_t stream) {
    bound_scalar_pair_kernel<<<(half + 255) / 256, 256, 0, stream>>>(half, *r, f, eq, out_f, out_eq);
    return cudaGetLastError();
}

// Round-zero fold for retained base SOA F plus column-major Ext Q. Subsequent
// rounds use the ordinary Ext/Ext fold.
__global__ void bound_base_f_and_ext_q_matrix_var_bottom_kernel(
    unsigned mle_half, unsigned stack_height, QuinticExt r,
    const Field *__restrict__ f_base_soa, const QuinticExt *__restrict__ q, QuinticExt *__restrict__ f_output, QuinticExt *__restrict__ q_output)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = blockIdx.y;
    if (row >= mle_half)
        return;

    const unsigned even_row = 2 * row;
    const unsigned odd_row = even_row + 1;

    const Field f_even = f_base_soa[even_row + size_t(col) * stack_height];
    const Field f_odd = f_base_soa[odd_row + size_t(col) * stack_height];
    const size_t cell = size_t(col) * mle_half + row;
    f_output[cell] = f_even + r * (f_odd - f_even);

    const size_t q_even_idx = 2 * cell;
    const size_t q_odd_idx = q_even_idx + 1;
    const QuinticExt q_even = q[q_even_idx];
    const QuinticExt q_odd = q[q_odd_idx];
    q_output[cell] = q_even + r * (q_odd - q_even);
}

extern "C" cudaError_t bound_base_f_and_ext_q_matrix_var_bottom_cuda(
    unsigned mle_half, unsigned width, unsigned stack_height, const QuinticExt *r_ptr,
    const Field *f_base_soa, const QuinticExt *q, QuinticExt *f_output,
    QuinticExt *q_output, cudaStream_t cuda_stream)
{
    const QuinticExt r = *r_ptr;
    dim3 thread_per_block;
    thread_per_block.x = min(mle_half, 256u);
    thread_per_block.y = 1;
    dim3 block_per_grid;
    block_per_grid.x = (mle_half + thread_per_block.x - 1) / thread_per_block.x;
    block_per_grid.y = width;
    bound_base_f_and_ext_q_matrix_var_bottom_kernel<<<block_per_grid, thread_per_block, 0, cuda_stream>>>(
        mle_half, stack_height, r, f_base_soa, q, f_output, q_output);
    return cudaGetLastError();
}
