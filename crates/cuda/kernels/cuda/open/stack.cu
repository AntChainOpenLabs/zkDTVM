// stack.cu — stacked base SOA, residual Q and factorized pair operators
// Rust FFI: src/ops/stacking.rs.
//
#include "common.cuh"
#include "field.cuh"
#include <stdint.h>

using field::Field;
using field::QuinticExt;

// POD source descriptor matching Rust StackedSourceCuda's repr(C) u32 fields.
// Keep field order and representation synchronized across Rust and CUDA.
struct StackedSource_
{
    uint32_t stacked_col;
    uint32_t slot;
    uint32_t selector_bits;
};

// Construct the full Q matrix on the device without uploading the matrix itself.
// WHIR's Q polynomial uses the same stacked column mapping:
//     Q[row][col] += Σ_src coeff · eq_prefix[row_prefix]
// row=(prefix<<selector_bits)|slot, and prefix=row>>selector_bits.
//
// The host merges each extension value's D flattened limb coefficients into one coefficient.
// Merged sources must have nonoverlapping (stacked_col,slot) destinations, avoiding atomics.
// The host prepares an equality-prefix table for each selector_bits value and uploads their concatenation.
// eq_offsets[b] is that table's element offset; eq_sizes[b] is 1<<(L-b).

// POD merged-source descriptor matching Rust MergedSourceCuda.
struct MergedSource_
{
    unsigned coeff[5]; // QuinticExt(base field limbs×5)
    unsigned selector_bits;
    unsigned slot;
    unsigned stacked_col;
};

struct FactorGroup_
{
    uint32_t source_offset;
    uint32_t source_count;
    uint32_t selector_bits;
    uint32_t slot;
};

struct FactorSource_
{
    uint32_t coeff[5];
    uint32_t stacked_col;
};

static_assert(sizeof(StackedSource_) == 12 && alignof(StackedSource_) == 4 && offsetof(StackedSource_, stacked_col) == 0 && offsetof(StackedSource_, slot) == 4 && offsetof(StackedSource_, selector_bits) == 8);
static_assert(sizeof(MergedSource_) == 32 && alignof(MergedSource_) == 4 &&
              offsetof(MergedSource_, coeff) == 0 && offsetof(MergedSource_, selector_bits) == 20 &&
              offsetof(MergedSource_, slot) == 24 && offsetof(MergedSource_, stacked_col) == 28);
static_assert(sizeof(FactorGroup_) == 16 && alignof(FactorGroup_) == 4 &&
              offsetof(FactorGroup_, source_offset) == 0 &&
              offsetof(FactorGroup_, source_count) == 4 &&
              offsetof(FactorGroup_, selector_bits) == 8 && offsetof(FactorGroup_, slot) == 12);
static_assert(sizeof(FactorSource_) == 24 && alignof(FactorSource_) == 4 &&
              offsetof(FactorSource_, coeff) == 0 && offsetof(FactorSource_, stacked_col) == 20);

// Factor source contributions by their shared `(selector_bits, slot)`
// polynomial. Both outputs retain the complete multilinear row domain.
__global__ void build_factorized_pair_kernel(const FactorGroup_ *groups, const FactorSource_ *sources,
                                             const Field *base_soa, const QuinticExt *eq_prefix_data,
                                             const unsigned *eq_offsets, const unsigned *eq_sizes,
                                             QuinticExt *f_out, QuinticExt *q_out, unsigned stack_height,
                                             unsigned first_column,
                                             unsigned column_count)
{
    const unsigned group_idx = blockIdx.y;
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const FactorGroup_ group = groups[group_idx];
    if (row >= stack_height)
        return;
    const unsigned b = group.selector_bits;
    const unsigned prefix = row >> b;

    QuinticExt combined(Field::zero());
    for (unsigned i = 0; i < group.source_count; ++i)
    {
        const FactorSource_ source = sources[group.source_offset + i];
        const QuinticExt coeff(source.coeff[0], source.coeff[1], source.coeff[2], source.coeff[3],
                               source.coeff[4]);
        if (source.stacked_col < first_column || source.stacked_col >= first_column + column_count)
            continue;
        const Field value = base_soa[row + size_t(source.stacked_col - first_column) * stack_height];
        combined = combined + coeff * value;
    }
    const size_t out_idx = size_t(group_idx) * stack_height + row;
    f_out[out_idx] = first_column == 0 ? combined : f_out[out_idx] + combined;
    if (first_column != 0)
        return;
    const unsigned suffix_mask = b == 0 ? 0 : ((1u << b) - 1u);
    const bool selector_active = b == 0 || (row & suffix_mask) == group.slot;
    q_out[out_idx] = selector_active && prefix < eq_sizes[b] ? eq_prefix_data[eq_offsets[b] + prefix]
                                                             : QuinticExt(Field::zero());
}

EXTERN cudaError_t build_factorized_pair_cuda(const void *groups, unsigned num_groups, const void *sources,
                                              const void *base_soa, const void *eq_prefix_data,
                                              const void *eq_offsets, const void *eq_sizes, void *f_out,
                                              void *q_out, unsigned stack_height, unsigned first_column,
                                              unsigned column_count, cudaStream_t stream)
{
    const unsigned tpb = 256;
    const unsigned blocks_x = (stack_height + tpb - 1) / tpb;
    const dim3 grid(blocks_x, num_groups, 1);
    build_factorized_pair_kernel<<<grid, tpb, 0, stream>>>(
        (const FactorGroup_ *)groups, (const FactorSource_ *)sources, (const Field *)base_soa,
        (const QuinticExt *)eq_prefix_data, (const unsigned *)eq_offsets, (const unsigned *)eq_sizes,
        (QuinticExt *)f_out, (QuinticExt *)q_out, stack_height, first_column, column_count);
    return cudaGetLastError();
}

// gridDim.y selects a source; x threads cover its 2^(L-selector_bits) prefix values.
// The host wrapper zeroes Q first; the kernel writes contributions without atomic operations.
__global__ void build_q_matrix_kernel(const MergedSource_ *sources, const QuinticExt *eq_prefix_data,
                                      const unsigned *eq_offsets, const unsigned *eq_sizes,
                                      QuinticExt *q_matrix_out, unsigned stack_height)
{
    const unsigned src_idx = blockIdx.y;
    const unsigned prefix = blockIdx.x * blockDim.x + threadIdx.x;
    const MergedSource_ src = sources[src_idx];

    const unsigned b = src.selector_bits;
    const unsigned eq_sz = eq_sizes[b];
    if (eq_sz == 0 || prefix >= eq_sz)
        return;

    const unsigned row = b == 0 ? prefix : ((prefix << b) | src.slot);
    if (row >= stack_height)
        return;

    const unsigned col = src.stacked_col;
    const QuinticExt coeff(src.coeff[0], src.coeff[1], src.coeff[2], src.coeff[3], src.coeff[4]);
    const QuinticExt eq_val = eq_prefix_data[eq_offsets[b] + prefix];
    const QuinticExt prod = coeff * eq_val;

    const size_t at = size_t(col) * stack_height + row;
    q_matrix_out[at] = q_matrix_out[at] + prod;
}

EXTERN cudaError_t
build_q_matrix_cuda(const void *sources, // Device array of MergedSource_.
                    unsigned num_sources,
                    const void *eq_prefix_data, // Device QuinticExt array
                                                // concatenating all prefix tables.
                    const void *eq_offsets, // Device unsigned[stack_log_height+1]
                                            // table of element offsets.
                    const void *eq_sizes,   // Device unsigned[stack_log_height+1]
                                            // table of lengths; zero marks an unused entry.
                    void *q_matrix_out,     // device: QuinticExt[stack_height * width]
                    unsigned stack_height, unsigned width, cudaStream_t stream)
{
    // Zero all Q cells so uncovered destinations remain zero.
    RETURN_IF_CUDA_ERROR(
        cudaMemsetAsync(q_matrix_out, 0, (size_t)stack_height * width * sizeof(QuinticExt), stream));

    const unsigned tpb = 256;
    const unsigned max_prefix = stack_height; // selector_bits==0 requires stack_height prefixes.
    const unsigned blocks_x = (max_prefix + tpb - 1) / tpb;
    dim3 grid(blocks_x, num_sources, 1);
    dim3 block(tpb, 1, 1);
    build_q_matrix_kernel<<<grid, block, 0, stream>>>(
        (const MergedSource_ *)sources, (const QuinticExt *)eq_prefix_data, (const unsigned *)eq_offsets,
        (const unsigned *)eq_sizes, (QuinticExt *)q_matrix_out, stack_height);
    return cudaGetLastError();
}

// Bounded complete physical columns, including other slots and layout padding.
#include "compact.cuh"
__global__ void stacked_original_columns(const OriginalColumn *columns, const StackedSource_ *sources,
                                         unsigned count, unsigned log_height, Field *out)
{
    const unsigned source = blockIdx.y;
    if (source >= count)
        return;
    const auto s = sources[source];
    const unsigned height = 1u << (log_height - s.selector_bits);
    for (unsigned r = blockIdx.x * blockDim.x + threadIdx.x; r < height; r += gridDim.x * blockDim.x)
        out[size_t(s.stacked_col) * (1u << log_height) + (r << s.selector_bits) + s.slot] =
            columns[source].at(r);
}
EXTERN cudaError_t stacked_original_columns_cuda(const void *columns, const void *sources, unsigned count,
                                                 unsigned log_height, unsigned width, void *out,
                                                 cudaStream_t stream)
{
    cudaError_t status = cudaMemsetAsync(out, 0, size_t(width) * (1u << log_height) * sizeof(Field), stream);
    if (status != cudaSuccess || count == 0)
        return status;
    stacked_original_columns<<<dim3(256, count), 256, 0, stream>>>(
        static_cast<const OriginalColumn *>(columns), static_cast<const StackedSource_ *>(sources), count,
        log_height, static_cast<Field *>(out));
    return cudaGetLastError();
}

__global__ void stacked_base_dot_kernel(const Field *column, const QuinticExt *eq, QuinticExt *partials,
                                        unsigned n)
{
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ QuinticExt sums[256];
    sums[threadIdx.x] = row < n ? eq[row].mul_base(column[size_t(blockIdx.y) * n + row]) : QuinticExt::zero();
    __syncthreads();
    for (unsigned d = 128; d; d >>= 1)
    {
        if (threadIdx.x < d)
            sums[threadIdx.x] = sums[threadIdx.x] + sums[threadIdx.x + d];
        __syncthreads();
    }
    if (!threadIdx.x)
        partials[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = sums[0];
}
EXTERN cudaError_t stacked_base_dot_cuda(const void *column, const void *eq, void *partials, unsigned n,
                                         unsigned width, cudaStream_t stream)
{
    stacked_base_dot_kernel<<<dim3((n + 255) / 256, width), 256, 0, stream>>>(
        static_cast<const Field *>(column), static_cast<const QuinticExt *>(eq),
        static_cast<QuinticExt *>(partials), n);
    return cudaGetLastError();
}
