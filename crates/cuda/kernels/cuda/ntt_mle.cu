#include "field.cuh"
#include "memory.cuh"
#include "open/compact.cuh"
#include <type_traits>
#include <utility>

using field::Field;

static constexpr unsigned OMEGA_LOG_ORDER = Field::get_two_adicity();
static constexpr unsigned LOG_WARP = 5;
static constexpr unsigned CPU_FULL_LOG_ROWS = 22;
static constexpr unsigned CPU_FULL_LOG_BLOWUP = 2;
static constexpr unsigned CPU_FULL_ENCODED_LOG_ROWS = CPU_FULL_LOG_ROWS + CPU_FULL_LOG_BLOWUP;
static constexpr unsigned FIRST_10_SHARED_MEM_SIZE = sizeof(Field) * 2 * 32 * 16 * 16;

// Source-specific projection is local; all butterfly arithmetic is shared.
struct MatrixNttRead
{
    const Field *values;
    unsigned active_rows, stride;
    DEVICE_FORCEINLINE Field at(unsigned column, unsigned row) const
    {
        return memory::load_ca(values + size_t(column) * stride + min(row, active_rows));
    }
};
struct CompactNttRead
{
    const CompactColumn *columns;
    DEVICE_FORCEINLINE Field at(unsigned column, unsigned row) const { return columns[column].at(row); }
};

// The 16 suffixes of a full CPU column group read adjacent words from
// the same eight packed planes. Schedule them together for L2 reuse.
struct CpuFullNttRead : CompactNttRead {};
struct SelectedNttRead : CompactNttRead {};

// Prefix arithmetic is unchanged. Only completed output coordinates are packed.
struct NttWrite
{
    Field *values;
    size_t column_stride;
    const unsigned *slots;
    unsigned suffix_bits;
    template <unsigned LOG_VALUES>
    DEVICE_FORCEINLINE void store(unsigned column, unsigned base, unsigned step,
                                  const Field (&vals)[1u << LOG_VALUES]) const
    {
        Field *out = values + size_t(column) * column_stride;
        if (slots)
        {
#pragma unroll
            for (unsigned i = 0; i < (1u << LOG_VALUES); i++)
            {
                const unsigned absolute = base + i * step;
                const unsigned slot = slots[absolute >> suffix_bits];
                if (slot != 0xffffffffu)
                    memory::store_cg(out + (slot << suffix_bits) + (absolute & ((1u << suffix_bits) - 1)),
                                     vals[i]);
            }
        }
        else
        {
#pragma unroll
            for (unsigned i = 0; i < (1u << LOG_VALUES); i++)
                memory::store_cg(out + base + i * step, vals[i]);
        }
    }
};

/// twiddle[i] = omega_{k}^{brv(k-1,i)}, for any k in [1,OMEGA_LOG_ORDER]
static __device__ __constant__ const Field *device_twiddles;
// Local stage s is global stage p+s in branch g. The skipped p stages
// act on identical repeated originals, so no cross-branch exchange is needed.
DEVICE_FORCEINLINE Field get_twiddle(unsigned branch, unsigned stage, unsigned pair)
{
    return memory::load_g(device_twiddles + (branch << (stage - 1)) + pair);
}

template <unsigned LOG_WARP_PER_BLOCK, unsigned LOG_VALS_PER_THREAD, bool CpuFull = false>
__global__ void ntt_opt_final_block_warp(Field *inout, const unsigned log_n, unsigned log_blow_up,
                                         const unsigned *groups, size_t column_stride,
                                         unsigned branch);
template <unsigned LOG_BLOW_UP, class Read>
__global__ void ntt_opt_first_10_block(Read input, NttWrite output, unsigned log_n, unsigned branch);

template <unsigned LOG_WARP_PER_BLOCK, unsigned LOG_VALS_PER_THREAD>
static constexpr unsigned ntt_opt_final_block_warp_smem_bytes()
{
    // Process the widest transpose in two tiles to admit a second CTA.
    constexpr unsigned log_tile_values = (LOG_WARP_PER_BLOCK == 4 && LOG_VALS_PER_THREAD == 5) ? 4 : LOG_VALS_PER_THREAD;
    return sizeof(Field) * (32u << (LOG_WARP_PER_BLOCK + log_tile_values));
}

template <unsigned LOG_WARP_PER_BLOCK, unsigned LOG_VALS_PER_THREAD>
static cudaError_t set_ntt_opt_final_block_warp_smem_attr()
{
    RETURN_IF_CUDA_ERROR(
        cudaFuncSetAttribute(ntt_opt_final_block_warp<LOG_WARP_PER_BLOCK, LOG_VALS_PER_THREAD>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
    RETURN_IF_CUDA_ERROR(
        cudaFuncSetAttribute(ntt_opt_final_block_warp<LOG_WARP_PER_BLOCK, LOG_VALS_PER_THREAD>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             ntt_opt_final_block_warp_smem_bytes<LOG_WARP_PER_BLOCK, LOG_VALS_PER_THREAD>()));
    return cudaSuccess;
}

template <unsigned LOG_BLOW_UP, class Read> static cudaError_t set_ntt_opt_first_10_block_smem_attr()
{
    RETURN_IF_CUDA_ERROR(cudaFuncSetAttribute(ntt_opt_first_10_block<LOG_BLOW_UP, Read>,
                                              cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared));
    RETURN_IF_CUDA_ERROR(cudaFuncSetAttribute(ntt_opt_first_10_block<LOG_BLOW_UP, Read>,
                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              FIRST_10_SHARED_MEM_SIZE));
    return cudaSuccess;
}

template <unsigned... Blowups>
static cudaError_t set_ntt_first_ten_attrs(std::integer_sequence<unsigned, Blowups...>)
{
    cudaError_t status = cudaSuccess;
    auto set = [&](auto blowup)
    {
        constexpr unsigned value = decltype(blowup)::value;
        RETURN_IF_CUDA_ERROR((set_ntt_opt_first_10_block_smem_attr<value, MatrixNttRead>()));
        return set_ntt_opt_first_10_block_smem_attr<value, CompactNttRead>();
    };
    ((status == cudaSuccess ? status = set(std::integral_constant<unsigned, Blowups>{}) : status), ...);
    return status;
}

__global__ void set_up_fine_twiddles(Field *twiddles, unsigned log_coarse, unsigned log_fine)
{
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < 1u << log_fine)
        twiddles[gid] = Field::two_adic_generator().exp_power_of_2(log_coarse)
            .exp_u32(__brev(gid) >> (32 - log_fine));
}

__global__ void expand_twiddles(Field *twiddles, unsigned log_coarse, unsigned log_fine)
{
    const unsigned group = blockIdx.y + 1;
    __shared__ Field step;
    if (threadIdx.x == 0)
        step = Field::two_adic_generator().exp_u32(__brev(group) >> (32 - log_coarse));
    __syncthreads();
    const unsigned local = blockIdx.x * blockDim.x + threadIdx.x;
    if (local < 1u << log_fine)
        twiddles[(group << log_fine) + local] = step * twiddles[local];
}

EXTERN cudaError_t ntt_set_up()
{
    unsigned log_coarse = (OMEGA_LOG_ORDER + 1) / 2;
    unsigned log_fine = OMEGA_LOG_ORDER - log_coarse - 1;
    // Set attributes before allocation. A failed setup owns no device tables.
    RETURN_IF_CUDA_ERROR((set_ntt_opt_final_block_warp_smem_attr<3, 4>()));
    RETURN_IF_CUDA_ERROR((set_ntt_opt_final_block_warp_smem_attr<4, 4>()));
    RETURN_IF_CUDA_ERROR((set_ntt_opt_final_block_warp_smem_attr<4, 5>()));
    RETURN_IF_CUDA_ERROR(cudaFuncSetAttribute(ntt_opt_final_block_warp<4, 5, true>,
                                              cudaFuncAttributePreferredSharedMemoryCarveout,
                                              cudaSharedmemCarveoutMaxShared));
    RETURN_IF_CUDA_ERROR(set_ntt_first_ten_attrs(std::make_integer_sequence<unsigned, 11>{}));
    RETURN_IF_CUDA_ERROR((set_ntt_opt_first_10_block_smem_attr<2, CpuFullNttRead>()));
    RETURN_IF_CUDA_ERROR((set_ntt_opt_first_10_block_smem_attr<2, SelectedNttRead>()));

    Field *twiddles = nullptr;
    RETURN_IF_CUDA_ERROR(cudaMalloc(&twiddles, sizeof(Field) << (OMEGA_LOG_ORDER - 1)));
    const auto status = [&]()
    {
        constexpr unsigned threads = 128;
        const unsigned blocks = ((1u << log_fine) + threads - 1) / threads;
        set_up_fine_twiddles<<<blocks, threads>>>(twiddles, log_coarse, log_fine);
        RETURN_IF_CUDA_ERROR(cudaGetLastError());
        expand_twiddles<<<dim3(blocks, (1u << log_coarse) - 1), threads>>>(twiddles, log_coarse, log_fine);
        RETURN_IF_CUDA_ERROR(cudaGetLastError());
        RETURN_IF_CUDA_ERROR(cudaStreamSynchronize(cudaStreamDefault));
        return cudaMemcpyToSymbol(device_twiddles, &twiddles, sizeof(twiddles));
    }();
    if (status != cudaSuccess)
    {
        cudaFree(twiddles);
    }
    return status;
}

__global__ void ntt_opt_stage(Field *inout, unsigned log_n, unsigned stage, unsigned branch)
{
    const unsigned ntt_index = blockIdx.y;
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = 1 << (log_n - stage);
    const unsigned group_idx = gid & (stride - 1);
    const unsigned pair_idx = gid >> (log_n - stage);

    Field *poly_start = inout + (size_t(ntt_index) << log_n);
    const unsigned left_index = group_idx + pair_idx * 2 * stride;
    const unsigned right_index = left_index + stride;

    Field left = memory::load_cg(poly_start + left_index);
    Field right = memory::load_cg(poly_start + right_index);

    const Field twiddle = get_twiddle(branch, stage, pair_idx) * (right - left);
    const Field sum = left + twiddle;
    const Field diff = left - twiddle;
    left = sum;
    right = diff;

    memory::store_cg(poly_start + left_index, left);
    memory::store_cg(poly_start + right_index, right);
}

EXTERN cudaError_t ntt_opt_native(Field *inout, unsigned log_n, unsigned num_poly, cudaStream_t stream,
                                  unsigned start_stage, unsigned end_stage, unsigned branch)
{
    if (log_n == 0)
        return cudaSuccess;
    dim3 block_dim{};
    block_dim.x = log_n <= 8 ? 1 << (log_n - 1) : 128;
    dim3 grid_dim{};
    grid_dim.y = num_poly;
    grid_dim.x = log_n <= 8 ? 1 : 1 << (log_n - 8);
    if (!(start_stage >= 1))
        return cudaErrorInvalidValue;
    if (!(end_stage <= log_n))
        return cudaErrorInvalidValue;
    for (unsigned stage = start_stage; stage <= end_stage; stage++)
    {
        ntt_opt_stage<<<grid_dim, block_dim, 0, stream>>>(inout, log_n, stage, branch);
        RETURN_IF_CUDA_ERROR(cudaGetLastError());
    }
    return cudaSuccess;
}

template <unsigned LOG_VALS_PER_THREAD, class Read>
__global__ void ntt_opt_first_block(Read input, NttWrite output, unsigned log_blow_up, unsigned log_n,
                                    unsigned branch)
{
    const unsigned log_n_blow_up = log_n + log_blow_up;
    constexpr unsigned min_stage = 1;
    constexpr unsigned middle_stage = min_stage + LOG_VALS_PER_THREAD;
    constexpr unsigned max_stage = middle_stage + LOG_VALS_PER_THREAD - 1;
    const unsigned min_stride = 1 << (log_n_blow_up - max_stage);

    const unsigned ntt_idx = blockIdx.z;
    const unsigned block_index_x = blockIdx.x;
    const unsigned warp_idx_in_block = threadIdx.y;
    const unsigned thread_idx_in_warp = threadIdx.x;

    const unsigned block_start = block_index_x << LOG_WARP;

    __shared__ Field smem[32 << (2 * LOG_VALS_PER_THREAD)];
    Field vals[1 << LOG_VALS_PER_THREAD];
    unsigned offset = warp_idx_in_block * min_stride + thread_idx_in_warp;

    const unsigned num_read =
        LOG_VALS_PER_THREAD >= log_blow_up ? 1 << (LOG_VALS_PER_THREAD - log_blow_up) : 1;
#pragma unroll
    for (unsigned i = 0; i < (1 << LOG_VALS_PER_THREAD); i++)
    {
        if (i < num_read)
        {
            unsigned address = block_start + offset + i * (min_stride << LOG_VALS_PER_THREAD);
            // for log_blow_up > LOG_VALS_PER_THREAD, address may execced n;
            address = address & ((1 << log_n) - 1);
            vals[i] = input.at(ntt_idx, address);
        }
        else
            vals[i] = vals[i & (num_read - 1)];
    }

#pragma unroll
    for (unsigned stage = min_stage; stage < middle_stage; stage++)
    {
        // Repeating the input blow_up times allows the first log_blow_up transform stages to be skipped.
        if (stage <= log_blow_up)
            continue;
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - min_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            const Field twiddle =
                get_twiddle(branch, stage, inner_pair_idx) * (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }

#pragma unroll
    for (unsigned i = 0; i < 1 << LOG_VALS_PER_THREAD; i++)
        smem[thread_idx_in_warp + (i << (LOG_WARP + LOG_VALS_PER_THREAD)) + (warp_idx_in_block << LOG_WARP)] =
            vals[i];
    __syncthreads();
#pragma unroll
    for (unsigned i = 0; i < 1 << LOG_VALS_PER_THREAD; i++)
        vals[i] = smem[thread_idx_in_warp + (i << LOG_WARP) +
                       (warp_idx_in_block << (LOG_WARP + LOG_VALS_PER_THREAD))];

    offset = warp_idx_in_block * (min_stride << LOG_VALS_PER_THREAD) + thread_idx_in_warp;
#pragma unroll
    for (unsigned stage = middle_stage; stage <= max_stage; stage++)
    {
        if (stage <= log_blow_up)
            continue;
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - middle_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            const unsigned outer_pair_idx = (block_start + offset) >> (1 + log_n_blow_up - stage);
            const Field twiddle = get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) *
                                  (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }
    output.store<LOG_VALS_PER_THREAD>(ntt_idx, block_start + offset, min_stride, vals);
}

template <unsigned LOG_VALUES, class Read>
static cudaError_t ntt_first_small(Read input, NttWrite output, unsigned log_blow_up, unsigned log_n,
                                   unsigned num_poly, unsigned branch, cudaStream_t stream)
{
    const unsigned total_log = log_n + log_blow_up;
    if (!(total_log >= 2 * LOG_VALUES + 5))
        return cudaErrorInvalidValue;
    const dim3 block{32, 1u << LOG_VALUES, 1};
    const dim3 grid{(1u << (total_log - 2 * LOG_VALUES)) / 32, 1, num_poly};
    ntt_opt_first_block<LOG_VALUES><<<grid, block, 0, stream>>>(input, output, log_blow_up, log_n, branch);
    return cudaGetLastError();
}

EXTERN cudaError_t ntt_opt_first_6_stage(const Field *input, unsigned truly_height, unsigned gpu_mem_height,
                                         Field *output, unsigned log_blow_up, unsigned log_n,
                                         unsigned num_poly, const unsigned *slots, unsigned suffix_bits,
                                         size_t column_stride, unsigned branch, cudaStream_t stream)
{
    return ntt_first_small<3>(MatrixNttRead{input, truly_height, gpu_mem_height},
                              NttWrite{output, column_stride, slots, suffix_bits}, log_blow_up, log_n,
                              num_poly, branch, stream);
}
EXTERN cudaError_t ntt_opt_first_8_stage(const Field *input, unsigned truly_height, unsigned gpu_mem_height,
                                         Field *output, unsigned log_blow_up, unsigned log_n,
                                         unsigned num_poly, const unsigned *slots, unsigned suffix_bits,
                                         size_t column_stride, unsigned branch, cudaStream_t stream)
{
    return ntt_first_small<4>(MatrixNttRead{input, truly_height, gpu_mem_height},
                              NttWrite{output, column_stride, slots, suffix_bits}, log_blow_up, log_n,
                              num_poly, branch, stream);
}
template <unsigned LOG_BLOW_UP, class Read>
__global__ __launch_bounds__(1024, 1) void ntt_opt_first_10_block(Read input, NttWrite output, unsigned log_n,
                                                                  unsigned branch)
{
    constexpr unsigned LOG_VALS_PER_THREAD = 5;
    constexpr unsigned min_stage = 1;
    constexpr unsigned middle_stage = min_stage + LOG_VALS_PER_THREAD;
    constexpr unsigned max_stage = middle_stage + LOG_VALS_PER_THREAD - 1;
    constexpr bool selected = std::is_same_v<Read, SelectedNttRead>;
    constexpr bool column_in_x = selected || std::is_same_v<Read, CpuFullNttRead>;

    const unsigned log_n_blow_up = log_n + LOG_BLOW_UP;
    const unsigned min_stride = 1 << (log_n_blow_up - max_stage);
    const unsigned ntt_idx = column_in_x ? blockIdx.x : blockIdx.z;
    const unsigned block_index_x = column_in_x ? blockIdx.z : blockIdx.x;
    const unsigned warp_idx_in_block = threadIdx.y;
    const unsigned thread_idx_in_warp = threadIdx.x;

    const unsigned block_start = block_index_x << LOG_WARP;

    extern __shared__ Field smem[];
    Field vals[1 << LOG_VALS_PER_THREAD];
    unsigned offset = warp_idx_in_block * min_stride + thread_idx_in_warp;

    constexpr unsigned num_read =
        1u << (LOG_BLOW_UP < LOG_VALS_PER_THREAD ? LOG_VALS_PER_THREAD - LOG_BLOW_UP : 0);
    const unsigned input_mask = (1u << log_n) - 1;
#pragma unroll
    for (unsigned i = 0; i < (1 << LOG_VALS_PER_THREAD); i++)
    {
        if (i < num_read)
        {
            const unsigned address = block_start + offset + i * (min_stride << LOG_VALS_PER_THREAD);
            vals[i] = input.at(ntt_idx, address & input_mask);
        }
        else
            vals[i] = vals[i & (num_read - 1)];
    }

#pragma unroll
    for (unsigned stage = min_stage; stage < middle_stage; stage++)
    {
        // Repeating the input blow_up times allows the first LOG_BLOW_UP transform stages to be skipped.
        if (stage <= LOG_BLOW_UP)
            continue;
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - min_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            const Field twiddle =
                get_twiddle(branch, stage, inner_pair_idx) * (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }

    // Transpose a 32-by-32 tile using four 16-by-16 transposes, two in each round.
    if (warp_idx_in_block < 16)
#pragma unroll
        for (unsigned var_index = 0; var_index < 16; var_index++)
            smem[thread_idx_in_warp + warp_idx_in_block * 32 + var_index * 32 * 16] = vals[var_index];
    else
#pragma unroll
        for (unsigned var_index = 16; var_index < 32; var_index++)
            smem[thread_idx_in_warp + (warp_idx_in_block - 16) * 32 + (var_index - 16) * 32 * 16 +
                 32 * 16 * 16] = vals[var_index];
    __syncthreads();

    if (warp_idx_in_block < 16)
#pragma unroll
        for (unsigned var_index = 0; var_index < 16; var_index++)
            vals[var_index] = smem[thread_idx_in_warp + var_index * 32 + warp_idx_in_block * 32 * 16];
    else
#pragma unroll
        for (unsigned var_index = 16; var_index < 32; var_index++)
            vals[var_index] = smem[thread_idx_in_warp + (var_index - 16) * 32 +
                                   (warp_idx_in_block - 16) * 32 * 16 + 32 * 16 * 16];
    __syncthreads();

    if (warp_idx_in_block < 16)
#pragma unroll
        for (unsigned var_index = 16; var_index < 32; var_index++)
            smem[thread_idx_in_warp + warp_idx_in_block * 32 + (var_index - 16) * 32 * 16 + 32 * 16 * 16] =
                vals[var_index];
    else
#pragma unroll
        for (unsigned var_index = 0; var_index < 16; var_index++)
            smem[thread_idx_in_warp + (warp_idx_in_block - 16) * 32 + var_index * 32 * 16] = vals[var_index];
    __syncthreads();

    if (warp_idx_in_block < 16)
#pragma unroll
        for (unsigned var_index = 16; var_index < 32; var_index++)
            vals[var_index] = smem[thread_idx_in_warp + (var_index - 16) * 32 + warp_idx_in_block * 32 * 16];
    else
#pragma unroll
        for (unsigned var_index = 0; var_index < 16; var_index++)
            vals[var_index] =
                smem[thread_idx_in_warp + var_index * 32 + (warp_idx_in_block - 16) * 32 * 16 + 32 * 16 * 16];

    // After the last block barrier each warp owns 32 consecutive groups.
    // All lanes use the same group map, with distinct low suffix bits.
    unsigned lane_slot = 0, selected_mask = 0;
    if constexpr (selected)
    {
        lane_slot = output.slots[warp_idx_in_block * 32 + thread_idx_in_warp];
        selected_mask = __ballot_sync(0xffffffffu, lane_slot != 0xffffffffu);
        if (!selected_mask)
            return;
    }
    offset = warp_idx_in_block * (min_stride << LOG_VALS_PER_THREAD) + thread_idx_in_warp;
#pragma unroll
    for (unsigned stage = middle_stage; stage <= max_stage; stage++)
    {
        if (stage <= LOG_BLOW_UP)
            continue;
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - middle_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            if constexpr (selected)
            {
                // The final two stages are independent within groups of
                // four and two outputs respectively. Skip only dead subtrees.
                if (stage == max_stage - 1 && !(selected_mask & (15u << (4 * inner_pair_idx))))
                    continue;
                if (stage == max_stage && !(selected_mask & (3u << (2 * inner_pair_idx))))
                    continue;
            }
            const unsigned outer_pair_idx = (block_start + offset) >> (1 + log_n_blow_up - stage);
            const Field twiddle = get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) *
                                  (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }
    if constexpr (selected)
    {
        Field *out = output.values + size_t(ntt_idx) * output.column_stride;
#pragma unroll
        for (unsigned i = 0; i < 32; ++i)
        {
            if (!(selected_mask & (1u << i)))
                continue;
            const unsigned slot = __shfl_sync(0xffffffffu, lane_slot, i);
            memory::store_cg(out + slot * min_stride + block_start + thread_idx_in_warp, vals[i]);
        }
    }
    else
    {
        output.store<LOG_VALS_PER_THREAD>(ntt_idx, block_start + offset, min_stride, vals);
    }
}

EXTERN cudaError_t ntt_cpu_full_group(const CompactColumn *columns, Field *output, cudaStream_t stream)
{
    constexpr size_t column_stride = size_t(1) << CPU_FULL_ENCODED_LOG_ROWS;
    constexpr unsigned bytes = ntt_opt_final_block_warp_smem_bytes<4, 5>();
    const CpuFullNttRead input{{columns}};
    const NttWrite writer{output, column_stride, nullptr, CPU_FULL_ENCODED_LOG_ROWS - 10};
    ntt_opt_first_10_block<CPU_FULL_LOG_BLOWUP>
        <<<dim3(16, 1, 512), dim3(32, 32), FIRST_10_SHARED_MEM_SIZE, stream>>>(input, writer, CPU_FULL_LOG_ROWS, 0);
    RETURN_IF_CUDA_ERROR(cudaGetLastError());

    ntt_opt_final_block_warp<4, 5, true><<<dim3(1024, 1, 16), dim3(32, 16), bytes, stream>>>(
        output, CPU_FULL_LOG_ROWS, CPU_FULL_LOG_BLOWUP, nullptr, column_stride, 0);
    return cudaGetLastError();
}

template <class Read>
static cudaError_t ntt_first_ten(Read input, NttWrite output, unsigned log_blow_up, unsigned log_n,
                                 unsigned num_poly, unsigned branch, cudaStream_t stream)
{
    constexpr unsigned log_val_per_thread = 5;
    const unsigned log_n_blowup = log_n + log_blow_up;
    if (!(log_n_blowup >= 2 * log_val_per_thread + 5))
        return cudaErrorInvalidValue;
    dim3 block_dim{32, 1 << log_val_per_thread, 1};
    dim3 grid_dim{};
    constexpr unsigned num_stage = 2 * log_val_per_thread;
    constexpr unsigned end_stage = num_stage;
    const unsigned min_stride = 1 << (log_n_blowup - end_stage);
    grid_dim.z = num_poly;
    grid_dim.x = min_stride / 32;
    grid_dim.y = 1;
    switch (log_blow_up)
    {
    case 0:
        ntt_opt_first_10_block<0>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 1:
        ntt_opt_first_10_block<1>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 2:
        ntt_opt_first_10_block<2>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 3:
        ntt_opt_first_10_block<3>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 4:
        ntt_opt_first_10_block<4>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 5:
        ntt_opt_first_10_block<5>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 6:
        ntt_opt_first_10_block<6>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 7:
        ntt_opt_first_10_block<7>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 8:
        ntt_opt_first_10_block<8>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 9:
        ntt_opt_first_10_block<9>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    case 10:
        ntt_opt_first_10_block<10>
            <<<grid_dim, block_dim, FIRST_10_SHARED_MEM_SIZE, stream>>>(input, output, log_n, branch);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

EXTERN cudaError_t ntt_opt_first_10_stage(const Field *input, unsigned truly_height, unsigned gpu_mem_height,
                                          Field *output, unsigned log_blow_up, unsigned log_n,
                                          unsigned num_poly, const unsigned *slots, unsigned suffix_bits,
                                          size_t column_stride, unsigned branch, cudaStream_t stream)
{
    return ntt_first_ten(MatrixNttRead{input, truly_height, gpu_mem_height},
                         NttWrite{output, column_stride, slots, suffix_bits}, log_blow_up, log_n, num_poly,
                         branch, stream);
}

__global__ void compact_ntt_repeat(CompactNttRead input, Field *output, unsigned log_n, unsigned log_blow_up,
                                   unsigned count)
{
    const size_t gid = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = size_t(1) << log_n;
    if (gid >= n * count)
        return;
    const unsigned column = gid >> log_n;
    const unsigned row = gid & (n - 1);
    const Field value = input.at(column, row);
    for (unsigned i = 0; i < (1u << log_blow_up); ++i)
        output[(size_t(column) << (log_n + log_blow_up)) + (size_t(i) << log_n) + row] = value;
}

EXTERN cudaError_t ntt_compact_first_stage(const CompactColumn *columns, Field *output, unsigned log_n,
                                           unsigned log_blow_up, unsigned num_poly, unsigned stages,
                                           const unsigned *slots, unsigned suffix_bits, size_t column_stride,
                                           unsigned branch, cudaStream_t stream)
{
    const CompactNttRead input{columns};
    switch (stages)
    {
    case 0:
    {
        const size_t len = (size_t(1) << log_n) * num_poly;
        compact_ntt_repeat<<<(len + 255) / 256, 256, 0, stream>>>(input, output, log_n, log_blow_up,
                                                                  num_poly);
        return cudaGetLastError();
    }
    case 6:
        return ntt_first_small<3>(input, NttWrite{output, column_stride, slots, suffix_bits}, log_blow_up,
                                  log_n, num_poly, branch, stream);
    case 8:
        return ntt_first_small<4>(input, NttWrite{output, column_stride, slots, suffix_bits}, log_blow_up,
                                  log_n, num_poly, branch, stream);
    case 10:
        // Packed groups only. The low suffix is exactly the final-stage stride.
        if (slots && log_blow_up == 2 && log_n >= 20 && log_n <= 22 && num_poly >= 8 &&
            suffix_bits == log_n + log_blow_up - 10)
        {
            const dim3 grid{num_poly, 1, 1u << (log_n - 13)};
            const SelectedNttRead input{{columns}};
            const NttWrite writer{output, column_stride, slots, suffix_bits};
            ntt_opt_first_10_block<2><<<grid, dim3(32, 32), FIRST_10_SHARED_MEM_SIZE, stream>>>(
                input, writer, log_n, branch);
            return cudaGetLastError();
        }
        return ntt_first_ten(input, NttWrite{output, column_stride, slots, suffix_bits}, log_blow_up, log_n,
                             num_poly, branch, stream);
    default:
        return cudaErrorInvalidValue;
    }
}

// log_stride = 4,3,2,1,0
template <unsigned LOG_VALS_PER_THREAD>
DEVICE_FORCEINLINE void shfl_xor_bf(Field *vals, const unsigned log_stride, const unsigned lane_id)
{
    const unsigned mask = 1 << log_stride;
    const unsigned num_pair_per_thread = 1 << (LOG_VALS_PER_THREAD - 1);
    __syncwarp();
#pragma unroll
    for (unsigned i = 0; i < num_pair_per_thread; i++)
    {
        Field *ptr = lane_id & mask ? vals + 2 * i : vals + 2 * i + 1;
        *ptr = __shfl_xor_sync(0xffffffff, ptr->val, mask);
    }
}

template <unsigned LOG_VALS_PER_THREAD>
__global__ void ntt_opt_final_warp(Field *inout, const unsigned log_n, unsigned log_blow_up,
                                   const unsigned *groups, unsigned group_count, size_t column_stride,
                                   unsigned branch)
{
    const unsigned log_n_blowup = log_n + log_blow_up;
    constexpr unsigned num_stage = LOG_WARP + LOG_VALS_PER_THREAD;
    const unsigned min_stage = log_n_blowup - num_stage + 1;
    const unsigned ntt_idx = blockIdx.y;
    const unsigned thread_idx_in_warp = threadIdx.x;
    const unsigned group_slot = blockDim.y * blockIdx.x + threadIdx.y;
    // A whole unused warp leaves before reads; selected warps retain all 32 lanes.
    if (group_slot >= group_count)
        return;
    const unsigned warps_idx_in_ntt = groups ? groups[group_slot] : group_slot;
    const unsigned log_vals_per_warp = LOG_VALS_PER_THREAD + LOG_WARP;
    const Field *input_ntt_start = inout + size_t(ntt_idx) * column_stride;
    unsigned warp_start = (warps_idx_in_ntt << log_vals_per_warp) + thread_idx_in_warp;

    Field vals[1 << LOG_VALS_PER_THREAD];
#pragma unroll
    for (unsigned i = 0; i < (1 << LOG_VALS_PER_THREAD); i++)
    {
        vals[i] = memory::load_cg(input_ntt_start + (group_slot << log_vals_per_warp) + thread_idx_in_warp +
                                  (i << LOG_WARP));
    }

    unsigned stage = min_stage;
#pragma unroll
    for (; stage < min_stage + LOG_VALS_PER_THREAD; stage++)
    {
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - min_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            const unsigned outer_pair_idx = warp_start >> (1 + log_n_blowup - stage);
            const Field twiddle = get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) *
                                  (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }

#pragma unroll
    for (; stage <= log_n_blowup; stage++)
    {
        const unsigned log_stride = log_n_blowup - stage;
        shfl_xor_bf<LOG_VALS_PER_THREAD>(vals, log_stride, thread_idx_in_warp);
#pragma unroll
        for (unsigned i = 0; i < 1 << (LOG_VALS_PER_THREAD - 1); i++)
        {
            const unsigned inner_pair_idx =
                (thread_idx_in_warp >> log_stride) + (i << (LOG_WARP - log_stride));
            const unsigned outer_pair_idx = warps_idx_in_ntt << (log_vals_per_warp - 1 - log_stride);
            // (warps_idx_in_ntt << log_vals_per_warp) / (2 << (log_n_blowup - stage));
            const Field twiddle =
                get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) * (vals[2 * i + 1] - vals[2 * i]);
            const Field sum = vals[2 * i] + twiddle;
            const Field diff = vals[2 * i] - twiddle;
            vals[2 * i] = sum;
            vals[2 * i + 1] = diff;
        }
    }

    Field *output_ntt_start = inout + size_t(ntt_idx) * column_stride;
    warp_start = (group_slot << log_vals_per_warp) + thread_idx_in_warp * 2;
    uint64_t *src = reinterpret_cast<uint64_t *>(vals);
    uint64_t *dst = reinterpret_cast<uint64_t *>(output_ntt_start + warp_start);

#pragma unroll
    for (unsigned i = 0; i < 1 << (LOG_VALS_PER_THREAD - 1); i++)
    {
        memory::store_cg(dst + (i << LOG_WARP), src[i]);
    }
}

template <unsigned LOG_VALUES>
static cudaError_t launch_final_warp(Field *inout, unsigned log_n, unsigned log_blow_up, unsigned num_poly,
                                     const unsigned *groups, unsigned count, size_t column_stride,
                                     unsigned branch, cudaStream_t stream)
{
    const unsigned total_log = log_n + log_blow_up;
    if (!(total_log >= LOG_VALUES + LOG_WARP))
        return cudaErrorInvalidValue;
    const unsigned n = groups ? count : 1u << (total_log - LOG_WARP - LOG_VALUES);
    const dim3 block{32, min(n, 4u), 1};
    const dim3 grid{(n + block.y - 1) / block.y, num_poly, 1};
    ntt_opt_final_warp<LOG_VALUES>
        <<<grid, block, 0, stream>>>(inout, log_n, log_blow_up, groups, n, column_stride, branch);
    return cudaGetLastError();
}

template <unsigned LOG_WARP_PER_BLOCK, unsigned LOG_VALS_PER_THREAD, bool CpuFull>
__global__ void ntt_opt_final_block_warp(Field *inout, const unsigned log_n, unsigned log_blow_up,
                                         const unsigned *groups, size_t column_stride,
                                         unsigned branch)
{
    // A band of 64 adjacent blocks shares its twiddles across all 16
    // columns. The permutation covers each (column, block) exactly once.
    static_assert(!CpuFull || (LOG_WARP_PER_BLOCK == 4 && LOG_VALS_PER_THREAD == 5));
    constexpr unsigned band_bits = 6;
    constexpr unsigned band_mask = (1u << band_bits) - 1;
    constexpr unsigned num_stage = LOG_VALS_PER_THREAD + LOG_WARP + LOG_WARP_PER_BLOCK;

    unsigned column, slot;
    if constexpr (CpuFull)
    {
        column = blockIdx.x >> band_bits;
        slot = (blockIdx.z << band_bits) | (blockIdx.x & band_mask);
        column_stride = size_t(1) << CPU_FULL_ENCODED_LOG_ROWS;
        branch = 0;
    }
    else
    {
        const bool column_in_x = groups && gridDim.y > 1;
        column = column_in_x ? blockIdx.x : blockIdx.z;
        slot = column_in_x ? blockIdx.y : blockIdx.x;
    }
    const unsigned log_n_blowup = CpuFull ? CPU_FULL_ENCODED_LOG_ROWS : log_n + log_blow_up;
    const unsigned min_stage = log_n_blowup - num_stage + 1;
    const unsigned warp_idx_in_block = threadIdx.y;
    const unsigned thread_idx_in_warp = threadIdx.x;

    const Field *input_ntt_start = inout + size_t(column) * column_stride;
    const unsigned block_index_y = !CpuFull && groups ? groups[slot] : slot;
    const unsigned block_start = (block_index_y << (LOG_WARP + LOG_VALS_PER_THREAD + LOG_WARP_PER_BLOCK));
    const unsigned storage_block_start = slot << num_stage;

    extern __shared__ Field smem[];
    Field vals[1 << LOG_VALS_PER_THREAD];

    unsigned offset = (warp_idx_in_block << LOG_WARP) + thread_idx_in_warp;
#pragma unroll
    for (unsigned i = 0; i < (1 << LOG_VALS_PER_THREAD); i++)
    {
        const unsigned address = storage_block_start + (i << (LOG_WARP + LOG_WARP_PER_BLOCK)) + offset;
        vals[i] = memory::load_cg(input_ntt_start + address);
    }
    unsigned stage = min_stage;
#pragma unroll
    for (; stage < min_stage + LOG_WARP_PER_BLOCK; stage++)
    {
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - min_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            const unsigned outer_pair_idx = (block_start + offset) >> (1 + log_n_blowup - stage);
            const Field twiddle = get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) *
                                  (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }

    if constexpr (LOG_WARP_PER_BLOCK == 4 && LOG_VALS_PER_THREAD == 5)
    {
        constexpr unsigned log_tile_values = LOG_VALS_PER_THREAD - 1;
        constexpr unsigned tile_values = 1u << log_tile_values;
        const unsigned write_base = (warp_idx_in_block << LOG_WARP) + thread_idx_in_warp;
        const unsigned read_base = (warp_idx_in_block << (LOG_WARP + log_tile_values))
                                   + thread_idx_in_warp;
        Field first[tile_values];
#pragma unroll
        for (unsigned i = 0; i < tile_values; ++i)
            smem[write_base + (i << (LOG_WARP + LOG_WARP_PER_BLOCK))] = vals[2 * i];
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < tile_values; ++i)
            first[i] = smem[read_base + (i << LOG_WARP)];
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < tile_values; ++i)
            smem[write_base + (i << (LOG_WARP + LOG_WARP_PER_BLOCK))] = vals[2 * i + 1];
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < tile_values; ++i)
        {
            vals[i] = first[i];
            vals[tile_values + i] = smem[read_base + (i << LOG_WARP)];
        }
    }
    else
    {
#pragma unroll
        for (unsigned i = 0; i < 1 << LOG_VALS_PER_THREAD; ++i)
            smem[thread_idx_in_warp + (i << (LOG_WARP + LOG_WARP_PER_BLOCK)) + (warp_idx_in_block << LOG_WARP)] =
                vals[i];
        __syncthreads();
#pragma unroll
        for (unsigned i = 0; i < 1 << LOG_VALS_PER_THREAD; ++i)
            vals[i] = smem[thread_idx_in_warp + (i << LOG_WARP) +
                           (warp_idx_in_block << (LOG_WARP + LOG_VALS_PER_THREAD))];
    }
    offset = (warp_idx_in_block << (LOG_WARP + LOG_VALS_PER_THREAD)) + thread_idx_in_warp;

    const unsigned warps_idx_in_ntt = blockDim.y * block_index_y + threadIdx.y;
    const unsigned log_vals_per_warp = LOG_VALS_PER_THREAD + LOG_WARP;
    unsigned warp_start = (warps_idx_in_ntt << log_vals_per_warp) + thread_idx_in_warp;
    const unsigned new_min_stage = min_stage + LOG_WARP_PER_BLOCK;
    stage = new_min_stage;
#pragma unroll
    for (; stage < new_min_stage + LOG_VALS_PER_THREAD; stage++)
    {
        const unsigned log_inner_stride_size = LOG_VALS_PER_THREAD - 1 - (stage - new_min_stage);
#pragma unroll
        for (unsigned gid = 0; gid < 1 << (LOG_VALS_PER_THREAD - 1); gid++)
        {
            const unsigned inner_group_idx = gid & ((1 << log_inner_stride_size) - 1);
            const unsigned inner_pair_idx = gid >> log_inner_stride_size;
            const unsigned inner_left_idx = inner_group_idx + (inner_pair_idx << (log_inner_stride_size + 1));
            const unsigned inner_right_idx = inner_left_idx + (1 << log_inner_stride_size);
            const unsigned outer_pair_idx = warp_start >> (1 + log_n_blowup - stage);
            const Field twiddle = get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) *
                                  (vals[inner_right_idx] - vals[inner_left_idx]);
            const Field sum = vals[inner_left_idx] + twiddle;
            const Field diff = vals[inner_left_idx] - twiddle;
            vals[inner_left_idx] = sum;
            vals[inner_right_idx] = diff;
        }
    }
#pragma unroll
    for (; stage <= log_n_blowup; stage++)
    {
        const unsigned log_stride = log_n_blowup - stage;
        shfl_xor_bf<LOG_VALS_PER_THREAD>(vals, log_stride, thread_idx_in_warp);
#pragma unroll
        for (unsigned i = 0; i < 1 << (LOG_VALS_PER_THREAD - 1); i++)
        {
            const unsigned inner_pair_idx =
                (thread_idx_in_warp >> log_stride) + (i << (LOG_WARP - log_stride));
            const unsigned outer_pair_idx = warps_idx_in_ntt << (log_vals_per_warp - 1 - log_stride);
            const Field twiddle =
                get_twiddle(branch, stage, outer_pair_idx + inner_pair_idx) * (vals[2 * i + 1] - vals[2 * i]);
            const Field sum = vals[2 * i] + twiddle;
            const Field diff = vals[2 * i] - twiddle;
            vals[2 * i] = sum;
            vals[2 * i + 1] = diff;
        }
    }

    Field *output_ntt_start = inout + size_t(column) * column_stride;
    warp_start = ((blockDim.y * slot + threadIdx.y) << log_vals_per_warp) + thread_idx_in_warp * 2;
    uint64_t *src = reinterpret_cast<uint64_t *>(vals);
    uint64_t *dst = reinterpret_cast<uint64_t *>(output_ntt_start + warp_start);

#pragma unroll
    for (unsigned i = 0; i < 1 << (LOG_VALS_PER_THREAD - 1); i++)
        memory::store_cg(dst + (i << LOG_WARP), src[i]);
}

template <unsigned LOG_WARPS, unsigned LOG_VALUES>
static cudaError_t launch_final_block(Field *inout, unsigned log_n, unsigned log_blow_up, unsigned num_poly,
                                      const unsigned *groups, unsigned count, size_t column_stride,
                                      unsigned branch, cudaStream_t stream)
{
    const unsigned total_log = log_n + log_blow_up;
    if (!(total_log >= LOG_VALUES + LOG_WARPS + LOG_WARP))
        return cudaErrorInvalidValue;
    const dim3 block{32, 1u << LOG_WARPS, 1};
    const unsigned n = groups ? count : 1u << (total_log - LOG_WARP - LOG_VALUES - LOG_WARPS);
    const dim3 grid = groups && num_poly >= 8 && n > 1 && n <= 256
        ? dim3(num_poly, n, 1) : dim3(n, 1, num_poly);
    constexpr unsigned bytes = ntt_opt_final_block_warp_smem_bytes<LOG_WARPS, LOG_VALUES>();
    ntt_opt_final_block_warp<LOG_WARPS, LOG_VALUES>
        <<<grid, block, bytes, stream>>>(inout, log_n, log_blow_up, groups, column_stride, branch);
    return cudaGetLastError();
}
EXTERN cudaError_t ntt_opt_final_selected(Field *inout, unsigned log_n, unsigned log_blow_up,
                                          unsigned num_poly, unsigned stages, const unsigned *groups,
                                          unsigned count, size_t column_stride, unsigned branch,
                                          cudaStream_t stream)
{
    switch (stages)
    {
    case 7:
        return launch_final_warp<2>(inout, log_n, log_blow_up, num_poly, groups, count, column_stride, branch,
                                    stream);
    case 8:
        return launch_final_warp<3>(inout, log_n, log_blow_up, num_poly, groups, count, column_stride, branch,
                                    stream);
    case 12:
        return launch_final_block<3, 4>(inout, log_n, log_blow_up, num_poly, groups, count, column_stride,
                                        branch, stream);
    case 13:
        return launch_final_block<4, 4>(inout, log_n, log_blow_up, num_poly, groups, count, column_stride,
                                        branch, stream);
    case 14:
        return launch_final_block<4, 5>(inout, log_n, log_blow_up, num_poly, groups, count, column_stride,
                                        branch, stream);
    default:
        return cudaErrorInvalidValue;
    }
}
