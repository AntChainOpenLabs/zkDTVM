#include "field.cuh"
#include <cub/cub.cuh>
using field::QuinticExt;

// Sum the point-2 and point-3 evaluations separately.
class PairQuinticExt
{
  public:
    QuinticExt data[2];
    PairQuinticExt() = default;
    PairQuinticExt(const PairQuinticExt &other) = default;
    ~PairQuinticExt() = default;
    DEVICE_FORCEINLINE PairQuinticExt operator+(const PairQuinticExt &other) const
    {
        return PairQuinticExt{.data = {this->data[0] + other.data[0], this->data[1] + other.data[1]}};
    }
};

EXTERN cudaError_t get_pair_sum_temp_storage_bytes(size_t len, size_t *bytes)
{
    *bytes = 0;
    return cub::DeviceReduce::Sum(nullptr, *bytes, (PairQuinticExt *)nullptr, (PairQuinticExt *)nullptr,
                                  len / 2, cudaStreamDefault);
}

EXTERN cudaError_t cuda_pair_sum_ext(const QuinticExt *input, unsigned len, QuinticExt *output, void *scratch,
                                     size_t scratch_bytes, cudaStream_t stream)
{
    if (len % 2)
        return cudaErrorInvalidValue;
    size_t need = 0;
    const auto *pairs = reinterpret_cast<const PairQuinticExt *>(input);
    auto *result = reinterpret_cast<PairQuinticExt *>(output);
    const auto status = cub::DeviceReduce::Sum(nullptr, need, pairs, result, len / 2, stream);
    if (status != cudaSuccess)
        return status;
    if (need > scratch_bytes)
        return cudaErrorInvalidValue;
    return cub::DeviceReduce::Sum(scratch, scratch_bytes, pairs, result, len / 2, stream);
}

struct RoundSegment
{
    const QuinticExt *input;
    unsigned length;
    unsigned output, block_end;
};
template <typename Job> DEVICE_FORCEINLINE unsigned round_job(const Job *jobs, unsigned count)
{
    unsigned lo = 0, hi = count;
    while (lo < hi)
    {
        const unsigned mid = (lo + hi) / 2;
        if (blockIdx.x >= jobs[mid].block_end)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}
DEVICE_FORCEINLINE QuinticExt block_sum(QuinticExt sum)
{
    __shared__ QuinticExt values[256];
    values[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned step = 128; step; step >>= 1)
    {
        if (threadIdx.x < step)
            values[threadIdx.x] = values[threadIdx.x] + values[threadIdx.x + step];
        __syncthreads();
    }
    return values[0];
}
__global__ void round_segment_partials(const RoundSegment *segments, unsigned count, QuinticExt *partial)
{
    const unsigned index = round_job(segments, count);
    const auto s = segments[index];
    const unsigned begin = index ? segments[index - 1].block_end : 0, blocks = s.block_end - begin;
    const unsigned local = blockIdx.x - begin;
    QuinticExt sum{};
    for (unsigned i = local * 256 + threadIdx.x; i < s.length; i += blocks * 256)
        sum = sum + s.input[i];
    const auto reduced = block_sum(sum);
    if (threadIdx.x == 0)
        partial[blockIdx.x] = reduced;
}
__global__ void round_segment_finalize(const RoundSegment *segments, const QuinticExt *partial,
                                       QuinticExt *out)
{
    const unsigned index = blockIdx.x;
    const auto s = segments[index];
    const unsigned begin = index ? segments[index - 1].block_end : 0;
    QuinticExt sum{};
    for (unsigned i = begin + threadIdx.x; i < s.block_end; i += 256)
        sum = sum + partial[i];
    const auto reduced = block_sum(sum);
    if (threadIdx.x == 0)
        out[s.output] = reduced;
}
EXTERN cudaError_t reduce_round_segments(const RoundSegment *segments, unsigned count, unsigned blocks,
                                         QuinticExt *partial, QuinticExt *out, cudaStream_t stream)
{
    if (!count)
        return cudaSuccess;
    round_segment_partials<<<blocks, 256, 0, stream>>>(segments, count, partial);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    round_segment_finalize<<<count, 256, 0, stream>>>(segments, partial, out);
    return cudaGetLastError();
}
__global__ void small_round_segments(const RoundSegment *jobs, QuinticExt *out)
{
    const auto s = jobs[blockIdx.x];
    if (s.length == 1)
    {
        if (threadIdx.x == 0)
            out[s.output] = s.input[0];
        return;
    }
    QuinticExt sum{};
    for (unsigned i = threadIdx.x; i < s.length; i += 256u)
        sum = sum + s.input[i];
    const auto reduced = block_sum(sum);
    if (threadIdx.x == 0)
        out[s.output] = reduced;
}
EXTERN cudaError_t reduce_small_round_segments(const RoundSegment *jobs, unsigned count, QuinticExt *out,
                                               cudaStream_t stream)
{
    small_round_segments<<<count, 256, 0, stream>>>(jobs, out);
    return cudaGetLastError();
}
__global__ void uniform_sum(const QuinticExt *input, unsigned length, unsigned blocks, QuinticExt *out)
{
    const unsigned lane = blockIdx.x / blocks, local = blockIdx.x % blocks;
    QuinticExt sum{};
    for (size_t i = size_t(local) * 256 + threadIdx.x; i < length; i += size_t(blocks) * 256)
        sum = sum + input[size_t(lane) * length + i];
    const auto reduced = block_sum(sum);
    if (threadIdx.x == 0)
        out[blockIdx.x] = reduced;
}
EXTERN cudaError_t reduce_uniform_lanes(const QuinticExt *input, unsigned length, unsigned lanes,
                                        unsigned blocks, QuinticExt *partial, QuinticExt *out,
                                        cudaStream_t stream)
{
    if (!lanes)
        return cudaSuccess;
    uniform_sum<<<lanes * blocks, 256, 0, stream>>>(input, length, blocks, blocks == 1 ? out : partial);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        return status;
    if (blocks > 1)
    {
        uniform_sum<<<lanes, 256, 0, stream>>>(partial, blocks, 1, out);
        return cudaGetLastError();
    }
    return cudaSuccess;
}
