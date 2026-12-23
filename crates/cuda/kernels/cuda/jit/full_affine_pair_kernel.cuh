
// Reduce lanes with the same low bits; the first lane of each bucket owns its sum.
__device__ __forceinline__ QuinticExt warp_bucket_sum(QuinticExt sum, unsigned buckets) {
    for (unsigned offset = 16; offset >= buckets; offset >>= 1) {
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            const Field other(__shfl_down_sync(0xffffffffu, sum.bases[i].val, offset));
            sum.bases[i] = sum.bases[i] + other;
        }
    }
    return sum;
}

__device__ __noinline__ QuinticExt affine_pair_endpoint(
    unsigned group, const GateExtLaunchArgs &a, unsigned row) {
    return dispatch_ext(group, a, row, 1u - a.skip, false);
}

extern "C" __global__ __launch_bounds__(128, 2)
void gate_ext_affine_pair_full(const __grid_constant__ GateExtLaunchArgs a) {
    const unsigned group = blockIdx.x, thread = threadIdx.x;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    auto *out = static_cast<QuinticExt *>(a.partial);
    const size_t blocks = size_t(gridDim.x) * gridDim.y;
    const size_t slot = size_t(group) * gridDim.y + blockIdx.y;
    const bool endpoint = blockIdx.z != 0;
    const unsigned lanes = endpoint ? 128 : 64;
    const unsigned span = ((a.work_pairs + gridDim.y * lanes - 1) / (gridDim.y * lanes)) * lanes;
    const unsigned first = blockIdx.y * span;
    const unsigned end = min(first + span, a.work_pairs);
    QuinticExt sum = QuinticExt::zero();
    __shared__ QuinticExt warps[4][2];
    if (endpoint) {
        for (unsigned row = first + thread; row < end; row += lanes)
            sum = sum + eq[row] * affine_pair_endpoint(group, a, row);
        if (!blockIdx.y && !thread && a.has_last_pair) {
            const unsigned row = a.pos.total_pairs - 1;
            sum = sum + eq[row] * affine_pair_endpoint(group, a, row);
        }
        sum = warp_sum(sum);
        if ((thread & 31) == 0) warps[thread >> 5][0] = sum;
    } else {
        for (unsigned row = first + (thread >> 1); row < end; row += lanes)
            sum = sum + eq[row] * dispatch_affine_pair(group, a, row);
        if (!blockIdx.y && thread < 2 && a.has_last_pair) {
            const unsigned row = a.pos.total_pairs - 1;
            sum = sum + eq[row] * dispatch_affine_pair(group, a, row);
        }
        sum = warp_bucket_sum(sum, 2);
        if ((thread & 31) < 2) warps[thread >> 5][thread & 1] = sum;
    }
    __syncthreads();
    if (thread < (endpoint ? 1u : 2u)) {
        sum = warps[0][thread];
        for (unsigned w = 1; w < 4; ++w) sum = sum + warps[w][thread];
        const unsigned point = endpoint ? 0u : a.points - 2 + thread;
        out[point * blocks + slot] = sum;
    }
}
