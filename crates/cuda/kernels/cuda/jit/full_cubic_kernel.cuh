#ifdef CUBIC_COLUMNS
// Each block projects 32 row pairs into a tile shared by all gate groups.
// Each warp owns one group per pass; all warps participate in both barriers.
extern "C" __global__ __launch_bounds__(256, 1)
void gate_ext_cubic_full(const __grid_constant__ GateExtLaunchArgs a, unsigned bits) {
    constexpr unsigned warps = 8;
    constexpr unsigned passes = (CUBIC_GROUPS + warps - 1) / warps;
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    const unsigned point = blockIdx.z;
    const bool slope = point == a.points - 1;
    const unsigned x = point == a.points - 2 ? 2u : 1u - a.skip;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    extern __shared__ unsigned storage[];
    auto *tile = reinterpret_cast<QuinticExt *>(storage);

    QuinticExt sums[passes];
#pragma unroll
    for (unsigned pass = 0; pass < passes; ++pass)
        sums[pass] = QuinticExt::zero();

    // Sparse directories list the original column IDs used by both dispatch functions.
#ifdef CUBIC_SLOPE_COUNT
#ifdef CUBIC_VALUE_COUNT
    const unsigned count = slope ? CUBIC_SLOPE_COUNT : CUBIC_VALUE_COUNT;
#else
    const unsigned count = slope ? CUBIC_SLOPE_COUNT : CUBIC_COLUMNS;
#endif
#else
    constexpr unsigned count = CUBIC_COLUMNS;
#endif
    for (unsigned start = blockIdx.y * 32; start < a.work_pairs; start += gridDim.y * 32) {
        const unsigned row = start + lane;
        for (unsigned i = warp; i < count; i += warps) {
#ifdef CUBIC_SLOPE_COUNT
#ifdef CUBIC_VALUE_COUNT
            const unsigned col = slope ? CUBIC_SLOPE_COLS[i] : CUBIC_VALUE_COLS[i];
#else
            const unsigned col = slope ? CUBIC_SLOPE_COLS[i] : i;
#endif
#else
            const unsigned col = i;
#endif
            const auto left = a.orig.at(col, 2u * row);
            const auto right = a.orig.at(col, 2u * row + 1u);
            if (slope)
                tile[32u * col + lane] = right - left;
            else if (x == 2)
                tile[32u * col + lane] = right + (right - left);
            else
                tile[32u * col + lane] = x ? right : left;
        }
        __syncthreads();

#pragma unroll
        for (unsigned pass = 0; pass < passes; ++pass) {
            const unsigned group = warp + pass * warps;
            if (group < CUBIC_GROUPS) {
                const auto value = slope ? dispatch_cubic(group, a, row, tile + lane)
                                         : dispatch_tile(group, a, row, tile + lane, x);
                sums[pass] = sums[pass] + eq[row >> bits] * value;
            }
        }
        __syncthreads();
    }

    const unsigned buckets = 1u << bits;
#pragma unroll
    for (unsigned pass = 0; pass < passes; ++pass) {
        const unsigned group = warp + pass * warps;
        if (group >= CUBIC_GROUPS) continue;
        const auto sum = warp_bucket_sum(sums[pass], buckets);
        if (lane < buckets) {
            const size_t slot =
                ((lane * a.points + point) * CUBIC_GROUPS + group) * gridDim.y + blockIdx.y;
            static_cast<QuinticExt *>(a.partial)[slot] = sum;
        }
    }
}
#else

__device__ __noinline__ QuinticExt affine_pair_at_two(
    unsigned group, const GateExtLaunchArgs &a, unsigned row) {
    return dispatch_ext(group, a, row, 2u, false);
}

extern "C" __global__ __launch_bounds__(128, 2)
void gate_ext_cubic_full(const __grid_constant__ GateExtLaunchArgs a, unsigned bits) {
    constexpr unsigned lanes = 128;
    const unsigned group = blockIdx.x, point = blockIdx.z;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    const unsigned span = ((a.work_pairs + gridDim.y * lanes - 1) / (gridDim.y * lanes)) * lanes;
    const unsigned first = blockIdx.y * span;
    const unsigned end = min(first + span, a.work_pairs);
    QuinticExt sum = QuinticExt::zero();
    if (point == a.points - 1u) {
        for (unsigned row = first + threadIdx.x; row < end; row += lanes)
            sum = sum + eq[row >> bits] * dispatch_cubic(group, a, row);
    } else if (point == a.points - 2u) {
        for (unsigned row = first + threadIdx.x; row < end; row += lanes)
            sum = sum + eq[row >> bits] * affine_pair_at_two(group, a, row);
    } else {
        for (unsigned row = first + threadIdx.x; row < end; row += lanes)
            sum = sum + eq[row >> bits] * affine_pair_endpoint(group, a, row);
    }
    const unsigned buckets = 1u << bits;
    sum = bits ? warp_bucket_sum(sum, buckets) : warp_sum(sum);
    __shared__ QuinticExt warps[4][2];
    const unsigned lane = threadIdx.x & 31u;
    if (lane < buckets) warps[threadIdx.x >> 5][lane] = sum;
    __syncthreads();
    if (threadIdx.x < buckets) {
        sum = warps[0][lane] + warps[1][lane] + warps[2][lane] + warps[3][lane];
        const size_t blocks = size_t(gridDim.x) * gridDim.y;
        const size_t slot = size_t(group) * gridDim.y + blockIdx.y;
        static_cast<QuinticExt *>(a.partial)[(lane * a.points + point) * blocks + slot] = sum;
    }
}
#endif
