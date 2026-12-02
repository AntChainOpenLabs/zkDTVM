
__device__ __forceinline__ QuinticExt warp_sum(QuinticExt sum) {
    #pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
#if __CUDA_ARCH__ >= 800
        // Splitting a Montgomery limb in two prevents 32-lane sums from
        // overflowing the integer reduction. Reduce into the field once.
        const unsigned low = __reduce_add_sync(0xffffffffu, sum.bases[i].val & 0xffffu);
        const unsigned high = __reduce_add_sync(0xffffffffu, sum.bases[i].val >> 16u);
        const uint64_t lanes = (uint64_t(high) << 16u) + low;
        // 2^31 ≡ 2^24 - 1 (mod p), and lanes < 32*p makes the fold < 2*p.
        const unsigned folded = (lanes & 0x7fffffffull) + (lanes >> 31u) * ((1u << 24u) - 1u);
        sum.bases[i] = Field::reduce_once(folded);
#else
        for (unsigned d = 16u; d; d >>= 1u) {
            sum.bases[i] = sum.bases[i] + Field(__shfl_down_sync(0xffffffffu, sum.bases[i].val, d));
        }
#endif
    }
    return sum;
}

__device__ __forceinline__ QuinticExt block_sum(QuinticExt sum, QuinticExt *warps) {
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5u;
    const QuinticExt local = warp_sum(sum);
    if (lane == 0u) warps[warp] = local;
    __syncthreads();
    if (warp == 0u) sum = warp_sum(lane < 8u ? warps[lane] : QuinticExt::zero());
    __syncthreads();
    return sum;
}

struct RawTile {
    unsigned group, sample, last, begin, end;

    __device__ __forceinline__ explicit RawTile(const GateRawLaunchArgs &a) {
        constexpr unsigned groups = sizeof(GROUP_DEGREES) / sizeof(GROUP_DEGREES[0]);
        group = blockIdx.x % groups;
        sample = blockIdx.x / groups;
        last = a.work_pairs + a.has_last_pair;
        const unsigned count = last + a.has_pad;
        const unsigned span = ((count + gridDim.y * 256u - 1u) / (gridDim.y * 256u)) * 256u;
        begin = blockIdx.y * span;
        end = min(begin + span, count);
    }

    __device__ __forceinline__ size_t slot() const {
        return size_t(blockIdx.x) * gridDim.y + blockIdx.y;
    }
};

extern "C" __global__ void gate_raw_kernel(const __grid_constant__ GateRawLaunchArgs a) {
    const RawTile tile(a);
    const unsigned g = tile.group;
    const bool is_replay = a.replay.count != 0u;
    const unsigned replay_points = is_replay ? a.replay.count : 1u;
    const unsigned s = tile.sample % replay_points;
    const unsigned raw_x = a.point_start + tile.sample / replay_points;
    const unsigned x = raw_x + unsigned(raw_x >= a.skip);
    const unsigned degree = GROUP_DEGREES[g];
    QuinticExt *partial = static_cast<QuinticExt *>(a.partial);
    // The collector stores one contiguous interval of blocks per x point.
    const size_t slot = tile.slot();
    if (is_replay && (s > degree || (x < 2u && s < 2u))) {
        if (!threadIdx.x) partial[slot] = QuinticExt::zero();
        return;
    }
    const QuinticExt *eq = static_cast<const QuinticExt *>(a.eq);
    QuinticExt acc = QuinticExt::zero();
    for (unsigned i = tile.begin + threadIdx.x; i < tile.end; i += 256u) {
        const bool padding = i == tile.last;
        const unsigned pair = i < a.work_pairs ? i : (padding ? 0u : a.total_pairs - 1u);
        const QuinticExt eq_w = padding ? a.pad_eq_mass : eq[pair];
        acc = acc + eq_w * dispatch_raw(g, a, pair, padding ? 0u : x, padding ? 0u : s,
            is_replay && !padding, padding);
    }

    __shared__ QuinticExt warp_totals[8];
    const QuinticExt total = block_sum(acc, warp_totals);
    // Interpolate the reduced result for each replay point.
    if (!threadIdx.x) partial[slot] = is_replay ? a.replay.lagrange[degree][s] * total : total;
}

extern "C" __global__ void gate_ext_kernel(const __grid_constant__ GateExtLaunchArgs a) {
    const unsigned g = blockIdx.y;
    const unsigned pts = a.points;
    const QuinticExt *eq = static_cast<const QuinticExt *>(a.eq);
    QuinticExt acc[GATE_ROUND_POINTS];
    #pragma unroll
    for (unsigned l = 0u; l < GATE_ROUND_POINTS; ++l) acc[l] = QuinticExt::zero();

    const unsigned step = gridDim.x * 256u;
    for (unsigned pair = blockIdx.x * 256u + threadIdx.x; pair < a.work_pairs; pair += step) {
        const QuinticExt eq_w = eq[pair];
        #pragma unroll
        for (unsigned l = 0u; l < GATE_ROUND_POINTS; ++l) {
            if (l < pts) {
                const unsigned raw_x = a.point_start + l;
                const unsigned x = raw_x + unsigned(raw_x >= a.skip);
                acc[l] = acc[l] + eq_w * dispatch_ext(g, a, pair, x, false);
            }
        }
    }

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        if (a.has_last_pair) {
            const unsigned pair = a.pos.total_pairs - 1u;
            const QuinticExt eq_w = eq[pair];
            #pragma unroll
            for (unsigned l = 0u; l < GATE_ROUND_POINTS; ++l) {
                if (l < pts) {
                    const unsigned raw_x = a.point_start + l;
                    const unsigned x = raw_x + unsigned(raw_x >= a.skip);
                    acc[l] = acc[l] + eq_w * dispatch_ext(g, a, pair, x, false);
                }
            }
        }
        if (a.has_pad) {
            const QuinticExt contrib = a.pad_eq_mass * dispatch_ext(g, a, 0u, 0u, true);
            #pragma unroll
            for (unsigned l = 0u; l < GATE_ROUND_POINTS; ++l) {
                if (l < pts) acc[l] = acc[l] + contrib;
            }
        }
    }

    __shared__ QuinticExt warp_totals[8];
    QuinticExt *partial = static_cast<QuinticExt *>(a.partial);
    const size_t total_blocks = size_t(gridDim.y) * gridDim.x;
    const size_t slot = size_t(g) * gridDim.x + blockIdx.x;
    #pragma unroll
    for (unsigned l = 0u; l < GATE_ROUND_POINTS; ++l) {
        if (l < pts) {
            const QuinticExt total = block_sum(acc[l], warp_totals);
            if (!threadIdx.x) partial[size_t(l) * total_blocks + slot] = total;
        }
    }
}
