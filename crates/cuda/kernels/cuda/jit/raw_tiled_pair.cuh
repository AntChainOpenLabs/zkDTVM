
template<bool Replay>
__device__ __forceinline__ void gate_raw_tiled_pair(const GateRawLaunchArgs &a, QuinticExt odd_mass) {
    constexpr unsigned groups = sizeof(GROUP_DEGREES) / sizeof(GROUP_DEGREES[0]);
    constexpr unsigned passes = TILE_PASSES;
    const unsigned first_group = TILE_GROUPS[blockIdx.x], end_group = TILE_GROUPS[blockIdx.x + 1];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, s = blockIdx.z;
    const unsigned last = a.work_pairs + a.has_last_pair, count = last + a.has_pad;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    __shared__ RawPair main[TILE_WIDTH][32];
    AffinePair even[passes], odd[passes];
    #pragma unroll
    for (unsigned j = 0; j < passes; ++j) even[j] = odd[j] = AffinePair::zero();
    for (unsigned begin = blockIdx.y * 32; begin < count; begin += gridDim.y * 32) {
        const unsigned i = begin + lane;
        const bool pad = i == last;
        const unsigned pair = i < a.work_pairs ? i : (pad ? 0u : a.total_pairs - 1u);
        if (i < count) {
            for (unsigned c = warp; c < TILE_WIDTH; c += 8) {
                unsigned bytes;
                const auto *base = a.main_raw.col_base(blockIdx.x * TILE_WIDTH + c, bytes);
                main[c][lane] = decode_pair_knots({base, bytes, a.main_raw.active_rows}, pair,
                    Field::from_u32_dynamic(s), s, Replay, pad);
            }
        }
        __syncthreads();
        if (i < count) {
            #pragma unroll
            for (unsigned j = 0; j < passes; ++j) {
                const unsigned g = first_group + warp + 8 * j;
                if (g >= end_group || (Replay && s > GROUP_DEGREES[g])) continue;
                const auto value = raw_pair_value(g, a, pair, s, Replay, pad, &main[0][lane]);
                if constexpr (Replay) {
                    even[j] = even[j] + (pad ? a.pad_eq_mass : eq[pair]) * value;
                } else if (pad) {
                    even[j] = even[j] + a.pad_eq_mass * value;
                    odd[j] = odd[j] + odd_mass * value;
                } else if (pair & 1u) {
                    odd[j] = odd[j] + eq[pair >> 1] * value;
                } else {
                    even[j] = even[j] + eq[pair >> 1] * value;
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < passes; ++j) {
        const unsigned g = first_group + warp + 8 * j;
        if (g >= end_group || (Replay && s > GROUP_DEGREES[g])) continue;
        const size_t node = Replay ? R1_OFFSETS[g] + s : g;
        auto *out = static_cast<QuinticExt *>(a.partial) + node * gridDim.y + blockIdx.y;
        const size_t stride = size_t(gridDim.y) * (Replay ? R1_COUNT : groups);
        const auto two = warp_sum(even[j].at_two), three = warp_sum(even[j].at_three);
        if constexpr (Replay) {
            if (!lane) {
                const auto w = a.replay.lagrange[GROUP_DEGREES[g]][s];
                out[0] = w * two;
                out[stride] = w * three;
            }
        } else {
            const auto odd_two = warp_sum(odd[j].at_two), odd_three = warp_sum(odd[j].at_three);
            if (!lane) {
                out[0] = two;
                out[stride] = three;
                out[2 * stride] = odd_two;
                out[3 * stride] = odd_three;
            }
        }
    }
}
extern "C" __global__ void gate_raw_r1_pair(const __grid_constant__ GateRawLaunchArgs a) {
    gate_raw_tiled_pair<true>(a, QuinticExt::zero());
}
extern "C" __global__ void gate_raw_first_split_kernel(const __grid_constant__ GateRawLaunchArgs a, QuinticExt odd) {
    gate_raw_tiled_pair<false>(a, odd);
}
