
// Low lane bits select the output bucket; shuffle only across higher bits.
__device__ __forceinline__ QuinticExt bucket_sum(QuinticExt sum, unsigned buckets) {
    for (unsigned offset = 16; offset >= buckets; offset >>= 1) {
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            const Field other(__shfl_down_sync(0xffffffffu, sum.bases[i].val, offset));
            sum.bases[i] = sum.bases[i] + other;
        }
    }
    return sum;
}

template<bool Replay>
__device__ __forceinline__ void gate_raw_tiled_pair(
    const GateRawLaunchArgs &a, QuinticExt odd_mass, unsigned bits) {
    constexpr unsigned groups = sizeof(GROUP_DEGREES) / sizeof(GROUP_DEGREES[0]);
    constexpr unsigned passes = TILE_PASSES;
#ifdef TILE_HEADER
    constexpr unsigned prefix = TILE_HEADER + 1;
#endif
    const unsigned first_group = TILE_GROUPS[blockIdx.x], end_group = TILE_GROUPS[blockIdx.x + 1];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, sample = blockIdx.z;
    const unsigned buckets = 1u << bits;
    const unsigned last = a.work_pairs + a.has_last_pair, count = last + a.has_pad;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    __shared__ RawPair main[TILE_WIDTH][32];
    AffinePair even[passes], odd[passes];

#pragma unroll
    for (unsigned pass = 0; pass < passes; ++pass) even[pass] = odd[pass] = AffinePair::zero();
    for (unsigned begin = blockIdx.y * 32; begin < count; begin += gridDim.y * 32) {
        const unsigned i = begin + lane;
        const bool pad = i == last;
        const unsigned pair = i < a.work_pairs ? i : (pad ? 0u : a.total_pairs - 1u);
        if (i < count) {
            for (unsigned col = warp; col < TILE_WIDTH; col += 8) {
                unsigned bytes;
#ifdef TILE_HEADER
                const unsigned column = col < prefix
                    ? col : TILE_HEADER + blockIdx.x * (TILE_WIDTH - prefix) + (col - prefix);
#else
                const unsigned column = blockIdx.x * TILE_WIDTH + col;
#endif
                const auto *base = a.main_raw.col_base(column, bytes);
                main[col][lane] = decode_pair_knots({base, bytes, a.main_raw.active_rows}, pair,
                    Field::from_u32_dynamic(sample), sample, Replay, pad);
            }
        }
        __syncthreads();
        if (i < count) {
#pragma unroll
            for (unsigned pass = 0; pass < passes; ++pass) {
                const unsigned group = first_group + warp + 8 * pass;
                if (group >= end_group || (Replay && sample > GROUP_DEGREES[group])) continue;
                const auto value = raw_pair_value(group, a, pair, sample, Replay, pad, &main[0][lane]);
                if (bits) {
                    even[pass] = even[pass] + eq[pair >> bits] * value;
                } else if constexpr (Replay) {
                    even[pass] = even[pass] + (pad ? a.pad_eq_mass : eq[pair]) * value;
                } else if (pad) {
                    even[pass] = even[pass] + a.pad_eq_mass * value;
                    odd[pass] = odd[pass] + odd_mass * value;
                } else if (pair & 1u) {
                    odd[pass] = odd[pass] + eq[pair >> 1] * value;
                } else {
                    even[pass] = even[pass] + eq[pair >> 1] * value;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (unsigned pass = 0; pass < passes; ++pass) {
        const unsigned group = first_group + warp + 8 * pass;
        if (group >= end_group || (Replay && sample > GROUP_DEGREES[group])) continue;
        const size_t node = Replay ? R1_OFFSETS[group] + sample : group;
        auto *out = static_cast<QuinticExt *>(a.partial) + node * gridDim.y + blockIdx.y;
        const size_t stride = size_t(gridDim.y) * (Replay ? R1_COUNT : groups);
        auto two = bits ? bucket_sum(even[pass].at_two, buckets) : warp_sum(even[pass].at_two);
        auto three = bits ? bucket_sum(even[pass].at_three, buckets) : warp_sum(even[pass].at_three);
        if (lane < buckets) {
            if constexpr (Replay) {
                const auto weight = a.replay.lagrange[GROUP_DEGREES[group]][sample];
                two = weight * two;
                three = weight * three;
            }
            out[(2 * lane) * stride] = two;
            out[(2 * lane + 1) * stride] = three;
        }
        if constexpr (!Replay) {
            if (!bits) {
                const auto odd_two = warp_sum(odd[pass].at_two);
                const auto odd_three = warp_sum(odd[pass].at_three);
                if (!lane) {
                    out[2 * stride] = odd_two;
                    out[3 * stride] = odd_three;
                }
            }
        }
    }
}

extern "C" __global__ void gate_raw_r1_pair(
    const __grid_constant__ GateRawLaunchArgs a, unsigned bits) {
    gate_raw_tiled_pair<true>(a, QuinticExt::zero(), bits);
}

extern "C" __global__ void gate_raw_first_split_kernel(
    const __grid_constant__ GateRawLaunchArgs a, QuinticExt odd, unsigned bits) {
    gate_raw_tiled_pair<false>(a, odd, bits);
}
