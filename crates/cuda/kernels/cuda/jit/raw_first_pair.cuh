
extern "C" __global__ void gate_raw_first_split_kernel(
    const __grid_constant__ GateRawLaunchArgs a, QuinticExt odd_mass) {
    const RawTile tile(a);
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    AffinePair even = AffinePair::zero(), odd = AffinePair::zero();
    for (unsigned i = tile.begin + threadIdx.x; i < tile.end; i += 256) {
        const bool pad = i == tile.last;
        const unsigned pair = i < a.work_pairs ? i : (pad ? 0u : a.total_pairs - 1u);
        const AffinePair values = raw_pair_value(tile.group, a, pair, 0, false, pad);
        if (pad) {
            even = even + a.pad_eq_mass * values;
            odd = odd + odd_mass * values;
        } else if (pair & 1u) {
            odd = odd + eq[pair >> 1] * values;
        } else {
            even = even + eq[pair >> 1] * values;
        }
    }
    __shared__ QuinticExt scratch[8];
    even.at_two = block_sum(even.at_two, scratch);
    even.at_three = block_sum(even.at_three, scratch);
    odd.at_two = block_sum(odd.at_two, scratch);
    odd.at_three = block_sum(odd.at_three, scratch);
    if (!threadIdx.x) {
        auto *out = static_cast<QuinticExt *>(a.partial) + tile.slot();
        const unsigned stride = gridDim.x * gridDim.y;
        out[0] = even.at_two;
        out[stride] = even.at_three;
        out[2 * stride] = odd.at_two;
        out[3 * stride] = odd.at_three;
    }
}
