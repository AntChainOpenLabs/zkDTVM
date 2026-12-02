
extern "C" __global__ void gate_raw_r1_pair(const __grid_constant__ GateRawLaunchArgs a) {
    const RawTile tile(a);
    const unsigned node = R1_NODES[blockIdx.x], g = node / 4, s = node % 4;
    auto *eq = static_cast<const QuinticExt *>(a.eq);
    AffinePair sum = AffinePair::zero();
    for (unsigned i = tile.begin + threadIdx.x; i < tile.end; i += 256u) {
        const bool pad = i == tile.last;
        unsigned pair = i < a.work_pairs ? i : (pad ? 0u : a.total_pairs - 1u);
        sum = sum + (pad ? a.pad_eq_mass : eq[pair]) * raw_pair_value(g, a, pair, s, true, pad);
    }
    __shared__ QuinticExt warps[8];
    auto two = block_sum(sum.at_two, warps);
    auto three = block_sum(sum.at_three, warps);
    if (!threadIdx.x) {
        auto *out = static_cast<QuinticExt *>(a.partial) + tile.slot();
        auto weight = a.replay.lagrange[GROUP_DEGREES[g]][s];
        out[0] = weight * two;
        out[size_t(gridDim.x) * gridDim.y] = weight * three;
    }
}
