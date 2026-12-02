
extern "C" __global__ void gate_raw_first_split_kernel(
    const __grid_constant__ GateRawLaunchArgs a, QuinticExt pad_eq_mass_odd) {
    const RawTile tile(a);
    const unsigned g = tile.group;
    const unsigned x = a.point_start + tile.sample;
    const QuinticExt *eq = static_cast<const QuinticExt *>(a.eq);
    QuinticExt even = QuinticExt::zero(), odd = QuinticExt::zero();
    for (unsigned i = tile.begin + threadIdx.x; i < tile.end; i += 256u) {
        const bool padding = i == tile.last;
        const unsigned pair = i < a.work_pairs ? i : (padding ? 0u : a.total_pairs - 1u);
        const QuinticExt value = dispatch_raw(g, a, pair, padding ? 0u : x, 0, false, padding);
        if (padding) {
            even = even + a.pad_eq_mass * value;
            odd = odd + pad_eq_mass_odd * value;
        } else if (pair & 1u) {
            odd = odd + eq[pair >> 1u] * value;
        } else {
            even = even + eq[pair >> 1u] * value;
        }
    }
    __shared__ QuinticExt warp_totals[8];
    even = block_sum(even, warp_totals);
    odd = block_sum(odd, warp_totals);
    if (!threadIdx.x) {
        auto *out = static_cast<QuinticExt *>(a.partial);
        out[tile.slot()] = even;
        out[gridDim.x * gridDim.y + tile.slot()] = odd;
    }
}
