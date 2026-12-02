
    if (gridDim.z > 1u) {
        __shared__ QuinticExt warp_totals[8];
        QuinticExt *partial = static_cast<QuinticExt *>(a.partial);
        const size_t total_blocks = size_t(gridDim.y) * gridDim.x;
        const size_t slot = size_t(g) * gridDim.x + blockIdx.x;
        const unsigned raw_x = a.point_start + blockIdx.z;
        const unsigned x = raw_x + unsigned(raw_x >= a.skip);
        const unsigned step = gridDim.x * 256u;
        QuinticExt sum = QuinticExt::zero();
        for (unsigned pair = blockIdx.x * 256u + threadIdx.x; pair < a.work_pairs; pair += step) {
            sum = sum + eq[pair] * dispatch_ext(g, a, pair, x, false);
        }
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            if (a.has_last_pair) {
                const unsigned pair = a.pos.total_pairs - 1u;
                sum = sum + eq[pair] * dispatch_ext(g, a, pair, x, false);
            }
            if (a.has_pad) sum = sum + a.pad_eq_mass * dispatch_ext(g, a, 0u, 0u, true);
        }
        const QuinticExt total = block_sum(sum, warp_totals);
        if (!threadIdx.x) partial[size_t(blockIdx.z) * total_blocks + slot] = total;
        return;
    }
