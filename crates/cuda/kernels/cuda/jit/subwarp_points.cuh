
    if (blockDim.y > 1u) {
        // One warp, partitioned into eight row pairs for each evaluation point.
        __shared__ QuinticExt lanes[32];
        const unsigned point = threadIdx.y;
        const unsigned lane = point * blockDim.x + threadIdx.x;
        QuinticExt sum = QuinticExt::zero();
        if (point < pts) {
            const unsigned raw_x = a.point_start + point;
            const unsigned x = raw_x + unsigned(raw_x >= a.skip);
            for (unsigned pair = blockIdx.x * blockDim.x + threadIdx.x; pair < a.work_pairs;
                 pair += gridDim.x * blockDim.x) {
                sum = sum + eq[pair] * dispatch_ext(g, a, pair, x, false);
            }
            if (blockIdx.x == 0u && threadIdx.x == 0u) {
                if (a.has_last_pair) {
                    const unsigned pair = a.pos.total_pairs - 1u;
                    sum = sum + eq[pair] * dispatch_ext(g, a, pair, x, false);
                }
                if (a.has_pad) sum = sum + a.pad_eq_mass * dispatch_ext(g, a, 0u, 0u, true);
            }
        }
        lanes[lane] = sum;
        __syncwarp();
        for (unsigned delta = blockDim.x / 2; delta; delta >>= 1u) {
            if (threadIdx.x < delta) lanes[lane] = lanes[lane] + lanes[lane + delta];
            __syncwarp();
        }
        if (point < pts && threadIdx.x == 0u) {
            const size_t blocks = size_t(gridDim.y) * gridDim.x;
            const size_t slot = size_t(g) * gridDim.x + blockIdx.x;
            static_cast<QuinticExt *>(a.partial)[size_t(point) * blocks + slot] = lanes[lane];
        }
        return;
    }
