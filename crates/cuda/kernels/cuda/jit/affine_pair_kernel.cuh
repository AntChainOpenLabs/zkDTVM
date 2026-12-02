
extern "C" __global__ void gate_ext_affine_pair_kernel(const __grid_constant__ GateExtLaunchArgs a) {
    const unsigned group = blockIdx.x, t = threadIdx.x;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    auto *out = static_cast<QuinticExt *>(a.partial);
    const size_t blocks = size_t(gridDim.x) * gridDim.y;
    const size_t slot = size_t(group) * gridDim.y + blockIdx.y;
    const bool kept = blockIdx.z != 0;
    const unsigned lanes = kept ? 256 : 128;
    const unsigned span = ((a.work_pairs + gridDim.y * lanes - 1) / (gridDim.y * lanes)) * lanes;
    const unsigned begin = blockIdx.y * span, end = min(begin + span, a.work_pairs);
    QuinticExt sum = QuinticExt::zero();
    if (kept) {
        for (unsigned p = begin + t; p < end; p += lanes)
            sum = sum + eq[p] * dispatch_ext(group, a, p, 1u - a.skip, false);
        if (!blockIdx.y && !t) {
            if (a.has_last_pair) {
                const unsigned p = a.pos.total_pairs - 1;
                sum = sum + eq[p] * dispatch_ext(group, a, p, 1u - a.skip, false);
            }
            if (a.has_pad) sum = sum + a.pad_eq_mass * dispatch_ext(group, a, 0, 0, true);
        }
        __shared__ QuinticExt totals[8];
        const auto result = block_sum(sum, totals);
        if (!t) out[slot] = result;
        return;
    }
    for (unsigned p = begin + (t >> 1); p < end; p += lanes)
        sum = sum + eq[p] * dispatch_affine_pair(group, a, p);
    if (!blockIdx.y && t < 2) {
        if (a.has_last_pair) {
            const unsigned p = a.pos.total_pairs - 1;
            sum = sum + eq[p] * dispatch_affine_pair(group, a, p);
        }
        if (a.has_pad) sum = sum + a.pad_eq_mass * dispatch_ext(group, a, 0, 0, true);
    }
    for (unsigned offset = 16; offset >= 2; offset >>= 1) {
        #pragma unroll
        for (unsigned i = 0; i < 5; ++i)
            sum.bases[i] = sum.bases[i] + Field(__shfl_down_sync(0xffffffffu, sum.bases[i].val, offset));
    }
    __shared__ QuinticExt warps[8][2];
    if ((t & 31) < 2) warps[t >> 5][t & 1] = sum;
    __syncthreads();
    if (t < 2) {
        sum = warps[0][t];
        for (unsigned w = 1; w < 8; ++w) sum = sum + warps[w][t];
        out[(a.points - 2 + t) * blocks + slot] = sum;
    }
}
