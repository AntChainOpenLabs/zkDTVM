
__device__ __noinline__ QuinticExt affine_pair_at_two(unsigned group, const GateExtLaunchArgs &a, unsigned row) {
    return dispatch_ext(group, a, row, 2u, false);
}

extern "C" __global__ __launch_bounds__(128, 3)
void gate_ext_cubic_full(const __grid_constant__ GateExtLaunchArgs a) {
    constexpr unsigned lanes = 128;
    const unsigned group = blockIdx.x, point = blockIdx.z;
    const auto *eq = static_cast<const QuinticExt *>(a.eq);
    const unsigned span = ((a.work_pairs + gridDim.y * lanes - 1) / (gridDim.y * lanes)) * lanes;
    const unsigned first = blockIdx.y * span;
    const unsigned end = min(first + span, a.work_pairs);
    QuinticExt sum = QuinticExt::zero();
    if (point == a.points - 1u) {
        for (unsigned row = first + threadIdx.x; row < end; row += lanes)
            sum = sum + eq[row] * dispatch_cubic(group, a, row);
    } else if (point == a.points - 2u) {
        for (unsigned row = first + threadIdx.x; row < end; row += lanes)
            sum = sum + eq[row] * affine_pair_at_two(group, a, row);
    } else {
        for (unsigned row = first + threadIdx.x; row < end; row += lanes)
            sum = sum + eq[row] * affine_pair_endpoint(group, a, row);
    }
    sum = warp_sum(sum);
    __shared__ QuinticExt warps[4];
    if ((threadIdx.x & 31u) == 0) warps[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        sum = warps[0] + warps[1] + warps[2] + warps[3];
        const size_t blocks = size_t(gridDim.x) * gridDim.y;
        const size_t slot = size_t(group) * gridDim.y + blockIdx.y;
        static_cast<QuinticExt *>(a.partial)[point * blocks + slot] = sum;
    }
}
