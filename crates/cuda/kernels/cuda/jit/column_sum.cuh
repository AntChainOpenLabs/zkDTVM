
__device__ __noinline__ QuinticExt column_sum_raw(const GateRawLaunchArgs &a, unsigned col,
    unsigned weight, unsigned count, Field bias, unsigned pair, unsigned x, unsigned s, bool replay, bool pad) {
    QuinticExt sum = QuinticExt::zero();
    const Field fx = Field::from_u32_dynamic(x), fs = Field::from_u32_dynamic(s);
    const auto *coeff = static_cast<const QuinticExt *>(a.const_ext) + weight;
    #pragma unroll 1
    for (unsigned i = 0; i < count; ++i)
        sum = sum + coeff[i].mul_base(rd_raw(a.main_raw, col + i, pair, fx, fs, x, s, replay, pad) - bias);
    return sum;
}
__device__ __noinline__ QuinticExt column_sum_ext(const GateExtLaunchArgs &a, unsigned col,
    unsigned weight, unsigned count, Field bias, unsigned pair, unsigned x, bool pad) {
    QuinticExt sum = QuinticExt::zero();
    const Field fx = Field::from_u32_dynamic(x);
    const auto *coeff = static_cast<const QuinticExt *>(a.const_ext) + weight;
    #pragma unroll 1
    for (unsigned i = 0; i < count; ++i)
        sum = sum + coeff[i] * (rd_ext(a.orig, col + i, pair, fx, x, pad) - bias);
    return sum;
}
