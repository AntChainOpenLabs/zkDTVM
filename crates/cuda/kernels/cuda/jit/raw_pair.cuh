
struct RawPair {
    Field two, three;
    RawPair() = default;
    DEVICE_FORCEINLINE RawPair(Field a, Field b) : two(a), three(b) {}
    DEVICE_FORCEINLINE RawPair(Field a) : RawPair(a, a) {}
    friend DEVICE_FORCEINLINE RawPair operator+(RawPair a, RawPair b) { return {a.two+b.two, a.three+b.three}; }
    friend DEVICE_FORCEINLINE RawPair operator-(RawPair a, RawPair b) { return {a.two-b.two, a.three-b.three}; }
    friend DEVICE_FORCEINLINE RawPair operator*(RawPair a, RawPair b) { return {a.two*b.two, a.three*b.three}; }
    friend DEVICE_FORCEINLINE RawPair operator*(Field a, RawPair b) { return RawPair(a) * b; }
    friend DEVICE_FORCEINLINE RawPair operator*(RawPair a, Field b) { return a * RawPair(b); }
    DEVICE_FORCEINLINE RawPair dbl() const { return {two.dbl(), three.dbl()}; }
    DEVICE_FORCEINLINE RawPair neg() const { return {two.neg(), three.neg()}; }
    DEVICE_FORCEINLINE RawPair sqr() const { return {two.sqr(), three.sqr()}; }
    DEVICE_FORCEINLINE bool is_zero() const { return (two.val | three.val) == 0; }
};
DEVICE_FORCEINLINE AffinePair weighted_pair(QuinticExt w, RawPair b) {
    return {w.mul_base(b.two), w.mul_base(b.three)};
}
DEVICE_FORCEINLINE AffinePair operator*(AffinePair a, RawPair b) {
    return {a.at_two.mul_base(b.two), a.at_three.mul_base(b.three)};
}
__device__ __noinline__ RawPair decode_pair_knots(PackedKnots column, unsigned pair, Field fs, unsigned s, bool is_replay, bool is_pad) {
    if (is_pad) return column.at(column.active_rows);
    if (!is_replay) {
        const Field a = column.at(2 * pair), b = column.at(2 * pair + 1);
        const Field delta = b - a;
        return {b + delta, b + delta + delta};
    }
    if (column.bytes >= 32 && s <= 4) {
        const unsigned pattern = read_bit_group(reinterpret_cast<const unsigned *>(column.base), column.bytes - 32,
            4 * pair, column.active_rows, 4);
        const int u = bit_pair(pattern, 0, s), v1 = bit_pair(pattern, 2, s);
        const int delta = v1 - u;
        return {small_field(v1 + delta), small_field(v1 + 2 * delta)};
    }
    auto project = [&](unsigned r) {
        if (s < 2) return column.at(r + s);
        Field a = column.at(r);
        return a + fs * (column.at(r + 1) - a);
    };
    Field u = project(4 * pair);
    Field v1 = project(4 * pair + 2);
    Field d = v1 - u;
    Field two = v1 + d;
    return {two, two + d};
}
DEVICE_FORCEINLINE RawPair rd_raw(const RawView &v, unsigned col, unsigned pair,
    RawPair, Field fs, unsigned, unsigned s, bool is_replay, bool is_pad) {
    unsigned bytes;
    const auto *base = v.col_base(col, bytes);
    return decode_pair_knots({base, bytes, v.active_rows}, pair, fs, s, is_replay, is_pad);
}
