
struct AffinePair {
    QuinticExt at_two, at_three;
    AffinePair() = default;
    DEVICE_FORCEINLINE AffinePair(QuinticExt a, QuinticExt b) : at_two(a), at_three(b) {}
    DEVICE_FORCEINLINE AffinePair(QuinticExt value) : AffinePair(value, value) {}
    DEVICE_FORCEINLINE AffinePair(Field value) : AffinePair(QuinticExt(value)) {}
    static DEVICE_FORCEINLINE AffinePair zero() { return AffinePair(QuinticExt::zero()); }
    friend DEVICE_FORCEINLINE AffinePair operator+(AffinePair a, AffinePair b) {
        return AffinePair(a.at_two + b.at_two, a.at_three + b.at_three);
    }
    friend DEVICE_FORCEINLINE AffinePair operator-(AffinePair a, AffinePair b) {
        return AffinePair(a.at_two - b.at_two, a.at_three - b.at_three);
    }
    friend DEVICE_FORCEINLINE AffinePair operator*(AffinePair a, AffinePair b) {
        return AffinePair(a.at_two * b.at_two, a.at_three * b.at_three);
    }
    friend DEVICE_FORCEINLINE AffinePair operator*(AffinePair a, Field b) {
        return AffinePair(a.at_two.mul_base(b), a.at_three.mul_base(b));
    }
    friend DEVICE_FORCEINLINE AffinePair operator*(Field a, AffinePair b) { return b * a; }
    DEVICE_FORCEINLINE AffinePair sqr() const { return AffinePair(at_two.sqr(), at_three.sqr()); }
    DEVICE_FORCEINLINE AffinePair neg() const { return AffinePair(at_two.neg(), at_three.neg()); }
    DEVICE_FORCEINLINE bool is_zero() const {
        unsigned value = 0;
        #pragma unroll
        for (unsigned i = 0; i < 5; ++i) value |= at_two.bases[i].val | at_three.bases[i].val;
        return value == 0u;
    }
};

// Adjacent lanes share the two original knots. Each lane retains one Ext5 value.
DEVICE_FORCEINLINE QuinticExt rd_pair(const FoldedView &v, unsigned col, unsigned pair, Field, unsigned, bool) {
    const unsigned parity = threadIdx.x & 1u;
    const QuinticExt own = v.at(col, 2u * pair + parity);
    QuinticExt other;
    #pragma unroll
    for (unsigned i = 0; i < 5; ++i)
        other.bases[i] = Field(__shfl_xor_sync(3u << (threadIdx.x & 30u), own.bases[i].val, 1));
    const auto high = parity ? own : other;
    const auto delta = parity ? own - other : other - own;
    const auto two = high + delta;
    return parity ? two + delta : two;
}
