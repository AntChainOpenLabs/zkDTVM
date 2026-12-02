    // Keep the convolution in the wide Montgomery representation until the
    // reduction modulo X^5 + X^2 - 1. Each output needs one Montgomery reduction.
    static_assert(Field::get_p() < (1u << 31));
    static constexpr uint64_t P_RADIX = uint64_t(Field::get_p()) << 32;

    static DEVICE_FORCEINLINE uint64_t reduce_wide(uint64_t value)
    {
        return value >= P_RADIX ? value - P_RADIX : value;
    }

    template<unsigned K>
    static DEVICE_FORCEINLINE uint64_t product_coefficient(const Field (&a)[5], const Field (&b)[5])
    {
        constexpr unsigned first = K < 5 ? 0 : K - 4;
        constexpr unsigned end = K < 5 ? K + 1 : 5;
        uint64_t value = 0;
#pragma unroll
        for (unsigned i = first; i < end; ++i)
        {
            // Four raw products fit below 2*p*R. Normalize before the fifth.
            if constexpr (K == 4)
                if (i == 4) value = reduce_wide(value);
            value += uint64_t(a[i].val) * b[K - i].val;
        }
        if constexpr (end - first <= 2) return value;
        else return reduce_wide(value);
    }

    static DEVICE_FORCEINLINE QuinticExt reduce_product(
        uint64_t c0, uint64_t c1, uint64_t c2, uint64_t c3, uint64_t c4,
        uint64_t c5, uint64_t c6, uint64_t c7, uint64_t c8)
    {
        // Inputs and every intermediate are below p*R after normalization.
        const auto add = [](uint64_t a, uint64_t b) { return reduce_wide(a + b); };
        const auto sub = [](uint64_t a, uint64_t b) { return reduce_wide(a + P_RADIX - b); };
        return QuinticExt{
            Field::monty_reduce(sub(add(c0, c5), c8)),
            Field::monty_reduce(add(c1, c6)),
            Field::monty_reduce(add(sub(c2, c5), add(c7, c8))),
            Field::monty_reduce(add(sub(c3, c6), c8)),
            Field::monty_reduce(sub(c4, c7))};
    }

    friend QUINTIC_PRODUCT_INLINE QuinticExt operator*(QuinticExt a, QuinticExt b)
    {
        return reduce_product(
            product_coefficient<0>(a.bases, b.bases), product_coefficient<1>(a.bases, b.bases),
            product_coefficient<2>(a.bases, b.bases), product_coefficient<3>(a.bases, b.bases),
            product_coefficient<4>(a.bases, b.bases), product_coefficient<5>(a.bases, b.bases),
            product_coefficient<6>(a.bases, b.bases), product_coefficient<7>(a.bases, b.bases),
            product_coefficient<8>(a.bases, b.bases));
    }

    static QUINTIC_PRODUCT_INLINE QuinticExt square(QuinticExt value)
    {
        const uint64_t a0 = value.bases[0].val, a1 = value.bases[1].val;
        const uint64_t a2 = value.bases[2].val, a3 = value.bases[3].val, a4 = value.bases[4].val;
        // A doubled cross term uses the same bound as two raw products.
        const uint64_t c0 = a0 * a0;
        const uint64_t c1 = 2 * a0 * a1;
        const uint64_t c2 = reduce_wide(2 * a0 * a2 + a1 * a1);
        const uint64_t c3 = reduce_wide(2 * a0 * a3 + 2 * a1 * a2);
        const uint64_t c4 = reduce_wide(reduce_wide(2 * a0 * a4 + 2 * a1 * a3) + a2 * a2);
        const uint64_t c5 = reduce_wide(2 * a1 * a4 + 2 * a2 * a3);
        const uint64_t c6 = reduce_wide(2 * a2 * a4 + a3 * a3);
        const uint64_t c7 = 2 * a3 * a4;
        const uint64_t c8 = a4 * a4;
        return reduce_product(c0, c1, c2, c3, c4, c5, c6, c7, c8);
    }

    DEVICE_FORCEINLINE QuinticExt sqr() const { return square(*this); }
