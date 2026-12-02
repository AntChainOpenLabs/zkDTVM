// A Boolean column folded over two or three row bits has only 16 or 256 values.
// Keep its original bit plane and share the challenge-dependent table across columns.
struct FoldColumn {
    const unsigned *bits;
    unsigned dense, origin;
};

__device__ __forceinline__ unsigned read_bit_group(const unsigned *bits, unsigned origin,
    unsigned base, unsigned stored, unsigned group) {
        unsigned pattern = 0;
        if (base + group <= stored) {
            const unsigned bit = origin + base;
            const unsigned shift = bit & 31u;
            pattern = bits[bit >> 5] >> shift;
            if (shift + group > 32) pattern |= bits[(bit >> 5) + 1] << (32u - shift);
            pattern &= (1u << group) - 1u;
        } else {
            for (unsigned i = 0; i < group; ++i) {
                const unsigned bit = origin + min(base + i, stored);
                pattern |= ((bits[bit >> 5] >> (bit & 31u)) & 1u) << i;
            }
        }
        return pattern;
}

struct BooleanFoldView {
    const FoldColumn *columns;
    const void *table;
    unsigned stored, group;

    template<class Ext>
    __device__ __forceinline__ Ext lookup(FoldColumn c, unsigned row) const {
        const unsigned pattern = read_bit_group(c.bits, c.origin, group * row, stored, group);
        return static_cast<const Ext *>(table)[pattern];
    }
};
