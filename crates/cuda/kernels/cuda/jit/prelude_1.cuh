
    friend QEXT_INLINE QuinticExt operator+(Field a, QuinticExt b) {
        return QuinticExt(a + b.bases[0], b.bases[1], b.bases[2], b.bases[3], b.bases[4]);
    }
    friend QEXT_INLINE QuinticExt operator+(QuinticExt a, Field b) {
        return QuinticExt(a.bases[0] + b, a.bases[1], a.bases[2], a.bases[3], a.bases[4]);
    }
    friend QEXT_INLINE QuinticExt operator-(Field a, QuinticExt b) {
        return QuinticExt(a - b.bases[0], b.bases[1].neg(), b.bases[2].neg(), b.bases[3].neg(), b.bases[4].neg());
    }
    friend QEXT_INLINE QuinticExt operator-(QuinticExt a, Field b) {
        return QuinticExt(a.bases[0] - b, a.bases[1], a.bases[2], a.bases[3], a.bases[4]);
    }
    friend QEXT_INLINE QuinticExt operator*(Field a, QuinticExt b) {
        return b.mul_base(a);
    }
    friend QEXT_INLINE QuinticExt operator*(QuinticExt a, Field b) {
        return a.mul_base(b);
    }
};

struct PackedKnots {
    const unsigned char *base;
    unsigned bytes, active_rows;
    __device__ __forceinline__ Field at(unsigned row) const {
        const unsigned r = row < active_rows ? row : active_rows;
        if (bytes >= 32u) {
            const unsigned bit = r + (bytes - 32u);
            return (reinterpret_cast<const unsigned *>(base)[bit >> 5] >> (bit & 31)) & 1u ? Field::one() : Field::zero();
        }
        const auto *p = base + size_t(r) * bytes;
        if (bytes == 1u) return Field::from_u32_dynamic(*p);
        if (bytes == 2u) return Field::from_u32_dynamic(*reinterpret_cast<const uint16_t *>(p));
        return *reinterpret_cast<const Field *>(p);
    }
};

struct RawView {
    const void *ptr;
    const PackedColumnFormat *packed;
    unsigned stride;
    unsigned active_rows;
    const Field *replay;
    unsigned replay_pairs;
    unsigned replay_width;
    __device__ __forceinline__ const unsigned char *col_base(unsigned col, unsigned &bytes) const {
        if (packed) {
            const auto c = packed[col];
            bytes = c.bytes ? c.bytes : (32u + c.kind);
            return static_cast<const unsigned char *>(ptr) + c.offset;
        }
        bytes = 4u;
        return reinterpret_cast<const unsigned char *>(
            static_cast<const Field *>(ptr) + size_t(col) * stride);
    }

};
static_assert(sizeof(RawView) == 40 && alignof(RawView) == 8);
// NVRTC has no stddef.h. Lock the order inside each aligned field group.
constexpr RawView raw_layout{nullptr, nullptr, 16, 20, nullptr, 32, 36};
static_assert(raw_layout.stride == 16 && raw_layout.active_rows == 20 &&
              raw_layout.replay_pairs == 32 && raw_layout.replay_width == 36);
