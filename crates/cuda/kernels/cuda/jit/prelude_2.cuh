
__device__ __noinline__ QuinticExt folded_bit(BooleanFoldView view, FoldColumn entry, unsigned row) {
    return view.lookup<QuinticExt>(entry, row);
}
struct FoldedView {
    const Field *ptr;
    unsigned stride;
    unsigned active_rows;
    unsigned padded;
    BooleanFoldView boolean;
    __device__ __forceinline__ QuinticExt at(unsigned col, unsigned row) const {
        const unsigned r = (padded && row > active_rows) ? active_rows : row;
        if (FOLDED_BITS && boolean.columns) {
            const auto entry = boolean.columns[col];
            if (entry.bits) return folded_bit(boolean, entry, r);
            col = entry.dense;
        }
        const Field *base = ptr + size_t(col) * 5 * stride;
        return QuinticExt(base[r], base[stride + r], base[2 * stride + r],
            base[3 * stride + r], base[4 * stride + r]);
    }
};

static_assert(sizeof(FoldedView) == 48 && alignof(FoldedView) == 8);
constexpr FoldedView folded_layout{nullptr, 8, 12, 16, {}};
static_assert(folded_layout.stride == 8 && folded_layout.active_rows == 12 && folded_layout.padded == 16);

struct PositionalArgs {
    unsigned total_pairs;
    unsigned round_k;
    QuinticExt first_scale;
    QuinticExt last_scale;
    QuinticExt index_offset;
};

struct GateReplayArgs {
    unsigned count;
    QuinticExt lagrange[5][5];
};

struct GateRawLaunchArgs {
    RawView main_raw;
    RawView prep_raw;
    RawView extra_raw;
    const void *const_base;
    const void *const_ext;
    const void *weights;
    const void *eq;
    void *partial;
    unsigned total_pairs;
    unsigned work_pairs;
    unsigned has_pad;
    unsigned has_last_pair;
    QuinticExt pad_eq_mass;
    unsigned points;
    unsigned point_start;
    unsigned skip;
    GateReplayArgs replay;
};

struct GateExtLaunchArgs {
    FoldedView orig;
    const void *const_base;
    const void *const_ext;
    const void *weights;
    const void *eq;
    void *partial;
    PositionalArgs pos;
    unsigned work_pairs;
    unsigned has_pad;
    unsigned has_last_pair;
    unsigned cubic_coefficient;
    QuinticExt pad_eq_mass;
    unsigned points;
    unsigned point_start;
    unsigned skip;
};

// At grid points 0..4 a bilinear interpolation of bits has magnitude at most 25.
// Its signed Montgomery representative needs a single integer multiply.
__device__ __forceinline__ Field small_field(int value) {
    const int residue = value * int(Field::one().val);
    return Field(unsigned(residue < 0 ? residue + int(Field::P) : residue));
}
__device__ __forceinline__ int bit_pair(unsigned pattern, unsigned index, int s) {
    const int low = (pattern >> index) & 1u;
    return low + s * (int((pattern >> (index + 1u)) & 1u) - low);
}
__device__ __noinline__ Field decode_raw_knots(PackedKnots column, unsigned pair, Field fx, Field fs,
    unsigned x, unsigned s, bool is_replay, bool is_pad) {
    if (is_pad) return column.at(column.active_rows);
    if (column.bytes >= 32 && x <= 4 && s <= 4) {
        const unsigned count = is_replay ? 4 : 2;
        const unsigned pattern = read_bit_group(reinterpret_cast<const unsigned *>(column.base), column.bytes - 32,
            count * pair, column.active_rows, count);
        if (!is_replay) return small_field(bit_pair(pattern, 0, x));
        const int low = bit_pair(pattern, 0, s), high = bit_pair(pattern, 2, s);
        return small_field(low + int(x) * (high - low));
    }
    if (!is_replay) {
        if (x < 2u) return column.at(2u * pair + x);
        const Field a = column.at(2u * pair);
        return a + (column.at(2u * pair + 1u) - a) * fx;
    }
    const unsigned r0 = 4u * pair;
    auto interp_s = [&](unsigned off) -> Field {
        if (s < 2u) return column.at(off + s);
        const Field a0 = column.at(off);
        return a0 + (column.at(off + 1u) - a0) * fs;
    };
    if (x < 2u) return interp_s(r0 + 2u * x);
    const Field p0 = interp_s(r0);
    const Field p1 = interp_s(r0 + 2u);
    return p0 + (p1 - p0) * fx;
}
RD_INLINE Field rd_raw(const RawView &v, unsigned col, unsigned pair,
    Field fx, Field fs, unsigned x, unsigned s, bool is_replay, bool is_pad) {
    if (is_replay && x >= 2u && pair < v.replay_pairs) {
        const size_t pitch = size_t(v.replay_width) * v.replay_pairs;
        const size_t offset = size_t(2 * (x - 2u)) * pitch + size_t(col) * v.replay_pairs + pair;
        return v.replay[offset] + fs * v.replay[offset + pitch];
    }
    unsigned bytes;
    const auto *base = v.col_base(col, bytes);
    return decode_raw_knots({base, bytes, v.active_rows}, pair, fx, fs, x, s, is_replay, is_pad);
}

// Keep the format-specific load in one device routine. The inlined row reader
// establishes the two row indices and the column base at the call site.
__device__ __noinline__ QuinticExt interpolate_limbs(const Field *base, unsigned stride,
    unsigned left, unsigned right, Field x) {
    QuinticExt value;
    if (left == right) {
        #pragma unroll
        for (unsigned i = 0; i < 5; ++i) value.bases[i] = base[i * stride + left];
    } else {
        #pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            const Field lo = base[i * stride + left];
            value.bases[i] = lo + x * (base[i * stride + right] - lo);
        }
    }
    return value;
}
__device__ __noinline__ QuinticExt interpolate_bits(BooleanFoldView view, FoldColumn col,
    unsigned left, unsigned right, Field x) {
    const auto lo = view.lookup<QuinticExt>(col, left);
    return left == right ? lo : lo + (view.lookup<QuinticExt>(col, right) - lo).mul_base(x);
}
RD_INLINE QuinticExt rd_ext(const FoldedView &v, unsigned col, unsigned pair,
    Field fx, unsigned x, bool is_pad) {
    unsigned left = is_pad ? v.active_rows : 2u * pair + (x == 1u);
    unsigned right = x < 2 || is_pad ? left : left + 1;
    if (v.padded) { left = min(left, v.active_rows); right = min(right, v.active_rows); }
    if (FOLDED_BITS && v.boolean.columns) {
        const auto entry = v.boolean.columns[col];
        if (entry.bits) return interpolate_bits(v.boolean, entry, left, right, fx);
        col = entry.dense;
    }
    return interpolate_limbs(v.ptr + size_t(col) * 5 * v.stride, v.stride, left, right, fx);
}

__device__ __noinline__ QuinticExt folded_slope(const FoldedView &v, unsigned col, unsigned pair) {
    const unsigned left = 2u * pair, right = left + 1u;
    if (FOLDED_BITS && v.boolean.columns) {
        const auto entry = v.boolean.columns[col];
        if (entry.bits) return v.boolean.lookup<QuinticExt>(entry, right) - v.boolean.lookup<QuinticExt>(entry, left);
        col = entry.dense;
    }
    const Field *base = v.ptr + size_t(col) * 5 * v.stride;
    QuinticExt value;
    #pragma unroll
    for (unsigned i = 0; i < 5; ++i)
        value.bases[i] = base[i * v.stride + right] - base[i * v.stride + left];
    return value;
}

template<class T> __device__ __forceinline__ T eval_first_raw(unsigned pair, T fx, Field fs, bool is_replay, bool is_pad) {
    if (is_pad || pair != 0u) return Field::zero();
    const T f0 = Field::one() - fx;
    return is_replay ? (Field::one() - fs) * f0 : f0;
}

template<class T> __device__ __forceinline__ T eval_last_raw(unsigned pair, unsigned total_pairs, T fx, Field fs, bool is_replay, bool is_pad) {
    if (is_pad || pair + 1u != total_pairs) return Field::zero();
    return is_replay ? fs * fx : fx;
}

template<class T> __device__ __forceinline__ T eval_index_raw(unsigned pair, T fx, Field fs, bool is_replay) {
    if (!is_replay) return Field::from_u32_dynamic(2u * pair) + fx;
    return Field::from_u32_dynamic(4u * pair) + fs + fx.dbl();
}

__device__ __forceinline__ QuinticExt eval_first_ext(const PositionalArgs &pos, unsigned pair, Field fx, bool is_pad) {
    if (is_pad || pair != 0u) return QuinticExt::zero();
    return pos.first_scale.mul_base(Field::one() - fx);
}

__device__ __forceinline__ QuinticExt eval_last_ext(const PositionalArgs &pos, unsigned pair, Field fx, bool is_pad) {
    if (is_pad || pair + 1u != pos.total_pairs) return QuinticExt::zero();
    return pos.last_scale.mul_base(fx);
}

__device__ __forceinline__ QuinticExt eval_index_ext(const PositionalArgs &pos, unsigned pair, Field fx) {
    const Field hi = Field::from_u32_dynamic((2u * pair) << pos.round_k);
    const Field cur = fx * Field::from_u32_dynamic(1u << pos.round_k);
    return pos.index_offset + (hi + cur);
}
