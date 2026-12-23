#pragma once
// Layouts follow the rv64-air numeric writers and CallRecords ABI.
namespace {
namespace call64 {
using Q = uint64_t;
struct Aligned {
    Q dst, src;
    U step, code, words[17];
};
struct Copy {
    Q src, dst;
    U step;
    uint16_t left, index;
    Q source[5], before[5], after[5];
};
template <int N, int Family> struct Fixed {
    Q dst, src;
    U step, mode;
    Q cells[N];
};
template <bool Short> struct Reverse { Copy value; };
static_assert(sizeof(Fixed<8, 5>) == 88 && sizeof(Fixed<10, 8>) == 104 &&
              sizeof(Fixed<20, 12>) == 184);
struct Permute {
    Q base;
    U step, count;
    Q before[26], after[26];
};
struct Sponge {
    Q src, dst;
    U step, prior, permutation, mode, length, count, reuse_previous, reuse_next;
    Q source[18], before[8], after[8], previous[25], input[17], output[25];
    uint16_t closed[5], delta, differs, has_successor;
};
static_assert(sizeof(Aligned) == 96 && sizeof(Sponge) == 872);

static_assert(sizeof(Copy) == 144 && alignof(Copy) == 8 && offsetof(Copy, src) == 0 && offsetof(Copy, dst) == 8 && offsetof(Copy, step) == 16 && offsetof(Copy, left) == 20 && offsetof(Copy, index) == 22 && offsetof(Copy, source) == 24 && offsetof(Copy, before) == 64 && offsetof(Copy, after) == 104);
static_assert(sizeof(Permute) == 432 && alignof(Permute) == 8 && offsetof(Permute, base) == 0 &&
              offsetof(Permute, step) == 8 && offsetof(Permute, count) == 12 &&
              offsetof(Permute, before) == 16 && offsetof(Permute, after) == 224);

template <typename T> struct Extended {
    T body;
    U upper_inverse[2];
};
__device__ AlignedAddress block_address(Q a, U *counts) {
    U low = uint16_t(a) >> 5;
    if (counts)
        count_hit(counts, slot(2048 + low, BitRange));
    return {low, uint16_t(a >> 16), uint16_t(a >> 32)};
}

template <typename T> __device__ Extended<T> aligned_row(const Aligned &r, U *counts) {
    Extended<T> result{};
    AlignedOperands args{};
    args.active = 1;
    word(args.step, r.step);
    args.dst = block_address(r.dst, counts);
    const bool unary = r.code == FixedIsZero;
    if (!unary) {
        args.src = block_address(r.src, counts);
        if (args.dst.block != args.src.block)
            args.disjoint = invert(difference(args.dst.block, args.src.block));
        else if (args.dst.mid != args.src.mid)
            result.upper_inverse[0] = invert(difference(args.dst.mid, args.src.mid));
        else
            result.upper_inverse[1] = invert(difference(args.dst.high, args.src.high));
    }
#pragma unroll
    for (U i = 0; i < 16; ++i) {
        args.x[i] = uint16_t(r.words[9 + i / 2] >> (16 * (i % 2)));
        args.y[i] = uint16_t(r.words[i / 2] >> (16 * (i % 2)));
        if (counts) {
            count_hit(counts, slot(args.x[i], U16Range));
            if (!unary)
                count_hit(counts, slot(args.y[i], U16Range));
        }
    }
    if constexpr (sizeof(T) == sizeof(AddSubCmpRow))
        result.body = add_sub_cmp_body(r.code, args, counts);
    else
        result.body = eq_is_zero_body(r.code, args);
    return result;
}

// Very wide controllers are written plane by plane to avoid a full
// per-thread row. A dedicated all-zero row backs every padding row.
struct Planes {
    U row;
    const Q *columns;
    uint8_t *data;
    U *counts;
    __device__ void put(U col, U x) const {
        const Q meta = columns[col];
        auto *base = data + (meta >> 2);
        switch (meta & 3) {
        case 0:
            base[row] = uint8_t(x);
            break;
        case 1:
            reinterpret_cast<uint16_t *>(base)[row] = uint16_t(x);
            break;
        case 2:
            reinterpret_cast<U *>(base)[row] = field::Field::from_u32_dynamic(x).val;
            break;
        }
    }
    __device__ void limbs(U col, Q x, U n, bool range = false) const {
        for (U j = 0; j < n; ++j) {
            U v = uint16_t(x >> (16 * j));
            put(col + j, v);
            if (range && counts)
                count_hit(counts, slot(v, U16Range));
        }
    }
    __device__ void bytes(U col, Q x, bool range) const {
        for (U i = 0; i < 8; i += 2) {
            U lo = uint8_t(x >> (8 * i)), hi = uint8_t(x >> (8 * i + 8));
            put(col + i, lo);
            put(col + i + 1, hi);
            if (range && counts)
                count_pair(counts, U8Range, lo, hi);
        }
    }
    __device__ void carry(U col, Q a, Q b) const {
        put(col, uint16_t(b) < uint16_t(a));
        put(col + 1, U(b) < U(a));
    }
    __device__ void addr(U col, Q a, U n) const {
        a &= ~Q(7);
        const U low = uint16_t(a) >> 3;
        put(col, low);
        limbs(col + 1, a >> 16, 2);
        for (U i = 0; i < n; ++i)
            carry(col + 3 + i * 2, a, a + 8 * (i + 1));
        if (counts)
            count_hit(counts, slot(8192 + low, BitRange));
    }
    __device__ void emit(const Permute &r) const {
        put(0, 1);
        limbs(1, r.step, 2);
        put(3, (r.base >> 2) & 1);
        addr(4, r.base, 25);
        for (U i = 0; i < 26; ++i) {
            limbs(57 + 4 * i, r.before[i], 4);
            bytes(161 + 8 * i, r.after[i], i < r.count);
        }
    }
    __device__ void side(U col, Q address, U len, const Q *values) const {
        addr(col, address, 4);
        for (U i = 0; i < 8; ++i)
            put(col + 11 + i, i == (address & 7));
        for (U i = 0; i < 5; ++i) {
            bool present = i * 8 < (address & 7) + len;
            put(col + 19 + i, present);
            bytes(col + 24 + 8 * i, values[i], present);
        }
    }
    __device__ void block(U col, Q a) const {
        const auto v = block_address(a, counts);
        put(col, v.block);
        put(col + 1, v.mid);
        put(col + 2, v.high);
    }
    // RV64 proves the first differing *unscaled* 16-bit address limb.
    __device__ void distinct(U col, Q a, Q b) const {
        bool found = false;
        for (U i = 0; i < 3; ++i) {
            const U x = uint16_t(a >> (16 * i)), y = uint16_t(b >> (16 * i));
            put(col + i, !found && x != y ? invert(difference(x, y)) : 0);
            found |= x != y;
        }
    }
    __device__ void header(U step, Q dst, Q src, bool memory = true) const {
        put(0, 1);
        limbs(1, step, 2);
        block(3, dst);
        if (memory) {
            block(6, src);
            distinct(9, dst, src);
        } else
            for (U i = 6; i < 12; ++i)
                put(i, 0);
    }
    __device__ void emit(const Fixed<8, 5> &r) const {
        header(r.step, r.dst, r.src);
        for (U i = 0; i < 8; ++i)
            limbs(12 + 4 * i, r.cells[i], 4);
    }
    __device__ static U get_byte(const Q *v, U i) { return uint8_t(v[i / 8] >> (8 * (i % 8))); }
    __device__ static U get_half(const Q *v, U i) { return uint16_t(v[i / 4] >> (16 * (i % 4))); }
    __device__ void emit(const Reverse<false> &input) const {
        const auto &r = input.value;
        put(0, 1);
        limbs(1, r.step, 2);
        side(3, r.src, 32, r.source);
        side(67, r.dst, 32, r.before);
        for (U i = 0; i < 5; ++i) {
            put(131 + i, i * 8 >= (r.dst & 7) && i * 8 + 8 <= (r.dst & 7) + 32);
            limbs(200 + 4 * i, r.after[i], 4);
        }
        for (U i = 0; i < 32; ++i) {
            const U v = get_byte(r.source, (r.src & 7) + i);
            put(136 + i, v);
            put(168 + 31 - i, difference(v, get_byte(r.before, (r.dst & 7) + 31 - i)));
        }
    }
    __device__ void emit(const Reverse<true> &input) const {
        const auto &r = input.value;
        for (U i = 0; i < 31; ++i) {
            put(i, i < r.left);
            put(100 + i, get_byte(r.source, (r.src & 7) + i));
        }
        limbs(31, r.step, 2);
        side(33, r.src, r.left, r.source);
        block(97, r.dst);
        for (U i = 0; i < 4; ++i)
            limbs(131 + 4 * i, r.after[i], 4);
    }
    __device__ void bits_range(U v, U bits) const {
        if (counts)
            count_hit(counts, slot((1u << bits) + v, BitRange));
    }
    // The low 256 bits require only the first 32 byte diagonals.
    __device__ static U product(const Q *x, U a, const Q *y, U b, U i) {
        U total = 0;
        for (U j = 0; j <= i; ++j)
            total += get_byte(x, a + j) * get_byte(y, b + i - j);
        return total;
    }
    template <int Family> __device__ void emit(const Fixed<10, Family> &r) const {
        constexpr bool small = Family == 9;
        const Q *y = r.cells, *x = y + 5;
        const U a = r.dst & 4, b = r.src & 4;
        put(0, 1);
        limbs(1, r.step, 2);
        addr(3, r.dst, 4);
        addr(14, r.src, 4);
        put(25, a != 0);
        put(26, b != 0);
        for (U i = 0; i < 5; ++i) {
            limbs(27 + 4 * i, x[i], 4);
            limbs(47 + 4 * i, y[i], 4);
        }
        bool lhs_scalar = false;
        if constexpr (small) {
            lhs_scalar = get_half(y, b / 2) > 1;
            for (U i = 1; i < 16; ++i)
                lhs_scalar |= get_half(y, b / 2 + i) != 0;
            put(135, lhs_scalar);
            put(136, lhs_scalar ? get_half(x, a / 2) : get_half(y, b / 2));
        }
        // Preserve the boundary halves for a 4-byte aligned destination.
        for (U i = 0; i < 4; ++i) {
            const U j = i < a / 2 ? i : 16 + i;
            put(67 + j, get_half(x, j));
        }
        U carry_in = 0;
        for (U i = 0; i < 16; ++i) {
            U result;
            if constexpr (small) {
                const U l = get_half(x, a / 2 + i), h = get_half(y, b / 2 + i);
                put(87 + i, l);
                put(103 + i, h);
                result = lhs_scalar ? h * get_half(x, a / 2) : l * get_half(y, b / 2);
                put(119 + i, result);
            } else {
                const U x0 = get_byte(x, a + 2 * i), x1 = get_byte(x, a + 2 * i + 1);
                const U y0 = get_byte(y, b + 2 * i), y1 = get_byte(y, b + 2 * i + 1);
                put(87 + 2 * i, x0);
                put(88 + 2 * i, x1);
                put(119 + 2 * i, y0);
                put(120 + 2 * i, y1);
                if (counts) {
                    count_pair(counts, U8Range, x0, x1);
                    count_pair(counts, U8Range, y0, y1);
                }
                const U total =
                    product(x, a, y, b, 2 * i) + 256 * product(x, a, y, b, 2 * i + 1) + carry_in;
                result = uint16_t(total);
                carry_in = total >> 16;
                put(151 + i, result);
                put(167 + i, carry_in);
                if (counts)
                    count_hit(counts, slot(result, U16Range));
                bits_range(carry_in, 13);
            }
            put(67 + a / 2 + i, result);
        }
    }
    // Whole-byte shifts omit the residual bit shift.
    template <int Family> __device__ void emit(const Fixed<8, Family> &r) const {
        constexpr bool small = Family == 11;
        const bool scalar = r.mode >= FixedShlImm;
        const bool left = r.mode == FixedShl || r.mode == FixedShlImm;
        header(r.step, r.dst, r.src, !scalar);
        limbs(12, r.src, 4);
        const Q *input = r.cells + 4;
        const U top = get_byte(input, 31), sign = top >> 7;
        const bool negative = r.mode == FixedSar && sign;
        const U lo = scalar ? U(r.src) : U(r.cells[0]);
        U high = uint8_t(lo >> 8);
        for (U i = 0; i < 16; ++i) {
            const U v = get_half(r.cells, i);
            put((small ? 39 : 48) + i, v);
            if (!scalar && counts)
                count_hit(counts, slot(v, U16Range));
            if (i && !scalar)
                high += v;
        }
        if (scalar)
            high += uint16_t(r.src >> 16) + uint16_t(r.src >> 32) + uint16_t(r.src >> 48);
        for (U i = 0; i < 5; ++i)
            put((small ? 17 : 16) + i, i == r.mode - FixedShl);
        put(small ? 16 : 22, high ? invert(high) : 0);
        put(small ? 22 : 21, high != 0);
        put(23, uint8_t(lo));
        put(24, uint8_t(lo >> 8));
        put(small ? 25 : 46, sign);
        put(small ? 26 : 47, negative);
        const U amount = high ? 256 : uint8_t(lo), bits = amount & 7, words = amount >> 5;
        for (U i = 0; i < 8; ++i)
            put((small ? 27 : 25) + i, !high && i == words);
        for (U i = 0; i < 4; ++i)
            put((small ? 35 : 33) + i, !high && i == ((amount >> 3) & 3));
        const U sh = left ? (8 - bits) & 7 : bits;
        if constexpr (small) {
            bits_range(uint8_t(lo), 8);
            bits_range(uint8_t(lo >> 8), 8);
            bits_range(top & 127, 7);
        } else {
            for (U i = 0; i < 8; ++i)
                put(37 + i, i == bits);
            put(45, sh);
            if (counts) {
                count_pair(counts, U8Range, uint8_t(lo), (top & 127) << 1);
                count_pair(counts, U8Range, uint8_t(lo >> 8), 0);
            }
        }
        const auto at = [&](int i) -> U {
            return unsigned(i) < 32 ? get_byte(input, i) : (i >= 32 && negative ? 255 : 0);
        };
        const auto shifted = [&](int i, int offset) -> U {
            const int j = left ? i - offset : i + offset;
            return left ? uint8_t((at(j) << bits) | (at(j - 1) >> (8 - bits)))
                        : uint8_t((at(j) >> bits) | (at(j + 1) << (8 - bits)));
        };
        for (U i = 0; i < 32; ++i) {
            const U v = at(i);
            put((small ? 55 : 64) + i, v);
            if constexpr (small) {
                if (counts && !(i & 1))
                    count_pair(counts, U8Range, v, at(i + 1));
            } else {
                put(96 + i, v >> sh);
                put(128 + i, v & ((1u << sh) - 1));
                if (counts)
                    count_pair(counts, ShrCarry, v, sh);
                put(160 + i, shifted(i, 0));
            }
            put((small ? 87 : 192) + i, high ? 0 : shifted(i, 4 * words));
            if (!(i & 1))
                put((small ? 119 : 224) + i / 2,
                    shifted(i, amount / 8) + 256 * shifted(i + 1, amount / 8));
        }
    }
    template <int Family> __device__ void emit(const Fixed<20, Family> &r) const {
        constexpr bool projected = Family == 13;
        const bool add = !projected && r.mode == FixedAddMod;
        const bool first = !projected || ((r.mode - 1) & 2);
        const bool rem = projected && ((r.mode - 1) & 1);
        const Q *x = r.cells, *y = x + 4, *m = y + 4, *q = m + 4, *z = q + 4;
        const Q *mod = add ? m : (first ? y : x), *dividend = first ? x : y;
        header(r.step, r.dst, r.src);
        for (U i = 0; i < 4; ++i) {
            bytes(12 + 8 * i, x[i], true);
            bytes(44 + 8 * i, y[i], true);
            bytes(76 + 8 * i, q[i], true);
            bytes(108 + 8 * i, z[i], true);
        }
        if constexpr (projected) {
            put(172, first);
            put(173, rem);
            for (U i = 0; i < 4; ++i)
                limbs(174 + 4 * i, rem ? z[i] : q[i], 4);
        } else {
            put(172, add);
            for (U i = 0; i < 4; ++i)
                bytes(173 + 8 * i, m[i], true);
            U value = uint16_t(r.dst) >> 6;
            if (add) {
                value = get_byte(m, 0);
                for (U i = 1; i < 32; ++i)
                    value += 2 * get_byte(m, i);
                value -= 2;
            }
            put(205, value);
            bits_range(value, 14);
            const Q base = add ? r.src : r.dst;
            block(206, base + 32);
            carry(209, base, base + 32);
            distinct(211, base + 32, add ? r.dst : r.src);
        }
        // Match the 16 low carries and highest differing limb in the division AIR.
        int incoming = 0;
        U index = 0;
        for (U i = 0; i < 16; ++i) {
            const int expected = get_half(dividend, i) + (add ? get_half(y, i) : 0);
            const int diagonal =
                product(q, 0, mod, 0, 2 * i) + 256 * product(q, 0, mod, 0, 2 * i + 1);
            const int z_i = get_half(z, i);
            incoming = (diagonal + z_i + incoming - expected) >> 16;
            put(140 + i, incoming + 1);
            bits_range(incoming + 1, 13);
            if (get_half(mod, i) != U(z_i))
                index = i;
        }
        const U delta = uint16_t(get_half(mod, index) - get_half(z, index) - 1);
        put(156, delta);
        if (counts)
            count_hit(counts, slot(delta, U16Range));
        for (U i = 1; i < 16; ++i)
            put(156 + i, i == index);
    }
    __device__ void link(U col, const Copy &r, U offset, bool active) const {
        if (!active) {
            for (U j = 0; j < 12; ++j)
                put(col + j, 0);
            return;
        }
        limbs(col, r.step, 2);
        put(col + 2, r.index + offset / 32);
        limbs(col + 3, (r.src & ~Q(7)) + offset, 3);
        limbs(col + 6, (r.dst & ~Q(7)) + offset, 3);
        put(col + 9, r.src & 7);
        put(col + 10, r.dst & 7);
        put(col + 11, r.left - offset);
    }
    __device__ void emit(const Copy &r) const {
        const U len = r.left > 32 ? 32 : r.left, rest = r.left - len;
        put(0, 1);
        limbs(1, r.step, 2);
        side(35, r.src, len, r.source);
        side(99, r.dst, len, r.before);
        for (U i = 0; i < 5; ++i) {
            put(163 + i, i * 8 >= (r.dst & 7) && i * 8 + 8 <= (r.dst & 7) + len);
            limbs(232 + 4 * i, r.after[i], 4);
        }
        for (U i = 0; i < 32; ++i) {
            U s = (r.src & 7) + i, d = (r.dst & 7) + i;
            U value = uint8_t(r.source[s / 8] >> (8 * (s % 8)));
            put(3 + i, i < len);
            put(168 + i, value);
            put(200 + i,
                i < len ? difference(value, uint8_t(r.before[d / 8] >> (8 * (d % 8)))) : 0);
        }
        put(252, r.index);
        put(253, !r.index);
        put(254, rest != 0);
        put(255, rest);
        if (counts) {
            count_pair(counts, U8Range, rest, 0);
            if (!r.index)
                count_pair(counts, U8Range, r.left - 1, 0);
        }
        link(256, r, 0, r.index != 0);
        link(268, r, 32, rest != 0);
    }
    __device__ void gap(U col, U diff, bool active) const {
        put(col, active ? uint16_t(diff) : 0);
        if (active && counts) {
            count_hit(counts, slot(uint16_t(diff), U16Range));
            count_hit(counts, slot(diff >> 16, U16Range));
        }
    }
    __device__ void emit(const Sponge &r) const {
        const bool more = r.mode == 1 || r.mode == 2;
        put(0, 1);
        for (U i = 0; i < 4; ++i)
            put(1 + i, r.mode == i);
        limbs(5, r.step, 2);
        limbs(7, r.prior, 2);
        limbs(9, r.permutation, 2);
        gap(11, r.step - r.prior - 1, r.mode >= 2);
        gap(12, r.step - r.permutation - 1, r.reuse_previous);
        put(13, r.reuse_previous);
        put(14, r.reuse_next);
        limbs(15, r.src, 4);
        if (r.length) {
            addr(19, r.src, 17);
            for (U i = 0; i < 8; ++i)
                put(56 + i, (r.src & 7) == i);
            U tail = 8 * r.count - r.length - (r.src & 7);
            for (U j = 0; j < 3; ++j)
                put(64 + j, (tail >> j) & 1);
        } else
            for (U j = 19; j < 67; ++j)
                put(j, 0);
        for (U i = 0; i < 18; ++i) {
            put(67 + i, i < r.count);
            bytes(85 + i * 8, r.source[i], i < r.count);
        }
        for (U i = 0; i < 136; ++i) {
            const U shift = 8 * (i % 8);
            U prev = uint8_t(r.previous[i / 8] >> shift), in = uint8_t(r.input[i / 8] >> shift);
            put(229 + i, i < r.length);
            put(365 + i, prev ^ in);
            put(587 + i, prev);
            put(755 + i, in);
            if (counts)
                count_pair(counts, XorByte, prev, prev ^ in);
        }
        addr(501, r.dst, 0);
        put(504, (r.dst >> 2) & 1);
        for (U i = 0; i < 8; ++i) {
            const Q address = (r.dst + 4 * i) & ~Q(7);
            carry(505 + 10 * i, r.dst & ~Q(7), address);
            limbs(507 + 10 * i, r.before[i], 4);
            limbs(511 + 10 * i, r.after[i], 4);
            limbs(723 + 4 * i, r.previous[17 + i], 4);
            if (i == 7 && more && counts)
                for (U j = 0; j < 3; ++j)
                    count_hit(counts, slot(uint16_t(address >> (16 * j)), U16Range));
        }
        limbs(585, more ? Q(r.step) : r.output[0], 2);
        for (U i = 0; i < 25; ++i)
            bytes(891 + 8 * i, r.output[i], true);
        for (U i = 0; i < 5; ++i) {
            put(1091 + i, r.closed[i]);
            put(1097 + i, r.differs == i);
        }
        put(1096, r.delta);
        put(1102, r.has_successor);
        if (counts && r.mode < 2)
            count_hit(counts, slot(r.delta, U16Range));
    }
};

template <class T>
__global__ void write(const T *records, U n, U width, const Q *columns, uint8_t *data, U *counts) {
    U row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row > n)
        return;
    Planes out{row, columns, data, counts};
    if (row == n) {
        for (U i = 0; i < width; ++i)
            out.put(i, 0);
    } else {
        out.emit(records[row]);
    }
}
} // namespace call64
} // namespace

extern "C" cudaError_t native_calls_expand64(const void *raw, U n, U family, U width,
                                             const uint64_t *columns, uint8_t *data, U *counts,
                                             cudaStream_t stream) {
    using namespace call64;
    const U grid = tiles(n + 1);
    if (family == 0 && width == 98) {
        expand_fixed256<aligned_row<AddSubCmpRow>><<<grid, BLOCK, 0, stream>>>(
            static_cast<const Aligned *>(raw), n, columns, data, counts);
    } else if (family == 1 && width == 64) {
        expand_fixed256<aligned_row<EqIsZeroRow>><<<grid, BLOCK, 0, stream>>>(
            static_cast<const Aligned *>(raw), n, columns, data, counts);
    } else if (family == 2 && width == 280) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Copy *>(raw), n, width, columns,
                                                  data, counts);
    } else if (family == 3 && width == 369) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Permute *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 4 && width == 1103) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Sponge *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 5 && width == 44) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<8, 5> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 6 && width == 220) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Reverse<false> *>(raw), n,
                                                  width, columns, data, counts);
    } else if (family == 7 && width == 147) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Reverse<true> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 8 && width == 183) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<10, 8> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 9 && width == 137) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<10, 9> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 10 && width == 240) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<8, 10> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 11 && width == 135) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<8, 11> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 12 && width == 214) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<20, 12> *>(raw), n, width,
                                                  columns, data, counts);
    } else if (family == 13 && width == 190) {
        call64::write<<<grid, BLOCK, 0, stream>>>(static_cast<const Fixed<20, 13> *>(raw), n, width,
                                                  columns, data, counts);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
