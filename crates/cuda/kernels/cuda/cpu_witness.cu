#include "field.cuh"
#include "native_byte_counts.cuh"
#include <cuda_runtime.h>
#include <stdint.h>

namespace
{
using U = uint32_t;
using namespace native_byte;

constexpr U BLOCK = 256;
constexpr U P = field_config::P;

struct Spec
{
    U pc_base, end_pc, first_step, end_step, u256_code, full;
};
static_assert(sizeof(Spec) == 24);

struct ByteSlot
{
    U active, a1, b, c;
};

__device__ void word(U (&dest)[2], U w)
{
    dest[0] = uint16_t(w);
    dest[1] = w >> 16;
}

__device__ void count_hit(U *counts, U slot)
{
    const U same = __match_any_sync(__activemask(), slot);
    if ((threadIdx.x & 31) == U(__ffs(same) - 1))
    {
        atomicAdd(counts + slot, __popc(same));
    }
}

__device__ void count_byte(U *counts, ByteSlot slot, U opcode)
{
    if (!slot.active)
        return;
    const U row = opcode == U16Range   ? slot.a1
                  : opcode == BitRange ? (1u << slot.b) + slot.a1
                                       : slot.b * 256 + slot.c;
    count_hit(counts, native_byte::slot(row, opcode));
}

__device__ U multiply(U a, U b) { return uint64_t(a) * b % P; }

__device__ U invert(U b)
{
    U r = 1;
    for (U exponent = P - 2; exponent; exponent >>= 1)
    {
        if (exponent & 1)
            r = multiply(r, b);
        b = multiply(b, b);
    }
    return r;
}

__device__ U difference(U a, U b) { return a >= b ? a - b : P - (b - a); }

// One inversion for both denominator columns of all 32 lanes.
__device__ void invert_pair(U &a, U &b)
{
    constexpr U full = 0xffffffffu;
    if (!__any_sync(full, a > 1 || b > 1))
        return;
    const U lane = threadIdx.x & 31;
    const U left_value = a ? a : 1;
    const U right_value = b ? b : 1;
    U left = multiply(left_value, right_value);
    U right = left;
#pragma unroll
    for (int d = 1; d < 32; d *= 2)
    {
        const U earlier = __shfl_up_sync(full, left, d);
        const U later = __shfl_down_sync(full, right, d);
        if (lane >= U(d))
            left = multiply(left, earlier);
        if (lane + U(d) < 32)
            right = multiply(right, later);
    }
    U prefix = __shfl_up_sync(full, left, 1);
    U suffix = __shfl_down_sync(full, right, 1);
    if (lane == 0)
        prefix = 1;
    if (lane == 31)
        suffix = 1;
    const U inv_total = __shfl_sync(full, lane == 31 ? invert(left) : 0, 31);
    const U inv_pair = multiply(inv_total, multiply(prefix, suffix));
    a = a ? multiply(inv_pair, right_value) : 0;
    b = b ? multiply(inv_pair, left_value) : 0;
}

__device__ void count_pair(U *counts, U opcode, U b, U c) { count_hit(counts, slot(b * 256 + c, opcode)); }

// Match the compact column projection in rv64_air::cpu::row::full_source.
__device__ constexpr U full_source(U col)
{
    switch (col)
    {
    case 0: return 96;
    case 1: return 97;
    case 2: return 101;
    case 3: return 88;
    case 6:
    case 7:
    case 8:
    case 9: return col + 83;
    case 10: return 80;
    case 12: return 81;
    case 13: return 82;
    case 22: return 83;
    case 24: return 84;
    case 25: return 85;
    case 36: return 86;
    case 37: return 87;
    case 54: return 93;
    case 55: return 94;
    case 57: return 95;
    default: return col;
    }
}

template <bool Full = false, bool Padding = false, typename Cells>
__device__ void pack(U row, const Cells &value, const uint64_t *columns, uint8_t *output,
                     U active = 0xffffffffu)
{
    constexpr U width = Full ? 80 : sizeof(Cells) / sizeof(U);
    const U *values = reinterpret_cast<const U *>(&value);
#pragma unroll
    for (U col = 0; col < width; ++col)
    {
        const U source = Full ? full_source(col) : col;
        const uint64_t encoded = columns[col];
        uint8_t *base = output + (encoded >> 2);
        if ((encoded & 3) == 0)
            base[row] = values[source];
        else if ((encoded & 3) == 1)
            reinterpret_cast<uint16_t *>(base)[row] = values[source];
        else if ((encoded & 3) == 2)
            reinterpret_cast<U *>(base)[row] = field::Field::from_u32_dynamic(values[source]).val;
        else
        {
            U *word = reinterpret_cast<U *>(base) + row / 32;
            if constexpr (Padding)
            {
                // The prior kernel wrote the partial word, including zero tail bits.
                if ((row & 31) == 0)
                    *word = values[source];
                else if (values[source])
                    *word |= 1u << (row & 31);
            }
            else
            {
                const U mask = __ballot_sync(active, values[source] != 0);
                if ((row & 31) == 0)
                    *word = mask;
            }
        }
    }
}

enum : U
{
    FixedAdd = 0x137,
    FixedReverseSub = 0x138,
    FixedGt = 0x13a,
    FixedSlt = 0x13b,
    FixedSgt = 0x13c,
    FixedIsZero = 0x13e,
    FixedAddMod = 0x144,
    FixedShl = 0x145,
    FixedSar = 0x147,
    FixedShlImm = 0x148,
};

struct AlignedAddress
{
    U block, mid, high;
};
struct AlignedOperands
{
    U active, step[2];
    AlignedAddress dst, src;
    U disjoint, x[16], y[16];
};
struct AddSubCmpRow
{
    AlignedOperands operands;
    U difference[16], carry[16], output[16], sub, compare, forward, signed_cmp, sign[2];
};
struct EqIsZeroRow
{
    AlignedOperands operands;
    U unary, result, select[16], difference, inverse;
};
static_assert(sizeof(AlignedOperands) == 42 * sizeof(U));
static_assert(sizeof(AddSubCmpRow) == 96 * sizeof(U));
static_assert(sizeof(EqIsZeroRow) == 62 * sizeof(U));

__device__ AddSubCmpRow add_sub_cmp_body(U op, AlignedOperands operands, U *counts)
{
    AddSubCmpRow row{};
    row.operands = operands;
    const bool signed_cmp = op == FixedSlt || op == FixedSgt;
    const bool forward = op == FixedGt || op == FixedSgt;
    const bool arithmetic = op == FixedAdd || op == FixedReverseSub;
    row.sub = op == FixedReverseSub;
    row.compare = !arithmetic;
    row.forward = forward;
    row.signed_cmp = signed_cmp;
    if (signed_cmp)
    {
        row.sign[0] = row.operands.x[15] >> 15;
        row.sign[1] = row.operands.y[15] >> 15;
        const U low_x = row.operands.x[15] & 0x7fff;
        const U low_y = row.operands.y[15] & 0x7fff;
        if (counts)
        {
            count_hit(counts, slot((1u << 15) + low_x, BitRange));
            count_hit(counts, slot((1u << 15) + low_y, BitRange));
        }
    }
    int carry = 0;
#pragma unroll
    for (U i = 0; i < 16; ++i)
    {
        const U mask = signed_cmp && i == 15 ? 0x8000 : 0;
        const int a = row.operands.x[i] ^ mask, b = row.operands.y[i] ^ mask;
        const int total = op == FixedAdd ? a + b + carry : (forward ? a - b : b - a) - carry;
        row.difference[i] = uint16_t(total);
        carry = total < 0 || total >= 65536;
        row.carry[i] = carry;
        if (arithmetic)
            row.output[i] = row.difference[i];
        if (counts)
            count_hit(counts, slot(row.difference[i], U16Range));
    }
    if (!arithmetic)
        row.output[0] = carry;
    return row;
}

__device__ EqIsZeroRow eq_is_zero_body(U code, AlignedOperands operands)
{
    EqIsZeroRow row{};
    row.unary = code == FixedIsZero;
    row.operands = operands;
#pragma unroll
    for (U i = 0; i < 16; ++i)
    {
        const U x = row.operands.x[i], y = row.operands.y[i];
        if (!row.difference && x != y)
        {
            row.select[i] = 1;
            row.difference = difference(x, y);
        }
    }
    row.result = row.difference == 0;
    if (row.difference)
        row.inverse = invert(row.difference);
    return row;
}

template <auto MakeRow, typename Record>
__global__ void expand_fixed256(const Record *records, U count, const uint64_t *columns, uint8_t *output,
                                U *counts)
{
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i > count)
        return;
    using Cells = decltype(MakeRow(Record{}, nullptr));
    const Cells row = i == count ? Cells{} : MakeRow(records[i], counts);
    pack(i, row, columns, output);
}

template <typename Cell> __global__ void static_column(const U *counts, U length, Cell *out, U *present)
{
    const U row = blockIdx.x * blockDim.x + threadIdx.x;
    const U count = row < length ? counts[row] : 0;
    if (row <= length)
    {
        if constexpr (sizeof(Cell) == 1)
            out[row] = count;
        else
            out[row] = field::Field::from_u32_dynamic(count).val;
    }
    if (__syncthreads_or(count != 0) && threadIdx.x == 0)
        atomicOr(present, 1u);
}

constexpr U tiles(U n) { return (n + BLOCK - 1) / BLOCK; }
} // namespace

extern "C" cudaError_t native_static_column(const U *counts, U length, bool image, uint8_t *output,
                                            U *present, cudaStream_t stream)
{
    if (image)
        static_column<<<tiles(length + 1), BLOCK, 0, stream>>>(counts, length, output, present);
    else
        static_column<<<tiles(length + 1), BLOCK, 0, stream>>>(counts, length, reinterpret_cast<U *>(output),
                                                               present);
    return cudaGetLastError();
}

// Column order follows the Cpu and CpuFull layouts in rv64-air/src/cpu/row.rs.
namespace packet64
{
using D = uint64_t;
struct Step
{
    U pc_and_micro, step;
    D lhs, rhs_or_before, old;
};
struct Instruction
{
    D b, c;
    U target, ports, flags, bus;
};
struct Port
{
    U high[4], middle[3], low, value[4];
};
struct Cpu
{
    U fetch, previous, micro, more, pc, next_pc, step[2], next_step[2];
    Port reads[3];
    U write, after[4], target, b[2], c[2], fill_b, fill_c;
    U cmp, branch, fixed, jalr, ext, ecall, sub, sign, eq, bus, narrow;
    U mem, store, byte, half, dbl, sign_cmp, numeric;
    U effect[13], scratch[7];
    ByteSlot a, z;
};
static_assert(sizeof(Step) == 32 && sizeof(Instruction) == 32);
static_assert(sizeof(Cpu) == 104 * sizeof(U) && offsetof(Cpu, a) == 96 * sizeof(U));
static_assert(offsetof(Cpu, effect) == 76 * sizeof(U) && offsetof(Cpu, scratch) == 89 * sizeof(U));

__device__ U limb(D value, U index) { return uint16_t(value >> (16 * index)); }

__device__ void limbs(U *out, D value)
{
#pragma unroll
    for (U j = 0; j < 4; ++j)
        out[j] = limb(value, j);
}

__device__ void port(Port &read, U packed, D value)
{
    const U id = packed & 31;
    read.high[0] = (packed & 32) && id < 16;
    read.high[1] = (packed & 32) && id >= 16;
#pragma unroll
    for (U j = 0; j < 3; ++j)
        read.middle[j] = (id >> (3 - j)) & 1;
    read.low = id & 1;
    limbs(read.value, value);
}

__device__ void decode(Cpu &r, Instruction ins)
{
    r.fetch = r.pc;
    r.target = ins.target;
    word(r.b, U(ins.b));
    word(r.c, U(ins.c));
    r.fill_b = (ins.b >> 32) != 0;
    r.fill_c = (ins.c >> 32) != 0;
    r.bus = ins.bus;
    const U flags = ins.flags;
    r.cmp = flags & 1;
    r.branch = flags >> 1 & 1;
    r.fixed = flags >> 2 & 1;
    r.jalr = flags >> 3 & 1;
    r.ext = flags >> 4 & 1;
    r.ecall = flags >> 5 & 1;
    r.sub = flags >> 6 & 1;
    r.sign = flags >> 7 & 1;
    r.eq = flags >> 8 & 1;
    r.narrow = flags >> 9 & 1;
    r.mem = flags >> 10 & 1;
    r.store = flags >> 11 & 1;
    r.byte = flags >> 12 & 1;
    r.half = flags >> 13 & 1;
    r.dbl = flags >> 14 & 1;
    r.write = flags >> 15 & 1;
}

__device__ void compare_words(Cpu &r, D lhs, D rhs, U *bytes)
{
    U x = limb(lhs, 0), y = limb(rhs, 0);
#pragma unroll
    for (U i = 0; i < 4; ++i)
    {
        const U a = limb(lhs, i), b = limb(rhs, i);
        r.scratch[i] = difference(a, b);
        if (i == 0)
            r.effect[0] = a == b;
        else
            r.scratch[3 + i] = a == b;
        if (a != b)
        {
            x = a;
            y = b;
        }
    }
    r.effect[2] = x;
    r.effect[3] = y;
    r.effect[5] = (lhs >> 32) == (rhs >> 32);
    r.effect[6] = (lhs >> 16) == (rhs >> 16);
    r.effect[11] = lhs == rhs;
    const bool lt = r.sign ? int64_t(lhs) < int64_t(rhs) : lhs < rhs;
    r.effect[12] = r.branch && ((r.eq ? lhs == rhs : lt) ^ r.sub);
    if (r.eq)
        return;
    r.effect[4] = lt;
    if (r.sign && (lhs >> 48) != (rhs >> 48))
    {
        const U lo = lt ? x : y, hi = lt ? y : x;
        r.sign_cmp = 1;
        r.effect[7] = lo >> 15;
        r.effect[8] = hi >> 15;
        r.effect[9] = lo;
        r.effect[10] = hi;
        r.a = {1, lo >= 32768 ? lo - 32768 : hi, 15, 0};
        r.z = {1, (lo ^ hi) & 32768 ? hi : hi - lo - 1, 15, 0};
        if (bytes)
        {
            count_byte(bytes, r.a, BitRange);
            count_byte(bytes, r.z, BitRange);
        }
    }
    else
    {
        r.a = {1, lt ? y - x - 1 : x - y, 0, 0};
        if (bytes)
            count_byte(bytes, r.a, U16Range);
    }
}

__device__ void cell(Cpu &r, D address, D saved, D source, U *bytes)
{
    const U offset = U(address) & 7, shift = 8 * offset;
    const D before = r.store && r.dbl ? 0 : saved;
    D after = before;
    if (r.store)
    {
        const D mask = r.dbl ? ~D(0) : r.byte ? 255u : r.half ? 65535u : 0xffffffffu;
        after = (before & ~(mask << shift)) | ((source & mask) << shift);
    }
    r.scratch[4] = offset >> 1 & 1;
    r.scratch[5] = offset >> 2;
    r.effect[1] = uint16_t(address) & ~7u;
    r.effect[2] = limb(address, 1);
    r.effect[3] = limb(address, 2);
    r.effect[4] = r.store * (1 + r.dbl);
    limbs(r.effect + 5, before);
    limbs(r.effect + 9, after);
    if (r.dbl)
        return;
    if (r.byte || r.half)
        r.scratch[6] = offset >= 6;
    if (r.byte)
    {
        r.a = {1, uint8_t(before >> shift), 8, 0};
        r.z = {1, uint8_t(before >> (8 * (offset ^ 1))), 8, 0};
        if (bytes)
        {
            count_byte(bytes, r.a, BitRange);
            count_byte(bytes, r.z, BitRange);
        }
    }
    else
    {
        if (!r.half)
            r.scratch[6] = limb(after, offset / 2);
        const U high = limb(after, offset / 2 + !r.half);
        if (r.sign && !r.store)
        {
            r.a = {1, high & 32767, 15, 0};
            r.z.a1 = high >> 15;
            if (bytes)
                count_byte(bytes, r.a, BitRange);
        }
        else
            r.a.a1 = high;
    }
}

__device__ D sext32(U x) { return D(int64_t(int32_t(x))); }

// Unsigned magnitudes keep MIN / -1 well-defined, including the W forms.
template <class T> __device__ T quotient_or_remainder(T x, T y, bool signed_op, bool rem)
{
    if (!y)
        return rem ? x : ~T(0);
    const bool nx = signed_op && (x >> (8 * sizeof(T) - 1));
    const bool ny = signed_op && (y >> (8 * sizeof(T) - 1));
    const T a = nx ? -x : x, b = ny ? -y : y;
    const T q = a / b;
    const T magnitude = rem ? a - q * b : q;
    return (rem ? nx : nx != ny) ? -magnitude : magnitude;
}

// The external bus carries the RV64 opcode. The ALU writer counts the byte lookups.
__device__ D external_result(U op, D x, D y)
{
    switch (op)
    {
    case 2: return x ^ y;
    case 3: return x | y;
    case 4: return x & y;
    case 5: return x << (y & 63);
    case 6: return x >> (y & 63);
    case 7: return D(int64_t(x) >> (y & 63));
    case 10: return x * y;
    case 11: return D(__mul64hi(int64_t(x), int64_t(y)));
    case 12: return __umul64hi(x, y);
    case 13: return __umul64hi(x, y) - ((x >> 63) ? y : 0);
    case 14:
    case 15:
    case 16:
    case 17: return quotient_or_remainder(x, y, !(op & 1), op >= 16);
    case 41: return sext32(U(x) << (y & 31));
    case 42: return sext32(U(x) >> (y & 31));
    case 43: return sext32(U(int32_t(x) >> (y & 31)));
    case 44: return sext32(U(x) * U(y));
    case 47:
    case 48:
    case 49:
    case 50: return sext32(quotient_or_remainder(U(x), U(y), op & 1, op >= 49));
    default: __trap(); return 0;
    }
}

template <bool Full> __device__ D arithmetic(Cpu &r, D lhs, D rhs, const Step &input, U *bytes)
{
    const D out = r.sub ? lhs - rhs : lhs + rhs;
    U carry = 0;
#pragma unroll
    for (U j = 0; j < 4; ++j)
    {
        const U x = limb(lhs, j), y = limb(rhs, j);
        carry = r.sub ? x < y + carry : x + y + carry >= 65536;
        if (!r.narrow || j < 2)
            r.scratch[j] = carry;
    }
    if (r.mem)
    {
        const D saved = input.rhs_or_before;
        cell(r, out, saved, input.old, bytes);
        if (r.store)
            return input.old;
        const D v = saved >> (8 * (U(out) & 7));
        if (r.dbl)
            return v;
        if (r.byte)
            return r.sign ? D(int8_t(v)) : uint8_t(v);
        if (r.half)
            return r.sign ? D(int16_t(v)) : uint16_t(v);
        return r.sign ? sext32(U(v)) : U(v);
    }
    const U low = limb(out, 0), high = limb(out, 1);
    r.a = {1, low, 0, 0};
    r.z = {1, high, 0, 0};
    if (r.jalr)
    {
        r.scratch[4] = low & 1;
        r.a = {1, low >> 2, 14, 0};
    }
    else if (r.narrow)
    {
        r.scratch[4] = high >> 15;
        r.z = {1, high & 32767, 15, 0};
    }
    else
    {
        r.effect[0] = limb(out, 2);
        r.effect[1] = limb(out, 3);
        if (!Full && bytes)
        {
            count_hit(bytes, slot(r.effect[0], U16Range));
            count_hit(bytes, slot(r.effect[1], U16Range));
        }
    }
    if (bytes)
    {
        count_byte(bytes, r.a, r.jalr ? BitRange : U16Range);
        count_byte(bytes, r.z, r.narrow ? BitRange : U16Range);
    }
    if (r.jalr)
        return (D(r.pc) + 1) * 4;
    return r.narrow ? sext32(U(out)) : out;
}

template <bool Full>
__global__ void cpu_rows(const Step *records, U n, const Instruction *rom, Spec spec,
                         const D *columns, uint8_t *data, U *program, U *bytes)
{
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    Cpu r{};
    if (i < n)
    {
        const Step input = records[i];
        r.pc = input.pc_and_micro >> 2;
        r.previous = 1;
        if constexpr (!Full)
        {
            r.micro = input.pc_and_micro & 1;
            word(r.step, input.step);
            if (bytes)
                count_hit(bytes, slot(uint16_t(input.step), U16Range));
        }
        if (r.micro)
        {
            r.next_pc = r.pc + 1;
            port(r.reads[0], 32 + 12, input.lhs);
            port(r.reads[1], 32 + 13, input.rhs_or_before);
            limbs(r.effect, input.lhs);
            limbs(r.effect + 4, input.rhs_or_before);
        }
        else
        {
            const U index = r.pc - (spec.pc_base >> 2);
            const Instruction ins = rom[index];
            decode(r, ins);
            if (program)
                count_hit(program, index);
            const D x = ins.ports & 32 ? input.lhs : ins.b;
            const D y = ins.ports & (32 << 6) ? input.rhs_or_before : ins.c;
            const D old = r.ecall ? U(input.old) : input.old;
            port(r.reads[0], ins.ports | 32, ins.ports & 32 ? x : 0);
            port(r.reads[1], (ins.ports >> 6) | 32, ins.ports & (32 << 6) ? y : 0);
            port(r.reads[2], ins.ports >> 12, old);
            D result;
            r.next_pc = i + 1 < n ? records[i + 1].pc_and_micro >> 2 : spec.end_pc >> 2;
            if (r.cmp || r.branch)
            {
                compare_words(r, r.branch ? old : x, r.branch ? x : y, bytes);
                result = r.branch ? old : r.effect[4];
            }
            else if (r.ext || r.ecall)
            {
                const U code = r.ecall ? uint16_t(old) : ins.target;
                // HINT_LEN (0xf0) is the only ECALL that changes x5.
                result =
                    r.ecall
                        ? (old == 0xf0 ? sext32(U(input.old >> 32)) : old)
                        : (ins.bus == 23
                               ? (code == 1 ? D(int8_t(input.rhs_or_before >> (8 * (U(x + y) & 7))))
                                            : old)
                               : external_result(code, x, y));
                r.effect[0] = code;
                limbs(r.effect + 1, x);
                limbs(r.effect + 5, y);
                limbs(r.effect + 9, result);
                if (r.ecall)
                {
                    r.numeric = code >> 8;
                    r.more = code == spec.u256_code;
                    r.scratch[0] = code;
                    r.scratch[1] = difference(code, spec.u256_code);
                    r.scratch[4] = code == 0;
                    r.a = {1, uint8_t(code), 8, 0};
                    if (bytes)
                        count_byte(bytes, r.a, BitRange);
                }
            }
            else if (r.fixed)
            {
                // A copy reads its real left register. Static constants
                // have either an immediate left operand or an x0 read.
                result = ins.b + (ins.ports & 32 ? input.lhs : 0) + (D(r.sign) << 32);
            }
            else
            {
                result = arithmetic<Full>(r, x, y, input, bytes);
            }
            // Branch/store rows carry their old register even without a write.
            // x0 is always zero, including on discarded ALU, load and jump results.
            limbs(r.after, r.write ? result : old);
        }
        if constexpr (!Full)
            word(r.next_step, input.step + !r.more);
    }
    // Non-comparison rows put only 0/1 carries or ECALL denominators here.
    invert_pair(r.scratch[0], r.scratch[1]);
    invert_pair(r.scratch[2], r.scratch[3]);
    if constexpr (Full)
    {
        // Only real primary rows enter this layout. Transform after using
        // the original selectors for the instruction and Byte counts.
        r.ext = r.ext + r.mem + r.ecall;
        r.fixed = 1 - r.fixed - r.cmp - r.branch - r.jalr - r.ext;
    }
    else
    {
        // Ordinary column 60 stores the add family after executing the
        // instruction. Micro rows have no old port. Padding stays zero.
        const U primary = r.reads[2].high[0] + r.reads[2].high[1];
        r.fixed = primary - r.fixed - r.cmp - r.branch - r.jalr - r.ext - r.mem - r.ecall;
    }
    const U active = __ballot_sync(0xffffffffu, i < n);
    if (i < n)
        pack<Full>(i, r, columns, data, active);
}

__global__ void cpu_tail(U n, Spec spec, const D *columns, uint8_t *data)
{
    Cpu r{};
    r.pc = r.next_pc = spec.end_pc >> 2;
    word(r.step, spec.end_step);
    word(r.next_step, spec.end_step);
    r.previous = 1;
    pack<false, true>(n, r, columns, data);
    r.previous = 0;
    pack<false, true>(n + 1, r, columns, data);
}
} // namespace packet64

extern "C" cudaError_t native_cpu_expand64(const packet64::Step *records, U n,
                                           const packet64::Instruction *rom, Spec spec,
                                           const uint64_t *columns, uint8_t *data, U *program,
                                           U *bytes, bool padded, cudaStream_t stream)
{
    if (spec.full)
    {
        packet64::cpu_rows<true>
            <<<tiles(n), BLOCK, 0, stream>>>(records, n, rom, spec, columns, data, program, bytes);
        return cudaGetLastError();
    }
    packet64::cpu_rows<false>
        <<<tiles(n), BLOCK, 0, stream>>>(records, n, rom, spec, columns, data, program, bytes);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess || !padded)
        return status;
    packet64::cpu_tail<<<1, 1, 0, stream>>>(n, spec, columns, data);
    return cudaGetLastError();
}

// Each AluFamily writes the column layout of its matching AIR in rv64-air/src/alu.
namespace packet64
{
struct Operation
{
    U step, op;
    D lhs, rhs;
};
struct Logic
{
    U active, step[2], opcode, a[8], b[8], c[8];
};
struct Direction
{
    U split[17], left[4], right[4], left_w[2], right_w[2], sra, sra_w;
};
struct Shift
{
    U active, step[2], b[4], right[4], q, sign_low, neg, result_sign;
    U quotient[4], remainder[4], result[4];
};
struct Product
{
    U step[2], op[5], x[8], y[8], result[4], other[4], carry[8], x_msb, y_msb;
};
struct Division
{
    U active, step[2], op[8], x[4], y[4], x_msb[2], y_msb[2], x_neg, y_neg;
    U dividend[4], divisor[8], abs_carry[2][3], quotient[8], remainder[4], carry[7];
    U inverse, zero, nonzero, div_zero, negative, result[4], result_carry[4], delta, flags[3], sign;
};
static_assert(sizeof(Operation) == 24);
static_assert(sizeof(Logic) == 28 * sizeof(U) && sizeof(Product) == 41 * sizeof(U));
static_assert(sizeof(Direction) == 31 * sizeof(U) && sizeof(Shift) == 27 * sizeof(U));
static_assert(sizeof(Division) == 80 * sizeof(U) && offsetof(Division, inverse) == 62 * sizeof(U));

__device__ void range(U *counts, U value, U bits = 16)
{
    if (counts)
        count_hit(counts,
                  bits == 16 ? slot(value, U16Range) : slot((1u << bits) + value, BitRange));
}

__device__ void octets(U *out, D value, U *counts)
{
#pragma unroll
    for (U i = 0; i < 8; ++i)
        out[i] = uint8_t(value >> (8 * i));
    if (counts)
    {
#pragma unroll
        for (U i = 0; i < 8; i += 2)
            count_pair(counts, U8Range, out[i], out[i + 1]);
    }
}

__device__ Logic logic(Operation input, U *counts)
{
    Logic row{};
    row.active = 1;
    row.opcode = input.op;
    const D result = input.op == XorByte  ? input.lhs ^ input.rhs
                     : input.op == OrByte ? input.lhs | input.rhs
                                          : input.lhs & input.rhs;
    octets(row.a, result, nullptr);
    octets(row.b, input.lhs, nullptr);
    octets(row.c, input.rhs, nullptr);
    if (counts)
    {
#pragma unroll
        for (U k = 0; k < 8; ++k)
            count_pair(counts, input.op, row.b[k], row.c[k]);
    }
    return row;
}

__global__ void shifts(const Operation *records, U n, const D *columns, uint8_t *out, U *counts)
{
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    const U row = i / 4, lane = i % 4;
    if (row > n / 4)
        return;
    Shift value{};
    Direction head{};
    if (i < n)
    {
        const Operation input = records[i];
        // The replay bucket writer fills only the suffix of a partial row with PADDING.
        if (input.op != 0xffffffffu)
        {
            const bool narrow = input.op >= 3, left = input.op % 3 == 0, sign = input.op % 3 == 2;
            const U amount = U(input.rhs) & (narrow ? 31 : 63);
            const U whole = amount / 16, split = left ? 16 - amount % 16 : amount % 16;
            if (!lane)
            {
                head.split[split] = 1;
                if (narrow)
                {
                    if (left)
                        head.left_w[whole] = 1;
                    else
                        head.right_w[whole] = 1;
                    head.sra_w = sign;
                }
                else
                {
                    if (left)
                        head.left[whole] = 1;
                    else
                        head.right[whole] = 1;
                    head.sra = sign;
                }
            }
            value.active = 1;
            word(value.step, input.step);
            limbs(value.b, input.lhs);
            limbs(value.right, input.rhs);
            value.q = uint16_t(input.rhs) >> (narrow ? 5 : 6);
            range(counts, value.q, narrow ? 11 : 10);
            const U top = sign ? limb(input.lhs, narrow ? 1 : 3) : 0;
            value.sign_low = top & 32767;
            value.neg = top >> 15;
            range(counts, value.sign_low, 15);
#pragma unroll
            for (U k = 0; k < 4; ++k)
            {
                value.quotient[k] = value.b[k] >> split;
                value.remainder[k] = value.b[k] & ((1u << split) - 1);
                range(counts, value.quotient[k], 16 - split);
                range(counts, value.remainder[k], split);
            }
            const D x = !narrow ? input.lhs : sign ? D(int32_t(input.lhs)) : D(U(input.lhs));
            const D shifted = left ? x << amount : sign ? D(int64_t(x) >> amount) : x >> amount;
            const D result = narrow ? D(int32_t(shifted)) : shifted;
            limbs(value.result, result);
            value.result_sign = value.result[1] >> 15;
            range(counts, value.result[1] & 32767, 15);
        }
    }
    if (!lane)
        pack(row, head, columns, out);
    pack(row, value, columns + 31 + lane * 27, out);
}

// Both multiplication and unsigned magnitude division constrain the full
// product with radix-256 diagonals and radix-65536 carries.
__device__ void diagonals(U *coeff, const U *x, const U *y)
{
#pragma unroll
    for (U i = 0; i < 8; ++i)
    {
#pragma unroll
        for (U j = 0; j < 8; ++j)
            coeff[i + j] += x[i] * y[j];
    }
}

__device__ Product product(Operation input, U *counts)
{
    Product r{};
    r.op[input.op] = 1;
    const bool narrow = input.op == 4, signed_x = input.op == 1 || input.op == 3;
    octets(r.x, input.lhs, counts);
    octets(r.y, input.rhs, counts);
    r.x_msb = r.x[7] >> 7;
    r.y_msb = r.y[7] >> 7;
    if (signed_x && counts)
        count_pair(counts, U8Range, (r.x[7] & 127) << 1, (r.y[7] & 127) << 1);
    U coeff[16]{};
    diagonals(coeff, r.x, r.y);
    U x_sum = 0, y_sum = 0, carry = 0;
#pragma unroll
    for (U i = 0; i < 8; ++i)
    {
        x_sum += r.x[i];
        y_sum += r.y[i];
        coeff[8 + i] += 255 * ((signed_x && r.x_msb) * y_sum + (input.op == 1 && r.y_msb) * x_sum);
    }
#pragma unroll
    for (U i = 0; i < 8; ++i)
    {
        if (narrow && i > 1)
            continue;
        const U sum = coeff[2 * i] + 256 * coeff[2 * i + 1] + carry;
        r.carry[i] = carry = sum >> 16;
        range(counts, carry, 12);
        const U part = uint16_t(sum);
        if (narrow || ((i < 4) == (input.op == 0)))
            r.result[i % 4] = part;
        else
            r.other[i % 4] = part;
        if (narrow && i == 1)
        {
            r.x_msb = part >> 15;
            r.result[2] = r.result[3] = r.x_msb * 65535;
            range(counts, part & 32767, 15);
        }
        else
            range(counts, part);
    }
    return r;
}

__device__ D magnitude(D bits, bool narrow, bool sign, U *raw, U *high, U &negative, U *carries,
                       U *counts)
{
    const D value = narrow ? U(bits) : bits;
    negative = sign && ((value >> (narrow ? 31 : 63)) != 0);
    U prefix = 0;
#pragma unroll
    for (U i = 0; i < 4; ++i)
    {
        const U part = limb(bits, i);
        raw[i] = (i & 1) ? part & 32767 : part;
        if (i & 1)
            high[i / 2] = part >> 15;
        range(counts, raw[i], (i & 1) ? 15 : 16);
        prefix |= part;
        if (i < 3)
            carries[i] = negative && prefix && (!narrow || i < 2);
    }
    const D absolute = negative ? D(0) - value : value;
    return narrow ? U(absolute) : absolute;
}

__device__ Division divide(Operation input, U *counts)
{
    Division r{};
    r.active = 1;
    r.op[input.op] = 1;
    const bool narrow = input.op >= 4, sign = !(input.op & 1), div = !(input.op & 2);
    const D x = magnitude(input.lhs, narrow, sign, r.x, r.x_msb, r.x_neg, r.abs_carry[0], counts);
    const D y = magnitude(input.rhs, narrow, sign, r.y, r.y_msb, r.y_neg, r.abs_carry[1], counts);
    const D q = y ? x / y : 0, rem = x - q * y;
    r.zero = !y;
    r.nonzero = y != 0;
    r.div_zero = div && !y;
    limbs(r.dividend, x);
    limbs(r.remainder, rem);
    octets(r.divisor, y, counts);
    octets(r.quotient, q, counts);
    U sum = 0, index = 0;
#pragma unroll
    for (U j = 0; j < 4; ++j)
    {
        sum += limb(y, j);
        if (r.remainder[j] != limb(y, j))
            index = j;
        range(counts, r.dividend[j]);
        range(counts, r.remainder[j]);
    }
    if (y)
    {
        r.inverse = invert(sum);
        r.delta = limb(y, index) - limb(rem, index) - 1;
#pragma unroll
        for (U j = 0; j < 3; ++j)
            r.flags[j] = index == j + 1;
        // FieldLtU16<3> supplies a little-endian BitVec event (opcode 8).
        if (counts)
            count_pair(counts, 8, (1u << index) >> 1, 0);
        range(counts, r.delta);
    }
    r.negative = div ? y && r.x_neg != r.y_neg : r.x_neg;
    const D absolute = div ? q : rem;
    const D result = r.div_zero ? ~D(0) : r.negative ? D(0) - absolute : absolute;
    limbs(r.result, narrow ? D(int32_t(result)) : result);
    r.sign = r.result[1] >> 15;
    U prefix = 0;
#pragma unroll
    for (U j = 0; j < 4; ++j)
    {
        prefix |= r.result[j];
        r.result_carry[j] = prefix != 0;
        if (j == 1)
            range(counts, r.result[j] & 32767, 15);
        else
            range(counts, r.result[j]);
    }
    U coeff[16]{};
    diagonals(coeff, r.quotient, r.divisor);
    U carry = 0;
#pragma unroll
    for (U j = 0; j < 7; ++j)
    {
        carry =
            (coeff[2 * j] + 256 * coeff[2 * j + 1] + carry + (j < 4 ? r.remainder[j] : 0)) >> 16;
        r.carry[j] = carry;
        range(counts, carry, 11);
    }
    return r;
}

template <auto Make>
__global__ void lanes(const Operation *records, U n, U width, const D *columns, uint8_t *out,
                      U *counts)
{
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= ((n + width - 1) / width + 1) * width)
        return;
    using Cells = decltype(Make(Operation{}, nullptr));
    Cells value{};
    if (i < n)
    {
        value = Make(records[i], counts);
        word(value.step, records[i].step);
    }
    pack(i / width, value, columns + (i % width) * (sizeof(Cells) / sizeof(U)), out);
}

// Each ByteMem event contains four words: a packed step/tag/offset, the base address,
// the register after execution, and the cell before the access.
struct ByteMemory
{
    U v[36];
};
__global__ void byte_mem_lanes(const D *events, U n, const D *columns, uint8_t *out, U *counts)
{
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= ((n + 1) / 2 + 1) * 2)
        return;
    ByteMemory row{};
    U *r = row.v;
    if (i < n)
    {
        const D *ev = events + 4 * i;
        const D header = ev[0], base = ev[1], reg = ev[2], before = ev[3];
        const U op = uint16_t(header >> 32);
        const bool store = op == 3;
        const D imm = D(int16_t(header >> 48)), addr = base + imm;
        const U offset = U(addr) & 7, shift = offset * 8;
        const D after = store ? (before & ~(D(255) << shift)) | (D(uint8_t(reg)) << shift) : before;
        r[0] = op == 1;
        r[1] = op == 2;
        r[2] = store;
        r[3] = uint16_t(header);
        r[4] = uint16_t(header >> 16);
        limbs(r + 5, base);
        r[9] = uint16_t(imm);
        r[10] = imm >> 63;
        limbs(r + 11, reg);
        U carry = 0;
#pragma unroll
        for (U j = 0; j < 4; ++j)
        {
            carry = (r[5 + j] + limb(imm, j) + carry) >> 16;
            r[15 + j] = carry;
        }
        r[19] = offset & 1;
        r[20] = (offset >> 1) & 1;
        r[21] = offset >> 2;
        r[22] = offset >= 6;
        limbs(r + 23, before);
        limbs(r + 27, after);
        const U pair = limb(before, offset / 2), old = uint8_t(before >> shift);
        r[31] = uint8_t(pair);
        r[32] = pair >> 8;
        r[33] = store ? 0 : old >> 7;
        r[34] = store ? uint8_t(reg) : old;
        r[35] = store ? uint8_t(reg >> 8) : 0;
        if (counts)
        {
            count_pair(counts, U8Range, r[31], r[32]);
            count_pair(counts, store ? U8Range : MSB, r[34], r[35]);
        }
    }
    pack(i / 2, row, columns + (i % 2) * 36, out);
}

struct HighLane
{
    U active, step[2], high[2];
};
static_assert(sizeof(HighLane) == 5 * sizeof(U));
__global__ void high_lanes(const D *events, U n, const D *columns, uint8_t *out, U *counts)
{
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    if (i >= ((n + 7) / 8 + 1) * 8)
        return;
    HighLane r{};
    if (i < n)
    {
        const D e = events[i];
        r.active = 1;
        word(r.step, U(e));
        word(r.high, U(e >> 32));
        range(counts, r.high[0]);
        range(counts, r.high[1]);
    }
    pack(i / 8, r, columns + (i % 8) * 5, out);
}
} // namespace packet64

extern "C" cudaError_t native_byte_mem_expand64(const uint64_t *events, U n,
                                                const uint64_t *columns, uint8_t *out, U *counts,
                                                cudaStream_t stream)
{
    if (!n || n > (2u << 21))
        return cudaErrorInvalidValue;
    packet64::byte_mem_lanes<<<tiles(((n + 1) / 2 + 1) * 2), BLOCK, 0, stream>>>(events, n, columns,
                                                                                 out, counts);
    return cudaGetLastError();
}

extern "C" cudaError_t native_high_expand64(const uint64_t *events, U n, const uint64_t *columns,
                                            uint8_t *out, U *counts, cudaStream_t stream)
{
    if (!n || n > (8u << 21))
        return cudaErrorInvalidValue;
    packet64::high_lanes<<<tiles(((n + 7) / 8 + 1) * 8), BLOCK, 0, stream>>>(events, n, columns,
                                                                             out, counts);
    return cudaGetLastError();
}

extern "C" cudaError_t native_alu_expand64(const packet64::Operation *records, U n, U family,
                                           U width, const uint64_t *columns, uint8_t *out,
                                           U *counts, cudaStream_t stream)
{
    if (width != (family == 3 ? 1 : 4))
        return cudaErrorInvalidValue;
    const U grid = tiles(((n + width - 1) / width + 1) * width);
    switch (family)
    {
    case 0:
        packet64::lanes<packet64::logic>
            <<<grid, BLOCK, 0, stream>>>(records, n, width, columns, out, counts);
        break;
    case 1: packet64::shifts<<<grid, BLOCK, 0, stream>>>(records, n, columns, out, counts); break;
    case 2:
        packet64::lanes<packet64::product>
            <<<grid, BLOCK, 0, stream>>>(records, n, width, columns, out, counts);
        break;
    case 3:
        packet64::lanes<packet64::divide>
            <<<grid, BLOCK, 0, stream>>>(records, n, width, columns, out, counts);
        break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

#include "calls.cuh"
