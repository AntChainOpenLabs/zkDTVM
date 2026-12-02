#include "field.cuh"
#include "native_byte_counts.cuh"
#include <cub/block/block_scan.cuh>
#include <cuda_runtime.h>
#include <stdint.h>

namespace
{
using U = uint32_t;
constexpr U BLOCK = 256;
constexpr U P = field_config::P;
using namespace native_byte;
enum : U
{
    Micro = 1,
    U256Head = 2
};
enum : U
{
    ImmB = 1u << 0,
    ImmC = 1u << 1,
    Add = 1u << 2,
    Cmp = 1u << 3,
    Mem = 1u << 4,
    Branch = 1u << 5,
    Static = 1u << 6,
    Jalr = 1u << 7,
    Ext = 1u << 8,
    Ecall = 1u << 9,
    Sub = 1u << 10,
    Signed = 1u << 11,
    Store = 1u << 12,
    Byte = 1u << 13,
    Half = 1u << 14,
    Equal = 1u << 15,
    Invert = 1u << 16,
};
struct Record
{
    U pc_idx, r0, r1, r2, mem_or_res, flags;
};
struct Rom
{
    U op_b, op_c, static_value, static_target, flags, opcode_and_rd, ext_bus;
};
struct Spec
{
    U pc_base, end_pc, first_step, end_step, u256_code, full;
};
static_assert(sizeof(Record) == 24 && sizeof(Rom) == 28 && sizeof(Spec) == 24);

struct Read
{
    U high[4], middle[3], low, word[2];
};
struct Registers
{
    Read reads[3];
    U write, after[2];
};
struct ByteSlot
{
    U active, a1, b, c;
};
struct CompareScratch
{
    U hi_inv, lo_inv, lhs_lo, rhs_lo, min_hi, max_hi, hi_eq, lo_eq, eq, lt, s_lo, s_hi, branch_choice;
};
struct MemoryScratch
{
    U carry[2], sel_half, store_half, unused_limb[2], addr_b0, addr_b1, unused_effect[5];
};
union Scratch
{
    CompareScratch cmp;
    MemoryScratch mem;
    U raw[13];
};
struct Row
{
    U fetch_pc, previous_active, is_micro, next_micro, pc, next_pc, step[2], next_step[2];
    Registers registers;
    U target_or_opcode, rom_op_b[2], rom_op_c[2];
    U is_cmp, is_mem, is_branch, is_static, is_jalr, is_ext, is_ecall, sub_or_invert, is_signed, is_store,
        is_byte, is_half, is_eq, ext_bus;
    U cmp_u16_lo, cmp_signed_hi, is_sb_row, ecall_b1;
    Scratch scratch;
    U effect_tail[1];
    ByteSlot byte_a, byte_b;
};
static_assert(sizeof(Row) == 88 * sizeof(U));

__device__ void word(U (&dest)[2], U w)
{
    dest[0] = uint16_t(w);
    dest[1] = w >> 16;
}

__device__ void effect(Row &row, const U (&values)[8])
{
    constexpr U columns[7] = {4, 5, 9, 10, 11, 12, 8};
#pragma unroll
    for (U i = 0; i < 7; ++i)
        row.scratch.raw[columns[i]] = values[i];
    row.effect_tail[0] = values[7];
}

__device__ void effect_words(Row &row, U a, U b, U c, U d)
{
    effect(row, {uint16_t(a), a >> 16, uint16_t(b), b >> 16, uint16_t(c), c >> 16, uint16_t(d), d >> 16});
}

__device__ Read read_register(U reg, U value, bool enabled)
{
    Read read{};
    if (enabled)
        read.high[reg >> 3] = 1;
#pragma unroll
    for (U i = 0; i < 3; ++i)
    {
        read.middle[i] = ((reg >> 1) & 3) == i + 1;
    }
    read.low = reg & 1;
    word(read.word, value);
    return read;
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

template <bool Full = false, bool Padding = false, typename Cells>
__device__ void pack(U row, const Cells &value, const uint64_t *columns, uint8_t *output,
                     U active = 0xffffffffu)
{
    const U *values = reinterpret_cast<const U *>(&value);
    constexpr U full_width = 80;
#pragma unroll
    for (U col = 0; col < (Full ? full_width : sizeof(Cells) / sizeof(U)); ++col)
    {
        // Full rows move the Byte slots into the old clock and lifecycle positions.
        const U source =
            Full && col < 10 && col != 4 && col != 5 ? col + full_width - (col >= 6 ? 2 : 0) : col;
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

__device__ void rom_columns(Row &row, Rom rom)
{
    row.fetch_pc = row.pc;
    row.is_cmp = (rom.flags & Cmp) != 0;
    row.is_mem = (rom.flags & Mem) != 0;
    row.is_branch = (rom.flags & Branch) != 0;
    row.is_static = (rom.flags & Static) != 0;
    row.is_jalr = (rom.flags & Jalr) != 0;
    row.is_ext = (rom.flags & Ext) != 0;
    row.is_ecall = (rom.flags & Ecall) != 0;
    row.sub_or_invert = (rom.flags & (Sub | Invert)) != 0;
    row.is_signed = (rom.flags & Signed) != 0;
    row.is_store = (rom.flags & Store) != 0;
    row.is_byte = (rom.flags & Byte) != 0;
    row.is_half = (rom.flags & Half) != 0;
    row.is_eq = (rom.flags & Equal) != 0;
    row.ext_bus = rom.ext_bus;
    row.target_or_opcode =
        row.is_ext ? uint8_t(rom.opcode_and_rd) : (row.is_static || row.is_branch ? rom.static_target : 0);
    word(row.rom_op_b, row.is_static || row.is_jalr ? rom.static_value : (rom.flags & ImmB ? rom.op_b : 0));
    word(row.rom_op_c, rom.flags & ImmC ? rom.op_c : 0);
}

__device__ U memory(Row &row, U address, U saved, U dest)
{
    auto &mem = row.scratch.mem;
    const U lo = uint16_t(address);
    const U b0 = lo & 1, b1 = (lo >> 1) & 1;
    mem.addr_b0 = b0;
    mem.addr_b1 = b1;
    const bool overwrite = row.is_store && !row.is_byte && !row.is_half;
    const U before = overwrite ? 0 : saved;
    const U shift = 8 * (address & 3);
    U after = before;
    U result = before;
    if (row.is_store)
    {
        if (row.is_byte)
            after = (before & ~(255u << shift)) | ((dest & 255) << shift);
        else if (row.is_half)
            after = (before & ~(65535u << shift)) | ((dest & 65535) << shift);
        else
            after = dest;
        result = 0;
    }
    else if (row.is_byte)
    {
        const U w = before >> shift;
        result = row.is_signed ? U(int8_t(w)) : uint8_t(w);
    }
    else if (row.is_half)
    {
        const U w = before >> shift;
        result = row.is_signed ? U(int16_t(w)) : uint16_t(w);
    }

    const U half = uint16_t(before >> (b1 * 16));
    const U sub_lo = uint8_t(half), sub_hi = half >> 8;
    const U selected = b0 ? sub_hi : sub_lo;
    mem.sel_half = half;
    if (row.is_byte || (row.is_half && row.is_signed && !row.is_store))
    {
        row.byte_a = {1, 0, sub_lo, sub_hi};
    }
    if (row.is_store)
    {
        row.is_sb_row = row.is_byte;
        if (row.is_byte)
        {
            const U s0 = uint8_t(dest), s1 = uint8_t(dest >> 8);
            mem.store_half = b0 ? sub_lo | (s0 << 8) : s0 | (sub_hi << 8);
            row.byte_b = {1, 0, s0, s1};
        }
        else if (row.is_half)
        {
            mem.store_half = uint16_t(dest);
        }
    }
    else if (row.is_byte || row.is_half)
    {
        mem.store_half = half;
        if (row.is_signed)
        {
            const U source = row.is_byte ? selected : sub_hi;
            row.byte_b = {1, source >> 7, source, 0};
        }
        else if (row.is_byte)
        {
            row.byte_b.b = selected;
        }
    }
    effect(row, {0, lo & ~3u, address >> 16, row.is_store + overwrite, uint16_t(before), before >> 16,
                 uint16_t(after), after >> 16});
    return result;
}

__device__ bool compare(Row &row, U lhs, U rhs)
{
    auto &cmp = row.scratch.cmp;
    const U a0 = uint16_t(lhs), a1 = lhs >> 16, b0 = uint16_t(rhs), b1 = rhs >> 16;
    cmp.lhs_lo = a0;
    cmp.rhs_lo = b0;
    cmp.hi_eq = a1 == b1;
    cmp.lo_eq = a0 == b0;
    cmp.hi_inv = difference(a1, b1);
    cmp.lo_inv = difference(a0, b0);
    cmp.eq = cmp.hi_eq && cmp.lo_eq;
    const bool lt = row.is_signed ? int32_t(lhs) < int32_t(rhs) : lhs < rhs;
    cmp.lt = lt;
    const U min_hi = lt ? a1 : b1, max_hi = lt ? b1 : a1;
    cmp.min_hi = min_hi;
    cmp.max_hi = max_hi;
    cmp.branch_choice = row.is_branch && ((row.is_eq ? cmp.eq : lt) ^ row.sub_or_invert);
    if (row.is_cmp || (row.is_branch && !row.is_eq))
    {
        if (cmp.hi_eq)
        {
            row.cmp_u16_lo = 1;
            row.byte_a = {1, lt ? b0 - a0 - 1 : a0 - b0, 0, 0};
        }
        else if (!row.is_signed)
        {
            row.byte_a = {1, max_hi - min_hi - 1, 0, 0};
        }
        else
        {
            row.cmp_signed_hi = 1;
            cmp.s_lo = min_hi >> 15;
            cmp.s_hi = max_hi >> 15;
            row.byte_a = {1, cmp.s_lo ? min_hi - 32768 : max_hi, 15, 0};
            row.byte_b = {1, cmp.s_lo != cmp.s_hi ? max_hi : max_hi - min_hi - 1, 15, 0};
        }
    }
    return lt;
}

__device__ bool expand(Row &row, const Record &record, U step, U next_pc, const Rom *rom, Spec spec)
{
    row.previous_active = 1;
    row.pc = spec.pc_base + 4 * record.pc_idx;
    row.next_pc = next_pc;
    word(row.step, step);
    const bool micro = (record.flags & Micro) != 0;
    row.is_micro = micro;
    if (micro)
    {
        row.next_pc = row.pc + 4;
        word(row.next_step, step + 1);
        row.registers.reads[0] = read_register(12, record.r0, true);
        row.registers.reads[1] = read_register(13, record.r1, true);
        effect_words(row, record.r0, record.r1, 0, 0);
        return false;
    }

    const Rom entry = rom[record.pc_idx];
    rom_columns(row, entry);
    const U rd = entry.opcode_and_rd >> 8;
    const bool imm_b = (entry.flags & ImmB) != 0;
    const bool imm_c = (entry.flags & ImmC) != 0;
    const U left = imm_b ? (row.is_static ? entry.static_value : entry.op_b) : record.r0;
    const U right = imm_c ? entry.op_c : record.r1;
    const U dest = rd ? record.r2 : 0;
    const U saved = record.mem_or_res;
    U result = saved;
    const bool is_add = (entry.flags & Add) != 0;
    if (is_add || row.is_mem || row.is_jalr)
    {
        const bool subtract = (entry.flags & Sub) != 0;
        const U left_lo = uint16_t(left), left_hi = left >> 16;
        const U right_lo = uint16_t(right), right_hi = right >> 16;
        const U carry_lo = subtract ? left_lo < right_lo : left_lo + right_lo >= 65536;
        const U carry_hi = subtract ? left_hi < right_hi + carry_lo : left_hi + right_hi + carry_lo >= 65536;
        row.scratch.mem.carry[0] = carry_lo;
        row.scratch.mem.carry[1] = carry_hi;
        const U out = subtract ? left - right : left + right;
        if (is_add)
        {
            result = out;
            row.byte_a = {1, uint16_t(out), 0, 0};
            row.byte_b = {1, out >> 16, 0, 0};
        }
        else if (row.is_jalr)
        {
            result = entry.static_value;
            row.scratch.mem.addr_b0 = out & 1;
            row.byte_a = {1, U(uint16_t(out) >> 2), 14, 0};
            row.byte_b = {1, out >> 16, 0, 0};
        }
        else
        {
            result = memory(row, out, saved, dest);
        }
    }
    else if (row.is_cmp || row.is_branch)
    {
        const auto lt = compare(row, row.is_cmp ? left : dest, row.is_cmp ? right : left);
        if (row.is_cmp)
            result = lt;
    }
    else if (row.is_static)
    {
        result = entry.static_value;
    }
    else if (row.is_ext)
    {
        effect(row, {row.target_or_opcode, uint16_t(left), left >> 16, uint16_t(right), right >> 16,
                     uint16_t(result), result >> 16, 0});
    }
    else if (row.is_ecall)
    {
        const U code_lo = uint16_t(dest);
        row.ecall_b1 = code_lo >> 8;
        row.scratch.raw[2] = dest == 0;
        row.next_micro = dest == spec.u256_code;
        row.scratch.raw[0] = code_lo;
        row.scratch.raw[1] = difference(code_lo, uint16_t(spec.u256_code));
        row.byte_a = {1, uint8_t(code_lo), 8, 0};
        effect_words(row, dest, left, right, result);
    }
    row.registers.reads[0] = read_register(imm_b ? 0 : entry.op_b, left, !imm_b);
    row.registers.reads[1] = read_register(imm_c ? 0 : entry.op_c, right, !imm_c);
    row.registers.reads[2] = read_register(rd, dest, true);
    row.registers.write = !row.is_store && !row.is_branch && rd;
    word(row.registers.after, row.registers.write ? result : dest);
    if (row.next_micro)
        row.next_pc = row.pc;
    word(row.next_step, step + !row.next_micro);
    return is_add;
}

__global__ void tile_heads(const Record *records, U count, U *heads)
{
    using Scan = cub::BlockScan<U, BLOCK>;
    __shared__ typename Scan::TempStorage temp;
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    U unused, total;
    const U is_head = i < count && (records[i].flags & U256Head);
    Scan(temp).ExclusiveSum(is_head, unused, total);
    if (!threadIdx.x)
        heads[blockIdx.x] = total;
}

template <bool Full>
__global__ void expand_rows(const Record *records, U count, const Rom *rom, Spec spec, const U *tile_prefix,
                            const uint64_t *columns, uint8_t *output, U *program_counts, U *byte_counts)
{
    using Scan = cub::BlockScan<U, BLOCK>;
    __shared__ typename Scan::TempStorage temp;
    const U i = blockIdx.x * BLOCK + threadIdx.x;
    const Record input = i < count ? records[i] : Record{};
    U step = spec.first_step + i;
    if constexpr (!Full)
    {
        const U is_head = (input.flags & U256Head) != 0;
        U previous_heads;
        Scan(temp).ExclusiveSum(is_head, previous_heads);
        step -= tile_prefix[blockIdx.x] + previous_heads;
    }
    Row row{};
    if (i < count)
    {
        const U next_pc = i + 1 < count ? spec.pc_base + 4 * records[i + 1].pc_idx : spec.end_pc;
        const bool add = expand(row, input, step, next_pc, rom, spec);
        const auto &high = row.registers.reads[2].high;
        if (program_counts && (high[0] | high[1] | high[2] | high[3]))
            count_hit(program_counts, input.pc_idx);
        if (byte_counts)
        {
            const U opcode_a = (row.is_jalr || row.is_ecall || row.cmp_signed_hi) ? BitRange
                               : (add || row.is_cmp || row.is_branch)             ? U16Range
                                                                                  : U8Range;
            const U opcode_b = (add || row.is_jalr) ? U16Range
                               : row.cmp_signed_hi  ? BitRange
                               : row.is_sb_row      ? U8Range
                                                    : MSB;
            count_byte(byte_counts, row.byte_a, opcode_a);
            count_byte(byte_counts, row.byte_b, opcode_b);
            if constexpr (!Full)
                count_hit(byte_counts, slot(uint16_t(step), U16Range));
        }
    }
    invert_pair(row.scratch.raw[0], row.scratch.raw[1]);
    const U active = __ballot_sync(0xffffffffu, i < count);
    if (i < count)
        pack<Full>(i, row, columns, output, active);
}

__global__ void padding(U count, Spec spec, const uint64_t *columns, uint8_t *output)
{
    Row row{};
    row.pc = row.next_pc = spec.end_pc;
    word(row.step, spec.end_step);
    word(row.next_step, spec.end_step);
    row.previous_active = 1;
    pack<false, true>(count, row, columns, output);
    row.previous_active = 0;
    pack<false, true>(count + 1, row, columns, output);
}

struct AluRecord
{
    U step, a, b, op;
};
struct BitwiseRow
{
    U active, step[2], byte_opcode, a[4], b[4], c[4];
};
struct ShiftHead
{
    U is_sll, is_sra, bit_onehot[8], byte_onehot[4], carry_shift;
};
struct ShiftLane
{
    U active, step[2], b[4], right_hi, right_q_lo, right_q_hi, msb, sra_neg, shifted[4], quotient[4],
        remainder[4], result[2];
};
struct MulRow
{
    U step[2], op[4], left[4], right[4], result[2], other[2], carry[4], left_msb, right_msb;
};
static_assert(sizeof(AluRecord) == 16);
static_assert(sizeof(BitwiseRow) == 16 * sizeof(U));
static_assert(sizeof(ShiftHead) == 15 * sizeof(U));
static_assert(sizeof(ShiftLane) == 26 * sizeof(U));
static_assert(sizeof(MulRow) == 24 * sizeof(U));

__device__ void byte_word(U (&bytes)[4], U word)
{
#pragma unroll
    for (U i = 0; i < 4; ++i)
        bytes[i] = uint8_t(word >> (8 * i));
}

__device__ void count_pair(U *counts, U opcode, U b, U c) { count_hit(counts, slot(b * 256 + c, opcode)); }

__device__ BitwiseRow bitwise_row(AluRecord record, U *counts)
{
    BitwiseRow row{};
    row.active = 1;
    const bool is_xor = record.op == 2;
    const bool is_or = record.op == 3;
    const U result = is_xor ? record.a ^ record.b : is_or ? record.a | record.b : record.a & record.b;
    row.byte_opcode = is_xor ? XorByte : is_or ? OrByte : AndByte;
    byte_word(row.a, result);
    byte_word(row.b, record.a);
    byte_word(row.c, record.b);
    if (counts)
    {
#pragma unroll
        for (U i = 0; i < 4; ++i)
            count_pair(counts, row.byte_opcode, row.b[i], row.c[i]);
    }
    return row;
}

__device__ ShiftLane shift_lane(AluRecord record, U bit_shift, U carry_shift, U *counts)
{
    ShiftLane row{};
    row.active = 1;
    word(row.step, record.step);
    const bool is_sll = record.op == 5;
    const bool is_sra = record.op == 7;
    byte_word(row.b, record.a);
    row.right_hi = record.b >> 16;
    row.right_q_lo = (record.b >> 5) & 255;
    row.right_q_hi = (record.b >> 13) & 7;
    row.msb = row.b[3] >> 7;
    row.sra_neg = is_sra * row.msb;
    const U shifted = is_sll   ? record.a << bit_shift
                      : is_sra ? U(int32_t(record.a) >> bit_shift)
                               : record.a >> bit_shift;
    byte_word(row.shifted, shifted);
    const U shamt = record.b & 31;
    const U result = is_sll ? record.a << shamt : is_sra ? U(int32_t(record.a) >> shamt) : record.a >> shamt;
    row.result[0] = result & 65535;
    row.result[1] = result >> 16;
    if (counts)
    {
        count_pair(counts, U8Range, row.right_q_lo, (row.b[3] & 127) << 1);
        count_hit(counts, slot(8 + row.right_q_hi, BitRange));
    }
    const U low_mask = (1u << carry_shift) - 1;
#pragma unroll
    for (U i = 0; i < 4; ++i)
    {
        row.quotient[i] = row.b[i] >> carry_shift;
        row.remainder[i] = row.b[i] & low_mask;
        if (counts)
            count_pair(counts, ShrCarry, row.b[i], carry_shift);
    }
    return row;
}

__global__ void expand_alu_shared(const AluRecord *records, U rows, U lanes, const uint64_t *columns,
                                  uint8_t *output, U *counts)
{
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    const U row = i / lanes, lane = i % lanes;
    const auto *lane_columns = columns + 15 + lane * 26;
    if (row == rows)
    {
        if (lane == 0)
            pack(row, ShiftHead{}, columns, output);
        pack(row, ShiftLane{}, lane_columns, output);
        return;
    }
    if (row > rows)
        return;

    const AluRecord record = records[i];
    const U shamt = record.b & 31;
    const U bit_shift = shamt & 7;
    const U carry_shift = record.op == 5 ? (8 - bit_shift) & 7 : bit_shift;
    if (lane == 0)
    {
        ShiftHead head{};
        head.is_sll = record.op == 5;
        head.is_sra = record.op == 7;
        head.bit_onehot[bit_shift] = 1;
        head.byte_onehot[shamt >> 3] = 1;
        head.carry_shift = carry_shift;
        pack(row, head, columns, output);
    }
    const ShiftLane witness =
        record.op == 0 ? ShiftLane{} : shift_lane(record, bit_shift, carry_shift, counts);
    pack(row, witness, lane_columns, output);
}

__device__ MulRow mul_row(AluRecord record, U *counts)
{
    MulRow row{};
    const U op = record.op - 10;
    row.op[op] = 1;
    byte_word(row.left, record.a);
    byte_word(row.right, record.b);
    const bool signed_left = op == 1 || op == 3;
    row.left_msb = record.a >> 31;
    row.right_msb = record.b >> 31;
    const U left_sign = signed_left && row.left_msb;
    const U right_sign = op == 1 && row.right_msb;
    U coefficients[8]{};
#pragma unroll
    for (U i = 0; i < 4; ++i)
    {
#pragma unroll
        for (U j = 0; j < 4; ++j)
            coefficients[i + j] += row.left[i] * row.right[j];
    }
    U a_prefix = 0, b_prefix = 0, carry = 0;
#pragma unroll
    for (U i = 0; i < 4; ++i)
    {
        a_prefix += row.left[i];
        b_prefix += row.right[i];
        coefficients[4 + i] += 255 * (left_sign * b_prefix + right_sign * a_prefix);
    }
#pragma unroll
    for (U i = 0; i < 4; ++i)
    {
        const U sum = coefficients[2 * i] + 256 * coefficients[2 * i + 1] + carry;
        carry = sum >> 16;
        row.carry[i] = carry;
        U *half = (i < 2) == (op == 0) ? row.result : row.other;
        const U value = sum & 65535;
        half[i % 2] = value;
        if (counts)
        {
            count_hit(counts, slot((1u << 11) + carry, BitRange));
            count_hit(counts, slot(value, U16Range));
        }
    }
    if (counts)
    {
        count_pair(counts, U8Range, row.left[0], row.left[1]);
        count_pair(counts, U8Range, row.left[2], row.left[3]);
        count_pair(counts, U8Range, row.right[0], row.right[1]);
        count_pair(counts, U8Range, row.right[2], row.right[3]);
        if (signed_left)
        {
            count_pair(counts, U8Range, (row.left[3] & 127) << 1, (row.right[3] & 127) << 1);
        }
    }
    return row;
}

template <auto MakeRow>
__global__ void expand_alu(const AluRecord *records, U count, U lanes, const uint64_t *columns,
                           uint8_t *output, U *counts)
{
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ((count + lanes - 1) / lanes + 1) * lanes)
        return;
    using Cells = decltype(MakeRow(AluRecord{}, nullptr));
    Cells row{};
    if (i < count)
    {
        row = MakeRow(records[i], counts);
        word(row.step, records[i].step);
    }
    pack(i / lanes, row, columns + (i % lanes) * (sizeof(Cells) / sizeof(U)), output);
}

struct Fixed256Record
{
    U step, dst, src, code, words[17];
};
struct DivRem256Record
{
    U step, dst, src, code, words[5][8];
};
template <U N> struct FixedAddress
{
    U arg_high, aligned_low, high[N];
};
template <U N> struct FixedHeader
{
    U active, step[2];
    FixedAddress<N> dst, src;
};
struct ReverseCopyRow
{
    FixedHeader<8> header;
    U src_align[3], dst_align[3], source[36], before[2][4], alignment_pairs[15], after[36];
};
struct MultiplyLowRow
{
    FixedHeader<7> header;
    U rhs[32], lhs[32], product[16], carry[16];
};
static_assert(sizeof(Fixed256Record) == 84);
static_assert(sizeof(DivRem256Record) == 176);
static_assert(sizeof(ReverseCopyRow) == 124 * sizeof(U));
static_assert(sizeof(MultiplyLowRow) == 117 * sizeof(U));

template <U N> __device__ void fixed_address(FixedAddress<N> &out, U address, U *counts)
{
    out.arg_high = address >> 16;
    out.aligned_low = (address & 0xffff) >> 2;
#pragma unroll
    for (U i = 0; i < N; ++i)
        out.high[i] = ((address & ~3u) + 4 * (i + 1)) >> 16;
    if (counts)
    {
        count_hit(counts, slot((1u << 14) + out.aligned_low, BitRange));
        count_hit(counts, slot((1u << 15) + out.arg_high, BitRange));
    }
}

template <U N> __device__ void fixed_header(FixedHeader<N> &out, const Fixed256Record &record, U *counts)
{
    out.active = 1;
    word(out.step, record.step);
    fixed_address(out.dst, record.dst, counts);
    fixed_address(out.src, record.src, counts);
}

template <U N> __device__ void fixed_bytes(U (&out)[N], const U *words, U *counts)
{
#pragma unroll
    for (U i = 0; i < N; ++i)
        out[i] = uint8_t(words[i / 4] >> (8 * (i % 4)));
    if (counts)
    {
#pragma unroll
        for (U i = 0; i < N; i += 2)
            count_pair(counts, U8Range, out[i], out[i + 1]);
    }
}

__device__ ReverseCopyRow reverse_copy_row(const Fixed256Record &record, U *counts)
{
    ReverseCopyRow row{};
    fixed_header(row.header, record, counts);
    const U src_align = record.src & 3, dst_align = record.dst & 3;
    if (src_align != 0)
        row.src_align[src_align - 1] = 1;
    if (dst_align != 0)
        row.dst_align[dst_align - 1] = 1;
    fixed_bytes(row.source, record.words, counts);
    fixed_bytes(row.before[0], record.words + 9, counts);
    fixed_bytes(row.before[1], record.words + 10, counts);
    const U pair = 4 * src_align + dst_align;
    if (pair)
        row.alignment_pairs[pair - 1] = 1;
#pragma unroll
    for (U i = 0; i < 36; ++i)
    {
        row.after[i] = i < dst_align        ? row.before[0][i & 3]
                       : i < 32 + dst_align ? row.source[src_align + 31 - (i - dst_align)]
                                            : row.before[1][i & 3];
    }
    return row;
}

__device__ MultiplyLowRow multiply_low_row(const Fixed256Record &record, U *counts)
{
    MultiplyLowRow row{};
    fixed_header(row.header, record, counts);
    fixed_bytes(row.rhs, record.words, counts);
    fixed_bytes(row.lhs, record.words + 9, counts);
    U previous = 0;
#pragma unroll 1
    for (U i = 0; i < 16; ++i)
    {
        U even = 0, odd = row.lhs[2 * i + 1] * row.rhs[0];
#pragma unroll 1
        for (U j = 0; j <= 2 * i; ++j)
        {
            even += row.lhs[j] * row.rhs[2 * i - j];
            odd += row.lhs[j] * row.rhs[2 * i + 1 - j];
        }
        const U total = even + 256 * odd + previous;
        row.product[i] = uint16_t(total);
        row.carry[i] = previous = total >> 16;
        if (counts)
        {
            count_hit(counts, slot(uint16_t(total), U16Range));
            count_hit(counts, slot((1u << 13) + previous, BitRange));
        }
    }
    return row;
}

enum : U
{
    FixedCopy = 0x131,
    FixedMul = 0x132,
    FixedSwap = 0x136,
    FixedAdd = 0x137,
    FixedReverseSub = 0x138,
    FixedLt = 0x139,
    FixedGt = 0x13a,
    FixedSlt = 0x13b,
    FixedSgt = 0x13c,
    FixedEq = 0x13d,
    FixedIsZero = 0x13e,
    FixedDivRem = 0x13f,
    FixedAddMod = 0x144,
    FixedShl = 0x145,
    FixedShr = 0x146,
    FixedSar = 0x147,
    FixedShlImm = 0x148,
    FixedShrImm = 0x149,
};

struct AlignedAddress
{
    U quotient, high, inverse;
};
struct DivRem256Row
{
    U active, step[2];
    AlignedAddress dst, src;
    U disjoint, dst_slot, disjoint_second, addmod, second_quotient, second_high, src_page_carry;
    U x[32], y[32], modulus[32], quotient[32], remainder[32];
    U second_after[16], carry[31], difference[16], borrow[16];
};
static_assert(sizeof(DivRem256Row) == 255 * sizeof(U));
struct Shift256Row
{
    U active, step[2];
    AlignedAddress dst, src;
    U disjoint, argument[2], modes[5], large, high_inverse, low, high;
    U words[8], bytes[4], bits[8], carry_shift, msb, negative;
    U shift_input[16], input[32], quotient[32], remainder[32];
    U bit_shifted[32], word_shifted[32], output[32];
};
static_assert(sizeof(Shift256Row) == 252 * sizeof(U));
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

__device__ AlignedAddress aligned_address(U address, U *counts)
{
    const U quotient = uint16_t(address) >> 5, high = address >> 16;
    if (counts)
    {
        count_hit(counts, slot((1u << 11) + quotient, BitRange));
        count_hit(counts, slot((1u << 15) + high, BitRange));
        count_hit(counts, slot((1u << 15) + high + 256, BitRange));
    }
    return {quotient, high, 0};
}

__device__ DivRem256Row divrem256_row(const DivRem256Record &record, U *counts)
{
    DivRem256Row row{};
    row.active = 1;
    word(row.step, record.step);
    row.dst = aligned_address(record.dst, counts);
    row.src = aligned_address(record.src, counts);
    const U dst = record.dst >> 5, src = record.src >> 5;
    const bool add = record.code == FixedAddMod;
    const U distance = difference(src, dst);
    const U second_distance = difference(add ? difference(dst, src) : distance, 1u);
    const U addresses = multiply(dst, src);
    const U disjoint = multiply(distance, second_distance);
    const U inverse = invert(multiply(addresses, disjoint));
    const U address_inverse = multiply(inverse, disjoint);
    const U disjoint_inverse = multiply(inverse, addresses);
    row.dst.inverse = multiply(address_inverse, src);
    row.src.inverse = multiply(address_inverse, dst);
    row.disjoint = multiply(disjoint_inverse, second_distance);
    row.disjoint_second = multiply(disjoint_inverse, distance);
    row.addmod = add;
    const U second = add ? record.src + 32 : record.dst;
    const auto middle = aligned_address(second, counts);
    row.second_quotient = middle.quotient;
    row.second_high = middle.high;
    row.src_page_carry = add && row.second_high != row.src.high;
    fixed_bytes(row.x, record.words[0], counts);
    fixed_bytes(row.y, record.words[1], counts);
    fixed_bytes(row.modulus, record.words[2], counts);
    fixed_bytes(row.quotient, record.words[3], counts);
    fixed_bytes(row.remainder, record.words[4], counts);
    if (add)
    {
        U upper = 0;
        for (U i = 1; i < 32; ++i)
            upper += row.modulus[i];
        row.dst_slot = row.modulus[0] + 2 * upper - 2;
    }
    else
    {
        row.dst_slot = uint16_t(record.dst) >> 6;
    }
    if (counts)
        count_hit(counts, slot((1u << 14) + row.dst_slot, BitRange));
    const U *modulus = add ? row.modulus : row.y;
    const U *after = add ? row.x : row.quotient;
    const auto limb = [](const U *v, int i) { return int(v[2 * i] + 256 * v[2 * i + 1]); };
    const auto diagonal = [&](int i)
    {
        int product = 0;
#pragma unroll 1
        for (int j = max(0, i - 31); j <= min(i, 31); ++j)
            product += row.quotient[j] * modulus[i - j];
        return product;
    };
    int carry = 0;
#pragma unroll 1
    for (int i = 0; i < 31; ++i)
    {
        const int product = diagonal(2 * i) + 256 * diagonal(2 * i + 1);
        const int expected = i < 16 ? limb(row.x, i) + (add ? limb(row.y, i) : 0) : 0;
        const int addend = i < 16 ? limb(row.remainder, i) : 0;
        carry = (product + addend + carry - expected) / 65536;
        row.carry[i] = carry + 1;
        if (counts)
            count_hit(counts, slot((1u << 13) + row.carry[i], BitRange));
    }
    int borrow = 0;
#pragma unroll 1
    for (U i = 0; i < 16; ++i)
    {
        const int difference = limb(row.remainder, i) - limb(modulus, i) - borrow;
        borrow = difference < 0;
        row.difference[i] = uint16_t(difference);
        row.borrow[i] = borrow;
        row.second_after[i] = limb(after, i);
        if (counts)
            count_hit(counts, slot(row.difference[i], U16Range));
    }
    return row;
}

__device__ Shift256Row shift256_row(const Fixed256Record &record, U *counts)
{
    Shift256Row row{};
    row.active = 1;
    word(row.step, record.step);
    word(row.argument, record.src);
    row.modes[record.code - FixedShl] = 1;
    const bool scalar = record.code >= FixedShlImm;
    const bool left = record.code == FixedShl || record.code == FixedShlImm;
    row.dst = aligned_address(record.dst, counts);
    const U dst = record.dst >> 5;
    if (scalar)
    {
        row.dst.inverse = invert(dst);
    }
    else
    {
        row.src = aligned_address(record.src, counts);
        const U src = record.src >> 5;
        const U distance = difference(src, dst);
        const U addresses = multiply(dst, src);
        const U inverse = invert(multiply(addresses, distance));
        const U address_inverse = multiply(inverse, distance);
        row.dst.inverse = multiply(address_inverse, src);
        row.src.inverse = multiply(address_inverse, dst);
        row.disjoint = multiply(inverse, addresses);
    }
    const U low = scalar ? record.src : record.words[0];
    row.low = low & 255;
    row.high = (low >> 8) & 255;
    U high = row.high + (scalar ? record.src >> 16 : 0);
    if (!scalar)
    {
#pragma unroll
        for (U i = 0; i < 16; ++i)
        {
            const U limb = uint16_t(record.words[i / 2] >> (16 * (i & 1)));
            row.shift_input[i] = limb;
            if (i)
                high += limb;
            if (counts)
                count_hit(counts, slot(limb, U16Range));
        }
    }
    row.large = high != 0;
    if (high)
        row.high_inverse = invert(high);
    const U amount = row.large ? 0 : row.low;
    const U bits = amount & 7, bytes = (amount >> 3) & 3, words = amount >> 5;
    if (!row.large)
    {
        row.words[words] = 1;
        row.bytes[bytes] = 1;
    }
    row.bits[bits] = 1;
    row.carry_shift = left ? (8 - bits) & 7 : bits;
    const U top = record.words[16] >> 24;
    row.msb = top >> 7;
    row.negative = record.code == FixedSar && row.msb;
    const U fill = 255 * row.negative;
    if (counts)
    {
        count_pair(counts, U8Range, row.low, (top & 127) << 1);
        count_pair(counts, U8Range, row.high, 0);
    }
    const U carry_mask = (1u << row.carry_shift) - 1;
#pragma unroll
    for (U i = 0; i < 32; ++i)
    {
        const U input = uint8_t(record.words[9 + i / 4] >> (8 * (i & 3)));
        row.input[i] = input;
        row.quotient[i] = input >> row.carry_shift;
        row.remainder[i] = input & carry_mask;
        if (counts)
            count_pair(counts, ShrCarry, input, row.carry_shift);
    }
#pragma unroll
    for (U i = 0; i < 32; ++i)
    {
        if (left)
        {
            row.bit_shifted[i] =
                bits == 0 ? row.quotient[i] : (row.remainder[i] << bits) + (i == 0 ? 0 : row.quotient[i - 1]);
        }
        else
        {
            const U high_bits =
                i == 31 ? row.negative * (256 - (1u << (8 - bits))) : row.remainder[i + 1] << (8 - bits);
            row.bit_shifted[i] = row.quotient[i] + high_bits;
        }
    }
    if (row.large)
    {
#pragma unroll
        for (U i = 0; i < 32; ++i)
            row.output[i] = fill;
    }
    else
    {
#pragma unroll
        for (U i = 0; i < 32; ++i)
        {
            row.word_shifted[i] = left ? (i >= 4 * words ? row.bit_shifted[i - 4 * words] : 0)
                                       : (i + 4 * words < 32 ? row.bit_shifted[i + 4 * words] : fill);
        }
#pragma unroll
        for (U i = 0; i < 32; ++i)
        {
            row.output[i] = left ? (i >= bytes ? row.word_shifted[i - bytes] : 0)
                                 : (i + bytes < 32 ? row.word_shifted[i + bytes] : fill);
        }
    }
    return row;
}

template <bool Range>
__device__ AlignedOperands aligned_operands(const Fixed256Record &record, U *counts, bool unary)
{
    AlignedOperands out{};
    out.active = 1;
    word(out.step, record.step);
    out.dst = aligned_address(record.dst, counts);
    const U dst = record.dst >> 5;
    if (unary)
    {
        out.dst.inverse = invert(dst);
    }
    else
    {
        out.src = aligned_address(record.src, counts);
        const U src = record.src >> 5;
        const U disjoint = difference(dst, src);
        const U pair = multiply(dst, src);
        const U inverse = invert(multiply(pair, disjoint));
        const U pair_inverse = multiply(inverse, disjoint);
        out.dst.inverse = multiply(pair_inverse, src);
        out.src.inverse = multiply(pair_inverse, dst);
        out.disjoint = multiply(inverse, pair);
    }
#pragma unroll
    for (U i = 0; i < 16; ++i)
    {
        const U shift = 16 * (i & 1);
        out.x[i] = uint16_t(record.words[9 + i / 2] >> shift);
        out.y[i] = uint16_t(record.words[i / 2] >> shift);
        if constexpr (Range)
        {
            if (counts)
            {
                count_hit(counts, slot(out.x[i], U16Range));
                if (!unary)
                    count_hit(counts, slot(out.y[i], U16Range));
            }
        }
    }
    return out;
}

__device__ AlignedOperands swap_row(const Fixed256Record &record, U *counts)
{
    return aligned_operands<false>(record, counts, false);
}

__device__ AddSubCmpRow add_sub_cmp_row(const Fixed256Record &record, U *counts)
{
    AddSubCmpRow row{};
    row.operands = aligned_operands<true>(record, counts, false);
    const U op = record.code;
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
        row.carry[i] = carry = total < 0 || total >= 65536;
        if (arithmetic)
            row.output[i] = row.difference[i];
        if (counts)
            count_hit(counts, slot(row.difference[i], U16Range));
    }
    if (!arithmetic)
        row.output[0] = carry;
    return row;
}

__device__ EqIsZeroRow eq_is_zero_row(const Fixed256Record &record, U *counts)
{
    EqIsZeroRow row{};
    row.unary = record.code == FixedIsZero;
    row.operands = aligned_operands<true>(record, counts, row.unary);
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

extern "C" cudaError_t native_cpu_heads(const Record *records, U count, U *heads, cudaStream_t stream)
{
    tile_heads<<<tiles(count), BLOCK, 0, stream>>>(records, count, heads);
    return cudaGetLastError();
}

extern "C" cudaError_t native_cpu_expand(const Record *records, U count, const Rom *rom, Spec spec,
                                         const U *tile_prefix, const uint64_t *columns, uint8_t *output,
                                         U *program_counts, U *byte_counts, bool has_padding,
                                         cudaStream_t stream)
{
    if (spec.full)
    {
        expand_rows<true><<<tiles(count), BLOCK, 0, stream>>>(records, count, rom, spec, nullptr, columns,
                                                              output, program_counts, byte_counts);
        return cudaGetLastError();
    }
    expand_rows<false><<<tiles(count), BLOCK, 0, stream>>>(records, count, rom, spec, tile_prefix, columns,
                                                           output, program_counts, byte_counts);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess || !has_padding)
        return status;
    padding<<<1, 1, 0, stream>>>(count, spec, columns, output);
    return cudaGetLastError();
}

extern "C" cudaError_t native_alu_expand(const AluRecord *records, U count, U family, U lanes,
                                         const uint64_t *columns, uint8_t *output, U *counts,
                                         cudaStream_t stream)
{
    const U grid = tiles(((count + lanes - 1) / lanes + 1) * lanes);
    if (family == 0)
        expand_alu<bitwise_row><<<grid, BLOCK, 0, stream>>>(records, count, lanes, columns, output, counts);
    else if (family == 1)
        expand_alu_shared<<<grid, BLOCK, 0, stream>>>(records, count / lanes, lanes, columns, output, counts);
    else
        expand_alu<mul_row><<<grid, BLOCK, 0, stream>>>(records, count, lanes, columns, output, counts);
    return cudaGetLastError();
}

extern "C" cudaError_t native_fixed256_expand(const void *input, U count, U code, const uint64_t *columns,
                                              uint8_t *output, U *counts, cudaStream_t stream)
{
    const U grid = tiles(count + 1);
    const auto *records = static_cast<const Fixed256Record *>(input);
    switch (code)
    {
    case FixedCopy:
        expand_fixed256<reverse_copy_row>
            <<<grid, BLOCK, 0, stream>>>(records, count, columns, output, counts);
        break;
    case FixedMul:
        expand_fixed256<multiply_low_row>
            <<<grid, BLOCK, 0, stream>>>(records, count, columns, output, counts);
        break;
    case FixedSwap:
        expand_fixed256<swap_row><<<grid, BLOCK, 0, stream>>>(records, count, columns, output, counts);
        break;
    case FixedAdd:
        expand_fixed256<add_sub_cmp_row><<<grid, BLOCK, 0, stream>>>(records, count, columns, output, counts);
        break;
    case FixedEq:
        expand_fixed256<eq_is_zero_row><<<grid, BLOCK, 0, stream>>>(records, count, columns, output, counts);
        break;
    case FixedDivRem:
        expand_fixed256<divrem256_row><<<grid, BLOCK, 0, stream>>>(
            static_cast<const DivRem256Record *>(input), count, columns, output, counts);
        break;
    case FixedShl:
        expand_fixed256<shift256_row><<<grid, BLOCK, 0, stream>>>(records, count, columns, output, counts);
        break;
    default:
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
