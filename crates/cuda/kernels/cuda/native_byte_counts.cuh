#pragma once

#include <stdint.h>

// Matches the fixed Byte table in rv32. A request shares one array
// across the native witness writers, with opcode as the innermost index.
namespace native_byte {
enum Opcode : uint32_t {
    AndByte = 0, OrByte = 1, XorByte = 2, U8Range = 3, ShrCarry = 4,
    MSB = 5, BitRange = 6, U16Range = 7,
    XorSplit1 = 9, XorSplit7 = 15, KeccakChi = 16,
};

__device__ constexpr uint32_t xor_split(uint32_t shift) { return XorSplit1 + shift - 1; }

__device__ constexpr uint32_t slot(uint32_t row, uint32_t opcode) {
    return (KeccakChi + 1) * row + opcode;
}
}

