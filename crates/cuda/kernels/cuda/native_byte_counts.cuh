#pragma once

#include <stdint.h>

// Native witness writers share the counter layout from rv64::byte.
namespace native_byte {
#include "byte_layout.cuh"

__device__ constexpr uint32_t xor_split(uint32_t shift) { return XorSplit1 + shift - 1; }

__device__ constexpr uint32_t slot(uint32_t row, uint32_t opcode) {
    return BYTE_STRIDE * row + opcode;
}
} // namespace native_byte

