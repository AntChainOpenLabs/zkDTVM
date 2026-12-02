#pragma once
#include "../memory.cuh"
#include <stddef.h>

// Original compressed/packed column view shared by all physical layouts.
struct OriginalColumn {
    const field::Field *ptr;
    uint32_t row_stride, true_height;
    DEVICE_FORCEINLINE field::Field at(unsigned row) const {
        if (!ptr) return field::Field::zero();
        if ((row_stride & ~31u) == 0x60000000u) {
            const unsigned bit = min(row, true_height) + (row_stride & 31u);
            return field::Field::from_u32_dynamic((reinterpret_cast<const unsigned *>(ptr)[bit >> 5] >> (bit & 31)) & 1);
        }
        const unsigned tag = row_stride >> 30;
        if (tag == 3) {
            // For front padding, height stores the first live logical row
            // and physical row zero is the only stored padding row.
            const unsigned original = row < true_height ? 0 : row - true_height + 1;
            return memory::load_ca(ptr + size_t(original) * (row_stride & 0x3fffffffu));
        }
        const unsigned original = min(row, true_height);
        if (!tag) return memory::load_ca(ptr + size_t(original) * row_stride);
        const unsigned bytes = tag == 1 ? 1 : 2;
        const auto p = reinterpret_cast<const unsigned char *>(ptr)
            + size_t(original) * (row_stride & 0x3fffffffu) * bytes;
        return bytes == 1 ? field::Field::from_u32_dynamic(*p)
            : field::Field::from_u32_dynamic(*reinterpret_cast<const uint16_t *>(p));
    }
};
static_assert(sizeof(OriginalColumn) == 16 && alignof(OriginalColumn) == 8);

// One scalar physical column, with explicit extension coefficient strides.
// Packing, opening and NTT read the same original coordinates and padding.
struct CompactColumn {
    const field::Field *lane[32];
    uint32_t row_stride[32];
    uint32_t true_height[32];
    uint32_t prefix_bits, tail_bits, suffix;

    DEVICE_FORCEINLINE field::Field at(unsigned row) const {
        const unsigned source_lane = row >> prefix_bits;
        const unsigned x = row & ((1u << prefix_bits) - 1);
        const unsigned packed_height = true_height[source_lane];
        unsigned source_row = (x << tail_bits) | suffix;
        // Clamp in original row coordinates, including partially filled strides.
        const unsigned stride_bits = (packed_height >> 24) & 3u;
        source_row = (source_row << stride_bits) | (packed_height >> 28);
        return OriginalColumn{lane[source_lane], row_stride[source_lane], packed_height & 0x00ffffffu}
            .at(source_row);
    }
};
static_assert(sizeof(CompactColumn) == 528 && alignof(CompactColumn) == 8);
static_assert(offsetof(CompactColumn, prefix_bits) == 512);
