#pragma once
#include "field.cuh"
#include <type_traits>

#include "packed_column.cuh"
#include <stddef.h>

// One descriptor for resident tables and bounded uploaded windows.
struct MatrixRead {
    const void *ptr;
    unsigned stride;
    unsigned row_origin;
    unsigned active_rows;
    const PackedColumnFormat *packed;
    template<typename T, bool Typed=true>
    DEVICE_FORCEINLINE T at(unsigned column, unsigned row) const {
        if constexpr (Typed && std::is_same<T, field::Field>::value) {
            if (packed) {
                const auto c = packed[column];
                if (!c.bytes) {
                    const unsigned r = min(row_origin + row, active_rows) + c.kind;
                    const auto *words = reinterpret_cast<const unsigned *>(static_cast<const unsigned char *>(ptr) + c.offset);
                    return field::Field::from_u32_dynamic((words[r >> 5] >> (r & 31)) & 1);
                }
                const auto p = static_cast<const unsigned char *>(ptr) + c.offset
                    + size_t(min(row_origin + row, active_rows)) * c.bytes;
                return c.bytes == 1 ? field::Field::from_u32_dynamic(*p)
                    : c.bytes == 2 ? field::Field::from_u32_dynamic(*reinterpret_cast<const uint16_t *>(p))
                    : *reinterpret_cast<const field::Field *>(p);
            }
        }
        return static_cast<const T*>(ptr)[size_t(column)*stride +
            min(row_origin+row, active_rows)];
    }
};

static_assert(sizeof(MatrixRead) == 32 && alignof(MatrixRead) == 8);
static_assert(offsetof(MatrixRead, stride) == 8 && offsetof(MatrixRead, row_origin) == 12 &&
              offsetof(MatrixRead, active_rows) == 16 && offsetof(MatrixRead, packed) == 24);
static_assert(offsetof(PackedColumnFormat, offset) == 0 && offsetof(PackedColumnFormat, bytes) == 8 &&
              offsetof(PackedColumnFormat, kind) == 12);

// Return the finite XOR dictionary address only for an exact byte tuple.
DEVICE_FORCEINLINE bool checked_xor_address(unsigned projection,const field::Field *tuple,unsigned &address) {
    const unsigned a=tuple[0].to_u32(),b=tuple[1].to_u32(),z=tuple[2].to_u32();
    const bool exact=a<=255&&b<=255&&z==(a^b)&&(!projection||tuple[3].to_u32()==(z&(projection==1?15u:127u)));
    address=3*(256*a+b)+projection;
    return exact;
}
