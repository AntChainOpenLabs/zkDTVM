#pragma once

#include "field.cuh"

namespace memory
{
    DEVICE_FORCEINLINE field::Field load_g(const field::Field *address)
    {
        return field::Field(__ldg(&address->val));
    }

    DEVICE_FORCEINLINE field::Field load_cg(const field::Field *address)
    {
        return field::Field(__ldcg(&address->val));
    }

    DEVICE_FORCEINLINE field::Field load_ca(const field::Field *address)
    {
        return field::Field(__ldca(&address->val));
    }

    DEVICE_FORCEINLINE void store_cg(field::Field *address, const field::Field &value)
    {
        __stcg(&address->val, value.val);
    }
    DEVICE_FORCEINLINE void store_cg(uint64_t *address, uint64_t value)
    {
        const uint2 words = make_uint2(static_cast<unsigned>(value), static_cast<unsigned>(value >> 32));
        __stcg(reinterpret_cast<uint2 *>(address), words);
    }
} // namespace memory
