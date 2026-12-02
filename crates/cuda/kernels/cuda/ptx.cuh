#pragma once

#include "common.cuh"

namespace ptx
{

    DEVICE_FORCEINLINE uint32_t mul_lo(const uint32_t x, const uint32_t y)
    {
        uint32_t result;
        asm("mul.lo.u32 %0, %1, %2;" : "=r"(result) : "r"(x), "r"(y));
        return result;
    }

    DEVICE_FORCEINLINE uint32_t mul_hi(const uint32_t x, const uint32_t y)
    {
        uint32_t result;
        asm("mul.hi.u32 %0, %1, %2;" : "=r"(result) : "r"(x), "r"(y));
        return result;
    }

    DEVICE_FORCEINLINE uint32_t mad_lo_cc(const uint32_t x, const uint32_t y, const uint32_t z)
    {
        uint32_t result;
        asm volatile("mad.lo.cc.u32 %0, %1, %2, %3;" : "=r"(result) : "r"(x), "r"(y), "r"(z));
        return result;
    }

    DEVICE_FORCEINLINE uint32_t madc_hi(const uint32_t x, const uint32_t y, const uint32_t z)
    {
        uint32_t result;
        asm volatile("madc.hi.u32 %0, %1, %2, %3;" : "=r"(result) : "r"(x), "r"(y), "r"(z));
        return result;
    }
} // namespace ptx
