#pragma once

namespace field_config
{
    // Must stay synchronized with `cuda/jit/prelude_0.cuh` (`Field::*`)
    // and `pcs::koalabear::KoalaBear` (p = 2^31 - 2^24 + 1).
    static constexpr unsigned TWO_ADICITY = 24;
    static constexpr unsigned P = 0x7f000001;
    static constexpr unsigned MONTY_MU = 0x7effffff;
    static constexpr unsigned MONTY_BITS = 32;
    static constexpr unsigned R2 = 0x17f7efe4;
    static constexpr unsigned TWO_ADIC_GENERATOR = 0x6ac49f88;
    static_assert(P == 0x7f000001u, "KoalaBear modulus P mismatch");
    static_assert(P * MONTY_MU == 0xffffffffu, "KoalaBear MONTY_MU mismatch (-P^-1 mod 2^32)");
    static_assert(
        static_cast<unsigned>(
            ((((unsigned long long)1u << 32) % P) * ((((unsigned long long)1u << 32) % P))) % P
        ) == R2,
        "KoalaBear R2 mismatch (2^64 mod P)"
    );
} // namespace field_config
