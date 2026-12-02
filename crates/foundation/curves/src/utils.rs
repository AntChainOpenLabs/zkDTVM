use num::{BigUint, Zero};

/// Invert in a known prime field of order greater than two; a zero residue yields zero.
///
/// Callers own the prime-modulus contract. This preserves the numerical value of the inherited
/// Fermat inversion, including its zero result, without accepting a zero denominator as valid.
pub fn inverse_or_zero(value: &BigUint, modulus: &BigUint) -> BigUint {
    value.modinv(modulus).unwrap_or_else(BigUint::zero)
}
