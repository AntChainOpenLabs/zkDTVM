use num::{BigUint, One};
use serde::{Deserialize, Serialize};

use crate::{
    fixed_uint::FixedUint,
    params::{FieldParameters, Length},
};

/// Although `U256` is technically not a field, we utilize `FieldParameters` here for compatibility.
/// This approach is specifically for the `FieldOps` multiplication operation, which employs these
/// parameters solely as a modulus, rather than enforcing the requirement of being a proper field.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct U256Field;

impl FieldParameters for U256Field {
    type Limbs = Length<32>;
    type U16Limbs = Length<16>;
    type U16Carries = Length<15>;
    type AddWitness = Length<32>;
    type WordsFieldElement = Length<8>;
    type WordsCurvePoint = Length<16>;

    /// The modulus of the field. It is represented as a little-endian array of 33 bytes.
    const MODULUS: &'static [u8] = &[
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1,
    ];

    /// The modulus of U256 is 2^256.
    fn modulus() -> BigUint {
        BigUint::one() << 256
    }
}

/// Multiply two eight-word little-endian integers and return eight little-endian words.
/// A zero modulus means reduction modulo 2^256; nonzero moduli use ordinary remainder.
/// Input arrays are snapshots, so guest-memory aliasing is handled before this pure operation.
pub fn mul_mod(x: &[u32; 8], y: &[u32; 8], modulus: &[u32; 8]) -> [u32; 8] {
    mul_div_rem(x, y, modulus).1
}

/// Return the complete quotient and the little-endian remainder of a wide product.
pub fn mul_div_rem(x: &[u32; 8], y: &[u32; 8], modulus: &[u32; 8]) -> ([u64; 8], [u32; 8]) {
    use ruint::aliases::{U256, U512};
    let limbs = |words: &[u32; 8]| {
        core::array::from_fn(|i| u64::from(words[2 * i]) | (u64::from(words[2 * i + 1]) << 32))
    };
    let product: U512 = U256::from_limbs(limbs(x)).widening_mul(U256::from_limbs(limbs(y)));
    let mut divisor = [0; 8];
    divisor[..4].copy_from_slice(&limbs(modulus));
    divisor[4] = u64::from(*modulus == [0; 8]);
    let (quotient, remainder) = product.div_rem(U512::from_limbs(divisor));
    (
        quotient.into_limbs(),
        core::array::from_fn(|i| (remainder.as_limbs()[i / 2] >> (32 * (i % 2))) as u32),
    )
}

/// Quotient and remainder of two eight-word little-endian integers.
pub fn div_rem(x: &[u32; 8], y: &[u32; 8]) -> ([u32; 8], [u32; 8]) {
    let (quotient, remainder) = FixedUint::<4>::from_words(x).div_rem(FixedUint::from_words(y));
    div_rem_words(quotient, remainder)
}

/// Quotient and remainder of a 257-bit sum by a modulus of at least two.
pub fn add_div_rem(x: &[u32; 8], y: &[u32; 8], m: &[u32; 8]) -> ([u32; 8], [u32; 8]) {
    let (quotient, remainder) = FixedUint::<4>::from_words(x)
        .add_div_rem(FixedUint::from_words(y), FixedUint::from_words(m));
    div_rem_words(quotient, remainder)
}

fn div_rem_words(quotient: FixedUint<4>, remainder: FixedUint<4>) -> ([u32; 8], [u32; 8]) {
    let mut q = [0; 8];
    let mut r = [0; 8];
    quotient.write_words(&mut q);
    remainder.write_words(&mut r);
    (q, r)
}

#[cfg(test)]
mod tests {
    use super::mul_mod;
    #[test]
    fn fixed_width_modular_product() {
        let mut two = [0; 8];
        two[0] = 2;
        let mut one = [0; 8];
        one[0] = 1;
        assert_eq!(
            mul_mod(&[u32::MAX; 8], &two, &[0; 8]),
            [u32::MAX - 1, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX]
        );
        assert_eq!(mul_mod(&two, &two, &one), [0; 8]);
        let mut three = [0; 8];
        three[0] = 3;
        assert_eq!(mul_mod(&two, &two, &three), one);
    }
}
