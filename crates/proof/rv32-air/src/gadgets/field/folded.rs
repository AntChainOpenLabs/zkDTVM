//! Exact integer relations checked two byte coefficients at a time.

use curves::params::{FieldParameters, FixedArray};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::byte::ByteRecord;

use crate::bytes::air::{
    bit_range_precompute_lc, slice_u8_range_precompute_lc, u8_range_pair_precompute_lc,
};

pub const RADIX: i64 = 1 << 16;

/// Cover the honest byte recurrence and bound each paired residual in KoalaBear.
pub const fn check_carry_bounds(d_min: i64, d_max: i64, carry_bits: u8, offset: i64) {
    let min = -offset;
    let max = (1 << carry_bits) - 1 - offset;
    let p = abi::consts::KOALABEAR_PRIME as i64;
    assert!(carry_bits <= 15 && min <= 0 && max >= 0);
    assert!(min * 255 <= d_min && max * 255 >= d_max);
    assert!(257 * d_min + min - RADIX * max > -p);
    assert!(257 * d_max + max - RADIX * min < p);
}

pub const fn modulus_byte_sum(modulus: &[u8]) -> i64 {
    let mut sum = 0;
    let mut i = 0;
    while i < modulus.len() {
        sum += modulus[i] as i64;
        i += 1;
    }
    sum
}

/// Coefficient of the ordinary byte convolution.
pub fn coefficient(left: &[u8], right: &[u8], degree: usize) -> i64 {
    (degree.saturating_sub(right.len() - 1)..=degree.min(left.len() - 1))
        .map(|i| i64::from(left[i]) * i64::from(right[degree - i]))
        .sum()
}

pub fn at_beta_squared<'a, AB: NativeAirBuilder>(
    builder: &AB,
    coefficients: impl IntoIterator<Item = &'a AB::VarMaybeExt>,
) -> AB::VarExt
where
    AB::VarMaybeExt: 'a,
{
    coefficients
        .into_iter()
        .zip(builder.beta_powers().iter().step_by(2))
        .fold(AB::from_ef(AB::EF::zero()), |sum, (value, power)| {
            sum + power.clone() * value.clone()
        })
}

/// For f(X) = e(X²) + X o(X²), evaluate [e(Y) + 256 o(Y), o(Y)] at Y = beta².
pub fn fold_bytes<AB: NativeAirBuilder>(
    builder: &AB,
    coefficients: &[AB::VarMaybeExt],
) -> [AB::VarExt; 2] {
    let eval = |parity| at_beta_squared::<AB>(builder, coefficients.iter().skip(parity).step_by(2));
    let odd = eval(1);
    [eval(0) + AB::from_ef(AB::EF::from_canonical_u32(256)) * odd.clone(), odd]
}

pub fn radix_delta<AB: NativeAirBuilder>(builder: &AB) -> AB::VarExt {
    builder.beta_powers()[2].clone() - AB::from_ef(AB::EF::from_canonical_u32(RADIX as u32))
}

pub fn folded_product<AB: NativeAirBuilder>(
    left: &[AB::VarExt; 2],
    right: &[AB::VarExt; 2],
    delta: &AB::VarExt,
) -> AB::VarExt {
    left[0].clone() * right[0].clone() + delta.clone() * left[1].clone() * right[1].clone()
}

#[derive(Clone, Debug, AlignedBorrow)]
#[repr(C)]
pub struct FoldedModCert<T, P: FieldParameters> {
    pub quotient: FixedArray<T, P::Limbs>,
    pub odd_carries: FixedArray<T, P::AddWitness>,
}

impl<F: Field, P: FieldParameters> FoldedModCert<F, P> {
    /// Solve the low quotient digits using the inverse of the odd modulus byte,
    /// then check that the leading coefficient closes. No integer division or
    /// heap allocation is needed to form the certificate.
    pub fn populate(
        &mut self,
        coefficient: impl Fn(usize) -> i64,
        top_bits: u8,
        carry_bits: u8,
        offset: i64,
        bytes: &mut impl ByteRecord,
    ) -> u8 {
        let modulus = P::MODULUS;
        let n = P::NB_LIMBS;
        let m0 = modulus[0];
        debug_assert_eq!(m0 & 1, 1);
        let mut inverse = m0;
        for _ in 0..3 {
            inverse = inverse.wrapping_mul(2u8.wrapping_sub(m0.wrapping_mul(inverse)));
        }
        let mut digits = FixedArray::<u8, P::Limbs>::default();
        let mut top = 0u8;
        let mut carry = 0;
        for k in 0..2 * n {
            let mut t = coefficient(k) + carry;
            for j in k.saturating_sub(n).max(1)..=k.min(n - 1) {
                let index = k - j;
                let digit = if index == n { top } else { digits[index] };
                t += i64::from(modulus[j]) * i64::from(digit);
            }
            if k <= n {
                let digit = (-t as u8).wrapping_mul(inverse);
                if k == n {
                    top = digit;
                } else {
                    digits[k] = digit;
                    self.quotient[k] = F::from_canonical_u8(digit);
                }
                t += i64::from(m0) * i64::from(digit);
            }
            debug_assert_eq!(t % 256, 0);
            if k == 2 * n - 1 {
                debug_assert_eq!(t, 0);
            } else {
                carry = t / 256;
                if k % 2 == 1 {
                    let ranged = carry + offset;
                    debug_assert!((0..1 << carry_bits).contains(&ranged));
                    self.odd_carries[k / 2] = F::from_canonical_u16(ranged as u16);
                    bytes.add_bit_range_check(ranged as u16, carry_bits);
                }
            }
        }
        bytes.add_u8_range_checks(&digits);
        debug_assert!(u16::from(top) < 1u16 << top_bits);
        match top_bits {
            0 | 1 => {}
            8 => bytes.add_u8_range_check(top, 0),
            _ => bytes.add_bit_range_check(u16::from(top), top_bits),
        }
        top
    }
}

impl<T: AbstractField, P: FieldParameters> FoldedModCert<T, P> {
    pub fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        builder: &mut AB,
        top: T,
        top_bits: u8,
        carry_bits: u8,
        offset: i64,
        quotient_bias: AB::VarExt,
    ) -> [AB::VarExt; 2] {
        slice_u8_range_precompute_lc(builder, &self.quotient);
        match top_bits {
            0 | 1 => {}
            8 => u8_range_pair_precompute_lc(builder, top.clone(), AB::zero_maybe()),
            _ => bit_range_precompute_lc(builder, top.clone(), T::from_canonical_u8(top_bits)),
        }
        for carry in &self.odd_carries {
            bit_range_precompute_lc(builder, carry.clone(), T::from_canonical_u8(carry_bits));
        }
        let modulus = P::MODULUS
            .iter()
            .map(|&value| T::from_canonical_u8(value))
            .collect::<FixedArray<T, P::Limbs>>();
        let modulus = fold_bytes::<AB>(builder, &modulus);
        let mut quotient = fold_bytes::<AB>(builder, &self.quotient);
        quotient[0] =
            quotient[0].clone() + builder.beta_powers()[P::NB_LIMBS].clone() * top - quotient_bias;
        let delta = radix_delta::<AB>(builder);
        let product = folded_product::<AB>(&quotient, &modulus, &delta);
        let offset = T::from_canonical_u32(offset as u32);
        let carries = self
            .odd_carries
            .iter()
            .map(|c| c.clone() - offset.clone())
            .collect::<FixedArray<T, P::AddWitness>>();
        [product, at_beta_squared::<AB>(builder, &carries) * delta]
    }
}
