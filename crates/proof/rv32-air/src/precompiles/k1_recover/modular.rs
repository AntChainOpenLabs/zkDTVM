//! Exact byte-coefficient certificates for the recovery head and group rows.
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::byte::ByteRecord;

use crate::bytes::air::{
    bit_range_precompute_lc, slice_u16_range_precompute_lc, slice_u8_range_precompute_lc,
};

pub(super) type Bytes<T> = [T; 32];

pub(super) fn c<AB: NativeAirBuilder>(value: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(value).into()
}

pub(super) fn coefficient(a: &[u8; 32], b: &[u8; 32], degree: usize) -> i64 {
    crate::gadgets::field::folded::coefficient(a, b, degree)
}

pub(super) fn digit(value: &[u8], index: usize) -> i64 {
    value.get(index).copied().map_or(0, i64::from)
}

pub(super) fn at_beta<'a, AB: NativeAirBuilder>(
    b: &AB,
    values: impl IntoIterator<Item = &'a AB::VarMaybeExt>,
) -> AB::VarExt
where
    AB::VarMaybeExt: 'a,
{
    values
        .into_iter()
        .zip(b.beta_powers())
        .fold(AB::from_ef(AB::EF::zero()), |sum, (value, power)| {
            sum + power.clone() * value.clone()
        })
}

pub(super) fn halves<T: AbstractField>(bytes: &[T; 32]) -> [T; 16] {
    core::array::from_fn(|i| {
        bytes[2 * i].clone() + T::from_canonical_u32(256) * bytes[2 * i + 1].clone()
    })
}

pub(super) fn raw_halves(bytes: &[u8; 32]) -> [u16; 16] {
    core::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

pub(super) fn set<F: Field>(target: &mut [F; 32], value: &[u8; 32], bytes: &mut impl ByteRecord) {
    *target = value.map(F::from_canonical_u8);
    bytes.add_u8_range_checks(value);
}

pub(super) fn check_bool<AB: NativeAirBuilder>(b: &mut AB, value: AB::VarMaybeExt) {
    b.assert_zero(value.clone() * (value - AB::one_maybe()));
}

/// Certifies E + (q - 4*256^32)*p = 0. Each coefficient recurrence is signed.
/// The wider unpaired carry covers two scaled products, where paired carries
/// would exceed the base-field coefficient bound.
#[derive(AlignedBorrow, Debug, Clone)]
#[repr(C)]
pub(super) struct Modular<T> {
    quotient: [T; 32],
    top: T,
    carry: [T; 63],
}

impl<F: Field> Modular<F> {
    pub(super) fn populate(
        &mut self,
        modulus: &[u8; 32],
        residual: impl Fn(usize) -> i64,
        bytes: &mut impl ByteRecord,
    ) {
        let m0 = modulus[0];
        let mut inverse = m0;
        for _ in 0..3 {
            inverse = inverse.wrapping_mul(2u8.wrapping_sub(m0.wrapping_mul(inverse)));
        }

        let mut quotient = [0u8; 33];
        let mut carry = 0;
        for k in 0usize..64 {
            let mut value = residual(k) + carry - 4 * digit(modulus, k.wrapping_sub(32));
            for i in k.saturating_sub(32).max(1)..=k.min(31) {
                value += i64::from(modulus[i]) * i64::from(quotient[k - i]);
            }
            if k <= 32 {
                quotient[k] = (-value as u8).wrapping_mul(inverse);
                value += i64::from(m0) * i64::from(quotient[k]);
            }
            debug_assert_eq!(value % 256, 0);
            if k < 63 {
                carry = value / 256;
                let digit = u16::try_from(carry + 32768).expect("K1 certificate carry");
                self.carry[k] = F::from_canonical_u16(digit);
                bytes.add_u16_range_check(digit);
            } else {
                debug_assert_eq!(value, 0);
            }
        }
        debug_assert!(quotient[32] < 8);
        set(&mut self.quotient, quotient[..32].try_into().unwrap(), bytes);
        self.top = F::from_canonical_u8(quotient[32]);
        bytes.add_bit_range_check(u16::from(quotient[32]), 3);
    }
}

impl<T: AbstractField> Modular<T> {
    pub(super) const LOOKUPS: usize = 80;

    pub(super) fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        modulus: &[u8; 32],
    ) -> AB::VarExt {
        slice_u8_range_precompute_lc(b, &self.quotient);
        bit_range_precompute_lc(b, self.top.clone(), c::<AB>(3));
        slice_u16_range_precompute_lc(b, &self.carry);
        let modulus = modulus.map(T::from_canonical_u8);
        let quot = at_beta::<AB>(b, &self.quotient)
            + b.beta_powers()[32].clone() * (self.top.clone() - c::<AB>(4));
        let carry = self.carry.clone().map(|value| value - c::<AB>(32768));
        let delta = b.beta_powers()[1].clone() - AB::from_ef(AB::EF::from_canonical_u32(256));
        at_beta::<AB>(b, &modulus) * quot + delta * at_beta::<AB>(b, &carry)
    }
}

// Each residual has at most three scaled byte products in the same direction.
// A further byte convolution comes from the bounded quotient. Bound before
// evaluating the polynomial so vanishing in KoalaBear implies integer equality.
const _: () = {
    const B: i64 = 4 * 32 * 65_025 + 4096;
    assert!(B + 257 * 32768 < abi::consts::KOALABEAR_PRIME as i64);
};
