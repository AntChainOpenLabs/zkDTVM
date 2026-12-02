//! Canonical KoalaBear LE32 encoding shared by hash inputs and field samples.
use crate::byte::XorByteBuses;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
    ops::Deref,
};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use prover_core::ir::air::{NativeAir, NativeAirBuilder, RowColumn};

// Canonical residues, shared by the two KoalaBear witness writers. The recurrence
// inv(i) = -(p / i) * inv(p % i) computes every entry without field inversions.
static SMALL_INVERSES: [u32; 892] = {
    let mut table = [0u32; 892];
    table[1] = 1;
    let p = <prover_core::KoalaBear as PrimeField32>::ORDER_U32 as u64;
    let mut i = 2usize;
    while i < table.len() {
        table[i] = (p - (p / i as u64) * table[(p % i as u64) as usize] as u64 % p) as u32;
        i += 1;
    }
    table
};

pub(crate) fn small_inverse<F: PrimeField32>(value: usize) -> F {
    const {
        assert!(F::ORDER_U32 == <prover_core::KoalaBear as PrimeField32>::ORDER_U32);
    }
    F::from_canonical_u32(SMALL_INVERSES[value])
}

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct CanonicalFieldCols<T> {
    pub value: T,
    pub bytes: [T; 4],
    pub high_inverse: T,
}
pub const CANONICAL_FIELD_WIDTH: usize = size_of::<CanonicalFieldCols<u8>>();

impl<F: PrimeField32> CanonicalFieldCols<F> {
    pub fn populate(&mut self, value: F) {
        self.value = value;
        (self.bytes, self.high_inverse) = canonical_certificate(value);
    }
}

/// Byte certificate for consumers that derive the scalar instead of storing an affine copy.
#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct CanonicalBytesCols<T> {
    pub bytes: [T; 4],
    pub high_inverse: T,
}
impl<T: AbstractField> CanonicalBytesCols<T> {
    pub fn value(&self) -> T {
        self.bytes
            .iter()
            .rev()
            .fold(T::zero(), |acc, byte| acc * T::from_canonical_u32(256) + byte.clone())
    }
}
impl<F: PrimeField32> CanonicalBytesCols<F> {
    pub fn populate(&mut self, value: F) {
        (self.bytes, self.high_inverse) = canonical_certificate(value);
    }
}

fn canonical_certificate<F: PrimeField32>(value: F) -> ([F; 4], F) {
    assert_eq!(
        F::ORDER_U32,
        <prover_core::KoalaBear as PrimeField32>::ORDER_U32,
        "canonical encoding is KoalaBear-specific"
    );
    let bytes = value.as_canonical_u32().to_le_bytes();
    (bytes.map(F::from_canonical_u8), -small_inverse::<F>(usize::from(127 - bytes[3])))
}

/// Four membership requests certify bytes 0..2 and a seven-bit high byte.
/// The same shared XOR provider certifies compression and canonical encoding.
pub fn precompute_canonical<AB: NativeAirBuilder>(
    b: &mut AB,
    q: &CanonicalFieldCols<AB::VarMaybeExt>,
    buses: XorByteBuses,
) {
    precompute_canonical_bytes(b, &q.bytes, buses);
}

pub fn precompute_canonical_bytes<AB: NativeAirBuilder>(
    b: &mut AB,
    bytes: &[AB::VarMaybeExt; 4],
    buses: XorByteBuses,
) {
    for (i, byte) in bytes.iter().enumerate() {
        let values = [byte.clone(), AB::zero_maybe(), byte.clone(), byte.clone()];
        buses.retain(b, if i == 3 { 2 } else { 0 }, &values[..if i == 3 { 4 } else { 3 }]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prover_core::KoalaBear;
    #[test]
    fn complete_small_inverse_domain_matches_field_oracle() {
        for value in 0..892 {
            let expected =
                KoalaBear::from_canonical_usize(value).try_inverse().unwrap_or(KoalaBear::zero());
            assert_eq!(small_inverse::<KoalaBear>(value), expected);
        }
    }
}

pub fn eval_canonical<AB: NativeAirBuilder>(b: &mut AB, q: &CanonicalFieldCols<AB::VarMaybeExt>)
where
    AB::F: PrimeField32,
{
    let packed =
        q.bytes.iter().rev().fold(AB::zero_maybe(), |acc, byte| {
            acc * AB::F::from_canonical_u32(256) + byte.clone()
        });
    b.assert_eq(q.value.clone(), packed);
    eval_canonical_bytes(b, &q.bytes, q.high_inverse.clone());
}

/// The certificate alone is sufficient when the consumer derives its value
/// from these bytes, rather than storing a second scalar copy.
pub fn eval_canonical_bytes<AB: NativeAirBuilder>(
    b: &mut AB,
    bytes: &[AB::VarMaybeExt; 4],
    high_inverse: AB::VarMaybeExt,
) where
    AB::F: PrimeField32,
{
    assert_eq!(
        AB::F::ORDER_U32,
        <prover_core::KoalaBear as PrimeField32>::ORDER_U32,
        "canonical encoding is KoalaBear-specific"
    );
    // If high=127, all three low bytes must be zero; otherwise the inverse
    // exists. Their sum is at most 765, so zero cannot hide a field wrap.
    let low_sum = bytes[0].clone() + bytes[1].clone() + bytes[2].clone();
    b.assert_zero(
        low_sum
            * ((bytes[3].clone() - AB::VarMaybeExt::from(AB::F::from_canonical_u32(127)))
                * high_inverse
                - AB::one_maybe()),
    );
}

#[derive(Debug, Clone, Copy)]
pub struct CanonicalFieldAir {
    pub xor_buses: XorByteBuses,
}
impl<F: Field> BaseAir<F> for CanonicalFieldAir {
    fn width(&self) -> usize {
        CANONICAL_FIELD_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for CanonicalFieldAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        CANONICAL_FIELD_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        5
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CanonicalFieldCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            precompute_canonical(b, &q, self.xor_buses);
        }
        {
            for _ in 0..4 {
                b.recv(AB::one_maybe());
            }
        }
        {
            let matrix = b.project_columns((0..CANONICAL_FIELD_WIDTH).map(RowColumn::Main));
            let row = matrix.row_slice(0);
            eval_canonical(b, row.deref().borrow());
        }
    }
}

pub fn canonical_field_row<F: PrimeField32>(value: F) -> Vec<F> {
    let mut row = vec![F::zero(); CANONICAL_FIELD_WIDTH];
    let q: &mut CanonicalFieldCols<F> = row.as_mut_slice().borrow_mut();
    q.populate(value);
    row
}
