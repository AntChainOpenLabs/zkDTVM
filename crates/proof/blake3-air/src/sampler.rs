//! Four-byte candidate decoding. The transcript controller owns candidate
//! order and requires the first accepted field candidate to end its event.
use crate::byte::XorByteBuses;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
    ops::Deref,
};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::ir::air::{NativeAir, NativeAirBuilder, RowColumn};

#[derive(Debug, Clone, Copy)]
pub struct SamplerBuses {
    pub xor: XorByteBuses,
    pub mask: u32,
}
impl SamplerBuses {
    pub fn mask_denominator<AB: NativeAirBuilder>(
        &self,
        b: &AB,
        values: impl IntoIterator<Item = AB::VarMaybeExt>,
    ) -> AB::VarExt {
        b.lookup_denominator(
            AB::VarMaybeExt::from(AB::F::from_canonical_u32(self.xor.kind)),
            core::iter::once(AB::VarMaybeExt::from(AB::F::from_canonical_u32(self.mask)))
                .chain(values),
        )
    }
}

#[repr(C)]
#[derive(Debug, Clone, AlignedBorrow)]
pub struct SampleCols<T> {
    /// Byte zero is the first byte popped from the digest's LIFO output.
    pub raw: [T; 4],
    pub high7: T,
    pub high_inverse: T,
    pub low_inverse: T,
    pub raw_reject: T,
    pub is_field: T,
    pub reject: T,
    pub bits: T,
    pub byte_bits: [T; 4],
    pub masked: [T; 4],
    pub value: T,
}
pub const SAMPLE_WIDTH: usize = size_of::<SampleCols<u8>>();
pub const SAMPLE_LOOKUPS: usize = 5;
impl<F: PrimeField32> SampleCols<F> {
    pub fn populate(&mut self, raw: u32, bits: Option<usize>) {
        const {
            assert!(F::ORDER_U32 == <prover_core::KoalaBear as PrimeField32>::ORDER_U32);
        }
        debug_assert!(bits.is_none_or(|n| n <= 30));
        let bytes = raw.to_le_bytes();
        let high = bytes[3] & 127;
        let low = bytes[..3].iter().map(|b| u32::from(*b)).sum::<u32>();
        self.raw = bytes.map(F::from_canonical_u8);
        self.high7 = F::from_canonical_u8(high);
        self.high_inverse = -crate::canonical::small_inverse::<F>(usize::from(127 - high));
        self.low_inverse = crate::canonical::small_inverse::<F>(low as usize);
        self.raw_reject = F::from_bool(raw & 0x7fffffff >= F::ORDER_U32);
        self.is_field = F::from_bool(bits.is_none());
        self.reject = self.is_field * self.raw_reject;
        self.bits = F::from_canonical_usize(bits.unwrap_or(0));
        self.byte_bits = core::array::from_fn(|i| {
            F::from_canonical_usize(bits.unwrap_or(0).saturating_sub(8 * i).min(8))
        });
        self.masked = core::array::from_fn(|i| {
            F::from_canonical_u32(
                u32::from(bytes[i]) & ((1u32 << self.byte_bits[i].as_canonical_u32()) - 1),
            )
        });
        self.value =
            F::from_wrapped_u32(bits.map_or(raw & 0x7fffffff, |n| raw & ((1u32 << n) - 1)));
    }
}
#[derive(Debug, Clone, Copy)]
pub struct BlakeSampleAir {
    pub buses: SamplerBuses,
}
impl<F: Field> BaseAir<F> for BlakeSampleAir {
    fn width(&self) -> usize {
        SAMPLE_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for BlakeSampleAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        SAMPLE_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        5
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &SampleCols<AB::VarMaybeExt> = b.main()[..SAMPLE_WIDTH].borrow();
            let q = q.clone();
            self.buses.xor.retain(
                b,
                2,
                &[q.raw[3].clone(), AB::zero_maybe(), q.raw[3].clone(), q.high7.clone()],
            );
            for i in 0..4 {
                let cap =
                    AB::VarMaybeExt::from(AB::F::from_canonical_usize(if i == 3 { 6 } else { 8 }));
                let d = self.buses.mask_denominator(
                    b,
                    [cap, q.byte_bits[i].clone(), q.raw[i].clone(), q.masked[i].clone()],
                );
                b.retain_precomputed(d);
            }
        }
        {
            for _ in 0..SAMPLE_LOOKUPS {
                b.recv(AB::one_maybe());
            }
        }
        {
            assert_eq!(AB::F::ORDER_U32, <prover_core::KoalaBear as PrimeField32>::ORDER_U32);
            let matrix = b.project_columns((0..SAMPLE_WIDTH).map(RowColumn::Main));
            let row = matrix.row_slice(0);
            let q: &SampleCols<AB::VarMaybeExt> = row.deref()[..SAMPLE_WIDTH].borrow();
            let one = AB::one_maybe();
            for flag in [&q.raw_reject, &q.is_field] {
                b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
            }
            let high = q.high7.clone() - AB::VarMaybeExt::from(AB::F::from_canonical_u32(127));
            let low = q.raw[..3].iter().cloned().sum::<AB::VarMaybeExt>();
            // raw_reject iff high7=127 and at least one low byte is nonzero.
            // Both implications are constrained, including the p-1 boundary.
            b.assert_zero(q.raw_reject.clone() * high.clone());
            b.assert_zero(
                low.clone()
                    * (high * q.high_inverse.clone() - (one.clone() - q.raw_reject.clone())),
            );
            b.assert_zero(q.raw_reject.clone() * (low * q.low_inverse.clone() - one.clone()));
            b.assert_eq(q.reject.clone(), q.is_field.clone() * q.raw_reject.clone());
            b.assert_eq(q.bits.clone(), q.byte_bits.iter().cloned().sum::<AB::VarMaybeExt>());
            b.assert_zero(q.is_field.clone() * q.bits.clone());
            // Mask widths form a little-endian prefix: a later nonempty byte
            // requires all eight bits of its predecessor. The final byte is <=6.
            for i in 0..3 {
                b.assert_zero(
                    (q.byte_bits[i].clone() - AB::VarMaybeExt::from(AB::F::from_canonical_u32(8)))
                        * q.byte_bits[i + 1].clone(),
                );
            }
            let pack = |bytes: &[AB::VarMaybeExt]| {
                bytes.iter().rev().fold(AB::zero_maybe(), |acc, v| {
                    acc * AB::F::from_canonical_u32(256) + v.clone()
                })
            };
            let field =
                pack(&[q.raw[0].clone(), q.raw[1].clone(), q.raw[2].clone(), q.high7.clone()]);
            b.assert_eq(
                q.value.clone(),
                q.is_field.clone() * field + (one - q.is_field.clone()) * pack(&q.masked),
            );
        }
    }
}

pub fn sample_row<F: PrimeField32>(raw: u32, bits: Option<usize>) -> Vec<F> {
    let mut row = vec![F::zero(); SAMPLE_WIDTH];
    let q: &mut SampleCols<F> = row.as_mut_slice().borrow_mut();
    q.populate(raw, bits);
    row
}

/// All 4096 entries: 9*256 ordinary masks plus 7*256 terminal masks.
/// Eight consecutive (cap, bits, byte, masked byte) tuples occupy each row.
pub const MASK_TABLE_LANES: usize = 8;
pub const MASK_TABLE_WIDTH: usize = MASK_TABLE_LANES;
pub const MASK_TABLE_PREP_WIDTH: usize = 4 * MASK_TABLE_LANES;
const MASK_CAPS: [usize; 2] = [8, 6];
const SECOND_START: usize = (MASK_CAPS[0] + 1) * 256;
const MASK_ENTRIES: usize = SECOND_START + (MASK_CAPS[1] + 1) * 256;
pub const MASK_TABLE_HEIGHT: usize = MASK_ENTRIES / MASK_TABLE_LANES;

pub fn mask_fixed_trace<F: Field>() -> RowMajorMatrix<F> {
    let mut values = Vec::with_capacity(MASK_TABLE_HEIGHT * MASK_TABLE_PREP_WIDTH);
    for cap in MASK_CAPS.map(|cap| cap as u32) {
        for bits in 0..=cap {
            for byte in 0..256u32 {
                values
                    .extend([cap, bits, byte, byte & ((1 << bits) - 1)].map(F::from_canonical_u32));
            }
        }
    }
    RowMajorMatrix::new(values, MASK_TABLE_PREP_WIDTH)
}
#[derive(Debug, Clone, Copy)]
pub struct ByteMaskAir {
    pub buses: SamplerBuses,
}
impl<F: Field> BaseAir<F> for ByteMaskAir {
    fn width(&self) -> usize {
        MASK_TABLE_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for ByteMaskAir {
    fn width(&self) -> usize {
        MASK_TABLE_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        5
    }
    fn build(&self, b: &mut AB) {
        {
            let prep = b.preprocessed().to_vec();
            for entry in prep.chunks_exact(4) {
                let d = self.buses.mask_denominator(b, entry.to_vec());
                b.retain_precomputed(d);
            }
        }
        {
            let m = b.project_columns((0..MASK_TABLE_WIDTH).map(RowColumn::Main));
            let row = m.row_slice(0);
            for multiplicity in row.iter() {
                b.send(multiplicity.clone());
            }
        }
    }
}

pub struct ByteMaskCounts {
    counts: Vec<u32>,
}
impl Default for ByteMaskCounts {
    fn default() -> Self {
        Self { counts: vec![0; MASK_ENTRIES] }
    }
}
impl ByteMaskCounts {
    pub fn record(&mut self, cap: usize, bits: usize, byte: u8) {
        self.record_count(cap, bits, byte, 1);
    }
    pub fn record_count(&mut self, cap: usize, bits: usize, byte: u8, amount: u32) {
        assert!(MASK_CAPS.contains(&cap) && bits <= cap);
        let start = if cap == MASK_CAPS[0] { 0 } else { SECOND_START };
        let v = &mut self.counts[start + 256 * bits + usize::from(byte)];
        *v = v.checked_add(amount).expect("mask multiplicity overflow");
    }

    /// Only transcript state sends mask lookups. Each logical state row,
    /// including padding, sends four, and a node has at most 2^22 state rows.
    pub fn native_counts(&self) -> &[u32] {
        &self.counts
    }
    pub fn trace<F: PrimeField32>(&self) -> RowMajorMatrix<F> {
        RowMajorMatrix::new(
            self.native_counts().iter().copied().map(F::from_canonical_u32).collect(),
            MASK_TABLE_WIDTH,
        )
    }
}
