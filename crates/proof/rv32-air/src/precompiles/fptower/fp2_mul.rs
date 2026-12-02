//! FP2 multiplication is certified directly against the two memory writeback components.
use crate::{
    gadgets::field::{
        folded::{self, coefficient, FoldedModCert},
        lt_u16::FieldLtU16,
    },
    precompiles::{
        fptower::fp2_mul_air::Fp2MulAir,
        ram::{word_limbs, HalfWriteSlot, ReadWord},
    },
    utils::zeroed_f_vec,
};
use curves::{
    params::{FieldParameters, FixedArray},
    weierstrass::{bls12_381::Bls12381BaseField, bn254::Bn254BaseField, FieldType, FpOpField},
};
use derive::AlignedBorrow;
use p3_field::Field;
use rv32::{byte::ByteRecord, precompile_layout::InPlace};
use std::{borrow::BorrowMut, mem::size_of};

pub const fn num_fp2_mul_cols<P: FpOpField>() -> usize {
    size_of::<Fp2MulAssignCols<u8, P>>()
}

pub(super) const CARRY_BITS: u8 = 15;

pub(super) const fn carry_offset(field: FieldType, imaginary: bool) -> i64 {
    match (field, imaginary) {
        (FieldType::Bls12381, false) => 12_768,
        (FieldType::Bls12381, true) => 24_992,
        (FieldType::Bn254, false) => 9_216,
        (FieldType::Bn254, true) => 17_408,
    }
}

const fn check_carry_bounds<P: FpOpField>(imaginary: bool) {
    let product = P::NB_LIMBS as i64 * 65_025;
    let positive = 255 * (folded::modulus_byte_sum(P::MODULUS) + 1);
    let (min, max) = if imaginary {
        (-2 * product, positive)
    } else {
        (-product - 16 * 255, product + positive)
    };
    folded::check_carry_bounds(min, max, CARRY_BITS, carry_offset(P::FIELD_TYPE, imaginary));
}

const _: () = {
    check_carry_bounds::<Bls12381BaseField>(false);
    check_carry_bounds::<Bls12381BaseField>(true);
    check_carry_bounds::<Bn254BaseField>(false);
    check_carry_bounds::<Bn254BaseField>(true);
};

/// Q has N+1 bytes and W contains only the N-1 nonterminal odd carries.
#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct Fp2CertificateCols<T, P: FieldParameters> {
    pub certificate: FoldedModCert<T, P>,
    pub quotient_hi: T,
}

impl<F: Field, P: FpOpField> Fp2CertificateCols<F, P> {
    fn populate(
        &mut self,
        bytes: &mut impl ByteRecord,
        inputs: &[FixedArray<u8, P::Limbs>; 4],
        output: &[u8],
        imaginary: bool,
    ) {
        let n = P::NB_LIMBS;
        let [a, b, c, d] = inputs;
        let residue = |k| {
            let product = if imaginary {
                coefficient(a, d, k) + coefficient(b, c, k)
            } else {
                coefficient(a, c, k) - coefficient(b, d, k)
            };
            let bias = if !imaginary && k >= n { 16 * i64::from(P::MODULUS[k - n]) } else { 0 };
            i64::from(output.get(k).copied().unwrap_or(0)) - product - bias
        };
        self.quotient_hi = F::from_canonical_u8(self.certificate.populate(
            residue,
            8,
            CARRY_BITS,
            carry_offset(P::FIELD_TYPE, imaginary),
            bytes,
        ));
    }
}

#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct Fp2MulAssignCols<T, P: FpOpField> {
    pub is_real: T,
    pub step_lo: T,
    pub step_hi: T,
    pub x_access: FixedArray<HalfWriteSlot<T>, P::WordsCurvePoint>,
    pub y_access: FixedArray<ReadWord<T>, P::WordsCurvePoint>,
    pub c0: Fp2CertificateCols<T, P>,
    pub c1: Fp2CertificateCols<T, P>,
    pub(crate) c0_range: FieldLtU16<T, P::U16Carries>,
    pub(crate) c1_range: FieldLtU16<T, P::U16Carries>,
}

impl<P: FpOpField> Fp2MulAir<P> {
    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        let mut row = zeroed_f_vec(num_fp2_mul_cols::<P>());
        let cols: &mut Fp2MulAssignCols<F, P> = row.as_mut_slice().borrow_mut();
        for range in [&mut cols.c0_range, &mut cols.c1_range] {
            *range.flags.last_mut().unwrap() = F::one();
        }
        row
    }

    /// Memory records own both raw operands and canonical writeback; no result is recomputed.
    pub fn populate_call<F: Field>(
        values: InPlace<'_>,
        cols: &mut Fp2MulAssignCols<F, P>,
        bytes: &mut impl ByteRecord,
    ) {
        let n = P::NB_LIMBS;
        let inputs: [FixedArray<u8, P::Limbs>; 4] = std::array::from_fn(|component| {
            (0..n)
                .map(|i| {
                    let word = (component % 2) * (n / 4) + i / 4;
                    let value = if component < 2 { values.before[word] } else { values.rhs[word] };
                    (value >> (8 * (i % 4))) as u8
                })
                .collect()
        });
        let outputs: [FixedArray<u8, P::Limbs>; 2] = std::array::from_fn(|component| {
            (0..n)
                .map(|i| (values.after[component * (n / 4) + i / 4] >> (8 * (i % 4))) as u8)
                .collect()
        });
        cols.is_real = F::one();

        for input in &inputs {
            bytes.add_u8_range_checks(input);
        }
        cols.c0.populate(bytes, &inputs, &outputs[0], false);
        cols.c1.populate(bytes, &inputs, &outputs[1], true);
        let modulus =
            super::fp2_addsub::modulus_limbs::<P>().collect::<FixedArray<u16, P::U16Limbs>>();
        for (range, output) in [&mut cols.c0_range, &mut cols.c1_range].into_iter().zip(&outputs) {
            let limbs = output
                .chunks_exact(2)
                .map(|d| u16::from_le_bytes([d[0], d[1]]))
                .collect::<FixedArray<u16, P::U16Limbs>>();
            bytes.add_u16_range_checks(&limbs);
            range.populate(&limbs, &modulus, bytes);
        }
        for (cols, &value) in cols.y_access.iter_mut().zip(values.rhs) {
            cols.populate_state(value);
        }
        for (cols, (&before, &after)) in
            cols.x_access.iter_mut().zip(values.before.iter().zip(values.after))
        {
            cols.prev = before.into();
            cols.after = word_limbs(after);
        }
    }
}
