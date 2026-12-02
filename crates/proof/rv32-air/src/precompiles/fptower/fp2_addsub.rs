use crate::precompiles::fptower::fp2_addsub_air::Fp2AddSubAir;
use std::{borrow::BorrowMut, mem::size_of};

use crate::utils::zeroed_f_vec;
use curves::{params::FixedArray, weierstrass::FpOpField};
use derive::AlignedBorrow;
use p3_field::Field;
use rv32::{byte::ByteRecord, field_op::FieldOperation, precompile_layout::InPlace};

use crate::{
    gadgets::field::lt_u16::FieldLtU16,
    precompiles::ram::{CompactRamSlot, CompactReadWord},
};

pub const fn num_fp2_addsub_cols<P: FpOpField>() -> usize {
    size_of::<Fp2AddSubAssignCols<u8, P>>()
}

/// A set of columns for the Fp2AddSub operation.
#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct Fp2AddSubAssignCols<T, P: FpOpField> {
    pub is_real: T,
    pub step_lo: T,
    pub step_hi: T,
    pub is_add: T,
    pub x_access: FixedArray<CompactRamSlot<T>, P::WordsCurvePoint>,
    pub y_access: FixedArray<CompactReadWord<T>, P::WordsCurvePoint>,
    pub(crate) components: [ComponentCols<T, P>; 2],
}

#[derive(Debug, Clone)]
#[repr(C)]
pub(crate) struct ComponentCols<T, P: FpOpField> {
    pub quotient: T,
    pub carries: FixedArray<T, P::U16Carries>,
    pub range: FieldLtU16<T, P::U16Carries>,
}

pub(super) fn modulus_limbs<P: FpOpField>(
) -> impl DoubleEndedIterator<Item = u16> + ExactSizeIterator {
    P::MODULUS.chunks_exact(2).map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]))
}

fn word_limbs(word: u32) -> [u16; 2] {
    [word as u16, (word >> 16) as u16]
}

impl<F: Field, P: FpOpField> ComponentCols<F, P> {
    fn populate(
        &mut self,
        bytes: &mut impl ByteRecord,
        x: &[u16],
        y: &[u16],
        z: &[u16],
        add: bool,
    ) {
        let sign = if add { 1 } else { -1 };
        let coefficient = |i: usize| i32::from(x[i]) + sign * i32::from(y[i]) - i32::from(z[i]);
        // The odd modulus makes the low limb determine the quotient bit.
        let quotient = i32::from(coefficient(0) % 65536 != 0);
        self.quotient = F::from_bool(quotient != 0);
        let mut carry = 0;
        for (i, modulus) in modulus_limbs::<P>().enumerate() {
            bytes.add_u16_range_check(z[i]);
            let residual = coefficient(i) - sign * quotient * i32::from(modulus) + carry;
            debug_assert_eq!(residual % 65536, 0);
            carry = residual / 65536;
            if i < self.carries.len() {
                self.carries[i] = match carry {
                    -1 => -F::one(),
                    0 => F::zero(),
                    1 => F::one(),
                    _ => unreachable!("16-bit FP2 carry"),
                };
            }
        }
        debug_assert_eq!(carry, 0);
        let modulus = modulus_limbs::<P>().collect::<FixedArray<u16, P::U16Limbs>>();
        self.range.populate(z, &modulus, bytes);
    }
}

impl<P: FpOpField> Fp2AddSubAir<P> {
    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        let mut row = zeroed_f_vec(num_fp2_addsub_cols::<P>());
        let cols: &mut Fp2AddSubAssignCols<F, P> = row.as_mut_slice().borrow_mut();
        cols.is_add = F::one();
        for component in &mut cols.components {
            *component.range.flags.last_mut().unwrap() = F::one();
        }
        row
    }

    pub fn populate_call<F: Field>(
        row: &mut [F],
        values: InPlace<'_>,
        operation: FieldOperation,
        bytes: &mut impl ByteRecord,
    ) {
        let cols: &mut Fp2AddSubAssignCols<F, P> = row.borrow_mut();
        cols.is_real = F::one();
        cols.is_add = F::from_bool(operation == FieldOperation::Add);

        let words = P::NB_LIMBS / 4;
        for (i, component) in cols.components.iter_mut().enumerate() {
            let range = i * words..(i + 1) * words;
            let halves = |input: &[u32]| {
                input[range.clone()]
                    .iter()
                    .flat_map(|&v| word_limbs(v))
                    .collect::<FixedArray<u16, P::U16Limbs>>()
            };
            let [x, y, z] = [values.before, values.rhs, values.after].map(halves);
            component.populate(bytes, &x, &y, &z, operation == FieldOperation::Add);
        }

        for i in 0..cols.y_access.len() {
            cols.y_access[i].0 = crate::precompiles::ram::word_limbs(values.rhs[i]);
        }
        for i in 0..cols.x_access.len() {
            cols.x_access[i].prev = crate::precompiles::ram::word_limbs(values.before[i]);
            cols.x_access[i].after = crate::precompiles::ram::word_limbs(values.after[i]);
        }
    }
}
