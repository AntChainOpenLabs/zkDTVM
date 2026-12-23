//! FP2 add/sub with two canonical results in the RAM writeback columns.
use super::fp2_addsub::{modulus_limbs, num_fp2_addsub_cols, Fp2AddSubAssignCols};
use crate::{
    bytes::air::{slice_u16_range_lookup, slice_u16_range_precompute_lc},
    gadgets::field::{folded::at_beta_squared, lt_u16::FieldLtU16},
    precompiles::ram::RamBindings,
};
use curves::{
    params::FixedArray,
    weierstrass::{FieldType, FpOpField},
};
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv64::syscalls::SyscallCode;
use std::{borrow::Borrow, marker::PhantomData};

#[derive(Clone, Copy)]
pub struct Fp2AddSubAir<P: FpOpField>(PhantomData<P>);

impl<P: FpOpField> Default for Fp2AddSubAir<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<P: FpOpField> Fp2AddSubAir<P> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<F: Field, P: FpOpField> BaseAir<F> for Fp2AddSubAir<P> {
    fn width(&self) -> usize {
        num_fp2_addsub_cols::<P>()
    }
}

fn c<AB: NativeAirBuilder>(v: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(v).into()
}

impl<P: FpOpField> Fp2AddSubAir<P> {
    pub(crate) fn required_max_beta_power(&self) -> usize {
        P::NB_LIMBS
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        (0..num_fp2_addsub_cols::<P>()).map(RowColumn::Main).collect()
    }

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) -> AB::VarMaybeExt {
        let row: &Fp2AddSubAssignCols<AB::VarMaybeExt, P> = main.borrow();
        let words = P::NB_LIMBS / 4;
        let mut values = Vec::with_capacity(8);
        for (i, component) in row.components.iter().enumerate() {
            let x = &row.x_access[i * words..(i + 1) * words];
            let y = &row.y_access[i * words..(i + 1) * words];
            let out = x
                .iter()
                .flat_map(|a| a.after.iter().cloned())
                .collect::<FixedArray<_, P::U16Limbs>>();
            slice_u16_range_precompute_lc(b, &out);
            component.range.precompute(b);
            values.extend([
                at_beta_squared::<AB>(b, x.iter().flat_map(|slot| &slot.prev)),
                at_beta_squared::<AB>(b, y.iter().flat_map(|slot| &slot.0)),
                at_beta_squared::<AB>(b, &out),
                at_beta_squared::<AB>(b, &component.carries),
            ]);
        }
        for slot in &row.y_access {
            ram.bind_limbs(slot.0.clone(), slot.0.clone());
        }
        for slot in &row.x_access {
            ram.bind_limbs(slot.prev.clone(), slot.after.clone());
        }
        let (add, sub) = match P::FIELD_TYPE {
            FieldType::Bn254 => (SyscallCode::BN254_FP2_ADD, SyscallCode::BN254_FP2_SUB),
            FieldType::Bls12381 => (SyscallCode::BLS12381_FP2_ADD, SyscallCode::BLS12381_FP2_SUB),
        };
        let id = row.is_add.clone() * c::<AB>(add.syscall_id())
            + (AB::one_maybe() - row.is_add.clone()) * c::<AB>(sub.syscall_id());
        ram.arithmetic.extend(values);
        id
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
        precomputed_row: &[AB::VarExt],
    ) {
        let slice = reserved_row;
        let row: &Fp2AddSubAssignCols<AB::VarMaybeExt, P> = slice.borrow();
        let precomputed = precomputed_row;
        let words = P::NB_LIMBS / 4;
        let real = row.is_real.clone();
        let one = AB::one_maybe();
        for x in [&real, &row.is_add] {
            b.assert_zero(x.clone() * (x.clone() - one.clone()));
        }
        let direction = c::<AB>(2) * row.is_add.clone() - one.clone();
        let modulus =
            modulus_limbs::<P>().map(|value| c::<AB>(u32::from(value))).collect::<Vec<_>>();
        let modulus_beta = at_beta_squared::<AB>(b, &modulus);
        let shift = b.beta_powers()[2].clone() - AB::from_ef(AB::EF::from_canonical_u32(65536));
        for (i, component) in row.components.iter().enumerate() {
            let quotient = component.quotient.clone();
            b.assert_zero(quotient.clone() * (quotient.clone() - one.clone()));
            for carry in &component.carries {
                let carry = carry.clone();
                b.assert_zero(
                    carry.clone() * (carry.clone() - one.clone()) * (carry + one.clone()),
                );
            }
            let offset = precomputed.len() - 8 + 4 * i;
            let [x, y, z, w] = std::array::from_fn(|j| precomputed[offset + j].clone());
            b.assert_zero_ext(
                x + y * direction.clone()
                    - z
                    - modulus_beta.clone() * (direction.clone() * quotient)
                    + shift.clone() * w,
            );
            let result = row.x_access[i * words..(i + 1) * words]
                .iter()
                .flat_map(|a| a.after.iter().cloned())
                .collect::<FixedArray<_, P::U16Limbs>>();
            component.range.eval(b, &result, &modulus, real.clone());
        }
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
        _check_before: bool,
    ) {
        let slice = reserved_row;
        let row: &Fp2AddSubAssignCols<AB::VarMaybeExt, P> = slice.borrow();
        let real = row.is_real.clone();
        for _ in 0..2 {
            slice_u16_range_lookup(b, real.clone(), P::NB_LIMBS / 2);
            FieldLtU16::<_, P::U16Carries>::lookup(b, real.clone());
        }
    }
}
