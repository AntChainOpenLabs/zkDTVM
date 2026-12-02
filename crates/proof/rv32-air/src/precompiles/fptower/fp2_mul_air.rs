//! Two memory-owned FP2 outputs, certified by biased wide quotients at beta.
use super::fp2_mul::{carry_offset, num_fp2_mul_cols, Fp2MulAssignCols, CARRY_BITS};
use crate::{
    bytes::air::{slice_u16_range_lookup, slice_u8_range_precompute_lc},
    gadgets::field::{
        folded::{at_beta_squared, fold_bytes, folded_product, radix_delta},
        lt_u16::FieldLtU16,
    },
    precompiles::ram::{ram_lookup, HalfWriteSlot, RamBindings},
};
use core::borrow::Borrow;
use curves::{
    params::{ArrayLength, FieldParameters, FixedArray},
    weierstrass::{FieldType, FpOpField},
};
use p3_field::AbstractField;
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv32::syscalls::SyscallCode;
use std::{
    marker::PhantomData,
    mem::{offset_of, size_of},
};

#[derive(Clone, Copy)]
pub struct Fp2MulAir<P: FpOpField> {
    _marker: PhantomData<P>,
}
impl<P: FpOpField> Default for Fp2MulAir<P> {
    fn default() -> Self {
        Self::new()
    }
}
impl<P: FpOpField> Fp2MulAir<P> {
    pub const fn new() -> Self {
        Self { _marker: PhantomData }
    }
}

impl<P: FpOpField> Fp2MulAir<P> {
    pub(crate) fn required_max_beta_power(&self) -> usize {
        2 * (P::NB_LIMBS - 1)
    }
    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        let wcp = <P as FieldParameters>::WordsCurvePoint::LEN;
        let x = offset_of!(Fp2MulAssignCols<u8,P>,x_access);
        let wx = size_of::<HalfWriteSlot<u8>>();
        let x_access = offset_of!(HalfWriteSlot<u8>, after);
        let mut indices = vec![0];
        // The RAM writeback holds C0 followed by C1.
        for i in 0..wcp {
            indices.extend((0..2).map(|j| x + i * wx + x_access + j));
        }
        let range = offset_of!(Fp2MulAssignCols<u8,P>,c0_range);
        indices.extend(range..range + 2 * size_of::<FieldLtU16<u8, P::U16Carries>>());
        indices.into_iter().map(RowColumn::Main).collect()
    }

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) {
        let local: &Fp2MulAssignCols<AB::VarMaybeExt, P> =
            main[..size_of::<Fp2MulAssignCols<u8, P>>()].borrow();
        let n = P::NB_LIMBS;
        let words = n / 4;
        let inputs: [Vec<AB::VarMaybeExt>; 4] = std::array::from_fn(|component| {
            let start = (component % 2) * words;
            if component < 2 {
                local.x_access[start..start + words]
                    .iter()
                    .flat_map(|a| a.prev.0.iter().cloned())
                    .collect()
            } else {
                local.y_access[start..start + words]
                    .iter()
                    .flat_map(|a| a.access.0.iter().cloned())
                    .collect()
            }
        });
        for input in &inputs {
            slice_u8_range_precompute_lc(builder, input);
        }
        for range in [&local.c0_range, &local.c1_range] {
            range.precompute(builder);
        }
        let [x_ptr, y_ptr, ..] = ram.arguments.clone();
        let step_lo = local.step_lo.clone();
        let step_hi = local.step_hi.clone();
        for (i, access) in local.y_access.iter().enumerate() {
            let addr = y_ptr.clone() + AB::VarMaybeExt::from(AB::F::from_canonical_usize(i * 4));
            ram.bind(builder, addr, &access.access, &access.access);
        }
        for (i, access) in local.x_access.iter().enumerate() {
            let addr = x_ptr.clone() + AB::VarMaybeExt::from(AB::F::from_canonical_usize(i * 4));
            ram.bind_half(builder, addr, access);
        }
        let id = match P::FIELD_TYPE {
            FieldType::Bn254 => SyscallCode::BN254_FP2_MUL,
            FieldType::Bls12381 => SyscallCode::BLS12381_FP2_MUL,
        }
        .syscall_id();
        ram.call.extend([
            step_lo,
            step_hi,
            AB::VarMaybeExt::from(AB::F::from_canonical_u32(id)),
            x_ptr.clone(),
            y_ptr.clone(),
        ]);
        let bias = builder.beta_powers()[n].clone() * AB::from_ef(AB::EF::from_canonical_u32(16));
        let real = local.c0.certificate.precompute(
            builder,
            local.c0.quotient_hi.clone(),
            8,
            CARRY_BITS,
            carry_offset(P::FIELD_TYPE, false),
            bias,
        );
        let imag = local.c1.certificate.precompute(
            builder,
            local.c1.quotient_hi.clone(),
            8,
            CARRY_BITS,
            carry_offset(P::FIELD_TYPE, true),
            AB::from_ef(AB::EF::zero()),
        );
        for input in &inputs {
            for factor in fold_bytes::<AB>(builder, input) {
                ram.arithmetic.push(factor);
            }
        }
        for coefficient in real.into_iter().chain(imag) {
            ram.arithmetic.push(coefficient);
        }
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
        precomputed_row: &[AB::VarExt],
    ) {
        let row = reserved_row;
        let local = row;
        let n = P::NB_LIMBS / 2;
        let real = local[0].clone();
        let [a0, a0_odd, a1, a1_odd, b0, b0_odd, b1, b1_odd, q0, w0, q1, w1] = {
            let row = precomputed_row;
            std::array::from_fn::<_, 12, _>(|i| row[row.len() - 12 + i].clone())
        };
        let (a0, a1, b0, b1) = ([a0, a0_odd], [a1, a1_odd], [b0, b0_odd], [b1, b1_odd]);
        let cbase = 1;
        let c0 = at_beta_squared::<AB>(builder, &local[cbase..cbase + n]);
        let c1 = at_beta_squared::<AB>(builder, &local[cbase + n..cbase + 2 * n]);
        let delta = radix_delta(builder);
        let product = |a, b| folded_product::<AB>(a, b, &delta);
        // T(qM + c - ab) + (Y - 65536)W_odd(Y) = 0.
        builder
            .assert_zero_ext((q0 + c0 - product(&a0, &b0) + product(&a1, &b1) + w0) * real.clone());
        builder
            .assert_zero_ext((q1 + c1 - product(&a0, &b1) - product(&a1, &b0) + w1) * real.clone());
        let modulus = super::fp2_addsub::modulus_limbs::<P>()
            .map(|v| AB::VarMaybeExt::from(AB::F::from_canonical_u16(v)))
            .collect::<FixedArray<_, P::U16Limbs>>();
        for component in 0..2 {
            let result = cbase + component * n;
            let base = cbase + 2 * n + component * n;
            let range: &FieldLtU16<_, P::U16Carries> = local[base..base + n].borrow();
            range.eval(builder, &local[result..result + n], &modulus, real.clone());
        }
        builder.assert_zero(real.clone() * (AB::one_maybe() - real));
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved_row: &[AB::VarMaybeExt],
        check_before: bool,
    ) {
        let row = reserved_row;
        let real = row[0].clone();
        for _ in 0..2 * P::NB_LIMBS {
            builder.send(real.clone());
        }
        FieldLtU16::<_, P::U16Carries>::lookup(builder, real.clone());
        FieldLtU16::<_, P::U16Carries>::lookup(builder, real.clone());
        let words = <P as FieldParameters>::WordsCurvePoint::LEN;
        for _ in 0..words {
            ram_lookup(builder, real.clone(), check_before);
        }
        for _ in 0..words {
            ram_lookup(builder, real.clone(), check_before);
            slice_u16_range_lookup(builder, real.clone(), 2);
        }
        for _ in 0..3 * P::NB_LIMBS {
            builder.send(real.clone());
        }
    }
}

use p3_air::BaseAir;
use p3_field::Field;

impl<F: Field, P: FpOpField> BaseAir<F> for Fp2MulAir<P> {
    fn width(&self) -> usize {
        num_fp2_mul_cols::<P>()
    }
}
