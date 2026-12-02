//! Short-Weierstrass doubling with half-word square and numerator witnesses.
// Derived from the SP1 short-Weierstrass precompile.
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/machine/src/syscall/precompiles/weierstrass/weierstrass_double.rs

use core::{
    borrow::{Borrow, BorrowMut},
    marker::PhantomData,
    mem::{offset_of, size_of},
};
use curves::{
    params::{FieldParameters, FixedArray},
    weierstrass::WeierstrassParameters,
    CurveType,
};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv32::{byte::ByteRecord, precompile_layout::InPlace, syscalls::SyscallCode};

use super::{
    folded::{
        digit, halves, intermediates, mixed_offset, product, range_bytes, range_halves,
        single_offset, u16_ranges, FieldOf, OutputRange, PointAccess, CARRY_BITS,
    },
    weierstrass_add::raw,
};
use crate::{
    bytes::air::{
        bit_range_precompute_lc, slice_u16_range_lookup, slice_u8_range_lookup,
        slice_u8_range_precompute_lc,
    },
    gadgets::field::folded::{
        at_beta_squared, check_carry_bounds, coefficient, fold_bytes, modulus_byte_sum,
        radix_delta, FoldedModCert,
    },
    precompiles::ram::RamBindings,
};

#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct WeierstrassDoubleAssignCols<T, P: FieldParameters> {
    active: T,
    step: [T; 2],
    pub(super) p_access: PointAccess<T, P>,
    x_sq: FixedArray<T, P::U16Limbs>,
    rhs: FixedArray<T, P::U16Limbs>,
    rhs_quotient: T,
    rhs_carry: FixedArray<T, P::U16Carries>,
    slope: FixedArray<T, P::Limbs>,
    py_inv: FixedArray<T, P::Limbs>,
    certs: [FoldedModCert<T, P>; 5],
    quotient_hi: [T; 2],
    range: OutputRange<T, P>,
}

#[derive(Clone, Copy)]
pub struct WeierstrassDoubleAir<E>(PhantomData<E>);

impl<E: WeierstrassParameters> WeierstrassDoubleAir<E> {
    const A: i32 = if matches!(E::CURVE_TYPE, CurveType::Secp256r1) { -3 } else { 0 };

    pub const fn new() -> Self {
        const {
            let n = FieldOf::<E>::NB_LIMBS as i64;
            let term = n * 65_025;
            let modulus = 255 * modulus_byte_sum(FieldOf::<E>::MODULUS);
            check_carry_bounds(
                -term - 765,
                term + modulus + 765,
                CARRY_BITS,
                mixed_offset::<FieldOf<E>>(),
            );
            check_carry_bounds(
                -term - 32 * 255,
                modulus + 765,
                CARRY_BITS,
                single_offset::<FieldOf<E>>(),
            );
            // The linear half-word recurrence uses no paired byte coefficient.
            assert!(6 * 65_535 + 16 + 16 * 65_536 < abi::consts::KOALABEAR_PRIME as i64);
        }
        Self(PhantomData)
    }

    pub(crate) fn required_max_beta_power(&self) -> usize {
        2 * (FieldOf::<E>::NB_LIMBS - 1)
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        type Row<E> = WeierstrassDoubleAssignCols<u8, FieldOf<E>>;
        let range = offset_of!(Row<E>, range);
        [0, offset_of!(Row<E>, quotient_hi) + 1]
            .into_iter()
            .map(RowColumn::Main)
            .chain(PointAccess::<u8, FieldOf<E>>::reserved(offset_of!(Row<E>, p_access)))
            .chain((range..range + FieldOf::<E>::NB_LIMBS).map(RowColumn::Main))
            .collect()
    }

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) {
        let row: &WeierstrassDoubleAssignCols<_, FieldOf<E>> = main.borrow();
        let p = ram.arguments[0].clone();
        let literal = |v| AB::VarMaybeExt::from(AB::F::from_canonical_usize(v));
        row.p_access.precompute(b, p.clone(), ram);
        row.range.precompute(b);
        u16_ranges(b, &row.x_sq);
        u16_ranges(b, &row.rhs);
        bit_range_precompute_lc(b, row.rhs_quotient.clone(), literal(3));
        for carry in &row.rhs_carry {
            bit_range_precompute_lc(b, carry.clone(), literal(5));
        }
        slice_u8_range_precompute_lc(b, &row.slope);
        slice_u8_range_precompute_lc(b, &row.py_inv);
        let n = FieldOf::<E>::NB_LIMBS;
        let bias = [0, 1, 32, 0, 0].map(|k| AB::from_ef(AB::EF::from_canonical_u32(k)));
        let tops = [
            row.quotient_hi[0].clone(),
            AB::zero_maybe(),
            AB::zero_maybe(),
            row.quotient_hi[1].clone(),
            AB::zero_maybe(),
        ];
        let evaluated: [[AB::VarExt; 2]; 5] = core::array::from_fn(|i| {
            let offset =
                if i == 3 { mixed_offset::<FieldOf<E>>() } else { single_offset::<FieldOf<E>>() };
            let bias = if i == 3 { b.beta_powers()[n].clone() } else { bias[i].clone() };
            row.certs[i].precompute(
                b,
                tops[i].clone(),
                [4, 0, 0, 1, 0][i],
                CARRY_BITS,
                offset,
                bias,
            )
        });
        let [px, py] = row.p_access.input_bytes();
        for limbs in [&px[..], &py, &row.slope, &row.py_inv] {
            for factor in fold_bytes::<AB>(b, limbs) {
                ram.arithmetic.push(factor);
            }
        }
        for value in evaluated.into_iter().flatten() {
            ram.arithmetic.push(value);
        }
        let square = at_beta_squared::<AB>(b, &row.x_sq);
        let rhs = at_beta_squared::<AB>(b, &row.rhs);
        let modulus = halves::<FieldOf<E>>(FieldOf::<E>::MODULUS)
            .into_iter()
            .map(|v| literal(usize::from(v)))
            .collect::<FixedArray<_, <FieldOf<E> as curves::params::FieldParameters>::U16Limbs>>();
        let q = row.rhs_quotient.clone() - literal(3);
        let carry = row
            .rhs_carry
            .iter()
            .map(|c| c.clone() - literal(16))
            .collect::<FixedArray<_, <FieldOf<E> as curves::params::FieldParameters>::U16Carries>>(
            );
        let ext = |k| AB::from_ef(AB::EF::from_canonical_u32(k));
        let linear = ext(3) * square.clone()
            - ext(2) * rhs.clone()
            - ext((-Self::A) as u32)
            - at_beta_squared::<AB>(b, &modulus) * q
            + radix_delta(b) * at_beta_squared::<AB>(b, &carry);
        for value in [square, rhs, linear] {
            ram.arithmetic.push(value);
        }
        let code = match E::CURVE_TYPE {
            CurveType::Secp256k1 => SyscallCode::SECP256K1_DOUBLE,
            CurveType::Secp256r1 => SyscallCode::SECP256R1_DOUBLE,
            CurveType::Bn254 => SyscallCode::BN254_DOUBLE,
            CurveType::Bls12381 => SyscallCode::BLS12381_DOUBLE,
        };
        ram.call.extend([
            row.step[0].clone(),
            row.step[1].clone(),
            literal(code.syscall_id() as usize),
            p,
            AB::zero_maybe(),
        ]);
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        row: &[AB::VarMaybeExt],
        precomputed: &[AB::VarExt],
    ) {
        let active = row[0].clone();
        b.assert_zero(row[1].clone() * (row[1].clone() - AB::one_maybe()));
        let n = FieldOf::<E>::NB_LIMBS;
        let (x, rest) = row[2..].split_at(n);
        let (y, rest) = rest.split_at(n / 2);
        let range: &OutputRange<_, FieldOf<E>> = rest.borrow();
        range.eval(b, x, y, active.clone());
        let values = precomputed.last_chunk::<21>().expect("affine doubling certificate");
        let pair = |i: usize| [values[i].clone(), values[i + 1].clone()];
        let [px, py, slope, py_inv] = [0, 2, 4, 6].map(pair);
        let out_x = fold_bytes::<AB>(b, x);
        let out_y = at_beta_squared::<AB>(b, y);
        let equations = [
            values[18].clone() - product::<AB>(b, px.clone(), px.clone()),
            values[19].clone() - product::<AB>(b, slope.clone(), py.clone()),
            out_x[0].clone() + px[0].clone() + px[0].clone()
                - product::<AB>(b, slope.clone(), slope.clone()),
            out_y
                + py[0].clone()
                + product::<AB>(
                    b,
                    slope,
                    core::array::from_fn(|i| out_x[i].clone() - px[i].clone()),
                ),
            AB::from_ef(AB::EF::one()) - product::<AB>(b, py, py_inv),
        ];
        b.assert_zero_ext(values[20].clone() * active.clone());
        for (i, equation) in equations.into_iter().enumerate() {
            b.assert_zero_ext(
                (equation + values[8 + 2 * i].clone() + values[9 + 2 * i].clone()) * active.clone(),
            );
        }
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        row: &[AB::VarMaybeExt],
        check_before: bool,
    ) {
        let active = row[0].clone();
        let n = FieldOf::<E>::NB_LIMBS;
        PointAccess::<_, FieldOf<E>>::lookup(b, active.clone(), check_before);
        OutputRange::<_, FieldOf<E>>::lookup(b, active.clone());
        slice_u16_range_lookup(b, active.clone(), n);
        for _ in 0..n / 2 {
            b.send(active.clone());
        }
        slice_u8_range_lookup(b, active.clone(), n);
        for _ in 0..5 * (n / 2 + n - 1) + 1 {
            b.send(active.clone());
        }
    }

    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        let mut row = vec![F::zero(); size_of::<WeierstrassDoubleAssignCols<u8, FieldOf<E>>>()];
        let cols: &mut WeierstrassDoubleAssignCols<F, FieldOf<E>> = row.as_mut_slice().borrow_mut();
        cols.range.pad();
        row
    }

    pub fn populate_row<F: Field>(
        values: InPlace<'_>,
        row: &mut WeierstrassDoubleAssignCols<F, FieldOf<E>>,
        bytes: &mut impl ByteRecord,
    ) {
        let n = FieldOf::<E>::NB_LIMBS;
        let [py_inv, slope, rhs, square] = intermediates::<E>(values.before, None);
        let [px, py] = raw::<FieldOf<E>>(values.before);
        let modulus = FieldOf::<E>::MODULUS;
        row.active = F::one();
        let (x, y) = row.p_access.populate(values.before, values.after, bytes);
        row.range.populate(&x, &y, bytes);
        range_bytes(&mut row.slope, &slope, bytes);
        range_bytes(&mut row.py_inv, &py_inv, bytes);
        let square16 = halves::<FieldOf<E>>(&square);
        let rhs16 = halves::<FieldOf<E>>(&rhs);
        let modulus16 = halves::<FieldOf<E>>(modulus);
        range_halves(&mut row.x_sq, &square16, bytes);
        range_halves(&mut row.rhs, &rhs16, bytes);
        let mut inverse = modulus16[0];
        for _ in 0..4 {
            inverse = inverse.wrapping_mul(2u16.wrapping_sub(modulus16[0].wrapping_mul(inverse)));
        }
        let linear = |i| {
            3 * i32::from(square16[i]) - 2 * i32::from(rhs16[i]) + if i == 0 { Self::A } else { 0 }
        };
        let q = (linear(0) as u16).wrapping_mul(inverse) as i16 as i32;
        row.rhs_quotient = F::from_canonical_u16((q + 3) as u16);
        bytes.add_bit_range_check((q + 3) as u16, 3);
        let mut carry = 0;
        for i in 0..n / 2 {
            let value = linear(i) - q * i32::from(modulus16[i]) + carry;
            debug_assert_eq!(value % 65_536, 0);
            carry = value / 65_536;
            if let Some(column) = row.rhs_carry.get_mut(i) {
                *column = F::from_canonical_u16((carry + 16) as u16);
                bytes.add_bit_range_check((carry + 16) as u16, 5);
            }
        }
        debug_assert_eq!(carry, 0);
        for (i, cert) in row.certs.iter_mut().enumerate() {
            let offset =
                if i == 3 { mixed_offset::<FieldOf<E>>() } else { single_offset::<FieldOf<E>>() };
            let bits = [4, 0, 0, 1, 0][i];
            let residue = |k: usize| match i {
                0 => digit(&square, k) - coefficient(&px, &px, k),
                1 => digit(&rhs, k) - coefficient(&slope, &py, k) - digit(modulus, k),
                2 => {
                    digit(&x, k) + 2 * digit(&px, k)
                        - coefficient(&slope, &slope, k)
                        - 32 * digit(modulus, k)
                }
                3 => {
                    digit(&y, k) + digit(&py, k) + coefficient(&slope, &x, k)
                        - coefficient(&slope, &px, k)
                        - digit(modulus, k.wrapping_sub(n))
                }
                _ => i64::from(k == 0) - coefficient(&py, &py_inv, k),
            };
            let top = cert.populate(residue, bits, CARRY_BITS, offset, bytes);
            if bits != 0 {
                row.quotient_hi[usize::from(i == 3)] = F::from_canonical_u8(top);
            }
        }
    }
}

impl<E: WeierstrassParameters> BaseAir<prover_core::KoalaBear> for WeierstrassDoubleAir<E> {
    fn width(&self) -> usize {
        size_of::<WeierstrassDoubleAssignCols<u8, FieldOf<E>>>()
    }
}
