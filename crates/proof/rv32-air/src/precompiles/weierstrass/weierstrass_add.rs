//! Four folded relations bind short-Weierstrass addition to the two RAM operands.
// Derived from the SP1 short-Weierstrass precompile.
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/machine/src/syscall/precompiles/weierstrass/weierstrass_add.rs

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

use super::folded::{
    digit, intermediates, mixed_offset, product, range_bytes, single_offset, FieldOf, OutputRange,
    PointAccess, CARRY_BITS,
};
use crate::{
    bytes::air::{slice_u8_range_lookup, slice_u8_range_precompute_lc},
    gadgets::field::folded::{
        at_beta_squared, check_carry_bounds, coefficient, fold_bytes, modulus_byte_sum,
        FoldedModCert,
    },
    precompiles::ram::{ram_lookup, RamBindings, ReadWord},
};

#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct WeierstrassAddAssignCols<T, P: FieldParameters> {
    active: T,
    step: [T; 2],
    pub(super) p_access: PointAccess<T, P>,
    pub q_access: FixedArray<ReadWord<T>, P::WordsCurvePoint>,
    inverse: FixedArray<T, P::Limbs>,
    slope: FixedArray<T, P::Limbs>,
    certs: [FoldedModCert<T, P>; 4],
    quotient_hi: [T; 3],
    range: OutputRange<T, P>,
}

#[derive(Clone, Copy)]
pub struct WeierstrassAddAir<E>(PhantomData<E>);

impl<E: WeierstrassParameters> WeierstrassAddAir<E> {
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
        }
        Self(PhantomData)
    }

    pub(crate) fn required_max_beta_power(&self) -> usize {
        2 * (FieldOf::<E>::NB_LIMBS - 1)
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        type Row<E> = WeierstrassAddAssignCols<u8, FieldOf<E>>;
        let q = offset_of!(Row<E>, quotient_hi);
        let range = offset_of!(Row<E>, range);
        [0, q, q + 2]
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
        let row: &WeierstrassAddAssignCols<_, FieldOf<E>> = main.borrow();
        let [p, q, ..] = ram.arguments.clone();
        let literal = |v| AB::VarMaybeExt::from(AB::F::from_canonical_usize(v));
        for (i, read) in row.q_access.iter().enumerate() {
            ram.bind(b, q.clone() + literal(i * 4), &read.access, &read.access);
        }
        row.p_access.precompute(b, p.clone(), ram);
        slice_u8_range_precompute_lc(b, &row.inverse);
        slice_u8_range_precompute_lc(b, &row.slope);
        row.range.precompute(b);
        let n = FieldOf::<E>::NB_LIMBS;
        let r = b.beta_powers()[n].clone();
        let bias =
            [r.clone(), r.clone() + r.clone(), AB::from_ef(AB::EF::from_canonical_u32(32)), r];
        let tops = [
            row.quotient_hi[0].clone(),
            row.quotient_hi[1].clone(),
            AB::zero_maybe(),
            row.quotient_hi[2].clone(),
        ];
        let evaluation: [[AB::VarExt; 2]; 4] = core::array::from_fn(|i| {
            let offset =
                if i == 2 { single_offset::<FieldOf<E>>() } else { mixed_offset::<FieldOf<E>>() };
            row.certs[i].precompute(
                b,
                tops[i].clone(),
                [1, 2, 0, 1][i],
                CARRY_BITS,
                offset,
                bias[i].clone(),
            )
        });
        let [px, py] = row.p_access.input_bytes();
        let [qx, qy] = core::array::from_fn(|i| {
            row.q_access[i * n / 4..(i + 1) * n / 4]
                .iter()
                .flat_map(|slot| slot.access.0.clone())
                .collect::<FixedArray<_, <FieldOf<E> as curves::params::FieldParameters>::Limbs>>()
        });
        for limbs in [&px[..], &py, &qx, &qy, &row.inverse, &row.slope] {
            for value in fold_bytes::<AB>(b, limbs) {
                ram.arithmetic.push(value);
            }
        }
        for value in evaluation.into_iter().flatten() {
            ram.arithmetic.push(value);
        }
        let code = match E::CURVE_TYPE {
            CurveType::Secp256k1 => SyscallCode::SECP256K1_ADD,
            CurveType::Secp256r1 => SyscallCode::SECP256R1_ADD,
            CurveType::Bn254 => SyscallCode::BN254_ADD,
            CurveType::Bls12381 => SyscallCode::BLS12381_ADD,
        };
        ram.call.extend([
            row.step[0].clone(),
            row.step[1].clone(),
            literal(code.syscall_id() as usize),
            p,
            q,
        ]);
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        b: &mut AB,
        row: &[AB::VarMaybeExt],
        precomputed: &[AB::VarExt],
    ) {
        let active = row[0].clone();
        for bit in &row[1..3] {
            b.assert_zero(bit.clone() * (bit.clone() - AB::one_maybe()));
        }
        let n = FieldOf::<E>::NB_LIMBS;
        let (x, rest) = row[3..].split_at(n);
        let (y, rest) = rest.split_at(n / 2);
        let range: &OutputRange<_, FieldOf<E>> = rest.borrow();
        range.eval(b, x, y, active.clone());
        let values = precomputed.last_chunk::<20>().expect("affine add certificate");
        let pair = |i: usize| [values[i].clone(), values[i + 1].clone()];
        let [px, py, qx, qy, inverse, slope] = [0, 2, 4, 6, 8, 10].map(pair);
        let dx = core::array::from_fn(|i| qx[i].clone() - px[i].clone());
        let out_x = fold_bytes::<AB>(b, x);
        let out_y = at_beta_squared::<AB>(b, y);
        let one = AB::from_ef(AB::EF::one());
        let equations = [
            product::<AB>(b, dx.clone(), inverse) - one,
            product::<AB>(b, dx, slope.clone()) + py[0].clone() - qy[0].clone(),
            out_x[0].clone() + px[0].clone() + qx[0].clone()
                - product::<AB>(b, slope.clone(), slope.clone()),
            out_y
                + py[0].clone()
                + product::<AB>(
                    b,
                    slope,
                    core::array::from_fn(|i| out_x[i].clone() - px[i].clone()),
                ),
        ];
        for (i, equation) in equations.into_iter().enumerate() {
            b.assert_zero_ext(
                (equation + values[12 + 2 * i].clone() + values[13 + 2 * i].clone())
                    * active.clone(),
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
        for _ in 0..n / 2 {
            ram_lookup(b, active.clone(), check_before);
        }
        PointAccess::<_, FieldOf<E>>::lookup(b, active.clone(), check_before);
        slice_u8_range_lookup(b, active.clone(), n);
        OutputRange::<_, FieldOf<E>>::lookup(b, active.clone());
        for _ in 0..4 * (n / 2 + n - 1) + 1 {
            b.send(active.clone());
        }
    }

    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        let mut row = vec![F::zero(); size_of::<WeierstrassAddAssignCols<u8, FieldOf<E>>>()];
        let cols: &mut WeierstrassAddAssignCols<F, FieldOf<E>> = row.as_mut_slice().borrow_mut();
        cols.range.pad();
        row
    }

    pub fn populate_row<F: Field>(
        values: InPlace<'_>,
        row: &mut WeierstrassAddAssignCols<F, FieldOf<E>>,
        bytes: &mut impl ByteRecord,
    ) {
        let n = FieldOf::<E>::NB_LIMBS;
        let [inverse, slope, ..] = intermediates::<E>(values.before, Some(values.rhs));
        let [px, py] = raw::<FieldOf<E>>(values.before);
        let [qx, qy] = raw::<FieldOf<E>>(values.rhs);
        let modulus = FieldOf::<E>::MODULUS;
        row.active = F::one();
        for (slot, record) in row.q_access.iter_mut().zip(values.rhs) {
            slot.populate_state(*record);
        }
        let (x, y) = row.p_access.populate(values.before, values.after, bytes);
        row.range.populate(&x, &y, bytes);
        range_bytes(&mut row.inverse, &inverse, bytes);
        range_bytes(&mut row.slope, &slope, bytes);
        for (i, cert) in row.certs.iter_mut().enumerate() {
            let bias = |k: usize| digit(modulus, k.wrapping_sub(n));
            let offset =
                if i == 2 { single_offset::<FieldOf<E>>() } else { mixed_offset::<FieldOf<E>>() };
            let top_bits = [1, 2, 0, 1][i];
            let residual = |k| match i {
                0 => {
                    coefficient(&qx, &inverse, k)
                        - coefficient(&px, &inverse, k)
                        - i64::from(k == 0)
                        - bias(k)
                }
                1 => {
                    coefficient(&qx, &slope, k) - coefficient(&px, &slope, k) + digit(&py, k)
                        - digit(&qy, k)
                        - 2 * bias(k)
                }
                2 => {
                    digit(&x, k) + digit(&px, k) + digit(&qx, k)
                        - coefficient(&slope, &slope, k)
                        - 32 * digit(modulus, k)
                }
                _ => {
                    digit(&y, k) + digit(&py, k) + coefficient(&slope, &x, k)
                        - coefficient(&slope, &px, k)
                        - bias(k)
                }
            };
            let top = cert.populate(residual, top_bits, CARRY_BITS, offset, bytes);
            if i != 2 {
                row.quotient_hi[if i == 3 { 2 } else { i }] = F::from_canonical_u8(top);
            }
        }
    }
}

pub(super) fn raw<P: FieldParameters>(point: &[u32]) -> [super::folded::Digits<P>; 2] {
    let n = P::NB_LIMBS / 4;
    core::array::from_fn(|i| {
        point[i * n..(i + 1) * n].iter().flat_map(|w| w.to_le_bytes()).collect()
    })
}

impl<E: WeierstrassParameters> BaseAir<prover_core::KoalaBear> for WeierstrassAddAir<E> {
    fn width(&self) -> usize {
        size_of::<WeierstrassAddAssignCols<u8, FieldOf<E>>>()
    }
}
