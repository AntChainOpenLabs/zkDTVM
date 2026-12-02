//! Base-field arithmetic certified over byte products and half-word writeback.
use core::{
    borrow::{Borrow, BorrowMut},
    marker::PhantomData,
    mem::{offset_of, size_of},
};

use curves::{
    params::FixedArray,
    weierstrass::{FieldType, FpOpField},
};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv32::{
    byte::ByteRecord, field_op::FieldOperation, precompile_layout::InPlace, syscalls::SyscallCode,
};

use crate::{
    gadgets::field::{
        folded::{
            at_beta_squared, check_carry_bounds, coefficient, fold_bytes, folded_product,
            modulus_byte_sum, radix_delta, FoldedModCert,
        },
        lt_u16::FieldLtU16,
    },
    precompiles::ram::{ram_lookup, word_limbs, HalfWriteSlot, RamBindings, ReadWord},
};

const CARRY_BITS: u8 = 15;
const BIAS: i64 = 16;

#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct FpOpCols<T, P: FpOpField> {
    pub is_real: T,
    pub step_lo: T,
    pub step_hi: T,
    pub is_sub: T,
    pub is_mul: T,
    pub x_access: FixedArray<HalfWriteSlot<T>, P::WordsFieldElement>,
    pub y_access: FixedArray<ReadWord<T>, P::WordsFieldElement>,
    certificate: FoldedModCert<T, P>,
    quotient_hi: T,
    output_range: FieldLtU16<T, P::U16Carries>,
}

#[derive(Clone, Copy, Default)]
pub struct FpOpAir<P: FpOpField>(PhantomData<P>);

impl<P: FpOpField> FpOpAir<P> {
    const OFFSET: i64 = match P::FIELD_TYPE {
        FieldType::Bn254 => 16_384,
        FieldType::Bls12381 => 19_456,
    };

    pub const fn new() -> Self {
        const {
            let max_sum = 255 * modulus_byte_sum(P::MODULUS);
            let max_product = P::NB_LIMBS as i64 * 65_025;
            check_carry_bounds(
                -max_product - BIAS * 255 - 510,
                max_sum + 510,
                CARRY_BITS,
                Self::OFFSET,
            );
        }
        Self(PhantomData)
    }

    pub(crate) fn required_max_beta_power(&self) -> usize {
        2 * (P::NB_LIMBS - 1)
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        let x = offset_of!(FpOpCols<u8, P>, x_access);
        let slot = size_of::<HalfWriteSlot<u8>>();
        let after = offset_of!(HalfWriteSlot<u8>, after);
        let range = offset_of!(FpOpCols<u8, P>, output_range);
        [0, 3, 4]
            .into_iter()
            .chain(
                (0..P::NB_LIMBS / 4).flat_map(|i| [x + i * slot + after, x + i * slot + after + 1]),
            )
            .chain(range..range + P::NB_LIMBS / 2)
            .map(RowColumn::Main)
            .collect()
    }

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) {
        let row: &FpOpCols<AB::VarMaybeExt, P> = main.borrow();
        let [x, y, ..] = ram.arguments.clone();
        for (i, read) in row.y_access.iter().enumerate() {
            let offset = AB::F::from_canonical_usize(i * 4);
            ram.bind(builder, y.clone() + offset.into(), &read.access, &read.access);
        }
        for (i, write) in row.x_access.iter().enumerate() {
            let offset = AB::F::from_canonical_usize(i * 4);
            ram.bind_half(builder, x.clone() + offset.into(), write);
        }
        row.output_range.precompute(builder);
        let bias = AB::from_ef(AB::EF::from_canonical_u32(BIAS as u32));
        for value in row.certificate.precompute(
            builder,
            row.quotient_hi.clone(),
            8,
            CARRY_BITS,
            Self::OFFSET,
            bias,
        ) {
            ram.arithmetic.push(value);
        }

        let x_bytes = row
            .x_access
            .iter()
            .flat_map(|slot| slot.prev.0.iter().cloned())
            .collect::<FixedArray<_, P::Limbs>>();
        let y_bytes = row
            .y_access
            .iter()
            .flat_map(|slot| slot.access.0.iter().cloned())
            .collect::<FixedArray<_, P::Limbs>>();
        for value in fold_bytes::<AB>(builder, &x_bytes)
            .into_iter()
            .chain(fold_bytes::<AB>(builder, &y_bytes))
        {
            ram.arithmetic.push(value);
        }

        let base = match P::FIELD_TYPE {
            FieldType::Bn254 => SyscallCode::BN254_FP_ADD,
            FieldType::Bls12381 => SyscallCode::BLS12381_FP_ADD,
        }
        .syscall_id();
        let id = AB::VarMaybeExt::from(AB::F::from_canonical_u32(base))
            + row.is_sub.clone()
            + row.is_mul.clone() * AB::F::two();
        ram.call.extend([row.step_lo.clone(), row.step_hi.clone(), id, x, y]);
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved: &[AB::VarMaybeExt],
        precomputed: &[AB::VarExt],
    ) {
        let real = reserved[0].clone();
        let sub = reserved[1].clone();
        let mul = reserved[2].clone();
        let one = AB::one_maybe();
        builder.assert_zero(sub.clone() * (sub.clone() - one.clone()));
        builder.assert_zero(mul.clone() * (mul.clone() - one.clone()));
        builder.assert_zero(sub.clone() * mul.clone());
        builder.assert_zero((one - real.clone()) * (sub.clone() + mul.clone()));
        let add = real.clone() - sub.clone() - mul.clone();
        let half = P::NB_LIMBS / 2;
        let out = &reserved[3..3 + half];
        let range: &FieldLtU16<_, P::U16Carries> = reserved[3 + half..].borrow();
        let modulus = P::MODULUS
            .chunks_exact(2)
            .map(|v| {
                AB::VarMaybeExt::from(AB::F::from_canonical_u16(u16::from_le_bytes([v[0], v[1]])))
            })
            .collect::<FixedArray<_, P::U16Limbs>>();
        range.eval(builder, out, &modulus, real.clone());

        let [qm, carry, a, a_odd, b, b_odd] =
            precomputed.last_chunk::<6>().expect("Fp certificate").clone();
        let delta = radix_delta(builder);
        let result = at_beta_squared::<AB>(builder, out);
        let product = folded_product::<AB>(&[a.clone(), a_odd], &[b.clone(), b_odd], &delta);
        builder.assert_zero_ext(
            (result + qm + carry) * real
                - (a.clone() + b.clone()) * add
                - (a - b) * sub
                - product * mul,
        );
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved: &[AB::VarMaybeExt],
        check_before: bool,
    ) {
        let active = reserved[0].clone();
        for _ in 0..P::NB_LIMBS / 4 {
            ram_lookup(builder, active.clone(), check_before);
        }
        for _ in 0..P::NB_LIMBS / 4 {
            ram_lookup(builder, active.clone(), check_before);
            builder.send(active.clone());
            builder.send(active.clone());
        }
        FieldLtU16::<_, P::U16Carries>::lookup(builder, active.clone());
        for _ in 0..P::NB_LIMBS / 2 + P::NB_LIMBS {
            builder.send(active.clone());
        }
    }

    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        let mut row = vec![F::zero(); size_of::<FpOpCols<u8, P>>()];
        let cols: &mut FpOpCols<F, P> = row.as_mut_slice().borrow_mut();
        *cols.output_range.flags.last_mut().unwrap() = F::one();
        row
    }

    pub fn populate<F: Field>(
        row: &mut [F],
        values: InPlace<'_>,
        operation: FieldOperation,
        bytes: &mut impl ByteRecord,
    ) {
        let cols: &mut FpOpCols<F, P> = row.borrow_mut();
        cols.is_real = F::one();
        cols.is_sub = F::from_bool(operation == FieldOperation::Sub);
        cols.is_mul = F::from_bool(operation == FieldOperation::Mul);
        let x = values
            .before
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<FixedArray<u8, P::Limbs>>();
        let y =
            values.rhs.iter().flat_map(|y| y.to_le_bytes()).collect::<FixedArray<u8, P::Limbs>>();
        let output = cols
            .x_access
            .iter_mut()
            .zip(values.before.iter().zip(values.after))
            .flat_map(|(slot, (&before, &after))| {
                slot.prev = before.into();
                slot.after = word_limbs(after);
                [after as u16, (after >> 16) as u16]
            })
            .collect::<FixedArray<u16, P::U16Limbs>>();
        for (slot, &value) in cols.y_access.iter_mut().zip(values.rhs) {
            slot.populate_state(value);
        }
        for &limb in &output {
            bytes.add_u16_range_check(limb);
        }
        let modulus = P::MODULUS
            .chunks_exact(2)
            .map(|x| u16::from_le_bytes([x[0], x[1]]))
            .collect::<FixedArray<u16, P::U16Limbs>>();
        cols.output_range.populate(&output, &modulus, bytes);
        let digit = |limbs: &[u8], k| i64::from(limbs.get(k).copied().unwrap_or(0));
        let coefficient = |k| {
            let a = digit(&x, k);
            let b = digit(&y, k);
            let out = i64::from((output.get(k / 2).copied().unwrap_or(0) >> (k % 2 * 8)) as u8);
            let op = match operation {
                FieldOperation::Add => a + b,
                FieldOperation::Sub => a - b,
                FieldOperation::Mul => coefficient(&x, &y, k),
            };
            out - op - BIAS * digit(P::MODULUS, k)
        };
        cols.quotient_hi = F::from_canonical_u8(cols.certificate.populate(
            coefficient,
            8,
            CARRY_BITS,
            Self::OFFSET,
            bytes,
        ));
    }
}

impl<P: FpOpField> BaseAir<prover_core::KoalaBear> for FpOpAir<P> {
    fn width(&self) -> usize {
        size_of::<FpOpCols<u8, P>>()
    }
}
