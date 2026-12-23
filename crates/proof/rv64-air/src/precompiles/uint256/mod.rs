//! Uint256 multiplication with integer carries and RAM-owned output.
// Memory conventions adapted from SP1.
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/machine/src/syscall/precompiles/uint256/air.rs

use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use curves::params::Length;
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv64::{byte::ByteRecord, precompile_layout::InPlace, syscalls::SyscallCode};

use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u8_range_precompute_lc},
    gadgets::{
        field::{
            folded::{
                at_beta_squared, check_carry_bounds, coefficient, fold_bytes, folded_product,
                radix_delta,
            },
            lt_u16::FieldLtU16,
        },
        is_zero_op_gate_constraints, IsZeroOperation,
    },
    precompiles::ram::{ram_lookup, word_limbs, HalfWriteSlot, RamBindings, ReadWord},
};

const LIMBS: usize = 32;
const WORDS: usize = LIMBS / 4;
const CARRY_BITS: u8 = 15;
const OFFSET: i64 = 16_384;
const _: () =
    check_carry_bounds(-(LIMBS as i64 * 65_025), LIMBS as i64 * 65_025 + 255, CARRY_BITS, OFFSET);

#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct Uint256MulCols<T> {
    pub is_real: T,
    pub step_lo: T,
    pub step_hi: T,
    pub x_memory: [HalfWriteSlot<T>; WORDS],
    pub y_memory: [ReadWord<T>; WORDS],
    pub modulus_memory: [ReadWord<T>; WORDS],
    modulus_zero: IsZeroOperation<T>,
    modulus_nonzero: T,
    quotient: [T; 2 * LIMBS],
    // q*m + z = x*y < 2^512, including the m=0 wrap case.
    // Keep all quotient coefficients, but close the carry at byte 63.
    odd_carry: [T; LIMBS - 1],
    comparison: FieldLtU16<T, Length<15>>,
}

#[derive(Clone, Copy, Default)]
pub struct Uint256MulAir;

impl Uint256MulAir {
    pub(crate) fn required_max_beta_power(&self) -> usize {
        3 * LIMBS - 2
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        let x = offset_of!(Uint256MulCols<u8>, x_memory);
        let modulus = offset_of!(Uint256MulCols<u8>, modulus_memory);
        let flags = offset_of!(Uint256MulCols<u8>, modulus_zero);
        let comparison = offset_of!(Uint256MulCols<u8>, comparison);
        [0, flags, flags + 1, flags + 2]
            .into_iter()
            .chain((0..WORDS).flat_map(|w| [x + 6 * w + 4, x + 6 * w + 5]))
            .chain(modulus..modulus + LIMBS)
            .chain(comparison..comparison + LIMBS / 2)
            .map(RowColumn::Main)
            .collect()
    }

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) -> AB::VarMaybeExt {
        let row: &Uint256MulCols<AB::VarMaybeExt> = main.borrow();
        let constant = |v| AB::VarMaybeExt::from(AB::F::from_canonical_usize(v));
        for access in row.x_memory.iter() {
            ram.bind_half(builder, access);
        }
        for access in row.y_memory.iter().chain(&row.modulus_memory) {
            ram.bind(builder, &access.access, &access.access);
        }
        slice_u8_range_precompute_lc(builder, &row.quotient);
        for carry in &row.odd_carry {
            bit_range_precompute_lc(builder, carry.clone(), constant(CARRY_BITS as usize));
        }
        row.comparison.precompute(builder);
        let x_bytes =
            core::array::from_fn::<_, LIMBS, _>(|i| row.x_memory[i / 4].prev[i % 4].clone());
        let y_bytes =
            core::array::from_fn::<_, LIMBS, _>(|i| row.y_memory[i / 4].access[i % 4].clone());
        let modulus = core::array::from_fn::<_, LIMBS, _>(|i| {
            row.modulus_memory[i / 4].access[i % 4].clone()
        });
        for input in [&x_bytes[..], &y_bytes[..], &modulus[..], &row.quotient[..]] {
            for value in fold_bytes::<AB>(builder, input) {
                ram.arithmetic.push(value);
            }
        }
        let carry = row.odd_carry.clone().map(|c| c - constant(OFFSET as usize));
        ram.arithmetic.push(at_beta_squared::<AB>(builder, &carry) * radix_delta(builder));
        constant(SyscallCode::UINT256_MUL.syscall_id() as usize)
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved: &[AB::VarMaybeExt],
        precomputed: &[AB::VarExt],
    ) {
        let active = reserved[0].clone();
        let inverse = reserved[1].clone();
        let zero = reserved[2].clone();
        let nonzero = reserved[3].clone();
        let (output, rest) = reserved[4..].split_at(LIMBS / 2);
        let (m_bytes, compared) = rest.split_at(LIMBS);
        is_zero_op_gate_constraints(
            builder,
            m_bytes.iter().cloned().sum(),
            inverse,
            zero.clone(),
            active.clone(),
        );
        builder.assert_eq(nonzero.clone(), active.clone() * (AB::one_maybe() - zero));
        let m = core::array::from_fn::<_, { LIMBS / 2 }, _>(|i| {
            m_bytes[2 * i].clone()
                + AB::VarMaybeExt::from(AB::F::from_canonical_u32(256)) * m_bytes[2 * i + 1].clone()
        });
        let range: &FieldLtU16<_, Length<15>> = compared.borrow();
        range.eval(builder, output, &m, nonzero.clone());
        let [x0, x1, y0, y1, m0, m1, q0, q1, carry] =
            precomputed.last_chunk::<9>().expect("modular product").clone();
        let delta = radix_delta(builder);
        let modulo = folded_product::<AB>(&[m0, m1], &[q0.clone(), q1], &delta);
        let wrap = builder.beta_powers()[LIMBS].clone() * q0;
        let output = at_beta_squared::<AB>(builder, output);
        let product = folded_product::<AB>(&[x0, x1], &[y0, y1], &delta);
        builder.assert_zero_ext(
            modulo * nonzero.clone()
                + wrap * (active.clone() - nonzero)
                + (output - product + carry) * active,
        );
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved: &[AB::VarMaybeExt],
        check_before: bool,
    ) {
        let active = reserved[0].clone();
        for _ in 0..WORDS {
            ram_lookup(builder, active.clone(), check_before);
            builder.send(active.clone());
            builder.send(active.clone());
        }
        for _ in 0..2 * WORDS {
            ram_lookup(builder, active.clone(), check_before);
        }
        for _ in 0..LIMBS + (LIMBS - 1) {
            builder.send(active.clone());
        }
        FieldLtU16::<_, Length<15>>::lookup(builder, reserved[3].clone());
    }

    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        let mut row = vec![F::zero(); size_of::<Uint256MulCols<u8>>()];
        let cols: &mut Uint256MulCols<F> = row.as_mut_slice().borrow_mut();
        cols.comparison.flags[14] = F::one();
        row
    }

    pub fn populate_call<F: Field>(
        row: &mut [F],
        values: InPlace<'_>,
        bytes: &mut impl ByteRecord,
    ) -> Result<(), &'static str> {
        let cols: &mut Uint256MulCols<F> = row.borrow_mut();
        let (rhs, modulus_words) = values.rhs.split_at(8);
        let (quotient, _) = curves::uint256::mul_div_rem(
            values.before.try_into().unwrap(),
            rhs.try_into().unwrap(),
            modulus_words.try_into().unwrap(),
        );
        cols.is_real = F::one();
        for (slot, (&before, &after)) in
            cols.x_memory.iter_mut().zip(values.before.iter().zip(values.after))
        {
            slot.prev = before.into();
            slot.after = word_limbs(after);
            bytes.add_u16_range_check(after as u16);
            bytes.add_u16_range_check((after >> 16) as u16);
        }
        for (slot, value) in cols.y_memory.iter_mut().zip(rhs) {
            slot.populate_state(*value);
        }
        for (slot, value) in cols.modulus_memory.iter_mut().zip(modulus_words) {
            slot.populate_state(*value);
        }
        let q: [u8; 2 * LIMBS] = core::array::from_fn(|i| quotient[i / 8].to_le_bytes()[i % 8]);
        cols.quotient = q.map(F::from_canonical_u8);
        bytes.add_u8_range_checks(&q);
        let x = crate::utils::words_to_bytes_le::<LIMBS>(values.before);
        let y = crate::utils::words_to_bytes_le::<LIMBS>(rhs);
        let modulus = crate::utils::words_to_bytes_le::<LIMBS>(modulus_words);
        let output: [u8; LIMBS] =
            core::array::from_fn(|i| values.after[i / 4].to_le_bytes()[i % 4]);
        let nonzero = cols.modulus_zero.populate(modulus.iter().map(|&b| u32::from(b)).sum()) == 0;
        cols.modulus_nonzero = F::from_bool(nonzero);
        if nonzero {
            let half = |v: [u8; LIMBS]| {
                core::array::from_fn::<_, { LIMBS / 2 }, _>(|i| {
                    u16::from_le_bytes([v[2 * i], v[2 * i + 1]])
                })
            };
            cols.comparison.populate(&half(output), &half(modulus), bytes);
        }
        let mut carry = 0;
        for k in 0..2 * LIMBS {
            let qm = if nonzero {
                coefficient(&q, &modulus, k)
            } else {
                i64::from(q.get(k.wrapping_sub(LIMBS)).copied().unwrap_or(0))
            };
            let z = i64::from(output.get(k).copied().unwrap_or(0));
            let residual = qm + z - coefficient(&x, &y, k) + carry;
            debug_assert_eq!(residual % 256, 0);
            carry = residual / 256;
            if k % 2 == 1 && k + 1 < 2 * LIMBS {
                let shifted = (carry + OFFSET) as u16;
                cols.odd_carry[k / 2] = F::from_canonical_u16(shifted);
                bytes.add_bit_range_check(shifted, CARRY_BITS);
            }
        }
        if carry != 0 {
            return Err("nonzero Uint256 carry above bit 511");
        }
        Ok(())
    }
}

impl BaseAir<prover_core::KoalaBear> for Uint256MulAir {
    fn width(&self) -> usize {
        size_of::<Uint256MulCols<u8>>()
    }
}

const _: () = assert!(size_of::<Uint256MulCols<u8>>() == 229);

#[cfg(test)]
pub(crate) const HIGH_QUOTIENT: usize = offset_of!(Uint256MulCols<u8>, quotient) + LIMBS;

#[cfg(test)]
mod tests {
    use super::*;
    use curves::{params::FieldParameters, uint256::U256Field, BigUint};
    use prover_core::KoalaBear;

    #[test]
    fn test_uint256_modulus() {
        assert_eq!(BigUint::from_bytes_le(U256Field::MODULUS), U256Field::modulus());
    }

    #[test]
    fn populate_call_keeps_the_full_512_bit_quotient() {
        let x = [u32::MAX; WORDS];
        let mut rhs = [0; 2 * WORDS];
        rhs[..WORDS].copy_from_slice(&x);
        rhs[WORDS] = 1;
        let call = InPlace { before: &x, rhs: &rhs, after: &[0; WORDS] };
        let mut row = Uint256MulAir.padding_row::<KoalaBear>();
        Uint256MulAir::populate_call(&mut row, call, &mut rv64::byte::ByteCounts::default())
            .unwrap();

        // (2^256 - 1)^2 = (2^256 - 2) * 2^256 + 1.
        let mut expected = [0; 2 * LIMBS];
        expected[0] = 1;
        expected[LIMBS..].fill(u8::MAX);
        expected[LIMBS] = u8::MAX - 1;
        let cols: &Uint256MulCols<KoalaBear> = row.as_slice().borrow();
        assert_eq!(cols.quotient, expected.map(KoalaBear::from_canonical_u8));
    }
}
