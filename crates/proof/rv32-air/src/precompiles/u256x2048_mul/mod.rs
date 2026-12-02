//! Eight fixed-width integer products with half-word carries.
// Memory conventions adapted from SP1.
// https://github.com/succinctlabs/sp1/blob/38f0f143dece864e8bffafad64196a924f190336/crates/core/machine/src/syscall/precompiles/u256x2048_mul/air.rs
use core::{borrow::Borrow, mem::size_of};

use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv32::{byte::ByteRecord, syscalls::SyscallCode};

use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u16_range_precompute_lc},
    gadgets::field::folded::{
        at_beta_squared, check_carry_bounds, coefficient, fold_bytes, folded_product, radix_delta,
    },
    precompiles::ram::{ram_lookup, word_limbs, OverwriteCompact, RamBindings, ReadWord},
};

pub(crate) const WORDS_FIELD_ELEMENT: usize = 8;
const LIMBS: usize = 32;
const SEGMENTS: usize = 8;
const ODD_CARRIES: usize = LIMBS - 1;
const CARRY_BITS: u8 = 13;
const _: () = check_carry_bounds(-255, LIMBS as i64 * 65_025 + 255, CARRY_BITS, 1);

#[derive(Debug, Clone, AlignedBorrow)]
#[repr(C)]
pub struct U256x2048MulCols<T> {
    pub is_real: T,
    pub step_lo: T,
    pub step_hi: T,
    pub a_memory: [ReadWord<T>; WORDS_FIELD_ELEMENT],
    pub b_memory: [ReadWord<T>; WORDS_FIELD_ELEMENT * SEGMENTS],
    pub lo_memory: [OverwriteCompact<T>; WORDS_FIELD_ELEMENT * SEGMENTS],
    pub hi_memory: [OverwriteCompact<T>; WORDS_FIELD_ELEMENT],
    carry: [[T; LIMBS / 2]; SEGMENTS - 1],
    odd_carry: [[T; ODD_CARRIES]; SEGMENTS],
}

#[derive(Clone, Copy, Default)]
pub struct U256x2048MulAir;

impl U256x2048MulAir {
    pub(crate) fn required_max_beta_power(&self) -> usize {
        2 * (LIMBS - 1)
    }

    pub(crate) fn projection_columns(&self) -> Vec<RowColumn> {
        vec![RowColumn::Main(0)]
    }

    pub(crate) fn precompute_lc<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        main: &[AB::VarMaybeExt],
        ram: &mut RamBindings<'_, AB>,
    ) {
        let row: &U256x2048MulCols<AB::VarMaybeExt> = main.borrow();
        let [a, b, lo, hi] = ram.arguments.clone();
        let literal = |n| AB::VarMaybeExt::from(AB::F::from_canonical_usize(n));
        for (address, words) in [(a.clone(), row.a_memory.as_slice()), (b.clone(), &row.b_memory)] {
            for (i, read) in words.iter().enumerate() {
                ram.bind(builder, address.clone() + literal(i * 4), &read.access, &read.access);
            }
        }
        for (address, words) in
            [(lo.clone(), row.lo_memory.as_slice()), (hi.clone(), &row.hi_memory)]
        {
            for (i, word) in words.iter().enumerate() {
                ram.bind_limbs(
                    builder,
                    address.clone() + literal(i * 4),
                    [AB::zero_maybe(), AB::zero_maybe()],
                    word.0.clone(),
                );
                slice_u16_range_precompute_lc(builder, &word.0);
            }
        }
        for carry in &row.carry {
            slice_u16_range_precompute_lc(builder, carry);
        }
        for value in row.odd_carry.iter().flatten() {
            bit_range_precompute_lc(builder, value.clone(), literal(CARRY_BITS.into()));
        }
        let a_bytes =
            core::array::from_fn::<_, LIMBS, _>(|i| row.a_memory[i / 4].access[i % 4].clone());
        for value in fold_bytes::<AB>(builder, &a_bytes) {
            ram.arithmetic.push(value);
        }
        let hi_eval = at_beta_squared::<AB>(builder, row.hi_memory.iter().flat_map(|word| &word.0));
        let carries = row.carry.each_ref().map(|carry| at_beta_squared::<AB>(builder, carry));
        let delta = radix_delta(builder);
        for i in 0..SEGMENTS {
            let b_bytes = core::array::from_fn::<_, LIMBS, _>(|j| {
                row.b_memory[i * WORDS_FIELD_ELEMENT + j / 4].access[j % 4].clone()
            });
            for value in fold_bytes::<AB>(builder, &b_bytes) {
                ram.arithmetic.push(value);
            }
            let start = i * WORDS_FIELD_ELEMENT;
            let out = at_beta_squared::<AB>(
                builder,
                row.lo_memory[start..start + WORDS_FIELD_ELEMENT].iter().flat_map(|word| &word.0),
            );
            let prev = i
                .checked_sub(1)
                .map_or_else(|| AB::from_ef(AB::EF::zero()), |i| carries[i].clone());
            let next = carries.get(i).unwrap_or(&hi_eval).clone();
            let odd = row.odd_carry[i].clone().map(|c| c - AB::one_maybe());
            let adjust = prev - out - builder.beta_powers()[LIMBS].clone() * next
                + delta.clone() * at_beta_squared::<AB>(builder, &odd);
            ram.arithmetic.push(adjust);
        }
        ram.call.extend([
            literal(3),
            row.step_lo.clone(),
            row.step_hi.clone(),
            literal(SyscallCode::U256XU2048_MUL.syscall_id() as usize),
            a,
            b,
            lo,
            hi,
        ]);
    }

    pub(crate) fn eval<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved: &[AB::VarMaybeExt],
        precomputed: &[AB::VarExt],
    ) {
        let tail = &precomputed[precomputed.len() - (2 + 3 * SEGMENTS)..];
        let a = [tail[0].clone(), tail[1].clone()];
        let delta = radix_delta(builder);
        for segment in tail[2..].chunks_exact(3) {
            let b = [segment[0].clone(), segment[1].clone()];
            builder.assert_zero_ext(
                (folded_product::<AB>(&a, &b, &delta) + segment[2].clone()) * reserved[0].clone(),
            );
        }
    }

    pub(crate) fn lookup<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        reserved: &[AB::VarMaybeExt],
        check_before: bool,
    ) {
        let active = reserved[0].clone();
        let words = WORDS_FIELD_ELEMENT * (1 + SEGMENTS);
        for _ in 0..words {
            ram_lookup(builder, active.clone(), check_before);
        }
        for _ in 0..words {
            builder.send(active.clone());
            builder.send(active.clone());
            builder.send(active.clone());
        }
        for _ in 0..(SEGMENTS - 1) * (LIMBS / 2) + SEGMENTS * ODD_CARRIES {
            builder.send(active.clone());
        }
    }

    pub(crate) fn padding_row<F: Field>(&self) -> Vec<F> {
        vec![F::zero(); size_of::<U256x2048MulCols<u8>>()]
    }

    pub fn populate_numeric_call<F: Field>(
        cols: &mut U256x2048MulCols<F>,
        words: &[u32],
        bytes: &mut impl ByteRecord,
    ) {
        let a_words = &words[..8];
        let b_words = &words[8..72];
        let (lo, hi) = words[72..].split_at(64);
        cols.is_real = F::one();
        for (slot, value) in cols.a_memory.iter_mut().zip(a_words) {
            slot.populate_state(*value);
        }
        for (slot, value) in cols.b_memory.iter_mut().zip(b_words) {
            slot.populate_state(*value);
        }
        for (slot, &value) in
            cols.lo_memory.iter_mut().chain(&mut cols.hi_memory).zip(lo.iter().chain(hi))
        {
            slot.0 = word_limbs(value);
            bytes.add_u16_range_check(value as u16);
            bytes.add_u16_range_check((value >> 16) as u16);
        }
        let a: [u8; LIMBS] = core::array::from_fn(|i| a_words[i / 4].to_le_bytes()[i % 4]);
        let mut previous = [0u8; LIMBS];
        for i in 0..SEGMENTS {
            let b: [u8; LIMBS] = core::array::from_fn(|j| {
                b_words[i * WORDS_FIELD_ELEMENT + j / 4].to_le_bytes()[j % 4]
            });
            let mut next = [0; LIMBS];
            let mut carry = 0;
            for k in 0..2 * LIMBS {
                let input = previous.get(k).copied().unwrap_or(0);
                let sum = coefficient(&a, &b, k) + i64::from(input) + carry;
                let digit = sum as u8;
                if k < LIMBS {
                    debug_assert_eq!(
                        digit,
                        lo[i * WORDS_FIELD_ELEMENT + k / 4].to_le_bytes()[k % 4]
                    );
                } else {
                    next[k - LIMBS] = digit;
                }
                carry = (sum - i64::from(digit)) / 256;
                if k % 2 == 1 && k + 1 < 2 * LIMBS {
                    let ranged = (carry + 1) as u16;
                    cols.odd_carry[i][k / 2] = F::from_canonical_u16(ranged);
                    bytes.add_bit_range_check(ranged, CARRY_BITS);
                }
            }
            debug_assert_eq!(carry, 0);
            if let Some(output) = cols.carry.get_mut(i) {
                for (limb, digits) in output.iter_mut().zip(next.chunks_exact(2)) {
                    let value = u16::from_le_bytes([digits[0], digits[1]]);
                    *limb = F::from_canonical_u16(value);
                    bytes.add_u16_range_check(value);
                }
            } else {
                debug_assert!(hi.iter().flat_map(|w| w.to_le_bytes()).eq(next));
            }
            previous = next;
        }
    }
}

impl BaseAir<prover_core::KoalaBear> for U256x2048MulAir {
    fn width(&self) -> usize {
        size_of::<U256x2048MulCols<u8>>()
    }
}

const _: () = assert!(size_of::<U256x2048MulCols<u8>>() == 795);
