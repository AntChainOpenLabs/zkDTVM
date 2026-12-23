//! Byte-aligned and saturated shifts do not need a residual bit shift.
use super::{binary, c, weighted, Shift256, F};
use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u16_range_precompute_lc},
    precompiles::direct::fixed256::range_bytes,
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;
use rv64::byte::ByteRecord;

#[derive(AlignedBorrow)]
#[repr(C)]
pub(crate) struct Math<T> {
    pub(crate) inverse: T,
    pub(crate) modes: [T; 5],
    pub(crate) saturated: T,
    pub(crate) low: T,
    pub(crate) high: T,
    pub(crate) sign: T,
    pub(crate) negative: T,
    pub(crate) words: [T; 8],
    pub(crate) bytes: [T; 4],
    pub(crate) shift: [[T; 2]; 8],
    pub(crate) input: [T; 32],
    pub(crate) word_shifted: [T; 32],
    pub(crate) output: [[T; 2]; 8],
}

pub(crate) fn eval_math<AB: NativeAirBuilder>(
    b: &mut AB,
    row: &Math<AB::VarMaybeExt>,
    active: AB::VarMaybeExt,
    low: AB::VarMaybeExt,
    upper: AB::VarMaybeExt,
) {
    let one = AB::one_maybe();
    let scalar = row.modes[3].clone() + row.modes[4].clone();
    let memory = active.clone() - scalar.clone();
    let left = row.modes[0].clone() + row.modes[3].clone();
    let right = active.clone() - left.clone();
    for flag in [&active, &row.sign, &row.saturated]
        .into_iter()
        .chain(&row.modes)
        .chain(&row.words)
        .chain(&row.bytes)
    {
        binary(b, flag.clone());
    }
    b.assert_eq(row.modes.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
    b.assert_zero(row.saturated.clone() * (one.clone() - active.clone()));
    let finite = active.clone() - row.saturated.clone();
    for choices in [&row.words[..], &row.bytes] {
        b.assert_eq(choices.iter().cloned().sum::<AB::VarMaybeExt>(), finite.clone());
    }
    bit_range_precompute_lc(b, row.low.clone(), c::<AB>(8));
    bit_range_precompute_lc(b, row.high.clone(), c::<AB>(8));
    bit_range_precompute_lc(b, row.input[31].clone() - c::<AB>(128) * row.sign.clone(), c::<AB>(7));
    range_bytes(b, &row.input);
    for _ in 0..19 {
        b.send(active.clone());
    }
    for limbs in &row.shift {
        slice_u16_range_precompute_lc(b, limbs);
        for value in limbs {
            b.send(memory.clone());
            b.assert_zero(scalar.clone() * value.clone());
        }
    }
    b.assert_eq(
        row.low.clone() + c::<AB>(256) * row.high.clone(),
        row.shift[0][0].clone() + scalar.clone() * low,
    );
    let high = row.high.clone()
        + scalar * upper
        + row.shift.iter().flatten().skip(1).cloned().sum::<AB::VarMaybeExt>();
    b.assert_eq(high.clone() * row.inverse.clone(), row.saturated.clone());
    b.assert_zero(high * (one - row.saturated.clone()));
    b.assert_zero(
        finite
            * (row.low.clone()
                - weighted(&row.words, |i| 32 * i)
                - weighted(&row.bytes, |i| 8 * i)),
    );

    b.assert_eq(row.negative.clone(), row.modes[2].clone() * row.sign.clone());
    let fill = c::<AB>(255) * row.negative.clone();
    let select = |values: &[AB::VarMaybeExt; 32],
                  selectors: &[AB::VarMaybeExt],
                  stride: usize,
                  index: usize| {
        let left_value = selectors
            .iter()
            .enumerate()
            .filter_map(|(pos, pick)| {
                index.checked_sub(stride * pos).map(|from| pick.clone() * values[from].clone())
            })
            .sum::<AB::VarMaybeExt>();
        let right_value = selectors
            .iter()
            .enumerate()
            .map(|(pos, pick)| {
                pick.clone()
                    * values.get(index + stride * pos).cloned().unwrap_or_else(|| fill.clone())
            })
            .sum::<AB::VarMaybeExt>();
        left.clone() * left_value + right.clone() * right_value
    };
    for (i, shifted) in row.word_shifted.iter().enumerate() {
        b.assert_eq(shifted.clone(), select(&row.input, &row.words, 4, i));
    }
    for (i, limb) in row.output.iter().flatten().enumerate() {
        b.assert_eq(
            limb.clone(),
            super::output_limb::<AB>(
                2 * i,
                &row.word_shifted,
                &row.bytes,
                &left,
                &right,
                &row.saturated,
                &fill,
            ),
        );
    }
}

pub(crate) fn fill_math(
    row: &mut Math<F>,
    op: Shift256,
    arg: u64,
    shift: &[u32; 8],
    input: &[u32; 8],
    bytes: &mut impl ByteRecord,
) {
    let f = F::from_canonical_u32;
    let limbs = |word| [f(word & 65535), f(word >> 16)];
    if !op.scalar() {
        row.shift = shift.map(limbs);
        for value in row.shift.iter().flatten() {
            bytes.add_u16_range_check(value.as_canonical_u32() as u16);
        }
    }
    row.modes[op as usize - Shift256::Left as usize] = F::one();
    let low = if op.scalar() { arg as u32 } else { shift[0] };
    row.low = f(low & 255);
    row.high = f((low >> 8) & 255);
    let high = row.high
        + if op.scalar() {
            f((arg >> 16) as u16 as u32)
                + f((arg >> 32) as u16 as u32)
                + f((arg >> 48) as u16 as u32)
        } else {
            row.shift.iter().flatten().skip(1).copied().sum()
        };
    row.inverse = high.try_inverse().unwrap_or_else(F::zero);
    let amount = if op.scalar() { Shift256::scalar_amount(arg) } else { op.amount(0, shift) };
    let large = amount == 256;
    row.saturated = F::from_bool(large);
    let byte = |values: &[u32; 8], i: usize| values[i / 4].to_le_bytes()[i % 4];
    let source: [u8; 32] = std::array::from_fn(|i| byte(input, i));
    row.input = source.map(F::from_canonical_u8);
    row.sign = F::from_bool(source[31] & 128 != 0);
    row.negative = F::from_bool(op == Shift256::Arithmetic && source[31] & 128 != 0);
    bytes.add_bit_range_check(low as u8 as u16, 8);
    bytes.add_bit_range_check((low >> 8) as u8 as u16, 8);
    bytes.add_bit_range_check((source[31] & 127).into(), 7);
    bytes.add_u8_range_checks(&source);
    if !large {
        row.words[(amount / 32) as usize] = F::one();
        row.bytes[((amount / 8) % 4) as usize] = F::one();
        let word_shifted = op.destination(input, amount & !31);
        row.word_shifted = std::array::from_fn(|i| F::from_canonical_u8(byte(&word_shifted, i)));
    }
    row.output = op.destination(input, amount).map(limbs);
}
