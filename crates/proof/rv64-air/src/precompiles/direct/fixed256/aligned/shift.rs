//! In-place 256-bit shifts with a memory or scalar shift amount.
use super::{binary, c, F};
use crate::bytes::{air::u16_range_precompute_lc, utils::shr_carry};
use abi::syscalls::Shift256;
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::{ir::air::NativeAirBuilder, InteractionKind};
use rv64::{
    byte::{ByteLookupEvent, ByteRecord},
    ByteOpcode,
};

pub(crate) mod short;

fn weighted<T: AbstractField>(flags: &[T], f: impl Fn(usize) -> usize) -> T {
    flags.iter().enumerate().map(|(i, flag)| T::from_canonical_usize(f(i)) * flag.clone()).sum()
}

#[derive(AlignedBorrow)]
#[repr(C)]
pub(crate) struct Math<T> {
    pub(crate) modes: [T; 5],
    pub(crate) large: T,
    pub(crate) high_inverse: T,
    pub(crate) low: T,
    pub(crate) high: T,
    pub(crate) words: [T; 8],
    pub(crate) bytes: [T; 4],
    pub(crate) bits: [T; 8],
    pub(crate) carry_shift: T,
    pub(crate) msb: T,
    pub(crate) negative: T,
    pub(crate) shift_input: [T; 16],
    pub(crate) input: [T; 32],
    pub(crate) quotient: [T; 32],
    pub(crate) remainder: [T; 32],
    pub(crate) bit_shifted: [T; 32],
    pub(crate) word_shifted: [T; 32],
    pub(crate) output: [T; 16],
}

pub(crate) fn scalar<T: AbstractField>(r: &Math<T>) -> T {
    r.modes[3].clone() + r.modes[4].clone()
}

pub(crate) fn byte_keys<AB: NativeAirBuilder>(b: &mut AB, r: &Math<AB::VarMaybeExt>) {
    let z = AB::zero_maybe();
    for limb in &r.shift_input {
        u16_range_precompute_lc(b, limb.clone());
    }
    let byte = |b: &mut AB, op, a1, a2, x, y| {
        b.retain_precomputed(b.lookup_denominator(
            c::<AB>(InteractionKind::Byte as u32),
            [c::<AB>(op as u32), a1, a2, x, y],
        ));
    };
    byte(
        b,
        ByteOpcode::U8Range,
        z.clone(),
        z.clone(),
        r.low.clone(),
        c::<AB>(2) * (r.input[31].clone() - c::<AB>(128) * r.msb.clone()),
    );
    byte(b, ByteOpcode::U8Range, z.clone(), z.clone(), r.high.clone(), z);
    for i in 0..32 {
        byte(
            b,
            ByteOpcode::ShrCarry,
            r.quotient[i].clone(),
            r.remainder[i].clone(),
            r.input[i].clone(),
            r.carry_shift.clone(),
        );
    }
}

pub(crate) fn eval_math<AB: NativeAirBuilder>(
    b: &mut AB,
    r: &Math<AB::VarMaybeExt>,
    active: AB::VarMaybeExt,
    low: AB::VarMaybeExt,
    upper: AB::VarMaybeExt,
) {
    let scalar = scalar(r);
    let memory = active.clone() - scalar.clone();
    let left = r.modes[0].clone() + r.modes[3].clone();
    let right = active.clone() - left.clone();
    let z = AB::zero_maybe();
    for flag in [&active, &r.large, &r.msb]
        .into_iter()
        .chain(&r.modes)
        .chain(&r.words)
        .chain(&r.bytes)
        .chain(&r.bits)
    {
        binary(b, flag.clone());
    }
    b.assert_eq(active.clone(), r.modes.iter().cloned().sum::<AB::VarMaybeExt>());
    b.assert_zero(r.large.clone() * (AB::one_maybe() - active.clone()));
    for selectors in [&r.words[..], &r.bytes[..]] {
        b.assert_eq(
            selectors.iter().cloned().sum::<AB::VarMaybeExt>(),
            active.clone() - r.large.clone(),
        );
    }
    b.assert_eq(r.bits.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
    b.assert_zero(r.large.clone() * (active.clone() - r.bits[0].clone()));
    for limb in &r.shift_input {
        b.assert_zero(scalar.clone() * limb.clone());
    }
    b.assert_eq(
        memory * r.shift_input[0].clone() + scalar.clone() * low,
        r.low.clone() + c::<AB>(256) * r.high.clone(),
    );
    let high = r.high.clone()
        + scalar * upper
        + r.shift_input[1..].iter().cloned().sum::<AB::VarMaybeExt>();
    b.assert_eq(high.clone() * r.high_inverse.clone(), r.large.clone());
    b.assert_zero(high * (AB::one_maybe() - r.large.clone()));

    let bits = weighted(&r.bits, |i| i);
    let amount = weighted(&r.words, |i| 32 * i) + weighted(&r.bytes, |i| 8 * i) + bits.clone();
    b.assert_zero((active.clone() - r.large.clone()) * (r.low.clone() - amount));
    b.assert_eq(
        r.carry_shift.clone(),
        bits.clone()
            + left.clone()
                * (c::<AB>(8) * (active.clone() - r.bits[0].clone()) - c::<AB>(2) * bits),
    );
    b.assert_eq(r.negative.clone(), r.modes[2].clone() * r.msb.clone());
    let left_factor = weighted(&r.bits, |i| 1 << i);
    let right_factor = weighted(&r.bits, |i| 1 << (8 - i));
    let fill = c::<AB>(255) * r.negative.clone();
    for i in 0usize..32 {
        let previous = i.checked_sub(1).map_or_else(|| z.clone(), |j| r.quotient[j].clone());
        let shifted_left = left_factor.clone() * r.remainder[i].clone()
            + previous.clone()
            + r.bits[0].clone() * (r.quotient[i].clone() - previous);
        let shifted_right = r.quotient[i].clone()
            + if i < 31 {
                right_factor.clone() * r.remainder[i + 1].clone()
            } else {
                r.negative.clone() * (c::<AB>(256) - right_factor.clone())
            };
        b.assert_eq(
            r.bit_shifted[i].clone(),
            left.clone() * shifted_left + right.clone() * shifted_right,
        );
        let select = |values: &[AB::VarMaybeExt; 32], choices: &[AB::VarMaybeExt], scale: usize| {
            let to_left = choices
                .iter()
                .enumerate()
                .take_while(|(j, _)| scale * *j <= i)
                .map(|(j, flag)| flag.clone() * values[i - scale * j].clone())
                .sum::<AB::VarMaybeExt>();
            let to_right = choices
                .iter()
                .enumerate()
                .map(|(j, flag)| {
                    flag.clone()
                        * values.get(i + scale * j).cloned().unwrap_or_else(|| fill.clone())
                })
                .sum::<AB::VarMaybeExt>();
            left.clone() * to_left + right.clone() * to_right
        };
        b.assert_eq(r.word_shifted[i].clone(), select(&r.bit_shifted, &r.words, 4));
    }
    for i in 0..16 {
        b.assert_eq(
            r.output[i].clone(),
            output_limb::<AB>(2 * i, &r.word_shifted, &r.bytes, &left, &right, &r.large, &fill),
        );
    }
}

// Both bytes of the limb use the same selector. Negative indices read zero,
// and indices past the most significant byte read the fill byte.
pub(super) fn output_limb<AB: NativeAirBuilder>(
    i: usize,
    input: &[AB::VarMaybeExt; 32],
    bytes: &[AB::VarMaybeExt; 4],
    left: &AB::VarMaybeExt,
    right: &AB::VarMaybeExt,
    large: &AB::VarMaybeExt,
    fill: &AB::VarMaybeExt,
) -> AB::VarMaybeExt {
    let byte = |k: isize| {
        if k < 0 {
            AB::zero_maybe()
        } else {
            input.get(k as usize).unwrap_or(fill).clone()
        }
    };
    let pair = |k: isize| byte(k) + c::<AB>(256) * byte(k + 1);
    let sum = |dir: isize| {
        bytes
            .iter()
            .enumerate()
            .map(|(j, flag)| flag.clone() * pair(i as isize + dir * j as isize))
            .sum::<AB::VarMaybeExt>()
    };
    left.clone() * sum(-1) + right.clone() * sum(1) + c::<AB>(257) * large.clone() * fill.clone()
}

pub(crate) fn fill_math(
    row: &mut Math<F>,
    op: Shift256,
    arg: u64,
    shift: &[u32; 8],
    value: &[u32; 8],
    counts: &mut impl ByteRecord,
) {
    let f = F::from_canonical_u32;
    row.modes[op as usize - Shift256::Left as usize] = F::one();
    let amount = if op.scalar() { Shift256::scalar_amount(arg) } else { op.amount(0, shift) };
    let large = amount >= 256;
    let low_word = if op.scalar() { arg as u32 } else { shift[0] };
    row.low = f(low_word & 255);
    row.high = f((low_word >> 8) & 255);
    for (i, value) in row.shift_input.iter_mut().enumerate() {
        let limb = (shift[i / 2] >> (16 * (i % 2))) as u16;
        *value = F::from_canonical_u16(limb);
        if !op.scalar() {
            counts.add_u16_range_check(limb);
        }
    }
    let high = row.high
        + if op.scalar() {
            f((arg >> 16) as u16 as u32)
                + f((arg >> 32) as u16 as u32)
                + f((arg >> 48) as u16 as u32)
        } else {
            row.shift_input[1..].iter().copied().sum()
        };
    row.large = F::from_bool(large);
    row.high_inverse = high.try_inverse().unwrap_or_else(F::zero);
    let bits = amount & 7;
    let bytes = (amount >> 3) & 3;
    let words = (amount >> 5) & 7;
    if !large {
        row.words[words as usize] = F::one();
        row.bytes[bytes as usize] = F::one();
    }
    row.bits[bits as usize] = F::one();
    let carry_shift = if op.left() { (8 - bits) & 7 } else { bits } as u8;
    row.carry_shift = F::from_canonical_u8(carry_shift);
    let sign = value[7] >> 31 != 0;
    let negative = op == Shift256::Arithmetic && sign;
    row.msb = F::from_bool(sign);
    row.negative = F::from_bool(negative);
    counts.add_u8_range_check(low_word as u8, ((value[7] >> 24) as u8 & 127) << 1);
    counts.add_u8_range_check((low_word >> 8) as u8, 0);
    let byte = |words: &[u32; 8], i: usize| (words[i / 4] >> (8 * (i % 4))) as u8;
    let bit_shifted = op.destination(value, bits);
    let word_shifted = op.destination(value, bits + 32 * words);
    let output = op.destination(value, amount);
    for i in 0..32 {
        let input = byte(value, i);
        let (quotient, remainder) = shr_carry(input, carry_shift);
        row.input[i] = F::from_canonical_u8(input);
        row.quotient[i] = F::from_canonical_u8(quotient);
        row.remainder[i] = F::from_canonical_u8(remainder);
        counts.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::ShrCarry,
            a1: u16::from(quotient),
            a2: remainder,
            b: input,
            c: carry_shift,
        });
        row.bit_shifted[i] = F::from_canonical_u8(byte(&bit_shifted, i));
        row.word_shifted[i] = F::from_canonical_u8(if large { 0 } else { byte(&word_shifted, i) });
    }
    for (i, limb) in row.output.iter_mut().enumerate() {
        *limb = F::from_canonical_u16((output[i / 2] >> (16 * (i % 2))) as u16);
    }
}

#[cfg(test)]
mod layout {
    #[test]
    fn packed_output_width() {
        assert_eq!(core::mem::size_of::<super::Math<u8>>(), 224);
    }
}
