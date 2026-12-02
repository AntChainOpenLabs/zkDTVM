//! In-place 256-bit shifts with a memory or scalar shift amount.
use super::{binary, c, populate_address, relations, AlignedHeader, Event, WriteKind, F};
use crate::bytes::{
    air::{bit_range_precompute_lc, u16_range_precompute_lc},
    utils::shr_carry,
};
use abi::syscalls::Shift256;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::{ir::air::NativeAirBuilder, InteractionKind};
use rv32::{
    byte::{ByteLookupEvent, ByteRecord},
    ByteOpcode,
};

pub(crate) mod short;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    header: AlignedHeader<T>,
    argument: [T; 2],
    modes: [T; 5],
    large: T,
    high_inverse: T,
    low: T,
    high: T,
    words: [T; 8],
    bytes: [T; 4],
    bits: [T; 8],
    carry_shift: T,
    msb: T,
    negative: T,
    shift_input: [T; 16],
    input: [T; 32],
    quotient: [T; 32],
    remainder: [T; 32],
    bit_shifted: [T; 32],
    word_shifted: [T; 32],
    output: [T; 32],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();
pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[1..offset_of!(Row<u8>, modes)].fill(2);
    for offset in [
        offset_of!(AlignedHeader<u8>, dst) + 2,
        offset_of!(AlignedHeader<u8>, src) + 2,
        offset_of!(AlignedHeader<u8>, disjoint),
        offset_of!(Row<u8>, high_inverse),
    ] {
        widths[offset] = 4;
    }
    widths[offset_of!(Row<u8>, shift_input)..offset_of!(Row<u8>, input)].fill(2);
    widths
}

fn scalar<T: AbstractField>(r: &Row<T>) -> T {
    r.modes[3].clone() + r.modes[4].clone()
}
fn weighted<T: AbstractField>(flags: &[T], f: impl Fn(usize) -> usize) -> T {
    flags.iter().enumerate().map(|(i, flag)| T::from_canonical_usize(f(i)) * flag.clone()).sum()
}

pub(crate) fn precompute<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let h = &r.header;
    let dst = h.dst.limbs::<AB>(0);
    let code = c::<AB>(Shift256::Left as u32) + weighted(&r.modes, |i| i);
    let z = AB::zero_maybe();
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            h.step[0].clone(),
            h.step[1].clone(),
            code.clone(),
            z.clone(),
            dst[0].clone(),
            dst[1].clone(),
            r.argument[0].clone(),
            r.argument[1].clone(),
            code,
            z.clone(),
        ],
    );
    for address in [&h.dst, &h.src] {
        bit_range_precompute_lc(b, address.quotient.clone(), c::<AB>(11));
        bit_range_precompute_lc(b, address.high.clone(), c::<AB>(15));
        bit_range_precompute_lc(b, address.high.clone() + c::<AB>(256), c::<AB>(15));
    }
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
    for i in 0..8 {
        let shift = [r.shift_input[2 * i].clone(), r.shift_input[2 * i + 1].clone()];
        let word =
            |bytes: &[AB::VarMaybeExt; 32]| super::super::word::<AB>(&bytes[4 * i..4 * i + 4]);
        for (site, [lo, hi], kind, before, after) in [
            (i, h.src.limbs::<AB>(i), WriteKind::Read, shift.clone(), shift),
            (8 + i, h.dst.limbs::<AB>(i), WriteKind::SubWrite, word(&r.input), word(&r.output)),
        ] {
            b.retain_request_lookup(
                c::<AB>(relations::Relation::RamEffect as u32),
                [
                    h.step[0].clone(),
                    h.step[1].clone(),
                    c::<AB>(site as u32),
                    lo,
                    hi,
                    c::<AB>(kind as u32),
                    before[0].clone(),
                    before[1].clone(),
                    after[0].clone(),
                    after[1].clone(),
                ],
            );
        }
    }
}

pub(crate) fn lookup<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let active = r.header.active.clone();
    let memory = active.clone() - scalar(r);
    b.recv(active.clone());
    for _ in 0..3 {
        b.send(active.clone());
    }
    for _ in 0..19 {
        b.send(memory.clone());
    }
    for _ in 0..34 {
        b.send(active.clone());
    }
    for _ in 0..8 {
        b.send(memory.clone());
        b.send(active.clone());
    }
}

pub(crate) fn eval<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let h = &r.header;
    let active = h.active.clone();
    let scalar = scalar(r);
    let memory = active.clone() - scalar.clone();
    let left = r.modes[0].clone() + r.modes[3].clone();
    let right = active.clone() - left.clone();
    let z = AB::zero_maybe();
    for flag in [&h.active, &r.large, &r.msb]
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
    let dst = h.dst.block::<AB>();
    let src = h.src.block::<AB>();
    let src_arg = h.src.limbs::<AB>(0);
    b.assert_eq(dst.clone() * h.dst.inverse.clone(), active.clone());
    b.assert_eq(src.clone() * h.src.inverse.clone(), memory.clone());
    b.assert_eq((src - dst) * h.disjoint.clone(), memory.clone());
    for i in 0..2 {
        b.assert_zero(memory.clone() * (r.argument[i].clone() - src_arg[i].clone()));
    }
    for limb in &r.shift_input {
        b.assert_zero(scalar.clone() * limb.clone());
    }
    b.assert_eq(
        memory * r.shift_input[0].clone() + scalar.clone() * r.argument[0].clone(),
        r.low.clone() + c::<AB>(256) * r.high.clone(),
    );
    let high = r.high.clone()
        + scalar * r.argument[1].clone()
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
        b.assert_eq(
            r.output[i].clone(),
            select(&r.word_shifted, &r.bytes, 1) + r.large.clone() * fill.clone(),
        );
    }
}

pub(crate) fn populate(
    main: &mut [F],
    ev: &Event,
    words: &[u32; 17],
    counts: &mut impl ByteRecord,
) {
    let row: &mut Row<F> = main.borrow_mut();
    let op = Shift256::from_code(ev.code as u32).expect("shift operation");
    let value: &[u32; 8] = words[9..].try_into().unwrap();
    let shift: &[u32; 8] = words[..8].try_into().unwrap();
    let f = F::from_canonical_u32;
    let limbs = |value| [f(value & 65535), f(value >> 16)];
    row.header.active = F::one();
    row.header.step = limbs(ev.step);
    row.header.dst = populate_address(ev.arg0, counts);
    if !op.scalar() {
        row.header.src = populate_address(ev.arg1, counts);
        row.header.disjoint = (f(ev.arg1 >> 5) - f(ev.arg0 >> 5)).inverse();
    }
    row.argument = limbs(ev.arg1);
    row.modes[op as usize - Shift256::Left as usize] = F::one();
    let amount = op.amount(ev.arg1, shift);
    let large = amount >= 256;
    let low_word = if op.scalar() { ev.arg1 } else { shift[0] };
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
        + if op.scalar() { f(ev.arg1 >> 16) } else { row.shift_input[1..].iter().copied().sum() };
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
        row.output[i] = F::from_canonical_u8(byte(&output, i));
    }
}
