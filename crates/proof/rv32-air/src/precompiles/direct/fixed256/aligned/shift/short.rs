//! Byte-aligned and saturated shifts do not need a residual bit shift.
use super::{binary, c, populate_address, weighted, AlignedHeader, Event, Shift256, WriteKind, F};
use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u16_range_precompute_lc},
    precompiles::direct::{
        fixed256::{range_bytes, word},
        memory_stream::ram,
    },
    relations,
};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;
use rv32::byte::ByteRecord;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    header: AlignedHeader<T>,
    argument: [T; 2],
    inverse: T,
    modes: [T; 5],
    saturated: T,
    low: T,
    high: T,
    sign: T,
    words: [T; 8],
    bytes: [T; 4],
    shift: [[T; 2]; 8],
    input: [T; 32],
    word_shifted: [T; 32],
    output: [[T; 2]; 8],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn eligible(op: Shift256, event: &Event) -> bool {
    op.amount(event.arg1, event.words[..8].try_into().unwrap()).is_multiple_of(8)
}

pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[1..offset_of!(Row<u8>, modes)].fill(2);
    for offset in [
        offset_of!(AlignedHeader<u8>, dst) + 2,
        offset_of!(AlignedHeader<u8>, src) + 2,
        offset_of!(AlignedHeader<u8>, disjoint),
        offset_of!(Row<u8>, inverse),
    ] {
        widths[offset] = 4;
    }
    widths[offset_of!(Row<u8>, shift)..offset_of!(Row<u8>, input)].fill(2);
    widths[offset_of!(Row<u8>, output)..].fill(2);
    widths
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let row: &Row<_> = main.as_slice().borrow();
    let h = &row.header;
    let active = h.active.clone();
    let z = AB::zero_maybe();
    let one = AB::one_maybe();
    let scalar = row.modes[3].clone() + row.modes[4].clone();
    let memory = active.clone() - scalar.clone();
    let left = row.modes[0].clone() + row.modes[3].clone();
    let right = active.clone() - left.clone();
    let code = c::<AB>(Shift256::Left as u32) + weighted(&row.modes, |i| i);
    let dst = h.dst.limbs::<AB>(0);
    let src = h.src.limbs::<AB>(0);
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            h.step[0].clone(),
            h.step[1].clone(),
            code.clone(),
            z.clone(),
            dst[0].clone(),
            dst[1].clone(),
            row.argument[0].clone(),
            row.argument[1].clone(),
            code,
            z,
        ],
    );
    b.recv(active.clone());
    for (address, enabled) in [(&h.dst, &active), (&h.src, &memory)] {
        bit_range_precompute_lc(b, address.quotient.clone(), c::<AB>(11));
        bit_range_precompute_lc(b, address.high.clone(), c::<AB>(15));
        bit_range_precompute_lc(b, address.high.clone() + c::<AB>(256), c::<AB>(15));
        for _ in 0..3 {
            b.send(enabled.clone());
        }
        b.assert_eq(address.block::<AB>() * address.inverse.clone(), enabled.clone());
    }
    b.assert_eq((h.src.block::<AB>() - h.dst.block::<AB>()) * h.disjoint.clone(), memory.clone());
    for (given, expected) in row.argument.iter().zip(src) {
        b.assert_zero(memory.clone() * (given.clone() - expected));
    }
    for flag in [&h.active, &row.sign, &row.saturated]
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
        row.shift[0][0].clone() + scalar.clone() * row.argument[0].clone(),
    );
    let high = row.high.clone()
        + scalar * row.argument[1].clone()
        + row.shift.iter().flatten().skip(1).cloned().sum::<AB::VarMaybeExt>();
    b.assert_eq(high.clone() * row.inverse.clone(), row.saturated.clone());
    b.assert_zero(high * (one - row.saturated.clone()));
    b.assert_zero(
        finite
            * (row.low.clone()
                - weighted(&row.words, |i| 32 * i)
                - weighted(&row.bytes, |i| 8 * i)),
    );

    let fill = c::<AB>(255) * row.modes[2].clone() * row.sign.clone();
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
    let output_byte =
        |i| select(&row.word_shifted, &row.bytes, 1, i) + row.saturated.clone() * fill.clone();
    for (i, limbs) in row.output.iter().enumerate() {
        for (j, limb) in limbs.iter().enumerate() {
            let pos = 4 * i + 2 * j;
            b.assert_eq(limb.clone(), output_byte(pos) + c::<AB>(256) * output_byte(pos + 1));
        }
        let shift = row.shift[i].clone();
        ram(
            b,
            &h.step,
            c::<AB>(i as u32),
            h.src.limbs::<AB>(i),
            WriteKind::Read,
            shift.clone(),
            shift,
        );
        b.send(memory.clone());
        ram(
            b,
            &h.step,
            c::<AB>((8 + i) as u32),
            h.dst.limbs::<AB>(i),
            WriteKind::SubWrite,
            word::<AB>(&row.input[4 * i..4 * i + 4]),
            limbs.clone(),
        );
        b.send(active.clone());
    }
}

pub(crate) fn populate(main: &mut [F], ev: &Event, bytes: &mut impl ByteRecord) {
    let row: &mut Row<_> = main.borrow_mut();
    let op = Shift256::from_code(ev.code as u32).expect("shift code");
    let shift: &[u32; 8] = ev.words[..8].try_into().unwrap();
    let input: &[u32; 8] = ev.words[9..].try_into().unwrap();
    let f = F::from_canonical_u32;
    let limbs = |word| [f(word & 65535), f(word >> 16)];
    row.header.active = F::one();
    row.header.step = limbs(ev.step);
    row.header.dst = populate_address(ev.arg0, bytes);
    if !op.scalar() {
        row.header.src = populate_address(ev.arg1, bytes);
        row.header.disjoint = (f(ev.arg1 >> 5) - f(ev.arg0 >> 5)).inverse();
        row.shift = shift.map(limbs);
        for value in row.shift.iter().flatten() {
            bytes.add_u16_range_check(value.as_canonical_u32() as u16);
        }
    }
    row.argument = limbs(ev.arg1);
    row.modes[op as usize - Shift256::Left as usize] = F::one();
    let low = if op.scalar() { ev.arg1 } else { shift[0] };
    row.low = f(low & 255);
    row.high = f((low >> 8) & 255);
    let high = row.high
        + if op.scalar() {
            f(ev.arg1 >> 16)
        } else {
            row.shift.iter().flatten().skip(1).copied().sum()
        };
    row.inverse = high.try_inverse().unwrap_or_else(F::zero);
    let amount = op.amount(ev.arg1, shift);
    let large = amount == 256;
    row.saturated = F::from_bool(large);
    let byte = |values: &[u32; 8], i: usize| values[i / 4].to_le_bytes()[i % 4];
    let source: [u8; 32] = std::array::from_fn(|i| byte(input, i));
    row.input = source.map(F::from_canonical_u8);
    row.sign = F::from_bool(source[31] & 128 != 0);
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

pub(crate) fn populate_packed(main: &mut [u32], ev: &Event, bytes: &mut impl ByteRecord) {
    let mut row = [F::zero(); WIDTH];
    populate(&mut row, ev, bytes);
    for (out, value) in main.iter_mut().zip(row) {
        *out = value.as_canonical_u32();
    }
}
