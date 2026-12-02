//! Copy and reverse a short big-endian sequence directly into a 256-bit slot.
use super::aligned::{populate_address, AlignedAddress};
use super::{c, copy_alignment, range_bytes, relations, word, Effect, Event, WriteKind, F};
use crate::bytes::air::bit_range_precompute_lc;
use abi::memory_precompile::reverse_to_slot;
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, PrimeField32};
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, syscalls::SyscallCode};

const READ_WORDS: usize = 9;
const MAX_LEN: usize = 31;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    dst: AlignedAddress<T>,
    src_lo: T,
    src_hi: T,
    src_alignment: [T; 3],
    present: [T; READ_WORDS],
    src_carry: [T; READ_WORDS - 1],
    first_page: T,
    last_carry: T,
    upper_page: T,
    end_byte: [T; 4],
    take: [T; MAX_LEN],
    source: [T; READ_WORDS * 4],
    output: [[T; 2]; 8],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[1..offset_of!(Row<u8>, src_alignment)].fill(2);
    widths[offset_of!(Row<u8>, dst) + 2] = 4;
    widths[offset_of!(Row<u8>, output)..].fill(2);
    widths
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let row: &Row<_> = main.as_slice().borrow();
    let active = row.active.clone();
    let one = AB::one_maybe();
    let zero = AB::zero_maybe();
    let alignment = copy_alignment(active.clone(), &row.src_alignment);
    for flag in core::iter::once(&row.active)
        .chain(&alignment)
        .chain(&row.present)
        .chain(&row.src_carry)
        .chain([&row.first_page, &row.last_carry, &row.upper_page])
        .chain(&row.end_byte)
        .chain(&row.take)
    {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
    }
    for flags in [&row.present[..], &row.take] {
        b.assert_eq(flags[0].clone(), active.clone());
        for pair in flags.windows(2) {
            b.assert_zero(pair[1].clone() * (one.clone() - pair[0].clone()));
        }
    }
    b.assert_eq(row.end_byte.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
    let offset = |flags: &[AB::VarMaybeExt; 4]| {
        flags
            .iter()
            .enumerate()
            .map(|(i, flag)| c::<AB>(i as u32) * flag.clone())
            .sum::<AB::VarMaybeExt>()
    };
    let len = row.take.iter().cloned().sum::<AB::VarMaybeExt>();
    let end_word = row.present.iter().cloned().sum::<AB::VarMaybeExt>() - active.clone();
    let src_alignment = offset(&alignment);
    b.assert_eq(
        c::<AB>(4) * end_word.clone() + offset(&row.end_byte),
        src_alignment.clone() + len.clone() - active.clone(),
    );
    let last: [AB::VarMaybeExt; READ_WORDS] = std::array::from_fn(|i| {
        row.present[i].clone() - row.present.get(i + 1).cloned().unwrap_or_else(AB::zero_maybe)
    });
    b.assert_eq(
        row.last_carry.clone(),
        last[1..]
            .iter()
            .zip(&row.src_carry)
            .map(|(last, carry)| last.clone() * carry.clone())
            .sum::<AB::VarMaybeExt>(),
    );
    let last_low = row.src_lo.clone() + end_word - c::<AB>(16384) * row.last_carry.clone();
    b.assert_zero(row.upper_page.clone() * last_low);
    b.assert_zero(row.first_page.clone() * row.src_hi.clone());

    let imm = c::<AB>(32) - len;
    let code = c::<AB>(SyscallCode::REVERSE_COPY32 as u32);
    let [dst_lo, dst_hi] = row.dst.limbs::<AB>(0);
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            row.step[0].clone(),
            row.step[1].clone(),
            code.clone(),
            imm.clone(),
            dst_lo,
            dst_hi,
            c::<AB>(4) * row.src_lo.clone() + src_alignment,
            row.src_hi.clone(),
            code,
            imm,
        ],
    );
    b.recv(active.clone());
    for (value, width) in [
        (row.dst.quotient.clone(), 11),
        (row.dst.high.clone(), 15),
        (row.dst.high.clone() + c::<AB>(256), 15),
        (row.src_lo.clone() - c::<AB>(8) * row.first_page.clone(), 14),
        (row.src_hi.clone() + row.first_page.clone() - one, 15),
        (row.src_hi.clone() + row.last_carry.clone() + c::<AB>(256) - row.upper_page.clone(), 15),
    ] {
        bit_range_precompute_lc(b, value, c::<AB>(width));
        b.send(active.clone());
    }
    b.assert_eq(row.dst.block::<AB>() * row.dst.inverse.clone(), active.clone());
    range_bytes(b, &row.source);
    for _ in 0..READ_WORDS * 2 {
        b.send(active.clone());
    }
    for (i, bytes) in row.source.chunks_exact(4).enumerate() {
        let carry =
            i.checked_sub(1).map(|i| row.src_carry[i].clone()).unwrap_or_else(AB::zero_maybe);
        let low = row.src_lo.clone() + c::<AB>(i as u32) - c::<AB>(16384) * carry.clone();
        bit_range_precompute_lc(b, low.clone(), c::<AB>(14));
        b.send(row.present[i].clone());
        let limbs = word::<AB>(bytes);
        crate::precompiles::direct::memory_stream::ram(
            b,
            &row.step,
            c::<AB>(i as u32),
            [c::<AB>(4) * low, row.src_hi.clone() + carry],
            WriteKind::Read,
            limbs.clone(),
            limbs,
        );
        b.send(row.present[i].clone());
    }
    let reversed: [AB::VarMaybeExt; MAX_LEN + 3] = std::array::from_fn(|i| {
        last.iter()
            .enumerate()
            .filter_map(|(j, flag)| {
                (4 * j + 3).checked_sub(i).map(|k| flag.clone() * row.source[k].clone())
            })
            .sum()
    });
    let selected = |i: usize| {
        if i == MAX_LEN {
            return AB::zero_maybe();
        }
        let value: AB::VarMaybeExt = row
            .end_byte
            .iter()
            .enumerate()
            .map(|(j, flag)| flag.clone() * reversed[i + 3 - j].clone())
            .sum();
        row.take[i].clone() * value
    };
    for (i, limbs) in row.output.iter().enumerate() {
        for (k, limb) in limbs.iter().enumerate() {
            let byte = 4 * i + 2 * k;
            b.assert_eq(limb.clone(), selected(byte) + c::<AB>(256) * selected(byte + 1));
        }
        crate::precompiles::direct::memory_stream::ram(
            b,
            &row.step,
            c::<AB>((READ_WORDS + i) as u32),
            row.dst.limbs::<AB>(i),
            WriteKind::FullOverwrite,
            [zero.clone(), zero.clone()],
            limbs.clone(),
        );
        b.send(active.clone());
    }
}

pub(crate) fn populate(main: &mut [F], ev: &Event, bytes: &mut impl ByteRecord) {
    let row: &mut Row<_> = main.borrow_mut();
    let len = 32 - ev.imm16 as usize;
    let align = (ev.arg1 & 3) as usize;
    let end = align + len - 1;
    let base = (ev.arg1 as u16) / 4;
    let high = (ev.arg1 >> 16) as u16;
    let first_page = u16::from(high == 0);
    let last_carry = (base + (end / 4) as u16) / 16384;
    let upper_page = u16::from(high + last_carry == 0x7f00);
    let limbs = |word: u32| {
        [F::from_canonical_u16(word as u16), F::from_canonical_u16((word >> 16) as u16)]
    };
    row.active = F::one();
    row.step = limbs(ev.step);
    row.dst = populate_address(ev.arg0, bytes);
    row.src_lo = F::from_canonical_u16(base);
    row.src_hi = F::from_canonical_u16(high);
    row.src_alignment = std::array::from_fn(|i| F::from_bool(align == i + 1));
    row.present = std::array::from_fn(|i| F::from_bool(i < ev.words.len()));
    row.first_page = F::from_canonical_u16(first_page);
    row.last_carry = F::from_canonical_u16(last_carry);
    row.upper_page = F::from_canonical_u16(upper_page);
    row.end_byte = std::array::from_fn(|i| F::from_bool(i == end % 4));
    row.take = std::array::from_fn(|i| F::from_bool(i < len));

    bytes.add_bit_range_check(base - 8 * first_page, 14);
    bytes.add_bit_range_check(high + first_page - 1, 15);
    bytes.add_bit_range_check(high + last_carry + 256 - upper_page, 15);
    for i in 0..ev.words.len() {
        let word = base + i as u16;
        bytes.add_bit_range_check(word % 16384, 14);
        if i != 0 {
            row.src_carry[i - 1] = F::from_canonical_u16(word / 16384);
        }
    }
    let mut data = [0; READ_WORDS * 4];
    for (dst, src) in data.chunks_exact_mut(4).zip(ev.words) {
        dst.copy_from_slice(&src.to_le_bytes());
    }
    bytes.add_u8_range_checks(&data);
    row.source = data.map(F::from_canonical_u8);
    row.output = reverse_to_slot(ev.words, align as u32, len as u32).map(limbs);
}

pub(crate) fn populate_packed(main: &mut [u32], ev: &Event, bytes: &mut impl ByteRecord) {
    let mut row = [F::zero(); WIDTH];
    populate(&mut row, ev, bytes);
    for (out, value) in main.iter_mut().zip(row) {
        *out = value.as_canonical_u32();
    }
}

pub(crate) fn effects<E>(
    ev: &Event,
    mut consume: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    for (i, &word) in ev.words.iter().enumerate() {
        consume(Effect {
            address: (ev.arg1 & !3) + 4 * i as u32,
            step: ev.step,
            site: i as u16,
            write_kind: WriteKind::Read,
            before: word,
            after: word,
        })?;
    }
    for (i, word) in
        reverse_to_slot(ev.words, ev.arg1 & 3, 32 - u32::from(ev.imm16)).into_iter().enumerate()
    {
        consume(Effect {
            address: ev.arg0 + 4 * i as u32,
            step: ev.step,
            site: (READ_WORDS + i) as u16,
            write_kind: WriteKind::FullOverwrite,
            before: 0,
            after: word,
        })?;
    }
    Ok(())
}
