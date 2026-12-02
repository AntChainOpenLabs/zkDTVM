//! A branch scan authenticates the minimal prefix words and the ordered writes.
use super::direct::memory_stream::WitnessValue;
use crate::{
    bytes::air::{bit_range_precompute_lc, u16_range_precompute_lc},
    gadgets::is_zero::{is_zero_op_gate_constraints, IsZeroOperation},
    numeric::Event,
    ram::Effect,
};
use ::protocol::{
    bus::{BusTuple, EffectTuple, RamEffectTuple},
    interaction::{native_request::Relation, InteractionKind},
};
use abi::rlp_branch::{CHILDREN, OFFSETS, PREFIXES};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::{ir::air::NativeAirBuilder, KoalaBear as F};
use rv32::{byte::ByteRecord, native_record::WriteKind, syscalls::SyscallCode, ByteOpcode};

const RADIX: u32 = 1 << 16;
const READ_SITE: usize = 4;
const OUTPUT_SITE: usize = 32;
const MATCHED_SITE: usize = 63;

#[repr(C)]
#[derive(AlignedBorrow)]
struct Prefix<T> {
    running: T,
    position: [T; 2],
    remaining: [T; 2],
    borrow: T,
    remaining_zero: IsZeroOperation<T>,
    remaining_high_zero: IsZeroOperation<T>,
    low_at_least_33: T,
    low_distance: T,
    address: [T; 2],
    address_carry: T,
    lane: [T; 4],
    word: [T; 4],
    opened: T,
    byte: T,
    empty: IsZeroOperation<T>,
    hash: IsZeroOperation<T>,
    advance_carry: T,
}

#[repr(C)]
#[derive(AlignedBorrow)]
struct Write<T> {
    carry: T,
    before: [T; 2],
    after: [T; 2],
}

#[repr(C)]
#[derive(AlignedBorrow)]
struct Row<T> {
    active: T,
    step: [T; 2],
    wide: T,
    descriptor: [T; 2],
    descriptor_carry: [T; 3],
    output: [T; 2],
    odd_half: T,
    node: [T; 2],
    begin: [T; 2],
    end: [T; 2],
    span: [T; 2],
    span_borrow: T,
    reversed_span: T,
    end_fits_u16: IsZeroOperation<T>,
    prefixes: [Prefix<T>; PREFIXES],
    last_low_is_one: IsZeroOperation<T>,
    matched: T,
    write_wide: T,
    write_odd: T,
    writes: [Write<T>; OFFSETS],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn widths() -> Vec<u8> {
    let mut widths = vec![2; WIDTH];
    for index in [offset_of!(Row<u8>, end_fits_u16), offset_of!(Row<u8>, last_low_is_one)] {
        widths[index] = 4;
    }
    for prefix in 0..PREFIXES {
        let base = offset_of!(Row<u8>, prefixes) + prefix * size_of::<Prefix<u8>>();
        for index in [
            offset_of!(Prefix<u8>, remaining_zero),
            offset_of!(Prefix<u8>, remaining_high_zero),
            offset_of!(Prefix<u8>, empty),
            offset_of!(Prefix<u8>, hash),
        ] {
            widths[base + index] = 4;
        }
    }
    widths
}

fn c<AB: NativeAirBuilder>(value: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(value).into()
}

fn bit<AB: NativeAirBuilder>(b: &mut AB, value: &AB::VarMaybeExt) {
    b.assert_zero(value.clone() * (value.clone() - AB::one_maybe()));
}

fn certify_zero<AB: NativeAirBuilder>(
    b: &mut AB,
    value: AB::VarMaybeExt,
    check: &IsZeroOperation<AB::VarMaybeExt>,
    active: &AB::VarMaybeExt,
) {
    is_zero_op_gate_constraints(
        b,
        value,
        check.inverse.clone(),
        check.result.clone(),
        active.clone(),
    );
    b.assert_zero((AB::one_maybe() - active.clone()) * check.result.clone());
}

fn range<AB: NativeAirBuilder>(b: &mut AB, value: AB::VarMaybeExt, active: &AB::VarMaybeExt) {
    u16_range_precompute_lc(b, value);
    b.send(active.clone());
}

fn word_at<AB: NativeAirBuilder>(
    base: &[AB::VarMaybeExt; 2],
    index: usize,
    carry: AB::VarMaybeExt,
) -> [AB::VarMaybeExt; 2] {
    [
        base[0].clone() + c::<AB>((4 * index) as u32) - c::<AB>(RADIX) * carry.clone(),
        base[1].clone() + carry,
    ]
}

fn memory<AB: NativeAirBuilder>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    site: usize,
    address: [AB::VarMaybeExt; 2],
    operation: AB::VarMaybeExt,
    before: [AB::VarMaybeExt; 2],
    after: [AB::VarMaybeExt; 2],
    active: AB::VarMaybeExt,
) {
    b.request_lookup(
        c::<AB>(Relation::RamEffect as u32),
        RamEffectTuple {
            step: step.clone(),
            site: c::<AB>(site as u32),
            address,
            operation,
            before,
            after,
        }
        .fields(),
        active,
        true,
    );
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let one = AB::one_maybe();
    let z = AB::zero_maybe();
    let radix = c::<AB>(RADIX);
    let full_write = c::<AB>(WriteKind::FullOverwrite as u32);
    let code = c::<AB>(SyscallCode::RLP_BRANCH_SCAN as u32);
    b.request_lookup(
        c::<AB>(Relation::NumericCall as u32),
        EffectTuple {
            step: r.step.clone(),
            payload: [
                code.clone(),
                r.wide.clone(),
                r.descriptor[0].clone(),
                r.descriptor[1].clone(),
                r.output[0].clone(),
                r.output[1].clone(),
                code,
                r.wide.clone(),
            ],
        }
        .fields(),
        r.active.clone(),
        false,
    );
    for flag in [&r.active, &r.wide, &r.odd_half, &r.span_borrow, &r.reversed_span]
        .into_iter()
        .chain(&r.descriptor_carry)
    {
        bit(b, flag);
    }
    for (i, word) in [&r.node, &r.begin, &r.end].into_iter().enumerate() {
        let carry = if i == 0 { z.clone() } else { r.descriptor_carry[i - 1].clone() };
        memory(
            b,
            &r.step,
            i,
            word_at::<AB>(&r.descriptor, i, carry),
            z.clone(),
            word.clone(),
            word.clone(),
            r.active.clone(),
        );
    }
    for word in [&r.node, &r.begin, &r.end, &r.span] {
        for limb in word {
            range(b, limb.clone(), &r.active);
        }
    }
    b.assert_zero(
        r.active.clone()
            * (r.end[0].clone() - r.begin[0].clone() + radix.clone() * r.span_borrow.clone()
                - r.span[0].clone()),
    );
    b.assert_zero(
        r.active.clone()
            * (r.end[1].clone() - r.begin[1].clone() - r.span_borrow.clone()
                + radix.clone() * r.reversed_span.clone()
                - r.span[1].clone()),
    );
    certify_zero(b, r.end[1].clone(), &r.end_fits_u16, &r.active);
    let can_start = r.wide.clone() + (one.clone() - r.wide.clone()) * r.end_fits_u16.result.clone();
    b.assert_zero((one.clone() - r.active.clone()) * r.reversed_span.clone());
    b.assert_eq(
        r.prefixes[0].running.clone(),
        (r.active.clone() - r.reversed_span.clone()) * can_start,
    );
    for limb in 0..2 {
        b.assert_zero(
            r.prefixes[0].running.clone()
                * (r.prefixes[0].position[limb].clone() - r.begin[limb].clone()),
        );
    }
    for (i, row) in r.prefixes.iter().enumerate() {
        let running = row.running.clone();
        for flag in [
            &row.running,
            &row.borrow,
            &row.low_at_least_33,
            &row.address_carry,
            &row.opened,
            &row.advance_carry,
        ]
        .into_iter()
        .chain(&row.lane)
        {
            bit(b, flag);
        }
        for value in row.position.iter().chain(&row.remaining).chain([&row.low_distance]) {
            range(b, value.clone(), &running);
        }
        b.assert_zero(
            running.clone()
                * (r.end[0].clone() - row.position[0].clone() + radix.clone() * row.borrow.clone()
                    - row.remaining[0].clone()),
        );
        b.assert_zero(
            running.clone()
                * (r.end[1].clone()
                    - row.position[1].clone()
                    - row.borrow.clone()
                    - row.remaining[1].clone()),
        );
        certify_zero(
            b,
            row.remaining[0].clone() + row.remaining[1].clone(),
            &row.remaining_zero,
            &running,
        );
        certify_zero(b, row.remaining[1].clone(), &row.remaining_high_zero, &running);
        let read = running.clone() - row.remaining_zero.result.clone();
        let lane = row
            .lane
            .iter()
            .enumerate()
            .fold(z.clone(), |total, (i, flag)| total + c::<AB>(i as u32) * flag.clone());
        b.assert_eq(row.lane.iter().cloned().sum::<AB::VarMaybeExt>(), read.clone());
        b.assert_zero(
            read.clone()
                * (r.node[0].clone() + row.position[0].clone()
                    - lane
                    - radix.clone() * row.address_carry.clone()
                    - row.address[0].clone()),
        );
        b.assert_zero(
            read.clone()
                * (r.node[1].clone() + row.position[1].clone() + row.address_carry.clone()
                    - row.address[1].clone()),
        );
        if let Some(previous) = i.checked_sub(1).map(|index| &r.prefixes[index]) {
            let reuse = previous.empty.result.clone() * (one.clone() - previous.lane[3].clone());
            b.assert_eq(row.opened.clone(), read.clone() * (one.clone() - reuse));
            for (actual, old) in row
                .word
                .iter()
                .chain(&row.address)
                .zip(previous.word.iter().chain(&previous.address))
            {
                b.assert_zero((read.clone() - row.opened.clone()) * (actual.clone() - old.clone()));
            }
        } else {
            b.assert_eq(row.opened.clone(), read.clone());
        }
        let value = core::array::from_fn(|i| {
            row.word[2 * i].clone() + c::<AB>(256) * row.word[2 * i + 1].clone()
        });
        memory(
            b,
            &r.step,
            READ_SITE + i,
            row.address.clone(),
            z.clone(),
            value.clone(),
            value,
            row.opened.clone(),
        );
        for pair in row.word.chunks_exact(2) {
            let lookup = b.lookup_denominator(
                c::<AB>(InteractionKind::Byte as u32),
                [
                    c::<AB>(ByteOpcode::U8Range as u32),
                    z.clone(),
                    z.clone(),
                    pair[0].clone(),
                    pair[1].clone(),
                ],
            );
            b.byte_lookup_opcodes(lookup, &[ByteOpcode::U8Range], row.opened.clone(), true);
        }
        let byte: AB::VarMaybeExt =
            row.lane.iter().zip(&row.word).map(|(flag, byte)| flag.clone() * byte.clone()).sum();
        b.assert_eq(row.byte.clone(), byte);
        certify_zero(b, row.byte.clone() - c::<AB>(0x80), &row.empty, &read);
        certify_zero(b, row.byte.clone() - c::<AB>(0xa0), &row.hash, &read);
        let low = row.remaining[0].clone();
        let ge = row.low_at_least_33.clone();
        let distance = row.low_distance.clone();
        b.assert_zero(
            running.clone() * ge.clone() * (low.clone() - c::<AB>(33) - distance.clone()),
        );
        b.assert_zero(
            running.clone() * (one.clone() - ge.clone()) * (c::<AB>(32) - low - distance),
        );
        let enough = one.clone() - row.remaining_high_zero.result.clone() * (one.clone() - ge);
        if i < CHILDREN {
            let next = &r.prefixes[i + 1];
            let advance = row.empty.result.clone() + row.hash.result.clone() * enough;
            b.assert_eq(next.running.clone(), advance);
            b.assert_zero(
                next.running.clone()
                    * (next.position[0].clone() + radix.clone() * row.advance_carry.clone()
                        - row.position[0].clone()
                        - one.clone()
                        - c::<AB>(32) * row.hash.result.clone()),
            );
            b.assert_zero(
                next.running.clone()
                    * (next.position[1].clone()
                        - row.position[1].clone()
                        - row.advance_carry.clone()),
            );
        } else {
            certify_zero(b, row.remaining[0].clone() - one.clone(), &r.last_low_is_one, &running);
            b.assert_eq(
                r.matched.clone(),
                row.empty.result.clone()
                    * r.last_low_is_one.result.clone()
                    * row.remaining_high_zero.result.clone(),
            );
        }
    }
    b.assert_zero(r.wide.clone() * r.odd_half.clone());
    let low_base = r.output[0].clone() - c::<AB>(2) * r.odd_half.clone();
    let quarter: AB::VarMaybeExt = AB::F::from_canonical_u32(4).inverse().into();
    bit_range_precompute_lc(b, low_base.clone() * quarter, c::<AB>(14));
    b.send(r.active.clone());
    b.assert_eq(r.write_wide.clone(), r.matched.clone() * r.wide.clone());
    b.assert_eq(r.write_odd.clone(), r.matched.clone() * r.odd_half.clone());
    let write_even = r.matched.clone() - r.write_wide.clone() - r.write_odd.clone();
    let position = |index: usize| {
        if index == PREFIXES {
            &r.end
        } else {
            &r.prefixes[index].position
        }
    };
    for (i, write) in r.writes.iter().enumerate() {
        bit(b, &write.carry);
        let active = if i < OFFSETS / 2 {
            r.matched.clone()
        } else if i == OFFSETS / 2 {
            r.write_wide.clone() + r.write_odd.clone()
        } else {
            r.write_wide.clone()
        };
        let partial = if matches!(i, 0 | 9) { r.write_odd.clone() } else { z.clone() };
        for limb in 0..2 {
            b.assert_zero(
                r.write_wide.clone() * (write.after[limb].clone() - position(i)[limb].clone()),
            );
            if i < OFFSETS / 2 {
                b.assert_zero(
                    write_even.clone()
                        * (write.after[limb].clone() - position(2 * i + limb)[0].clone()),
                );
            }
            if i <= OFFSETS / 2 {
                let offset = 2 * i + limb;
                let expected = if offset == 0 || offset > OFFSETS {
                    write.before[limb].clone()
                } else {
                    position(offset - 1)[0].clone()
                };
                b.assert_zero(r.write_odd.clone() * (write.after[limb].clone() - expected));
            }
            b.assert_zero((active.clone() - partial.clone()) * write.before[limb].clone());
        }
        memory(
            b,
            &r.step,
            OUTPUT_SITE + i,
            word_at::<AB>(&[low_base.clone(), r.output[1].clone()], i, write.carry.clone()),
            full_write.clone() - partial,
            write.before.clone(),
            write.after.clone(),
            active,
        );
    }
    memory(
        b,
        &r.step,
        MATCHED_SITE,
        word_at::<AB>(&r.descriptor, 3, r.descriptor_carry[2].clone()),
        full_write,
        [z.clone(), z.clone()],
        [r.matched.clone(), z],
        r.active.clone(),
    );
}

fn split<T: WitnessValue>(word: u32) -> [T; 2] {
    [T::integer(word & 0xffff), T::integer(word >> 16)]
}

fn certify<T: WitnessValue>(out: &mut IsZeroOperation<T>, value: F) {
    out.result = T::flag(value.is_zero());
    out.inverse = T::integer(value.try_inverse().unwrap_or(F::zero()).as_canonical_u32());
}

#[derive(Clone, Copy)]
struct Read {
    address: u32,
    word: u32,
    opened: bool,
}

struct Scan {
    node: u32,
    begin: u32,
    end: u32,
    edges: [u32; 2],
    reads: [Option<Read>; PREFIXES],
    offsets: Option<[u32; OFFSETS]>,
}

fn scan_record(event: &Event) -> Scan {
    let &[node, begin, end, matched, left, right, ref words @ ..] = event.words else {
        unreachable!("RLP branch scan record")
    };
    let mut reads = [None; PREFIXES];
    let mut index = 0;
    let mut last = 0;
    let mut last_addr = None;
    let mut words = words.iter();
    let offsets = if event.imm16 == 1 || end <= u32::from(u16::MAX) {
        abi::rlp_branch::scan(begin, end, |position| {
            let address = node + position;
            let aligned = address & !3;
            let opened = last_addr != Some(aligned);
            if opened {
                last = *words.next().expect("RLP prefix word");
                last_addr = Some(aligned);
            }
            reads[index] = Some(Read { address, word: last, opened });
            index += 1;
            (last >> (8 * (address & 3))) as u8
        })
    } else {
        None
    };
    assert!(words.next().is_none());
    assert_eq!(matched, u32::from(offsets.is_some()));
    Scan { node, begin, end, edges: [left, right], reads, offsets }
}

fn output_word(
    offsets: &[u32; OFFSETS],
    edges: [u32; 2],
    wide: bool,
    odd: bool,
    i: usize,
) -> (u32, u32, WriteKind) {
    if wide {
        return (0, offsets[i], WriteKind::FullOverwrite);
    }
    if odd {
        return match i {
            0 => (edges[0], (edges[0] & 0xffff) | (offsets[0] << 16), WriteKind::SubWrite),
            9 => (edges[1], (edges[1] & 0xffff_0000) | offsets[PREFIXES], WriteKind::SubWrite),
            _ => (0, offsets[2 * i - 1] | (offsets[2 * i] << 16), WriteKind::FullOverwrite),
        };
    }
    (0, offsets[2 * i] | (offsets[2 * i + 1] << 16), WriteKind::FullOverwrite)
}

fn output_words(wide: bool, odd: bool) -> usize {
    if wide {
        OFFSETS
    } else {
        OFFSETS / 2 + usize::from(odd)
    }
}

pub(crate) fn effects<E>(
    event: &Event,
    mut emit: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    let scan = scan_record(event);
    let wide = event.imm16 == 1;
    let odd = event.arg1 & 2 != 0;
    let effect = |address, site, write_kind, before, after| Effect {
        address,
        step: event.step,
        site: site as u16,
        write_kind,
        before,
        after,
    };
    for (i, word) in [scan.node, scan.begin, scan.end].into_iter().enumerate() {
        emit(effect(event.arg0 + 4 * i as u32, i, WriteKind::Read, word, word))?;
    }
    for (i, read) in scan.reads.into_iter().enumerate() {
        if let Some(read) = read.filter(|read| read.opened) {
            emit(effect(read.address & !3, READ_SITE + i, WriteKind::Read, read.word, read.word))?;
        }
    }
    if let Some(offsets) = scan.offsets {
        for i in 0..output_words(wide, odd) {
            let (old, new, kind) = output_word(&offsets, scan.edges, wide, odd, i);
            emit(effect((event.arg1 & !3) + 4 * i as u32, OUTPUT_SITE + i, kind, old, new))?;
        }
    }
    emit(effect(
        event.arg0 + 12,
        MATCHED_SITE,
        WriteKind::FullOverwrite,
        0,
        u32::from(scan.offsets.is_some()),
    ))
}

pub(crate) fn populate<T: WitnessValue>(
    main: &mut [T],
    event: &Event,
    bytes: &mut impl ByteRecord,
) {
    let scan = scan_record(event);
    let row: &mut Row<T> = main.borrow_mut();
    let wide = event.imm16 == 1;
    let odd = event.arg1 & 2 != 0;
    row.active = T::flag(true);
    row.step = split(event.step);
    row.wide = T::flag(wide);
    row.descriptor = split(event.arg0);
    row.descriptor_carry =
        core::array::from_fn(|i| T::flag((event.arg0 & 0xffff) + 4 * (i as u32 + 1) >= RADIX));
    row.output = split(event.arg1);
    row.odd_half = T::flag(odd);
    row.node = split(scan.node);
    row.begin = split(scan.begin);
    row.end = split(scan.end);
    let span = scan.end.wrapping_sub(scan.begin);
    row.span = split(span);
    row.span_borrow = T::flag((scan.end as u16) < scan.begin as u16);
    row.reversed_span = T::flag(scan.end < scan.begin);
    certify(&mut row.end_fits_u16, F::from_canonical_u32(scan.end >> 16));
    for word in [scan.node, scan.begin, scan.end, span] {
        bytes.add_u16_range_check(word as u16);
        bytes.add_u16_range_check((word >> 16) as u16);
    }
    bytes.add_bit_range_check((event.arg1 as u16) >> 2, 14);
    let mut pos = scan.begin;
    let mut running = scan.begin <= scan.end && (wide || scan.end <= u32::from(u16::MAX));
    for (i, prefix) in row.prefixes.iter_mut().enumerate() {
        if !running {
            break;
        }
        let remaining = scan.end - pos;
        let low = remaining as u16;
        let hi = (remaining >> 16) as u16;
        let ge = low >= 33;
        let distance = if ge { low - 33 } else { 32 - low };
        prefix.running = T::flag(true);
        prefix.position = split(pos);
        prefix.remaining = split(remaining);
        prefix.borrow = T::flag((scan.end as u16) < pos as u16);
        prefix.low_at_least_33 = T::flag(ge);
        prefix.low_distance = T::integer(u32::from(distance));
        certify(&mut prefix.remaining_zero, F::from_canonical_u32(u32::from(low) + u32::from(hi)));
        certify(&mut prefix.remaining_high_zero, F::from_canonical_u16(hi));
        for value in [pos as u16, (pos >> 16) as u16, low, hi, distance] {
            bytes.add_u16_range_check(value);
        }
        if i == CHILDREN {
            certify(&mut row.last_low_is_one, F::from_canonical_u16(low) - F::one());
        }
        running = false;
        if let Some(read) = scan.reads[i] {
            let lane = (read.address & 3) as usize;
            let word = read.word.to_le_bytes();
            let byte = word[lane];
            let raw = F::from_canonical_u8(byte);
            prefix.address = split(read.address & !3);
            prefix.address_carry =
                T::flag(u32::from(scan.node as u16) + u32::from(pos as u16) >= RADIX);
            prefix.lane[lane] = T::flag(true);
            prefix.word = word.map(|byte| T::integer(u32::from(byte)));
            prefix.opened = T::flag(read.opened);
            prefix.byte = T::integer(u32::from(byte));
            certify(&mut prefix.empty, raw - F::from_canonical_u8(0x80));
            certify(&mut prefix.hash, raw - F::from_canonical_u8(0xa0));
            if read.opened {
                bytes.add_u8_range_checks(&word);
            }
            let length = if byte == 0x80 {
                1
            } else if i < CHILDREN && byte == 0xa0 {
                33
            } else {
                0
            };
            if length != 0 && length <= remaining {
                prefix.advance_carry = T::flag(u32::from(pos as u16) + length >= RADIX);
                pos += length;
                running = true;
            }
        }
    }
    if let Some(offsets) = scan.offsets {
        row.matched = T::flag(true);
        row.write_wide = T::flag(wide);
        row.write_odd = T::flag(odd);
        let base = event.arg1 & !3;
        for (i, write) in row.writes[..output_words(wide, odd)].iter_mut().enumerate() {
            write.carry = T::flag((base & 0xffff) + 4 * i as u32 >= RADIX);
            let (before, after, _) = output_word(&offsets, scan.edges, wide, odd, i);
            write.before = split(before);
            write.after = split(after);
        }
    }
}
