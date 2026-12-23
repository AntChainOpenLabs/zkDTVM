//! RLP branch scanning. Descriptor reads bind the input span and child selection.
//! Enabled prefix reads authenticate the traversal against RAM. The selected child
//! determines the output, with separate sites for reads and output writes.

use super::constant as c;
use super::{span::*, *};
use crate::{bytes::air::u16_range_precompute_lc, gadgets::IsZeroOperation};
use ::protocol::interaction::InteractionKind;
use abi::rlp_branch::{CHILDREN, OFFSETS, PREFIXES};
use rv64::ByteOpcode;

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
    address: [T; 3],
    address_carry: [T; 2],
    lane: [T; 8],
    word: [T; 8],
    opened: T,
    byte: T,
    empty: IsZeroOperation<T>,
    hash: IsZeroOperation<T>,
    advance_carry: T,
}

#[repr(C)]
#[derive(AlignedBorrow)]
struct Write<T> {
    before: [T; 4],
    after: [T; 4],
}

#[repr(C)]
#[derive(AlignedBorrow)]
struct Row<T> {
    active: T,
    step: [T; 2],
    wide: T,
    descriptor: Address<T, 2>,
    output: Address<T, 9>,
    output_high: T,
    half: [T; 4],
    node: [T; 4],
    begin: [T; 2],
    end: [T; 2],
    span: [T; 2],
    span_borrow: T,
    reversed_span: T,
    end_fits_u16: IsZeroOperation<T>,
    prefixes: [Prefix<T>; PREFIXES],
    last_low_is_one: IsZeroOperation<T>,
    matched: T,
    modes: [T; 6],
    writes: [Write<T>; 10],
    matched_before: [T; 4],
}

pub const WIDTH: usize = size_of::<Row<u8>>();

fn bit<AB: NativeAirBuilder>(b: &mut AB, v: &AB::VarMaybeExt) {
    boolean(b, v.clone());
}

fn certify_zero<AB: NativeAirBuilder>(
    b: &mut AB,
    value: AB::VarMaybeExt,
    check: &IsZeroOperation<AB::VarMaybeExt>,
    active: &AB::VarMaybeExt,
) {
    // A disabled zero test sets the result to zero and leaves the inverse unconstrained.
    b.assert_eq(
        check.result.clone(),
        active.clone() * (AB::one_maybe() - value.clone() * check.inverse.clone()),
    );
    b.assert_zero(value * check.result.clone());
}

fn range<AB: NativeAirBuilder>(b: &mut AB, value: AB::VarMaybeExt, active: &AB::VarMaybeExt) {
    u16_range_precompute_lc(b, value);
    b.send(active.clone());
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &Row<_> = main.as_slice().borrow();
    let one = AB::one_maybe();
    let z = AB::zero_maybe();
    let radix = c::<AB>(RADIX);
    for v in [&r.active, &r.wide, &r.span_borrow, &r.reversed_span].into_iter().chain(&r.half) {
        bit(b, v);
    }
    r.descriptor.eval(b, r.active.clone());
    r.output.eval(b, r.active.clone());
    b.assert_eq(r.half.iter().cloned().sum::<AB::VarMaybeExt>(), r.active.clone());
    b.assert_zero(r.wide.clone() * (r.half[1].clone() + r.half[3].clone()));
    let [lo, mi, hi] = r.output.cell::<AB>(0);
    let off = r
        .half
        .iter()
        .enumerate()
        .map(|(i, s)| c::<AB>(2 * i as u32) * s.clone())
        .sum::<AB::VarMaybeExt>();
    receive(
        b,
        r.step.clone(),
        SyscallCode::RLP_BRANCH_SCAN,
        r.wide.clone(),
        register::<AB>(r.descriptor.cell::<AB>(0)),
        [lo + off, mi, hi, r.output_high.clone()],
        r.active.clone(),
    );
    for (i, v) in [
        r.node.clone(),
        [r.begin[0].clone(), r.begin[1].clone(), r.end[0].clone(), r.end[1].clone()],
    ]
    .into_iter()
    .enumerate()
    {
        send_cell(
            b,
            r.step.clone(),
            c::<AB>(i as u32),
            r.descriptor.cell::<AB>(i),
            WriteKind::Read,
            v.clone(),
            v,
            r.active.clone(),
        );
    }
    for v in &r.span {
        range(b, v.clone(), &r.active);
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
    let mut read_count = z.clone();
    for (i, row) in r.prefixes.iter().enumerate() {
        let running = row.running.clone();
        for flag in
            [&row.running, &row.borrow, &row.low_at_least_33, &row.opened, &row.advance_carry]
                .into_iter()
                .chain(&row.lane)
                .chain(&row.address_carry)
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
                    - radix.clone() * row.address_carry[0].clone()
                    - row.address[0].clone()),
        );
        b.assert_zero(
            read.clone()
                * (r.node[1].clone() + row.position[1].clone() + row.address_carry[0].clone()
                    - radix.clone() * row.address_carry[1].clone()
                    - row.address[1].clone()),
        );
        b.assert_zero(
            read.clone()
                * (r.node[2].clone() + row.address_carry[1].clone() - row.address[2].clone()),
        );
        read_count += read.clone();
        if let Some(previous) = i.checked_sub(1).map(|index| &r.prefixes[index]) {
            let reuse = previous.empty.result.clone() * (one.clone() - previous.lane[7].clone());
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
        send_cell(
            b,
            r.step.clone(),
            c::<AB>((READ_SITE + i) as u32),
            row.address.clone(),
            WriteKind::Read,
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
            running.clone()
                * (ge.clone() * (low.clone() - c::<AB>(33))
                    + (one.clone() - ge.clone()) * (c::<AB>(32) - low)
                    - distance),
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

    // Each prefix contributes zero or one read, at most PREFIXES in total.
    b.assert_zero(read_count * r.node[3].clone());
    b.assert_zero(r.matched.clone() * r.output_high.clone());
    let wide = r.wide.clone() * r.matched.clone();
    let short = r.matched.clone() - wide.clone();
    let modes = [(false, 0usize), (false, 1), (false, 2), (false, 3), (true, 0), (true, 2)];
    for (m, (wide_mode, off)) in r.modes.iter().zip(modes) {
        b.assert_eq(
            m.clone(),
            r.half[off].clone() * if wide_mode { wide.clone() } else { short.clone() },
        );
    }
    let position = |i: usize| if i == PREFIXES { &r.end } else { &r.prefixes[i].position };
    for (cell, w) in r.writes.iter().enumerate() {
        let mut live = z.clone();
        let mut partial = z.clone();
        let mut selected = [z.clone(), z.clone(), z.clone(), z.clone()];
        for (m, (wide_mode, off)) in r.modes.iter().zip(modes) {
            let size = if wide_mode { 2 } else { 1 };
            let end = off + OFFSETS * size;
            if cell * 4 >= end {
                continue;
            }
            live += m.clone();
            if 4 * cell < off || 4 * cell + 4 > end {
                partial += m.clone();
            }
            for j in 0..4 {
                let idx = 4 * cell + j;
                let expected = if idx < off || idx >= end {
                    w.before[j].clone()
                } else {
                    let k = idx - off;
                    position(k / size)[k % size].clone()
                };
                selected[j] += m.clone() * expected;
            }
        }
        for (after, expected) in w.after.iter().zip(selected) {
            b.assert_eq(live.clone() * after.clone(), expected);
        }
        for x in &w.before {
            b.assert_zero((live.clone() - partial.clone()) * x.clone());
        }
        let ram = RamEffectTuple {
            step: r.step.clone(),
            site: c::<AB>((OUTPUT_SITE + cell) as u32),
            address: r.output.cell::<AB>(cell),
            operation: c::<AB>(WriteKind::FullOverwrite as u32) - partial,
            before: w.before.clone(),
            after: w.after.clone(),
        };
        b.request_lookup(c::<AB>(Relation::RamEffect as u32), ram.fields(), live, true);
    }
    let mut after = r.matched_before.clone();
    after[0] = r.matched.clone();
    after[1] = z;
    send_cell(
        b,
        r.step.clone(),
        c::<AB>(MATCHED_SITE as u32),
        r.descriptor.cell::<AB>(2),
        WriteKind::SubWrite,
        r.matched_before.clone(),
        after,
        r.active.clone(),
    );
}

#[derive(Clone, Copy)]
struct Read {
    address: u64,
    word: u64,
    opened: bool,
}

pub struct Call {
    step: u32,
    descriptor: u64,
    output: u64,
    wide: bool,
    node: u64,
    begin: u32,
    end: u32,
    reads: [Option<Read>; PREFIXES],
    matched: bool,
    effects: Vec<CellEffect>,
}

impl Call {
    pub fn new(
        step: u32,
        immediate: u16,
        descriptor: u64,
        output: u64,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        let wide = immediate == 1;
        if immediate > 1
            || !descriptor.is_multiple_of(8)
            || !output.is_multiple_of(if wide { 4 } else { 2 })
        {
            return Err("invalid RLP scan arguments");
        }
        check_span(descriptor, 24)?;
        let node = read_cell(descriptor);
        let bounds = read_cell(descriptor + 8);
        let begin = bounds as u32;
        let end = (bounds >> 32) as u32;
        let read = |address, site, v| CellEffect {
            address,
            step,
            site,
            write_kind: WriteKind::Read,
            before: v,
            after: v,
        };
        let mut effects = vec![read(descriptor, 0, node), read(descriptor + 8, 1, bounds)];
        let mut reads = [None; PREFIXES];
        let mut count = 0;
        let mut last = None;
        let mut bad = false;
        let offsets = if wide || end <= u32::from(u16::MAX) {
            abi::rlp_branch::scan(begin, end, |pos| {
                let Some(addr) = node.checked_add(u64::from(pos)) else {
                    bad = true;
                    return 0;
                };
                if check_span(addr, 1).is_err() {
                    bad = true;
                    return 0;
                }
                let cell = addr & !7;
                let opened = last.is_none_or(|(a, _)| a != cell);
                let word = if opened {
                    let v = read_cell(cell);
                    effects.push(read(cell, (READ_SITE + count) as u16, v));
                    last = Some((cell, v));
                    v
                } else {
                    last.unwrap().1
                };
                reads[count] = Some(Read { address: addr, word, opened });
                count += 1;
                (word >> (8 * (addr & 7))) as u8
            })
        } else {
            None
        };
        if bad {
            return Err("RLP prefix address outside RAM");
        }
        let mut matched_before = None;
        if let Some(offsets) = offsets {
            let mut payload = Vec::with_capacity(72);
            for pos in offsets {
                if wide {
                    payload.extend_from_slice(&pos.to_le_bytes());
                } else {
                    payload.extend_from_slice(&(pos as u16).to_le_bytes());
                }
            }
            check_span(output, payload.len())?;
            let aligned = output & !7;
            let off = (output & 7) as usize;
            for i in 0..(off + payload.len()).div_ceil(8) {
                let start = (8 * i).max(off);
                let end = (8 * i + 8).min(off + payload.len());
                let cell = aligned + 8 * i as u64;
                let full = end - start == 8;
                let before = if full { 0 } else { read_cell(cell) };
                let mut bytes = before.to_le_bytes();
                bytes[start - 8 * i..end - 8 * i].copy_from_slice(&payload[start - off..end - off]);
                let after = u64::from_le_bytes(bytes);
                effects.push(CellEffect {
                    address: cell,
                    step,
                    site: (OUTPUT_SITE + i) as u16,
                    write_kind: if full { WriteKind::FullOverwrite } else { WriteKind::SubWrite },
                    before,
                    after,
                });
                if cell == descriptor + 16 {
                    matched_before = Some(after);
                }
            }
        }
        let matched = offsets.is_some();
        let before = matched_before.unwrap_or_else(|| read_cell(descriptor + 16));
        effects.push(CellEffect {
            address: descriptor + 16,
            step,
            site: MATCHED_SITE as u16,
            write_kind: WriteKind::SubWrite,
            before,
            after: (before & 0xffff_ffff_0000_0000) | u64::from(matched),
        });
        Ok(Self { step, descriptor, output, wide, node, begin, end, reads, matched, effects })
    }
    pub fn row_count(&self) -> usize {
        1
    }
    pub fn effects(&self) -> &[CellEffect] {
        &self.effects
    }
    pub fn owned_bytes(&self) -> usize {
        self.effects.capacity() * size_of::<CellEffect>()
    }
}

fn certify(out: &mut IsZeroOperation<F>, value: F) {
    out.result = F::from_bool(value.is_zero());
    out.inverse = value.try_inverse().unwrap_or(F::zero());
}

fn populate(row: &mut Row<F>, scan: &Call, bytes: &mut impl ByteRecord) {
    let wide = scan.wide;
    row.active = F::one();
    row.step = limbs(u64::from(scan.step));
    row.wide = F::from_bool(wide);
    row.descriptor.fill(scan.descriptor, bytes);
    row.output.fill(scan.output, bytes);
    row.output_high = F::from_canonical_u16((scan.output >> 48) as u16);
    let off = ((scan.output & 7) / 2) as usize;
    row.half[off] = F::one();
    row.node = limbs(scan.node);
    row.begin = limbs(u64::from(scan.begin));
    row.end = limbs(u64::from(scan.end));
    let span = scan.end.wrapping_sub(scan.begin);
    row.span = limbs(u64::from(span));
    row.span_borrow = F::from_bool((scan.end as u16) < scan.begin as u16);
    row.reversed_span = F::from_bool(scan.end < scan.begin);
    certify(&mut row.end_fits_u16, F::from_canonical_u32(scan.end >> 16));
    bytes.add_u16_range_checks(&[span as u16, (span >> 16) as u16]);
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
        prefix.running = F::from_bool(true);
        prefix.position = limbs(u64::from(pos));
        prefix.remaining = limbs(u64::from(remaining));
        prefix.borrow = F::from_bool((scan.end as u16) < pos as u16);
        prefix.low_at_least_33 = F::from_bool(ge);
        prefix.low_distance = F::from_canonical_u32(u32::from(distance));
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
            let lane = (read.address & 7) as usize;
            let word = read.word.to_le_bytes();
            let byte = word[lane];
            let raw = F::from_canonical_u8(byte);
            prefix.address = limbs(read.address & !7);
            let low = u32::from(scan.node as u16) + u32::from(pos as u16);
            let middle = u32::from((scan.node >> 16) as u16) + (pos >> 16) + (low >> 16);
            prefix.address_carry = [F::from_bool(low >= RADIX), F::from_bool(middle >= RADIX)];
            prefix.lane[lane] = F::from_bool(true);
            prefix.word = word.map(|byte| F::from_canonical_u32(u32::from(byte)));
            prefix.opened = F::from_bool(read.opened);
            prefix.byte = F::from_canonical_u32(u32::from(byte));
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
                prefix.advance_carry = F::from_bool(u32::from(pos as u16) + length >= RADIX);
                pos += length;
                running = true;
            }
        }
    }

    row.matched = F::from_bool(scan.matched);
    if scan.matched {
        row.modes[if wide { 4 + off / 2 } else { off }] = F::one();
    }
    for event in scan.effects.iter().filter(|e| usize::from(e.site) >= OUTPUT_SITE) {
        if usize::from(event.site) == MATCHED_SITE {
            row.matched_before = limbs(event.before);
        } else {
            let w = &mut row.writes[usize::from(event.site) - OUTPUT_SITE];
            w.before = limbs(event.before);
            w.after = limbs(event.after);
        }
    }
}

pub fn trace(calls: &[Call]) -> Result<(HostTrace, ByteCounts), &'static str> {
    trace_rows(calls, false, None)
}

pub fn trace_rows(
    calls: &[Call],
    packed: bool,
    owner: Option<&PlaneOwner>,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    if calls.is_empty() || calls.len() > 1 << 19 {
        return Err("RLP trace height");
    }
    let mut widths = vec![1; WIDTH];
    let r: &mut Row<u8> = widths.as_mut_slice().borrow_mut();
    r.step.fill(2);
    r.descriptor.quotient = 2;
    r.descriptor.upper.fill(2);
    r.output.quotient = 2;
    r.output.upper.fill(2);
    r.output_high = 2;
    r.node.fill(2);
    r.begin.fill(2);
    r.end.fill(2);
    r.span.fill(2);
    r.end_fits_u16.inverse = 4;
    r.last_low_is_one.inverse = 4;
    for p in &mut r.prefixes {
        p.position.fill(2);
        p.remaining.fill(2);
        p.remaining_zero.inverse = 4;
        p.remaining_high_zero.inverse = 4;
        p.low_distance = 2;
        p.address.fill(2);
        p.empty.inverse = 4;
        p.hash.inverse = 4;
    }
    for w in &mut r.writes {
        w.before.fill(2);
        w.after.fill(2);
    }
    r.matched_before.fill(2);
    grouped_rows(
        calls,
        calls.len(),
        widths,
        packed,
        owner,
        |_| 1,
        |out, group, bytes| {
            for c in group {
                populate(out.row()?.borrow_mut(), c, bytes);
            }
            Ok(())
        },
    )
}
