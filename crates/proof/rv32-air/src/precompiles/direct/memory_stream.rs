//! Ordered memory streams for bounded copies and zero fills.
use abi::memory_precompile::{
    covered_words, MemoryStream, MEMORY_STREAM_BYTES, MEMORY_STREAM_WRITE_SITE,
};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::AbstractField;
use p3_maybe_rayon::prelude::*;
use protocol::InteractionKind;
use prover_core::KoalaBear as F;
use prover_core::{
    engine::{
        global_rows::AdjacentRelation,
        raw::{HostTrace, Packed, PackedBytes},
        working_set::Lease,
    },
    ir::air::{NativeAirBuilder, RowColumn},
};
use rv32::{byte::ByteRecord, native_record::WriteKind, syscalls::SyscallCode, ByteOpcode};
use std::sync::Arc;

use crate::{
    bytes::air::bit_range_precompute_lc,
    numeric::{CallBatch, Event},
    ram::Effect,
    relations,
};

pub(crate) mod aligned_slot;
pub(crate) mod zero_fill;

pub const COPY: &str = "MemcpyStream";
const WORDS: usize = 8;
const ROW_BYTES: u32 = 4 * WORDS as u32;
const LINKS: usize = 11;

#[derive(AlignedBorrow)]
#[repr(C)]
pub(crate) struct Address<T> {
    pub(crate) word_lo: T,
    pub(crate) hi: T,
    low_page: T,
    low_slack: T,
    last_page: T,
    high_slack: T,
}

#[derive(AlignedBorrow)]
#[repr(C)]
pub(crate) struct EndAddress<T> {
    word_lo: T,
    pub(crate) hi: T,
    last_page: T,
    high_slack: T,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Span<T> {
    address: Address<T>,
    last: EndAddress<T>,
    alignment: [T; 3],
    padding: [T; 3],
    present: [T; WORDS],
    carry: [T; WORDS - 1],
    rest: T,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Edge<T> {
    before: [T; 4],
    payload: [T; 4],
    after: [T; 2],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    first: T,
    more: T,
    index: T,
    step: [T; 2],
    len_minus_one: T,
    src: Span<T>,
    dst: Span<T>,
    shift: [T; 6],
    source: [[T; 4]; WORDS],
    overlap: [T; 4],
    after: [[T; 2]; WORDS],
    head: T,
    merged: T,
    tail_lane: [T; WORDS],
    edges: [Edge<T>; 2],
    incoming: [T; LINKS],
    outgoing: [T; LINKS],
}
pub const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 181);

pub(crate) fn address_widths(widths: &mut [u8]) {
    widths[offset_of!(Address<u8>, low_page)] = 1;
    widths[offset_of!(Address<u8>, last_page)] = 1;
}

pub(crate) fn end_address_widths(widths: &mut [u8]) {
    widths[offset_of!(EndAddress<u8>, last_page)] = 1;
}

pub(crate) fn copy_widths() -> Vec<u8> {
    let mut widths = vec![2; WIDTH];
    widths[..offset_of!(Row<u8>, step)].fill(1);
    widths[offset_of!(Row<u8>, len_minus_one)] = 1;
    for start in [offset_of!(Row<u8>, src), offset_of!(Row<u8>, dst)] {
        address_widths(&mut widths[start + offset_of!(Span<u8>, address)..]);
        end_address_widths(&mut widths[start + offset_of!(Span<u8>, last)..]);
        widths[start + offset_of!(Span<u8>, alignment)..start + size_of::<Span<u8>>()].fill(1);
    }
    widths[offset_of!(Row<u8>, shift)..offset_of!(Row<u8>, after)].fill(1);
    widths[offset_of!(Row<u8>, head)..offset_of!(Row<u8>, edges)].fill(1);
    let edges = offset_of!(Row<u8>, edges);
    for start in [edges, edges + size_of::<Edge<u8>>()] {
        widths[start..start + offset_of!(Edge<u8>, after)].fill(1);
    }
    for start in [offset_of!(Row<u8>, incoming), offset_of!(Row<u8>, outgoing)] {
        widths[start + 3..start + 5].fill(4);
    }
    widths
}

pub(crate) trait WitnessValue: Copy {
    fn integer(value: u32) -> Self;

    fn flag(value: bool) -> Self {
        Self::integer(u32::from(value))
    }

    fn byte(value: u8) -> Self {
        Self::integer(u32::from(value))
    }
}

impl WitnessValue for F {
    fn integer(value: u32) -> Self {
        Self::from_canonical_u32(value)
    }
}

impl WitnessValue for u32 {
    fn integer(value: u32) -> Self {
        value
    }
}

struct PackedPlaneWriter<'a> {
    widths: &'a [u8],
    planes: Vec<&'a mut [u8]>,
    written: usize,
}

impl PackedPlaneWriter<'_> {
    fn push(&mut self, rows: &[u32]) {
        let width = self.widths.len();
        let tile_rows = (16 * 1024 / (width * size_of::<u32>())).max(1);
        for tile in rows.chunks(tile_rows * width) {
            let count = tile.len() / width;
            for (column, (&bytes, plane)) in self.widths.iter().zip(&mut self.planes).enumerate() {
                let stride = usize::from(bytes);
                let start = self.written * stride;
                let output = &mut plane[start..start + count * stride];
                let input = tile[column..].iter().step_by(width).copied();
                match bytes {
                    1 => {
                        for (out, value) in output.iter_mut().zip(input) {
                            *out = value.try_into().expect("packed witness byte");
                        }
                    }
                    2 => {
                        for (out, value) in output.chunks_exact_mut(2).zip(input) {
                            let value: u16 = value.try_into().expect("packed witness limb");
                            out.copy_from_slice(&value.to_ne_bytes());
                        }
                    }
                    4 => {
                        for (out, value) in output.chunks_exact_mut(4).zip(input) {
                            out.copy_from_slice(&prover_core::engine::raw::val_to_raw(
                                F::from_canonical_u32(value),
                            ));
                        }
                    }
                    _ => unreachable!("packed witness width"),
                }
            }
            self.written += count;
        }
    }
}

pub(crate) fn packed_rows(
    chunks: &[CallBatch<'_>],
    widths: Vec<u8>,
    maximum_height: usize,
    owner: Option<&Arc<Lease>>,
    populate: impl Fn(&mut [u32], &Event, &mut crate::bytes::ByteBatch<'_, '_>) + Sync,
) -> Result<(HostTrace, rv32::byte::ByteCounts), &'static str> {
    use crate::bytes::{fill_parallel, ByteBatch};
    use rv32::byte::ByteCounts;
    let count = chunks.iter().map(|&chunk| chunk.len()).sum::<usize>();
    if count == 0 {
        return Err("empty memory stream packet");
    }
    debug_assert!(chunks.iter().flat_map(|chunk| chunk.calls()).map(|call| call.step).is_sorted());
    let width = widths.len();
    let grain = if count <= 256 { count } else { 128 };
    let mut groups = chunks
        .iter()
        .copied()
        .flat_map(|chunk| chunk.groups(grain))
        .map(|chunk| {
            let rows = chunk.calls().map(|event| event.rows()).sum::<usize>();
            (chunk, rows, Vec::<&mut [u8]>::with_capacity(width))
        })
        .collect::<Vec<_>>();
    let stored = groups.iter().map(|(_, rows, _)| rows).sum::<usize>();
    let height = stored.next_power_of_two();
    if height > 1 << maximum_height {
        return Err("packed precompile source capacity");
    }
    let mut end = 0usize;
    let offsets = widths
        .iter()
        .map(|&bytes| {
            let bytes = usize::from(bytes);
            let offset = end.div_ceil(bytes) * bytes;
            end = offset + (stored + 1) * bytes;
            offset
        })
        .collect::<Vec<_>>();
    let mut data = vec![0; end];
    let mut remaining = data.as_mut_slice();
    let mut previous = 0;
    for (&bytes, &offset) in widths.iter().zip(&offsets) {
        let bytes = usize::from(bytes);
        let gap = offset - previous;
        let (plane, rest) = remaining.split_at_mut(gap + (stored + 1) * bytes);
        remaining = rest;
        previous = offset + (stored + 1) * bytes;
        let mut plane = &mut plane[gap..];
        for (_, rows, columns) in &mut groups {
            let (part, rest) = plane.split_at_mut(*rows * bytes);
            columns.push(part);
            plane = rest;
        }
    }
    let mut counts = ByteCounts::default();
    let fill = |bytes: &mut ByteBatch<'_, '_>,
                scratch: &mut Vec<u32>,
                (chunk, _, planes): (CallBatch<'_>, usize, Vec<&mut [u8]>)| {
        let mut writer = PackedPlaneWriter { widths: &widths, planes, written: 0 };
        for event in chunk.calls() {
            scratch.clear();
            scratch.resize(event.rows() * width, 0);
            populate(scratch, &event, bytes);
            writer.push(scratch);
        }
    };
    if groups.len() == 1 {
        fill(&mut ByteBatch::Serial(&mut counts), &mut Vec::new(), groups.pop().unwrap());
    } else {
        fill_parallel(&mut counts, groups.into_par_iter(), fill);
    }
    Ok((
        HostTrace::Packed(Arc::new(Packed {
            id: prover_core::engine::raw::MatrixId::fresh(),
            bytes: PackedBytes::Owned(Arc::new(data)),
            widths,
            offsets,
            stored,
            height,
            lease: owner.cloned(),
            decode: prover_core::engine::raw::val_from_raw,
        })),
        counts,
    ))
}

macro_rules! link {
    ($i:expr) => {
        AdjacentRelation {
            outgoing: &[(offset_of!(Row<u8>, outgoing) + $i, 1)],
            incoming: &[(offset_of!(Row<u8>, incoming) + $i, 1)],
            incoming_constant: 0,
            terminal_zero: true,
        }
    };
}
pub const ADJACENT: &[AdjacentRelation] = &[
    AdjacentRelation {
        outgoing: &[(offset_of!(Row<u8>, more), 1)],
        incoming: &[(offset_of!(Row<u8>, active), 1), (offset_of!(Row<u8>, first), -1)],
        incoming_constant: 0,
        terminal_zero: true,
    },
    link!(0),
    link!(1),
    link!(2),
    link!(3),
    link!(4),
    link!(5),
    link!(6),
    link!(7),
    link!(8),
    link!(9),
    link!(10),
];

fn c<AB: NativeAirBuilder>(v: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(v).into()
}
fn zero<AB: NativeAirBuilder>() -> [AB::VarMaybeExt; 2] {
    [AB::zero_maybe(), AB::zero_maybe()]
}
fn sum<T: Clone + core::iter::Sum>(v: &[T]) -> T {
    v.iter().cloned().sum()
}

impl<T: AbstractField> Address<T> {
    pub(crate) fn limbs<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> [T; 2] {
        [c::<AB>(4) * self.word_lo.clone(), self.hi.clone()]
    }

    pub(crate) fn index<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T {
        self.word_lo.clone() + c::<AB>(16384) * self.hi.clone()
    }

    pub(crate) fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB) {
        for (limb, bits) in
            [(&self.word_lo, 14), (&self.hi, 15), (&self.low_slack, 15), (&self.high_slack, 15)]
        {
            bit_range_precompute_lc(b, limb.clone(), c::<AB>(bits));
        }
    }

    pub(crate) fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, enabled: T) {
        let low = self.low_page.clone();
        let high = self.last_page.clone();
        b.assert_zero(low.clone() * (low.clone() - enabled.clone()));
        b.assert_zero(high.clone() * (high.clone() - enabled.clone()));
        b.assert_zero(low.clone() * self.hi.clone());
        b.assert_zero(low.clone() * (self.word_lo.clone() - c::<AB>(8) - self.low_slack.clone()));
        b.assert_zero(
            (enabled.clone() - low) * (self.hi.clone() - AB::one_maybe() - self.low_slack.clone()),
        );
        b.assert_zero(high.clone() * self.word_lo.clone());
        b.assert_zero(high.clone() * self.high_slack.clone());
        b.assert_zero(
            enabled * (self.hi.clone() + self.high_slack.clone() - c::<AB>(0x7eff)) - high,
        );
    }
}

impl<T: AbstractField> EndAddress<T> {
    pub(crate) fn limbs<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> [T; 2] {
        [c::<AB>(4) * self.word_lo.clone(), self.hi.clone()]
    }

    pub(crate) fn index<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T {
        self.word_lo.clone() + c::<AB>(16384) * self.hi.clone()
    }

    pub(crate) fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB) {
        for (limb, bits) in [(&self.word_lo, 14), (&self.hi, 15), (&self.high_slack, 15)] {
            bit_range_precompute_lc(b, limb.clone(), c::<AB>(bits));
        }
    }

    pub(crate) fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, enabled: T) {
        let high = self.last_page.clone();
        b.assert_zero(high.clone() * (high.clone() - enabled.clone()));
        b.assert_zero(high.clone() * self.word_lo.clone());
        b.assert_zero(high.clone() * self.high_slack.clone());
        b.assert_zero(
            enabled * (self.hi.clone() + self.high_slack.clone() - c::<AB>(0x7eff)) - high,
        );
    }
}

impl<T: AbstractField> Span<T> {
    fn alignment<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T {
        self.alignment
            .iter()
            .enumerate()
            .map(|(i, flag)| c::<AB>(i as u32 + 1) * flag.clone())
            .sum()
    }

    fn remaining<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T {
        let pad: T = self
            .padding
            .iter()
            .enumerate()
            .map(|(i, flag)| c::<AB>(i as u32 + 1) * flag.clone())
            .sum();
        c::<AB>(4) * sum(&self.present) + self.rest.clone() - pad
    }

    fn last_at<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, word: usize) -> T {
        self.present[word].clone()
            - self.present.get(word + 1).cloned().unwrap_or_else(AB::zero_maybe)
    }

    fn word_address<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, word: usize) -> [T; 2] {
        let [lo, hi] = self.address.limbs::<AB>();
        let carry = if word == 0 { AB::zero_maybe() } else { self.carry[word - 1].clone() };
        [lo + c::<AB>(4 * word as u32) - c::<AB>(65536) * carry.clone(), hi + carry]
    }

    fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, row: &Row<T>) {
        let one = AB::one_maybe();
        let enabled = self.present[0].clone();
        self.address.eval(b, enabled.clone());
        self.last.eval(b, enabled.clone());
        for flag in
            self.alignment.iter().chain(&self.present).chain(&self.padding).chain(&self.carry)
        {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        }
        let unaligned = sum(&self.alignment);
        b.assert_zero(unaligned.clone() * (unaligned - row.active.clone()));
        for pair in self.present.windows(2) {
            b.assert_zero(pair[1].clone() * (one.clone() - pair[0].clone()));
        }
        let padding = sum(&self.padding);
        b.assert_zero(padding.clone() * (padding.clone() - enabled.clone()));
        b.assert_zero(self.rest.clone() * padding);
        b.assert_zero(self.rest.clone() * (one.clone() - self.present[WORDS - 1].clone()));
        b.assert_zero(self.rest.clone() * (one.clone() - row.more.clone()));
        let len = row.len_minus_one.clone() + AB::one_maybe();
        b.assert_zero(row.first.clone() * (self.remaining::<AB>() - len - self.alignment::<AB>()));
        b.assert_zero(
            enabled
                * (self.last.index::<AB>() - self.address.index::<AB>() - sum(&self.present)
                    + one.clone()),
        );
        let mut previous = AB::zero_maybe();
        for word in 0..WORDS {
            let carry = if word == 0 { AB::zero_maybe() } else { self.carry[word - 1].clone() };
            b.assert_zero(previous.clone() * (one.clone() - carry.clone()));
            b.assert_zero(
                (carry.clone() - previous)
                    * (self.address.word_lo.clone() + c::<AB>(word as u32) - c::<AB>(16384)),
            );
            b.assert_zero(
                self.last_at::<AB>(word)
                    * (self.last.hi.clone() - self.address.hi.clone() - carry.clone()),
            );
            previous = carry;
        }
    }
}

fn limbs<AB: NativeAirBuilder>(bytes: &[AB::VarMaybeExt; 4]) -> [AB::VarMaybeExt; 2] {
    [
        bytes[0].clone() + c::<AB>(256) * bytes[1].clone(),
        bytes[2].clone() + c::<AB>(256) * bytes[3].clone(),
    ]
}

pub(super) fn ram<AB: NativeAirBuilder>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    site: AB::VarMaybeExt,
    address: [AB::VarMaybeExt; 2],
    kind: WriteKind,
    before: [AB::VarMaybeExt; 2],
    after: [AB::VarMaybeExt; 2],
) {
    b.retain_request_lookup(
        c::<AB>(relations::Relation::RamEffect as u32),
        [
            step[0].clone(),
            step[1].clone(),
            site,
            address[0].clone(),
            address[1].clone(),
            c::<AB>(kind as u32),
            before[0].clone(),
            before[1].clone(),
            after[0].clone(),
            after[1].clone(),
        ],
    );
}

fn range<AB: NativeAirBuilder>(b: &mut AB, a: AB::VarMaybeExt, d: AB::VarMaybeExt) {
    let z = AB::zero_maybe();
    b.retain_precomputed(b.lookup_denominator(
        c::<AB>(InteractionKind::Byte as u32),
        [c::<AB>(ByteOpcode::U8Range as u32), z.clone(), z, a, d],
    ));
}

pub fn reserved() -> Vec<RowColumn> {
    (0..WIDTH).map(RowColumn::Main).collect()
}

impl<T: AbstractField> Row<T> {
    fn tail(&self) -> T {
        sum(&self.dst.padding) - self.merged.clone()
    }

    fn full(&self, word: usize) -> T {
        let value = self.dst.present[word].clone() - self.tail_lane[word].clone();
        if word == 0 {
            value - self.head.clone()
        } else {
            value
        }
    }

    fn all_shifts(&self) -> [T; 7] {
        core::array::from_fn(|i| match i {
            0..=2 => self.shift[i].clone(),
            3 => self.active.clone() - sum(&self.shift),
            _ => self.shift[i - 1].clone(),
        })
    }

    fn shifted(&self, word: usize) -> [T; 4] {
        let shifts = self.all_shifts();
        core::array::from_fn(|byte| {
            shifts
                .iter()
                .enumerate()
                .map(|(align, flag)| {
                    let position = (4 * word + byte + align) as isize - 3;
                    let lane = position.rem_euclid(4) as usize;
                    let value = if (0..ROW_BYTES as isize).contains(&position) {
                        &self.source[position as usize / 4][lane]
                    } else {
                        &self.overlap[lane]
                    };
                    flag.clone() * value.clone()
                })
                .sum()
        })
    }
}

pub fn precompute<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let z = AB::zero_maybe();
    let [dst_lo, dst_hi] = r.dst.address.limbs::<AB>();
    let [src_lo, src_hi] = r.src.address.limbs::<AB>();
    let code = c::<AB>(SyscallCode::MEMCPY_STREAM_IMM as u32);
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            r.step[0].clone(),
            r.step[1].clone(),
            code.clone(),
            r.len_minus_one.clone(),
            dst_lo + r.dst.alignment::<AB>(),
            dst_hi,
            src_lo + r.src.alignment::<AB>(),
            src_hi,
            code,
            r.len_minus_one.clone(),
        ],
    );
    range(b, r.len_minus_one.clone(), z);
    for span in [&r.src, &r.dst] {
        span.address.precompute(b);
        span.last.precompute(b);
        bit_range_precompute_lc(b, span.rest.clone(), c::<AB>(9));
    }
    for (word, bytes) in r.source.iter().enumerate() {
        let source = limbs::<AB>(bytes);
        ram(
            b,
            &r.step,
            r.index.clone() + c::<AB>(word as u32),
            r.src.word_address::<AB>(word),
            WriteKind::Read,
            source.clone(),
            source,
        );
        for pair in bytes.chunks_exact(2) {
            range(b, pair[0].clone(), pair[1].clone());
        }
    }
    for pair in r.overlap.chunks_exact(2) {
        range(b, pair[0].clone(), pair[1].clone());
    }

    let site = r.index.clone() + c::<AB>(MEMORY_STREAM_WRITE_SITE as u32);
    for (word, after) in r.after.iter().enumerate() {
        ram(
            b,
            &r.step,
            site.clone() + c::<AB>(word as u32),
            r.dst.word_address::<AB>(word),
            WriteKind::FullOverwrite,
            zero::<AB>(),
            after.clone(),
        );
    }
    let tail_site = site.clone() + sum(&r.dst.present) - AB::one_maybe();
    for (edge, site, address) in [
        (&r.edges[0], site, r.dst.address.limbs::<AB>()),
        (&r.edges[1], tail_site, r.dst.last.limbs::<AB>()),
    ] {
        for pair in edge.before.chunks_exact(2) {
            range(b, pair[0].clone(), pair[1].clone());
        }
        ram(
            b,
            &r.step,
            site,
            address,
            WriteKind::SubWrite,
            limbs::<AB>(&edge.before),
            edge.after.clone(),
        );
    }
}

pub fn eval<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let one = AB::one_maybe();
    for flag in [&r.active, &r.first, &r.more].into_iter().chain(&r.shift) {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
    }
    for flag in [&r.first, &r.more] {
        b.assert_zero(flag.clone() * (one.clone() - r.active.clone()));
    }
    b.assert_zero(r.first.clone() * r.index.clone());
    let continuation = r.active.clone() - r.first.clone();
    b.assert_zero(b.is_first_row() * continuation.clone());
    r.src.eval(b, r);
    r.dst.eval(b, r);
    let present = &r.dst.present[0];
    b.assert_eq(
        r.active.clone(),
        present.clone() + r.src.present[0].clone() * (one.clone() - present.clone()),
    );

    let src_align = r.src.alignment::<AB>();
    let dst_align = r.dst.alignment::<AB>();
    let no_shift = r.active.clone() - sum(&r.shift);
    b.assert_zero(no_shift.clone() * (no_shift - one.clone()));
    let shift: AB::VarMaybeExt =
        r.all_shifts().into_iter().enumerate().map(|(i, flag)| c::<AB>(i as u32) * flag).sum();
    b.assert_eq(shift - c::<AB>(3) * r.active.clone(), src_align.clone() - dst_align.clone());

    b.assert_eq(r.head.clone(), r.first.clone() * sum(&r.dst.alignment));
    b.assert_eq(r.merged.clone(), r.head.clone() * r.dst.last_at::<AB>(0) * sum(&r.dst.padding));
    let tail = r.tail();
    for word in 0..WORDS {
        let at_tail = r.tail_lane[word].clone();
        b.assert_eq(at_tail.clone(), tail.clone() * r.dst.last_at::<AB>(word));
        let shifted = r.shifted(word);
        for (output, value) in r.after[word].iter().zip(limbs::<AB>(&shifted)) {
            b.assert_zero(r.full(word) * (output.clone() - value));
        }
        for (byte, value) in shifted.into_iter().enumerate() {
            if word == 0 {
                b.assert_zero(r.head.clone() * (r.edges[0].payload[byte].clone() - value.clone()));
            }
            b.assert_zero(at_tail.clone() * (r.edges[1].payload[byte].clone() - value));
        }
    }
    for (index, edge) in r.edges.iter().enumerate() {
        let blended = core::array::from_fn(|byte| {
            let suffix = sum(&r.dst.padding[3 - byte..]);
            let preserve = if index == 0 {
                r.first.clone() * sum(&r.dst.alignment[byte..]) + r.merged.clone() * suffix
            } else {
                suffix
            };
            let copied = edge.payload[byte].clone();
            copied.clone() + preserve * (edge.before[byte].clone() - copied)
        });
        for (output, value) in edge.after.iter().zip(limbs::<AB>(&blended)) {
            b.assert_eq(output.clone(), value);
        }
    }

    let src_addr = r.src.address.index::<AB>();
    let dst_addr = r.dst.address.index::<AB>();
    let negative = sum(&r.shift[..3]);
    let positive = sum(&r.shift[3..]);
    let overlap = limbs::<AB>(&r.overlap);
    let lead = limbs::<AB>(&r.source[0]);
    let end = limbs::<AB>(&r.source[WORDS - 1]);
    // For a negative shift the preceding row provides its final source word.
    // For a positive shift the following row provides its first source word.
    let incoming_word = core::array::from_fn::<_, 2, _>(|i| {
        negative.clone() * overlap[i].clone() + positive.clone() * lead[i].clone()
    });
    let outgoing_word = core::array::from_fn::<_, 2, _>(|i| {
        negative.clone() * end[i].clone() + positive.clone() * overlap[i].clone()
    });
    let incoming = [
        r.step[0].clone(),
        r.step[1].clone(),
        r.index.clone(),
        src_addr.clone(),
        dst_addr.clone(),
        r.src.remaining::<AB>(),
        r.dst.remaining::<AB>(),
        src_align.clone(),
        dst_align.clone(),
    ];
    let outgoing = [
        r.step[0].clone(),
        r.step[1].clone(),
        r.index.clone() + c::<AB>(WORDS as u32),
        src_addr + c::<AB>(WORDS as u32),
        dst_addr + c::<AB>(WORDS as u32),
        r.src.rest.clone(),
        r.dst.rest.clone(),
        src_align,
        dst_align,
    ];
    for (slot, value) in r.incoming.iter().zip(incoming.into_iter().chain(incoming_word)) {
        b.assert_eq(slot.clone(), continuation.clone() * value);
    }
    for (slot, value) in r.outgoing.iter().zip(outgoing.into_iter().chain(outgoing_word)) {
        b.assert_eq(slot.clone(), r.more.clone() * value);
    }
}

pub fn lookup<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    b.recv(r.first.clone());
    b.send(r.first.clone());
    for span in [&r.src, &r.dst] {
        for _ in 0..2 {
            b.send(r.active.clone());
        }
        for _ in 0..5 {
            b.send(span.present[0].clone());
        }
        b.send(r.active.clone());
    }
    for read in &r.src.present {
        for _ in 0..3 {
            b.send(read.clone());
        }
    }
    for _ in 0..2 {
        b.send(r.active.clone());
    }
    for word in 0..WORDS {
        b.send(r.full(word));
    }
    for edge in [r.head.clone(), r.tail()] {
        for _ in 0..3 {
            b.send(edge.clone());
        }
    }
}

pub fn event_view<'a>(event: &Event<'a>) -> Option<MemoryStream<'a>> {
    let &[src, len, left, right, ref source @ ..] = event.words else { return None };
    if !(1..=MEMORY_STREAM_BYTES).contains(&len) {
        return None;
    }
    let expected = match event.code {
        SyscallCode::MEMCPY_STREAM_IMM
            if src == event.arg1 && len == u32::from(event.imm16) + 1 =>
        {
            covered_words(src, len)
        }
        SyscallCode::MEMSET_ZERO if src == 0 && event.arg1 == len => 0,
        _ => return None,
    };
    (expected == source.len()).then_some(MemoryStream {
        dst: event.arg0,
        src,
        len,
        old: [left, right],
        source,
    })
}

pub fn rows(event: &Event) -> usize {
    let span = event_view(event).unwrap();
    covered_words(span.dst, span.len).max(span.source.len()).div_ceil(WORDS)
}

fn f<T: WitnessValue>(value: u32) -> T {
    T::integer(value)
}
pub(crate) fn fill_address<T: WitnessValue>(
    row: &mut Address<T>,
    ptr: u32,
    present: bool,
    bytes: &mut impl ByteRecord,
) {
    let lo = ((ptr as u16) >> 2) as u32;
    let hi = ptr >> 16;
    row.word_lo = f(lo);
    row.hi = f(hi);
    for (value, width) in [(lo, 14), (hi, 15)] {
        bytes.add_bit_range_check(value as u16, width);
    }
    if present {
        let low = hi == 0;
        let high = hi == 0x7f00;
        let lower = if low { lo - 8 } else { hi - 1 };
        let upper = 0x7eff + u32::from(high) - hi;
        row.low_page = T::flag(low);
        row.last_page = T::flag(high);
        row.low_slack = f(lower);
        row.high_slack = f(upper);
        for value in [lower, upper] {
            bytes.add_bit_range_check(value as u16, 15);
        }
    }
}

pub(crate) fn fill_end_address<T: WitnessValue>(
    row: &mut EndAddress<T>,
    ptr: u32,
    present: bool,
    bytes: &mut impl ByteRecord,
) {
    let lo = (ptr as u16) >> 2;
    let hi = (ptr >> 16) as u16;
    row.word_lo = f(u32::from(lo));
    row.hi = f(u32::from(hi));
    if present {
        bytes.add_bit_range_check(lo, 14);
        bytes.add_bit_range_check(hi, 15);
        let high = hi == 0x7f00;
        let upper = 0x7eff + u32::from(high) - u32::from(hi);
        row.last_page = T::flag(high);
        row.high_slack = f(upper);
        bytes.add_bit_range_check(upper as u16, 15);
    }
}

fn fill_span<T: WitnessValue>(
    row: &mut Span<T>,
    base: u32,
    remaining: u32,
    bytes: &mut impl ByteRecord,
) {
    let width = remaining.min(ROW_BYTES);
    let words = width.div_ceil(4) as usize;
    let rest = remaining - width;
    let present = words != 0;
    fill_address(&mut row.address, base, present, bytes);
    fill_end_address(&mut row.last, base + 4 * words.saturating_sub(1) as u32, present, bytes);
    row.present[..words].fill(T::integer(1));
    let padding = (4 - width % 4) % 4;
    if padding != 0 {
        row.padding[padding as usize - 1] = T::integer(1);
    }
    for (word, carry) in row.carry.iter_mut().enumerate() {
        *carry = T::flag((base + 4 * (word as u32 + 1)) >> 16 != base >> 16);
    }
    row.rest = f(rest);
    bytes.add_bit_range_check(rest as u16, 9);
}

fn packed<T: WitnessValue>(word: u32) -> [T; 2] {
    [f(word & 65535), f(word >> 16)]
}

pub(crate) fn populate<T: WitnessValue>(
    values: &mut [T],
    event: &Event,
    bytes: &mut impl ByteRecord,
) {
    let span = event_view(event).unwrap();
    let number_rows = values.len() / WIDTH;
    let dst_words = covered_words(span.dst, span.len);
    let source = |word: usize| span.source.get(word).copied().unwrap_or_default();
    let delta = (span.src & 3) as isize - (span.dst & 3) as isize;
    let payload = |word: usize| {
        core::array::from_fn(|lane| {
            let position = (4 * word + lane) as isize + delta;
            let byte = if let Ok(position) = usize::try_from(position) {
                (source(position / 4) >> (8 * (position % 4))) as u8
            } else {
                0
            };
            T::byte(byte)
        })
    };
    for (i, row) in values.chunks_exact_mut(WIDTH).enumerate() {
        let row: &mut Row<T> = row.borrow_mut();
        let index = i * WORDS;
        let first = i == 0;
        let more = i + 1 < number_rows;
        row.active = T::integer(1);
        row.first = T::flag(first);
        row.more = T::flag(more);
        row.index = f(index as u32);
        row.step = [f(event.step & 65535), f(event.step >> 16)];
        if delta != 0 {
            row.shift[if delta < 0 { delta + 3 } else { delta + 2 } as usize] = T::integer(1);
        }
        if first {
            row.len_minus_one = f(span.len - 1);
            bytes.add_u8_range_check((span.len - 1) as u8, 0);
        }

        let remaining =
            |base: u32, word: usize| ((base & 3) + span.len).saturating_sub(4 * word as u32);
        for (column, base) in [(&mut row.src, span.src), (&mut row.dst, span.dst)] {
            let alignment = (base & 3) as usize;
            if alignment != 0 {
                column.alignment[alignment - 1] = T::integer(1);
            }
            fill_span(column, (base & !3) + 4 * index as u32, remaining(base, index), bytes);
        }
        for (lane, word) in row.source.iter_mut().enumerate() {
            if let Some(&value) = span.source.get(index + lane) {
                let value = value.to_le_bytes();
                bytes.add_u8_range_checks(&value);
                *word = value.map(T::byte);
            }
        }
        let overlap = if delta < 0 && !first {
            source(index - 1)
        } else if delta > 0 && more {
            source(index + WORDS)
        } else {
            0
        };
        let overlap_bytes = overlap.to_le_bytes();
        bytes.add_u8_range_checks(&overlap_bytes);
        row.overlap = overlap_bytes.map(T::byte);

        let head = first && span.dst & 3 != 0;
        let has_tail =
            index < dst_words && dst_words <= index + WORDS && (span.dst + span.len) & 3 != 0;
        let merged = head && has_tail && dst_words == 1;
        row.head = T::flag(head);
        row.merged = T::flag(merged);
        let last = dst_words - 1;
        for word in index..(index + WORDS).min(dst_words) {
            row.after[word - index] = packed(span.overwrite(word, 0));
        }
        if has_tail && !merged {
            row.tail_lane[last - index] = T::integer(1);
        }
        for (edge, word, enabled) in [(0, index, head), (1, last, has_tail && !merged)] {
            if !enabled {
                continue;
            }
            let before = span.kept(word).expect("partial copy word");
            let old = before.to_le_bytes();
            bytes.add_u8_range_checks(&old);
            row.edges[edge].before = old.map(T::byte);
            row.edges[edge].payload = payload(word);
            row.edges[edge].after = packed(span.overwrite(word, before));
        }

        let link = |word: usize, carried: u32| {
            let [lo, hi] = packed(carried);
            [
                row.step[0],
                row.step[1],
                f(word as u32),
                f(span.src / 4 + word as u32),
                f(span.dst / 4 + word as u32),
                f(remaining(span.src, word)),
                f(remaining(span.dst, word)),
                f(span.src & 3),
                f(span.dst & 3),
                lo,
                hi,
            ]
        };
        if !first {
            let incoming = if delta < 0 {
                overlap
            } else if delta > 0 {
                source(index)
            } else {
                0
            };
            row.incoming = link(index, incoming);
        }
        if more {
            let outgoing = if delta < 0 {
                source(index + WORDS - 1)
            } else if delta > 0 {
                overlap
            } else {
                0
            };
            row.outgoing = link(index + WORDS, outgoing);
        }
    }
}

pub fn effects<E>(
    event: &Event,
    mut consume: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    let span = event_view(event).unwrap();
    let mut emit = |address, site, write_kind, before, after| {
        consume(Effect { address, step: event.step, site, write_kind, before, after })
    };
    for (i, &source) in span.source.iter().enumerate() {
        emit((span.src & !3) + i as u32 * 4, i as u16, WriteKind::Read, source, source)?;
    }
    for i in 0..covered_words(span.dst, span.len) {
        let kept = span.kept(i);
        let kind = if kept.is_some() { WriteKind::SubWrite } else { WriteKind::FullOverwrite };
        let before = kept.unwrap_or_default();
        emit(
            (span.dst & !3) + i as u32 * 4,
            (MEMORY_STREAM_WRITE_SITE + i) as u16,
            kind,
            before,
            span.overwrite(i, before),
        )?;
    }
    Ok(())
}
