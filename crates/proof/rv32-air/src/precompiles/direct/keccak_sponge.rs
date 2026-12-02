//! Keccak-256 absorption and authenticated continuation around the shared round chip.
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use protocol::InteractionKind;
use prover_core::ir::air::{NativeAirBuilder, RowColumn};
use rv32::{
    byte::{ByteLookupEvent, ByteRecord},
    native_record::WriteKind,
    syscalls::SyscallCode,
    ByteOpcode,
};

use super::memory_stream::{
    address_widths, end_address_widths, fill_address, fill_end_address, Address, EndAddress,
    WitnessValue,
};
use crate::{bytes::air::u16_range_precompute_lc, numeric::Event, ram::Effect, relations};

const RATE: usize = 136;
const SOURCE_WORDS: usize = 35;
const TOKEN: usize = 40;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Span<T, const N: usize> {
    base: Address<T>,
    end: EndAddress<T>,
    carry: [T; N],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    modes: [T; 3],
    step: [T; 2],
    previous_step: [T; 2],
    difference_lo: T,
    source_arg: [T; 2],
    src: Span<T, { SOURCE_WORDS - 1 }>,
    dst: Span<T, 7>,
    alignment: [T; 3],
    tail_padding: [T; 3],
    present: [T; SOURCE_WORDS],
    source: [[T; 4]; SOURCE_WORDS],
    block: [T; RATE],
    previous_rate: [[T; 8]; 17],
    previous_capacity: [[T; 4]; 8],
    input: [[T; 8]; 17],
    output_digest: [[T; 4]; 4],
    output_tail: [[T; 4]; 21],
    token_after: [T; 2],
    permutation_step: [T; 2],
    reuse_previous: T,
    reuse_next: T,
    reuse_difference_lo: T,
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 800);
pub(crate) fn reserved() -> Vec<RowColumn> {
    (0..WIDTH).map(RowColumn::Main).collect()
}

pub(crate) fn widths() -> Vec<u8> {
    let mut result = vec![1; WIDTH];
    result[offset_of!(Row<u8>, step)..offset_of!(Row<u8>, src)].fill(2);
    for start in [offset_of!(Row<u8>, src), offset_of!(Row<u8>, dst)] {
        let base_end = start + size_of::<Address<u8>>();
        let end = base_end + size_of::<EndAddress<u8>>();
        result[start..end].fill(2);
        address_widths(&mut result[start..base_end]);
        end_address_widths(&mut result[base_end..end]);
    }
    result[offset_of!(Row<u8>, previous_capacity)..offset_of!(Row<u8>, input)].fill(2);
    let permutation_step = offset_of!(Row<u8>, permutation_step);
    result[offset_of!(Row<u8>, output_digest)..permutation_step + 2].fill(2);
    result[offset_of!(Row<u8>, reuse_difference_lo)] = 2;
    result
}

fn n<AB: NativeAirBuilder>(x: usize) -> AB::VarMaybeExt {
    AB::F::from_canonical_usize(x).into()
}
fn weighted<T: AbstractField>(flags: &[T], start: usize) -> T {
    flags
        .iter()
        .enumerate()
        .map(|(i, value)| T::from_canonical_usize(start + i) * value.clone())
        .sum()
}
fn halves<T: AbstractField>(bytes: &[T; 4]) -> [T; 2] {
    core::array::from_fn(|i| {
        bytes[2 * i].clone() + T::from_canonical_u32(256) * bytes[2 * i + 1].clone()
    })
}
fn binary<AB: NativeAirBuilder>(b: &mut AB, value: &AB::VarMaybeExt) {
    b.assert_zero(value.clone() * (value.clone() - AB::one_maybe()));
}

impl<T: AbstractField, const N: usize> Span<T, N> {
    fn carry(&self, i: usize) -> T {
        if i == 0 {
            T::zero()
        } else {
            self.carry[i - 1].clone()
        }
    }

    fn address<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, i: usize) -> [T; 2] {
        let [low, high] = self.base.limbs::<AB>();
        [low + n::<AB>(4 * i) - n::<AB>(65536) * self.carry(i), high + self.carry(i)]
    }

    fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, present: &[T]) {
        let enabled = present[0].clone();
        self.base.eval(b, enabled.clone());
        self.end.eval(b, enabled.clone());
        b.assert_zero(
            enabled
                * (self.end.index::<AB>()
                    - self.base.index::<AB>()
                    - present.iter().cloned().sum::<T>()
                    + AB::one_maybe()),
        );
        let mut previous = AB::zero_maybe();
        for (i, present_i) in present.iter().enumerate() {
            let carry = self.carry(i);
            binary(b, &carry);
            b.assert_zero(previous.clone() * (AB::one_maybe() - carry.clone()));
            b.assert_zero(
                (carry.clone() - previous)
                    * (self.base.word_lo.clone() + n::<AB>(i) - n::<AB>(16384)),
            );
            let last =
                present_i.clone() - present.get(i + 1).cloned().unwrap_or_else(AB::zero_maybe);
            b.assert_zero(last * (self.end.hi.clone() - self.base.hi.clone() - carry.clone()));
            previous = carry.clone();
        }
    }
}

impl<T: AbstractField> Row<T> {
    fn more(&self) -> T {
        self.modes[0].clone() + self.modes[1].clone()
    }
    fn continuing(&self) -> T {
        self.modes[1].clone() + self.modes[2].clone()
    }
    fn last(&self) -> T {
        self.active.clone() - self.more()
    }

    fn all_alignments(&self) -> [T; 4] {
        let aligned = self.present[0].clone() - self.alignment.iter().cloned().sum::<T>();
        let [one, two, three] = self.alignment.clone();
        [aligned, one, two, three]
    }

    fn immediate(&self) -> T {
        T::from_canonical_u32(4) * self.present.iter().cloned().sum::<T>()
            - weighted(&self.alignment, 1)
            - weighted(&self.tail_padding, 1)
            - T::from_canonical_usize(RATE) * self.more()
    }

    fn borrow<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T
    where
        T: From<AB::F>,
    {
        let inv_radix: T = AB::F::from_canonical_u32(65536).inverse().into();
        inv_radix
            * (self.previous_step[0].clone() + T::one() + self.difference_lo.clone()
                - self.step[0].clone())
    }

    fn reuse_borrow<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> T
    where
        T: From<AB::F>,
    {
        let inv_radix: T = AB::F::from_canonical_u32(65536).inverse().into();
        inv_radix
            * (self.permutation_step[0].clone() + T::one() + self.reuse_difference_lo.clone()
                - self.step[0].clone())
    }

    /// A word prefix and the trailing padding determine whether each physical
    /// byte belongs to the message. Alignment then selects its logical index.
    fn present_byte(&self, byte: usize) -> T {
        let word = byte / 4;
        let current = self.present[word].clone();
        let next = self.present.get(word + 1).cloned().unwrap_or_else(T::zero);
        let tail = self.tail_padding[3 - byte % 4..].iter().cloned().sum::<T>();
        current.clone() - (current - next) * tail
    }
}

pub(crate) fn precompute<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let dst = r.dst.base.limbs::<AB>();
    let code = n::<AB>(0x0140) + weighted(&r.modes, 1);
    let immediate = r.immediate();
    b.retain_request_lookup(
        n::<AB>(relations::Relation::NumericCall as usize),
        [
            r.step[0].clone(),
            r.step[1].clone(),
            code.clone(),
            immediate.clone(),
            dst[0].clone(),
            dst[1].clone(),
            r.source_arg[0].clone(),
            r.source_arg[1].clone(),
            code,
            immediate.clone(),
        ],
    );
    let z = AB::zero_maybe();
    let byte = |b: &mut AB, op, x, y, out| {
        b.retain_precomputed(b.lookup_denominator(
            n::<AB>(InteractionKind::Byte as usize),
            [n::<AB>(op as usize), out, z.clone(), x, y],
        ));
    };
    byte(b, ByteOpcode::U8Range, n::<AB>(135) - immediate, z.clone(), z.clone());
    u16_range_precompute_lc(b, r.difference_lo.clone());
    u16_range_precompute_lc(b, r.step[1].clone() - r.previous_step[1].clone() - r.borrow::<AB>());
    u16_range_precompute_lc(b, r.reuse_difference_lo.clone());
    u16_range_precompute_lc(
        b,
        r.step[1].clone() - r.permutation_step[1].clone() - r.reuse_borrow::<AB>(),
    );
    r.src.base.precompute(b);
    r.src.end.precompute(b);
    r.dst.base.precompute(b);
    r.dst.end.precompute(b);
    let ram = |b: &mut AB,
               site,
               [lo, hi]: [AB::VarMaybeExt; 2],
               kind,
               [b0, b1]: [AB::VarMaybeExt; 2],
               [a0, a1]: [AB::VarMaybeExt; 2]| {
        b.retain_request_lookup(
            n::<AB>(relations::Relation::RamEffect as usize),
            [r.step[0].clone(), r.step[1].clone(), n::<AB>(site), lo, hi, kind, b0, b1, a0, a1],
        );
    };
    for (i, bytes) in r.source.iter().enumerate() {
        let value = halves(bytes);
        ram(b, i, r.src.address::<AB>(i), n::<AB>(WriteKind::Read as usize), value.clone(), value);
        for pair in bytes.chunks_exact(2) {
            byte(b, ByteOpcode::U8Range, pair[0].clone(), pair[1].clone(), z.clone());
        }
    }
    let continuation = r.continuing();
    let kind = n::<AB>(WriteKind::SubWrite as usize) * continuation.clone()
        + n::<AB>(WriteKind::FullOverwrite as usize) * (r.active.clone() - continuation);
    ram(b, TOKEN, dst.clone(), kind, r.previous_step.clone(), r.token_after.clone());
    for i in 0..8 {
        let digest = &r.output_digest[i / 2][2 * (i % 2)..2 * (i % 2) + 2];
        if i != 0 {
            ram(
                b,
                TOKEN + i,
                r.dst.address::<AB>(i),
                n::<AB>(WriteKind::FullOverwrite as usize),
                [z.clone(), z.clone()],
                [digest[0].clone(), digest[1].clone()],
            );
        }
        for value in digest {
            u16_range_precompute_lc(b, value.clone());
        }
    }
    for i in 0..RATE {
        byte(
            b,
            ByteOpcode::XOR,
            r.previous_rate[i / 8][i % 8].clone(),
            r.block[i].clone(),
            r.input[i / 8][i % 8].clone(),
        );
    }
    for slice in 0..4 {
        let limb = |lane: &[AB::VarMaybeExt; 8]| {
            lane[2 * slice].clone() + n::<AB>(256) * lane[2 * slice + 1].clone()
        };
        for (step, round, state, scoped) in [
            (&r.permutation_step, n::<AB>(26) * r.reuse_previous.clone(), 0, false),
            (&r.permutation_step, n::<AB>(24) + n::<AB>(3) * r.reuse_previous.clone(), 1, false),
            (&r.step, n::<AB>(25), 1, true),
            (&r.previous_step, n::<AB>(25), 2, true),
            (&r.step, n::<AB>(26), 0, false),
            (&r.step, n::<AB>(27), 1, false),
        ] {
            let state = (0..25).map(|i| match state {
                0 if i < 17 => limb(&r.input[i]),
                1 if i < 4 => r.output_digest[i][slice].clone(),
                1 => r.output_tail[i - 4][slice].clone(),
                _ if i < 17 => limb(&r.previous_rate[i]),
                _ => r.previous_capacity[i - 17][slice].clone(),
            });
            // Continuation keys include the output address. A copied token in
            // a different buffer cannot consume the original sponge's state.
            let tuple = [step[0].clone(), step[1].clone(), round, n::<AB>(slice)]
                .into_iter()
                .chain(state)
                .chain(scoped.then_some(dst.clone()).into_iter().flatten());
            b.retain_request_lookup(n::<AB>(relations::Relation::KeccakRound as usize), tuple);
        }
    }
}

pub(crate) fn lookup<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let active = r.active.clone();
    let last = r.last();
    let continuation = r.continuing();
    b.recv(active.clone());
    b.send(active.clone()); // Immediate range.
    for _ in 0..2 {
        b.send(continuation.clone());
    }
    for _ in 0..2 {
        b.send(r.reuse_previous.clone());
    }
    for _ in 0..7 {
        b.send(r.present[0].clone());
    }
    for _ in 0..7 {
        b.send(active.clone());
    }
    for present in &r.present {
        for _ in 0..3 {
            b.send(present.clone());
        }
    }
    b.send(active.clone()); // Token or first digest word.
    for i in 0..8 {
        if i != 0 {
            b.send(last.clone());
        }
        for _ in 0..2 {
            b.send(last.clone());
        }
    }
    for _ in 0..RATE {
        b.send(active.clone());
    }
    for _ in 0..4 {
        b.send(active.clone());
        b.recv(active.clone());
        b.send(r.more());
        b.recv(continuation.clone());
        b.recv(r.reuse_next.clone());
        b.send(r.reuse_next.clone());
    }
}

pub(crate) fn eval<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let active = r.active.clone();
    let continuation = r.continuing();
    let first = active.clone() - continuation.clone();
    let more = r.more();
    let last = r.last();
    for flag in core::iter::once(&r.active)
        .chain([&r.reuse_previous, &r.reuse_next])
        .chain(&r.modes)
        .chain(&r.present)
        .chain(&r.alignment)
        .chain(&r.tail_padding)
    {
        binary(b, flag);
    }
    let standalone = active.clone() - r.modes.iter().cloned().sum::<AB::VarMaybeExt>();
    binary(b, &standalone);
    b.assert_zero(more.clone() * r.immediate());
    b.assert_zero(r.present[0].clone() * (AB::one_maybe() - active.clone()));
    for pair in r.present.windows(2) {
        b.assert_zero(pair[1].clone() * (AB::one_maybe() - pair[0].clone()));
    }
    let available = r.present[0].clone();
    let alignment = weighted(&r.alignment, 1);
    let padding = r.tail_padding.iter().cloned().sum::<AB::VarMaybeExt>();
    let alignments = r.all_alignments();
    binary(b, &alignments[0]);
    b.assert_zero(padding.clone() * (padding - available.clone()));
    let [lo, hi] = r.src.base.limbs::<AB>();
    b.assert_zero(available.clone() * (r.source_arg[0].clone() - lo - alignment));
    b.assert_zero(available * (r.source_arg[1].clone() - hi));
    r.src.eval(b, &r.present);
    r.dst.eval(b, &core::array::from_fn::<_, 8, _>(|_| active.clone()));

    let mut preceding = active.clone();
    for (i, value) in r.block.iter().enumerate() {
        let mut present = AB::zero_maybe();
        let mut raw = AB::zero_maybe();
        for (offset, align) in alignments.iter().enumerate() {
            let byte = i + offset;
            let selected = align.clone() * r.present_byte(byte);
            present += selected.clone();
            raw += selected * r.source[byte / 4][byte % 4].clone();
        }
        if i == 0 {
            b.assert_eq(r.present[0].clone(), present.clone());
        }
        let at_end = preceding - present.clone();
        let padding = if i == RATE - 1 { n::<AB>(128) + at_end } else { at_end };
        b.assert_eq(value.clone(), raw + last.clone() * padding);
        preceding = present;
    }
    for value in r.previous_rate.iter().flatten().chain(r.previous_capacity.iter().flatten()) {
        b.assert_zero(first.clone() * value.clone());
    }
    let borrow = r.borrow::<AB>();
    b.assert_zero(continuation.clone() * borrow.clone() * (borrow - AB::one_maybe()));
    let reuse_borrow = r.reuse_borrow::<AB>();
    let reuse = r.reuse_previous.clone();
    b.assert_zero(reuse.clone() * reuse_borrow.clone() * (reuse_borrow - AB::one_maybe()));
    b.assert_zero((AB::one_maybe() - active.clone()) * reuse.clone());
    b.assert_zero((AB::one_maybe() - active.clone()) * r.reuse_next.clone());
    for (step, permutation_step) in r.step.iter().zip(&r.permutation_step) {
        b.assert_zero(
            (AB::one_maybe() - reuse.clone()) * (step.clone() - permutation_step.clone()),
        );
    }
    let digest = &r.output_digest[0];
    for i in 0..2 {
        b.assert_zero(first.clone() * r.previous_step[i].clone());
        b.assert_eq(
            r.token_after[i].clone(),
            last.clone() * digest[i].clone() + more.clone() * r.step[i].clone(),
        );
    }
}

pub(crate) struct Snapshot<'a> {
    pub source: &'a [u32],
    previous_step: u32,
    previous: &'a [u32],
    pub input: &'a [u32],
    output: &'a [u32],
}

pub(crate) fn snapshot<'a>(event: &Event<'a>) -> Option<Snapshot<'a>> {
    if !(0x0140..=0x0143).contains(&(event.code as u32)) || event.imm16 > 135 {
        return None;
    }
    let &[previous_step, count, ref rest @ ..] = event.words else {
        return None;
    };
    let (_, continuing, length) = mode(event);
    let expected = if length == 0 { 0 } else { ((event.arg1 & 3) as usize + length).div_ceil(4) };
    if count as usize != expected
        || expected > SOURCE_WORDS
        || rest.len() != expected + 100 + 50 * usize::from(continuing)
    {
        return None;
    }
    let (source, states) = rest.split_at(expected);
    let (previous, states) = states.split_at(50 * usize::from(continuing));
    let (input, output) = states.split_at(50);
    Some(Snapshot { source, previous_step, previous, input, output })
}

fn mode(event: &Event) -> (bool, bool, usize) {
    use SyscallCode::*;
    let more = matches!(event.code, KECCAK256_INIT | KECCAK256_MID);
    let continuing = matches!(event.code, KECCAK256_MID | KECCAK256_FINAL);
    (more, continuing, if more { RATE } else { usize::from(event.imm16) })
}

fn fill_span<T: WitnessValue, const N: usize>(
    r: &mut Span<T, N>,
    address: u32,
    count: usize,
    bytes: &mut impl ByteRecord,
) {
    fill_address(&mut r.base, address, true, bytes);
    fill_end_address(&mut r.end, address + 4 * (count - 1) as u32, true, bytes);
    for (i, out) in r.carry.iter_mut().enumerate() {
        *out = T::flag((address + 4 * (i + 1) as u32) >> 16 != address >> 16);
    }
}

pub(crate) fn populate<T: WitnessValue>(
    main: &mut [T],
    event: &Event,
    bytes: &mut impl ByteRecord,
) {
    let r: &mut Row<T> = main.borrow_mut();
    let record = snapshot(event).expect("Keccak sponge snapshot");
    let (more, continuing, length) = mode(event);
    let f = T::integer;
    let split = |value| [f(value & 65535), f(value >> 16)];
    let source = record.source;
    r.active = T::integer(1);
    let mode = event.code as usize - 0x0140;
    if mode != 0 {
        r.modes[mode - 1] = T::integer(1);
    }
    r.step = split(event.step);
    let link = event.1;
    r.permutation_step = split(link.previous.unwrap_or(event.step));
    r.reuse_previous = T::flag(link.previous.is_some());
    r.reuse_next = T::flag(link.feeds_next);
    if let Some(previous) = link.previous {
        let difference = event
            .step
            .checked_sub(previous)
            .and_then(|n| n.checked_sub(1))
            .expect("ordered sponge permutation link");
        r.reuse_difference_lo = f(difference & 65535);
        bytes.add_u16_range_check(difference as u16);
        bytes.add_u16_range_check((difference >> 16) as u16);
    }
    r.previous_step = split(record.previous_step);
    bytes.add_u8_range_check(135 - event.imm16 as u8, 0);
    r.source_arg = split(event.arg1);
    let alignment = (event.arg1 & 3) as usize;
    if !source.is_empty() {
        fill_span(&mut r.src, event.arg1 & !3, source.len(), bytes);
        if alignment != 0 {
            r.alignment[alignment - 1] = T::integer(1);
        }
        let padding = 4 * source.len() - length - alignment;
        if padding != 0 {
            r.tail_padding[padding - 1] = T::integer(1);
        }
        r.present[..source.len()].fill(T::integer(1));
        for (output, word) in r.source.iter_mut().zip(source) {
            let value = word.to_le_bytes();
            *output = value.map(T::byte);
            bytes.add_u8_range_checks(&value);
        }
    }
    fill_span(&mut r.dst, event.arg0, 8, bytes);
    if continuing {
        let difference = event.step - record.previous_step - 1;
        r.difference_lo = f(difference & 65535);
        bytes.add_u16_range_check(difference as u16);
        bytes.add_u16_range_check((difference >> 16) as u16);
    }
    r.token_after = if more { r.step } else { split(record.output[0]) };
    let byte_at =
        |words: &[u32], i: usize| (words.get(i / 4).copied().unwrap_or(0) >> (8 * (i % 4))) as u8;
    for (i, slot) in r.previous_rate.iter_mut().flatten().enumerate() {
        *slot = T::byte(byte_at(record.previous, i));
    }
    for (lane, words) in r.output_digest.iter_mut().zip(record.output[..8].chunks_exact(2)) {
        let [a, b] = [split(words[0]), split(words[1])];
        *lane = [a[0], a[1], b[0], b[1]];
    }
    for (index, lane) in r.previous_capacity.iter_mut().enumerate() {
        let index = 34 + 2 * index;
        let [a, b] =
            [index, index + 1].map(|word| split(record.previous.get(word).copied().unwrap_or(0)));
        *lane = [a[0], a[1], b[0], b[1]];
    }
    for (lane, words) in r.output_tail.iter_mut().zip(record.output[8..].chunks_exact(2)) {
        let [a, b] = [split(words[0]), split(words[1])];
        *lane = [a[0], a[1], b[0], b[1]];
    }
    if !more {
        for word in &record.output[..8] {
            bytes.add_u16_range_check(*word as u16);
            bytes.add_u16_range_check((*word >> 16) as u16);
        }
    }
    for i in 0..RATE {
        let mut value = if i < length { byte_at(source, i + alignment) } else { 0 };
        if !more {
            if i == length {
                value ^= 1;
            }
            if i == RATE - 1 {
                value ^= 128;
            }
        }
        let before = byte_at(record.previous, i);
        let after = byte_at(record.input, i);
        r.block[i] = T::byte(value);
        r.input[i / 8][i % 8] = T::byte(after);
        bytes.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::XOR,
            a1: u16::from(after),
            a2: 0,
            b: before,
            c: value,
        });
    }
}

pub(crate) fn effects<E>(
    event: &Event,
    mut consume: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    let record = snapshot(event).expect("Keccak sponge snapshot");
    let (more, continuing, _) = mode(event);
    let mut emit = |address, site, write_kind, before, after| {
        consume(Effect { address, step: event.step, site, write_kind, before, after })
    };
    for (i, &word) in record.source.iter().enumerate() {
        emit((event.arg1 & !3) + 4 * i as u32, i as u16, WriteKind::Read, word, word)?;
    }
    let kind = if continuing { WriteKind::SubWrite } else { WriteKind::FullOverwrite };
    emit(
        event.arg0,
        TOKEN as u16,
        kind,
        record.previous_step,
        if more { event.step } else { record.output[0] },
    )?;
    if !more {
        for (i, word) in record.output[..8].iter().enumerate().skip(1) {
            emit(
                event.arg0 + 4 * i as u32,
                (TOKEN + i) as u16,
                WriteKind::FullOverwrite,
                0,
                *word,
            )?;
        }
    }
    Ok(())
}
