//! Keccak sponge sessions link successive calls by all three limbs of the output address.
//!
//! Every live call has one incoming edge and at most one outgoing edge.
//! INIT and MID pass the state to a later call at the same destination.
//! SHORT and FINAL may pass an idle edge to a new session. Its key strictly
//! increases in (destination, step) order. Only HALT supplies the zero key.
//! Thus no cycle or second chain can exist, even across packet boundaries.
//! Equal destinations are contiguous, so a restart requires a closed session.
use super::*;
use crate::{bytes::air::u16_range_precompute_lc, precompiles::direct::keccak_sponge};
use rv64::ByteOpcode;

pub use writer::{trace, trace_chunks, Call, Sessions};
const RATE: usize = 17 * 8;
const SOURCE_CELLS: usize = RATE / 8 + 1;
const TOKEN_SITE: usize = 40;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Store<T> {
    carry: [T; 2],
    before: [T; 4],
    after: [T; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    // SHORT, INIT, MID, FINAL in syscall-id order.
    modes: [T; 4],
    step: [T; 2],
    previous_step: [T; 2],
    permutation_step: [T; 2],
    difference_lo: T,
    reuse_difference_lo: T,
    reuse_previous: T,
    reuse_next: T,
    source_arg: [T; 4],
    src: span::Address<T, { SOURCE_CELLS - 1 }>,
    align: [T; 8],
    tail_bits: [T; 3],
    cells: [T; SOURCE_CELLS],
    source: [[T; 8]; SOURCE_CELLS],
    message: [T; RATE],
    block: [T; RATE],
    dst: span::Address<T, 0>,
    upper: T,
    writes: [Store<T>; 8],
    token_after: [T; 2],
    previous_rate: [[T; 8]; 17],
    previous_capacity: [[T; 4]; 8],
    input: [[T; 8]; 17],
    output: [[T; 8]; 25],
    closed: [T; 5],
    delta: T,
    differs: [T; 5],
    has_successor: T,
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub fn storage_widths() -> Vec<u8> {
    use core::mem::offset_of;
    let mut widths = vec![1; WIDTH];
    for (first, n) in [
        (offset_of!(Row<u8>, step), 8),
        (offset_of!(Row<u8>, source_arg), 7),
        (offset_of!(Row<u8>, dst), 3),
        (offset_of!(Row<u8>, token_after), 2),
        (offset_of!(Row<u8>, previous_capacity), 32),
        (offset_of!(Row<u8>, closed), 6),
    ] {
        widths[first..first + n].fill(2);
    }
    for store in 0..8 {
        let first = offset_of!(Row<u8>, writes) + store * size_of::<Store<u8>>() + 2;
        widths[first..first + 8].fill(2);
    }
    widths
}

fn prefix<AB: NativeAirBuilder>(
    b: &mut AB,
    flags: &[AB::VarMaybeExt],
    mut previous: AB::VarMaybeExt,
) {
    for bit in flags {
        b.assert_zero(bit.clone() * (bit.clone() - previous));
        previous = bit.clone();
    }
}

fn earlier<AB: NativeAirBuilder>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    previous: &[AB::VarMaybeExt; 2],
    difference_lo: AB::VarMaybeExt,
    live: AB::VarMaybeExt,
) {
    let inv: AB::VarMaybeExt = AB::F::from_canonical_u32(65536).inverse().into();
    let carry =
        (previous[0].clone() + AB::one_maybe() + difference_lo.clone() - step[0].clone()) * inv;
    b.assert_zero(live.clone() * carry.clone() * (carry.clone() - AB::one_maybe()));
    for limb in [difference_lo, step[1].clone() - previous[1].clone() - carry] {
        u16_range_precompute_lc(b, limb);
        b.send(live.clone());
    }
}

/// Phase 28 carries an idle session boundary, separate from the round slices.
pub(crate) fn idle_edge<AB: NativeAirBuilder>(
    b: &mut AB,
    key: [AB::VarMaybeExt; 5],
    active: AB::VarMaybeExt,
    send: bool,
) {
    b.request_lookup(
        constant::<AB>(Relation::KeccakRound as u32),
        [constant::<AB>(28)].into_iter().chain(key),
        active,
        send,
    );
}

fn session_order<AB: NativeAirBuilder>(
    b: &mut AB,
    r: &Row<AB::VarMaybeExt>,
    [lo, mid, hi]: [AB::VarMaybeExt; 3],
    first: AB::VarMaybeExt,
    last: AB::VarMaybeExt,
) {
    let key = [hi, mid, lo, r.step[1].clone(), r.step[0].clone()];
    idle_edge(b, r.closed.clone(), first.clone(), false);
    idle_edge(b, key.clone(), r.has_successor.clone(), true);
    b.assert_zero(r.has_successor.clone() * (r.has_successor.clone() - last));

    // The predecessor's limbs are authenticated by its sender. All more
    // significant limbs agree and the first differing limb increases.
    let mut equal = first.clone();
    for ((now, prev), differs) in key.into_iter().zip(&r.closed).zip(&r.differs) {
        span::boolean(b, differs.clone());
        equal = equal - differs.clone();
        let diff = now - prev.clone();
        b.assert_zero(equal.clone() * diff.clone());
        b.assert_zero(differs.clone() * (diff - AB::one_maybe() - r.delta.clone()));
    }
    b.assert_zero(equal);
    u16_range_precompute_lc(b, r.delta.clone());
    b.send(first);
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &Row<_> = main.as_slice().borrow();
    let live = r.active.clone();
    let limb = |i: usize, j: usize| {
        r.output[i][2 * j].clone() + constant::<AB>(256) * r.output[i][2 * j + 1].clone()
    };
    let digest = core::array::from_fn(|i| core::array::from_fn(|j| limb(i, j)));
    let output_tail = core::array::from_fn(|i| core::array::from_fn(|j| limb(4 + i, j)));
    span::boolean(b, live.clone());
    for flag in &r.modes {
        span::boolean(b, flag.clone());
    }
    b.assert_eq(r.modes.iter().cloned().sum::<AB::VarMaybeExt>(), live.clone());
    let more = r.modes[1].clone() + r.modes[2].clone();
    let continuing = r.modes[2].clone() + r.modes[3].clone();
    let last = live.clone() - more.clone();
    let first = live.clone() - continuing.clone();
    prefix(b, &r.message, live.clone());
    b.assert_eq(r.message[RATE - 1].clone(), more.clone());
    let length = r.message.iter().cloned().sum::<AB::VarMaybeExt>();
    let imm = length.clone() - constant::<AB>(RATE as u32) * more.clone();
    let code = constant::<AB>(SyscallCode::KECCAK256_SHORT as u32)
        + r.modes
            .iter()
            .enumerate()
            .map(|(i, f)| constant::<AB>(i as u32) * f.clone())
            .sum::<AB::VarMaybeExt>();
    let mut dst = r.dst.cell::<AB>(0);
    dst[0] = dst[0].clone() + constant::<AB>(4) * r.upper.clone();
    session_order(b, r, dst.clone(), first.clone(), last.clone());
    let call = EffectTuple::rv64(
        r.step.clone(),
        code.clone(),
        register::<AB>(dst.clone()),
        r.source_arg.clone(),
        [code, imm, AB::zero_maybe(), AB::zero_maybe()],
    );
    b.request_lookup(
        constant::<AB>(Relation::NumericCall as u32),
        call.fields(),
        live.clone(),
        false,
    );

    let nonempty = r.message[0].clone();
    let align = span::onehot(b, &r.align, nonempty.clone());
    let mut src = register::<AB>(r.src.cell::<AB>(0));
    src[0] = src[0].clone() + align.clone();
    for (arg, addr) in r.source_arg.iter().zip(src) {
        b.assert_zero(nonempty.clone() * (arg.clone() - addr));
    }
    r.src.eval(b, nonempty.clone());
    // The request multiplicities already require individual boolean roots.
    // At most 18 boolean transitions can contribute to this sum.
    let count = r.cells.iter().cloned().sum::<AB::VarMaybeExt>();
    let mut links = AB::zero_maybe();
    let mut prior = nonempty.clone();
    for cell in &r.cells {
        span::boolean(b, cell.clone());
        links += cell.clone() * prior;
        prior = cell.clone();
    }
    b.assert_eq(count.clone(), links);
    for flag in &r.tail_bits {
        span::boolean(b, flag.clone());
    }
    let tail = r
        .tail_bits
        .iter()
        .enumerate()
        .map(|(i, f)| constant::<AB>(1 << i) * f.clone())
        .sum::<AB::VarMaybeExt>();
    b.assert_eq(constant::<AB>(8) * count, length + align + tail);
    for (i, (bytes, flag)) in r.source.iter().zip(&r.cells).enumerate() {
        let value = span::packed::<AB>(bytes);
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(i as u32),
            r.src.cell::<AB>(i),
            WriteKind::Read,
            value.clone(),
            value,
            flag.clone(),
        );
        for pair in bytes.chunks_exact(2) {
            span::byte_pair(b, pair[0].clone(), pair[1].clone(), flag.clone());
        }
    }
    let mut preceding = live.clone();
    for (i, byte) in r.block.iter().enumerate() {
        let raw = r
            .align
            .iter()
            .enumerate()
            .map(|(offset, flag)| {
                let index = i + offset;
                flag.clone() * r.source[index / 8][index % 8].clone()
            })
            .sum::<AB::VarMaybeExt>();
        let present = r.message[i].clone();
        let padding =
            preceding - present.clone() + constant::<AB>(if i + 1 == RATE { 128 } else { 0 });
        b.assert_eq(byte.clone(), present.clone() * raw + last.clone() * padding);
        preceding = present;
        let denominator = b.lookup_denominator(
            constant::<AB>(::protocol::InteractionKind::Byte as u32),
            [
                constant::<AB>(ByteOpcode::XOR as u32),
                r.input[i / 8][i % 8].clone(),
                AB::zero_maybe(),
                r.previous_rate[i / 8][i % 8].clone(),
                byte.clone(),
            ],
        );
        b.byte_lookup_opcodes(denominator, &[ByteOpcode::XOR], live.clone(), true);
    }
    // first implies live. XOR bounds every previous rate byte, so its
    // sum is at most 136*255. Capacity and step are not XOR operands.
    let total = r.previous_rate.iter().flatten().cloned().sum::<AB::VarMaybeExt>();
    b.assert_zero(first.clone() * total);
    for limb in r.previous_capacity.iter().flatten().chain(&r.previous_step) {
        b.assert_zero(first.clone() * limb.clone());
    }
    earlier(b, &r.step, &r.previous_step, r.difference_lo.clone(), continuing.clone());
    for flag in [&r.reuse_previous, &r.reuse_next, &r.upper] {
        span::boolean(b, flag.clone());
        b.assert_zero(flag.clone() * (AB::one_maybe() - live.clone()));
    }
    earlier(
        b,
        &r.step,
        &r.permutation_step,
        r.reuse_difference_lo.clone(),
        r.reuse_previous.clone(),
    );
    for (actual, perm) in r.step.iter().zip(&r.permutation_step) {
        b.assert_zero(
            (AB::one_maybe() - r.reuse_previous.clone()) * (actual.clone() - perm.clone()),
        );
    }
    for i in 0..2 {
        b.assert_eq(
            r.token_after[i].clone(),
            more.clone() * r.step[i].clone() + last.clone() * digest[0][i].clone(),
        );
    }
    r.dst.eval(b, live.clone());
    for (i, store) in r.writes.iter().enumerate() {
        let enabled = if i == 0 { live.clone() } else { last.clone() };
        let half = if i % 2 == 0 { r.upper.clone() } else { AB::one_maybe() - r.upper.clone() };
        let [c0, c1] = store.carry.clone();
        span::boolean(b, c0.clone());
        span::boolean(b, c1.clone());
        let [a0, a1, a2] = r.dst.cell::<AB>(0);
        let address = [
            a0 + constant::<AB>(8 * (i / 2) as u32)
                + constant::<AB>(8 * (i % 2) as u32) * r.upper.clone()
                - constant::<AB>(65536) * c0.clone(),
            a1 + c0 - constant::<AB>(65536) * c1.clone(),
            a2 + c1,
        ];
        // INIT and MID authenticate the entire original destination span even
        // though they only write the first logical word.
        if i == 7 {
            for limb in &address {
                u16_range_precompute_lc(b, limb.clone());
                b.send(more.clone());
            }
        }
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>((TOKEN_SITE + i) as u32),
            address,
            WriteKind::SubWrite,
            store.before.clone(),
            store.after.clone(),
            enabled.clone(),
        );
        for j in 0..2 {
            let word = if i == 0 {
                r.token_after[j].clone()
            } else {
                digest[i / 2][2 * (i % 2) + j].clone()
            };
            for (limb, selected) in [(j, AB::one_maybe() - half.clone()), (2 + j, half.clone())] {
                b.assert_zero(
                    enabled.clone()
                        * (store.after[limb].clone()
                            - store.before[limb].clone()
                            - selected.clone() * (word.clone() - store.before[limb].clone())),
                );
                if i == 0 {
                    b.assert_zero(
                        continuing.clone()
                            * selected
                            * (store.before[limb].clone() - r.previous_step[j].clone()),
                    );
                }
            }
        }
    }
    for word in &r.output {
        for pair in word.chunks_exact(2) {
            crate::bytes::air::u8_range_pair_precompute_lc(b, pair[0].clone(), pair[1].clone());
            b.send(live.clone());
        }
    }
    keccak_sponge::round_keys(
        b,
        &r.step,
        &r.previous_step,
        &r.permutation_step,
        &r.reuse_previous,
        &r.input,
        &r.previous_rate,
        &r.previous_capacity,
        &digest,
        &output_tail,
        Some(&r.output),
        dst,
    );
    for _ in 0..4 {
        b.send(live.clone());
        b.recv(live.clone());
        b.send(more.clone());
        b.recv(continuing.clone());
        b.recv(r.reuse_next.clone());
        b.send(r.reuse_next.clone());
    }
}

mod writer {
    use super::*;
    use crate::numeric::{SpongeLink, SpongeLinks};
    use rv64::{byte::ByteLookupEvent, native_record::KeccakPermRecord};
    use std::collections::BTreeMap;

    /// Open guest sessions indexed by the full destination pointer.
    pub type Sessions = BTreeMap<u64, (u32, [u64; 25])>;

    #[derive(Clone, Debug)]
    pub struct Call {
        step: u32,
        mode: usize,
        dst: u64,
        src: u64,
        length: usize,
        count: usize,
        previous_step: u32,
        previous: [u64; 25],
        input: [u64; 25],
        output: [u64; 25],
        effects: Vec<CellEffect>,
    }

    impl Call {
        /// Snapshot one block from aligned 8-byte cells, advance its session and
        /// describe ordered RAM effects. A rejected call leaves sessions intact.
        pub fn new(
            step: u32,
            code: SyscallCode,
            imm: u16,
            dst: u64,
            src: u64,
            sessions: &mut Sessions,
            read_cell: impl FnMut(u64) -> u64,
        ) -> Result<Self, &'static str> {
            Self::from_capture(step, code, imm, dst, src, sessions, None, read_cell)
        }

        pub fn from_capture(
            step: u32,
            code: SyscallCode,
            imm: u16,
            dst: u64,
            src: u64,
            sessions: &mut Sessions,
            captured: Option<rv64::native_record::CapturedPermutation>,
            mut read_cell: impl FnMut(u64) -> u64,
        ) -> Result<Self, &'static str> {
            use SyscallCode::*;
            let mode = match code {
                KECCAK256_SHORT => 0,
                KECCAK256_INIT => 1,
                KECCAK256_MID => 2,
                KECCAK256_FINAL => 3,
                _ => return Err("expected a Keccak sponge syscall"),
            };
            let more = mode == 1 || mode == 2;
            let continuing = mode == 2 || mode == 3;
            if step == 0 || !dst.is_multiple_of(4) || usize::from(imm) >= RATE || (more && imm != 0)
            {
                return Err("invalid RV64 Keccak sponge arguments");
            }
            let length = if more { RATE } else { usize::from(imm) };
            span::check_span(dst, 32)?;
            if length != 0 {
                span::check_span(src, length)?;
            }
            let dst_base = dst & !7;
            let dst_cell = read_cell(dst_base);
            let (previous_step, previous) = match (sessions.get(&dst), continuing) {
                (None, false) => (0, [0; 25]),
                (Some(&(prev, state)), true)
                    if prev < step && ((dst_cell >> (8 * (dst % 8))) as u32 == prev) =>
                {
                    (prev, state)
                }
                _ => return Err("invalid RV64 Keccak sponge session"),
            };
            let align = (src % 8) as usize;
            let count = if length == 0 { 0 } else { (align + length).div_ceil(8) };
            let mut effects = Vec::with_capacity(count + if more { 1 } else { 8 });
            for i in 0..count {
                let address = (src & !7) + 8 * i as u64;
                let before = read_cell(address);
                effects.push(CellEffect {
                    address,
                    step,
                    site: i as u16,
                    write_kind: WriteKind::Read,
                    before,
                    after: before,
                });
            }
            let mut input = previous;
            for i in 0..length {
                let index = align + i;
                let byte = effects[index / 8].before.to_le_bytes()[index % 8];
                input[i / 8] ^= u64::from(byte) << (8 * (i % 8));
            }
            if !more {
                input[length / 8] ^= 1u64 << (8 * (length % 8));
                input[RATE / 8 - 1] ^= 1u64 << 63;
            }
            let output = crate::numeric::permutation_output(input, captured)?;
            for i in 0..if more { 1 } else { 8 } {
                let ptr = dst + 4 * i as u64;
                let address = ptr & !7;
                let before = if i == 0 {
                    dst_cell
                } else if ptr % 8 == 4 {
                    effects.last().expect("preceding low word").after
                } else {
                    read_cell(address)
                };
                let shift = 8 * (ptr % 8);
                let word = if more { step } else { (output[i / 2] >> (32 * (i % 2))) as u32 };
                let after = (before & !(u64::from(u32::MAX) << shift)) | (u64::from(word) << shift);
                effects.push(CellEffect {
                    address,
                    step,
                    site: (TOKEN_SITE + i) as u16,
                    write_kind: WriteKind::SubWrite,
                    before,
                    after,
                });
            }
            if more {
                sessions.insert(dst, (step, output));
            } else if continuing {
                sessions.remove(&dst);
            }
            Ok(Self {
                step,
                mode,
                dst,
                src,
                length,
                count,
                previous_step,
                previous,
                input,
                output,
                effects,
            })
        }

        /// Session endpoints in request order, independent of permutation reuse.
        pub fn session(&self) -> (u64, u32, bool, bool) {
            (self.dst, self.step, self.mode < 2, matches!(self.mode, 0 | 3))
        }

        fn order(&self, link: SpongeLink) -> Result<([u16; 5], usize, u16), &'static str> {
            let key = |(dst, step): (u64, u32)| {
                [
                    (dst >> 32) as u16,
                    (dst >> 16) as u16,
                    dst as u16,
                    (step >> 16) as u16,
                    step as u16,
                ]
            };
            if self.mode >= 2 {
                return Ok(([0; 5], 5, 0));
            }
            let closed = key(link.closed);
            let next = key((self.dst, self.step));
            let i = next
                .iter()
                .zip(&closed)
                .position(|(a, b)| a != b)
                .ok_or("duplicate Keccak session key")?;
            if next[i] < closed[i] {
                return Err("unordered Keccak sessions");
            }
            Ok((closed, i, next[i] - closed[i] - 1))
        }

        pub fn device_record(
            &self,
            links: Option<&SpongeLinks>,
        ) -> Result<rv64::witness::SpongeRecord, &'static str> {
            let link = links.and_then(|l| l.get(&self.step)).copied().unwrap_or_default();
            if link.previous.is_some_and(|p| p >= self.step)
                || (self.mode >= 2 && self.previous_step >= self.step)
            {
                return Err("unordered sponge steps");
            }
            let (closed, differs, delta) = self.order(link)?;
            let mut r = rv64::witness::SpongeRecord {
                closed,
                delta,
                differs: differs as u16,
                has_successor: u16::from(link.has_successor),
                src: self.src,
                dst: self.dst,
                step: self.step,
                previous_step: self.previous_step,
                permutation_step: link.previous.unwrap_or(self.step),
                mode: self.mode as u32,
                length: self.length as u32,
                count: self.count as u32,
                reuse_previous: u32::from(link.previous.is_some()),
                reuse_next: u32::from(link.feeds_next),
                previous: self.previous,
                output: self.output,
                ..Default::default()
            };
            r.input.copy_from_slice(&self.input[..17]);
            for (i, e) in self.effects[..self.count].iter().enumerate() {
                r.source[i] = e.before;
            }
            for (i, e) in self.effects[self.count..].iter().enumerate() {
                r.store_before[i] = e.before;
                r.store_after[i] = e.after;
            }
            Ok(r)
        }

        pub fn effects(&self) -> &[CellEffect] {
            &self.effects
        }

        pub fn owned_bytes(&self) -> usize {
            self.effects.capacity() * size_of::<CellEffect>()
        }

        pub fn permutation(&self) -> KeccakPermRecord {
            KeccakPermRecord { step: self.step, addr: 0, state_in: self.input }
        }

        fn populate(
            &self,
            row: &mut Row<F>,
            link: SpongeLink,
            bytes: &mut ByteCounts,
        ) -> Result<(), &'static str> {
            let (closed, differs, delta) = self.order(link)?;
            row.closed = closed.map(F::from_canonical_u16);
            row.has_successor = F::from_bool(link.has_successor);
            if differs < closed.len() {
                row.differs[differs] = F::one();
                row.delta = F::from_canonical_u16(delta);
                bytes.add_u16_range_check(delta);
            }
            row.active = F::one();
            row.step = limbs(u64::from(self.step));
            row.previous_step = limbs(u64::from(self.previous_step));
            row.permutation_step = limbs(u64::from(link.previous.unwrap_or(self.step)));
            row.reuse_previous = F::from_bool(link.previous.is_some());
            row.reuse_next = F::from_bool(link.feeds_next);
            let continuing = self.mode == 2 || self.mode == 3;
            let more = self.mode == 1 || self.mode == 2;
            for (prev, field) in [
                (link.previous, &mut row.reuse_difference_lo),
                (continuing.then_some(self.previous_step), &mut row.difference_lo),
            ] {
                if let Some(prev) = prev {
                    let diff = self
                        .step
                        .checked_sub(prev)
                        .and_then(|d| d.checked_sub(1))
                        .ok_or("unordered sponge steps")?;
                    *field = F::from_canonical_u16(diff as u16);
                    bytes.add_u16_range_check(diff as u16);
                    bytes.add_u16_range_check((diff >> 16) as u16);
                }
            }
            row.modes[self.mode] = F::one();
            row.source_arg = limbs(self.src);
            if self.length != 0 {
                let align = (self.src % 8) as usize;
                row.src.fill(self.src & !7, bytes);
                row.align[align] = F::one();
                let tail = 8 * self.count - self.length - align;
                row.tail_bits = core::array::from_fn(|i| F::from_bool(tail & (1 << i) != 0));
                row.cells[..self.count].fill(F::one());
                row.message[..self.length].fill(F::one());
            }
            for (out, effect) in row.source.iter_mut().zip(&self.effects[..self.count]) {
                let raw = effect.before.to_le_bytes();
                *out = raw.map(F::from_canonical_u8);
                bytes.add_u8_range_checks(&raw);
            }
            for (i, (previous, input)) in
                row.previous_rate.iter_mut().zip(&mut row.input).enumerate()
            {
                let left = self.previous[i].to_le_bytes();
                let right = self.input[i].to_le_bytes();
                *previous = left.map(F::from_canonical_u8);
                *input = right.map(F::from_canonical_u8);
                for j in 0..8 {
                    let byte = left[j] ^ right[j];
                    row.block[8 * i + j] = F::from_canonical_u8(byte);
                    bytes.add_byte_lookup_event(ByteLookupEvent {
                        opcode: ByteOpcode::XOR,
                        a1: u16::from(right[j]),
                        a2: 0,
                        b: left[j],
                        c: byte,
                    });
                }
            }
            row.previous_capacity = core::array::from_fn(|i| limbs(self.previous[i + 17]));
            row.output = self.output.map(|v| v.to_le_bytes().map(F::from_canonical_u8));
            row.token_after = limbs(if more { u64::from(self.step) } else { self.output[0] });
            let base = self.dst & !7;
            row.dst.fill(base, bytes);
            row.upper = F::from_bool(self.dst % 8 == 4);
            for (i, store) in row.writes.iter_mut().enumerate() {
                let address = (self.dst + 4 * i as u64) & !7;
                let delta = (address - base) as u16;
                let (_, c0) = (base as u16).overflowing_add(delta);
                let (_, c1) = ((base >> 16) as u16).overflowing_add(u16::from(c0));
                store.carry = [F::from_bool(c0), F::from_bool(c1)];
                if let Some(event) = self.effects.get(self.count + i) {
                    store.before = limbs(event.before);
                    store.after = limbs(event.after);
                }
                if i == 7 && more {
                    for j in 0..3 {
                        bytes.add_u16_range_check((address >> (16 * j)) as u16);
                    }
                }
            }
            for word in self.output {
                bytes.add_u8_range_checks(&word.to_le_bytes());
            }
            Ok(())
        }
    }

    /// Build the sponge trace and count its byte lookups.
    pub fn trace(
        calls: &[Call],
        links: Option<&SpongeLinks>,
    ) -> Result<(HostTrace, ByteCounts), &'static str> {
        trace_chunks(&[calls], links)
    }

    pub fn trace_chunks(
        chunks: &[&[Call]],
        links: Option<&SpongeLinks>,
    ) -> Result<(HostTrace, ByteCounts), &'static str> {
        let n = chunks.iter().map(|s| s.len()).sum::<usize>();
        let calls = chunks.iter().flat_map(|s| s.iter());
        if n == 0 || n > 1 << 19 {
            return Err("RV64 Keccak sponge trace height");
        }
        let mut bytes = ByteCounts::default();
        let mut main = vec![F::zero(); n.checked_mul(WIDTH).ok_or("Keccak sponge trace size")?];
        for (fields, call) in main.chunks_exact_mut(WIDTH).zip(calls) {
            let link = links.and_then(|map| map.get(&call.step)).copied().unwrap_or_default();
            call.populate(fields.borrow_mut(), link, &mut bytes)?;
        }
        Ok((
            CompressedMatrix::new(
                RowMajorMatrix::new(main, WIDTH),
                PaddingRow::Zero { width: WIDTH },
                n.next_power_of_two(),
            )
            .into(),
            bytes,
        ))
    }
}
