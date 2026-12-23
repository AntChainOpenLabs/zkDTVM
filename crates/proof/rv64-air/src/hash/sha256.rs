//! Constraint specification
//! A 32-bit SHA word selects one half of an aligned 64-bit RAM cell.
//! Writes preserve the other half. The SHA schedule and round equations
//! operate on the selected words, independently of their cell positions.

mod writer;
use super::{c, Kernel, Kind, F, SHA_EXTEND_ACCESS_DELTAS};
use crate::{
    bytes::air::{slice_u16_range_lookup, slice_u16_range_precompute_lc},
    gadgets::compact::{add_n_without_result_gate_constraints, CompactWord},
    numeric::{receive, send_cell},
    precompiles::sha256::{
        compress::{compress_air, ShaCompressCols, NUM_SHA_COMPRESS_COLS},
        extend::{extend_air, ShaExtendCols, NUM_SHA_EXTEND_COLS},
    },
    ram::CellEffect,
    relations::Relation,
};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_field::AbstractField;
use prover_core::ir::air::NativeAirBuilder;
use rv64::native_record::WriteKind;
pub use writer::{trace_chunks, Call};

#[derive(AlignedBorrow)]
#[repr(C)]
struct Header<T> {
    active: T,
    step: [T; 2],
    schedule: [T; 3],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Read<T> {
    upper_half: T,
    carry: [T; 2],
    cell: [T; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Write<T> {
    read: Read<T>,
    after: [T; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct ReadSlot<T> {
    carry: [T; 2],
    cell: [T; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct BoundaryRead<T> {
    carry: [T; 2],
    neighbor: [T; 2],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Update<T> {
    before: [T; 4],
    after: [T; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct WriteSlot<T> {
    carry: [T; 2],
    update: Update<T>,
}

impl<T: Clone> ReadSlot<T> {
    fn with_half(&self, upper_half: T) -> Read<T> {
        Read { upper_half, carry: self.carry.clone(), cell: self.cell.clone() }
    }
}

impl<T: Clone> Update<T> {
    fn at(&self, upper_half: T, carry: [T; 2]) -> Write<T> {
        Write {
            read: Read { upper_half, carry, cell: self.before.clone() },
            after: self.after.clone(),
        }
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct CompressController<T> {
    header: Header<T>,
    state_pointer: [T; 3],
    initial: [[T; 2]; 8],
    working: [[T; 2]; 8],
    result: [[T; 2]; 8],
    upper_half: T,
    first: Update<T>,
    rest: [WriteSlot<T>; 7],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct ExtendMemory<T> {
    pointer_upper: [T; 2],
    upper_half: T,
    reads: [ReadSlot<T>; 2],
    boundaries: [BoundaryRead<T>; 2],
    write: WriteSlot<T>,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct CompressMemory<T> {
    pointer_upper: [T; 2],
    read: Read<T>,
}

pub(super) fn width(k: Kernel) -> usize {
    match k.kind {
        Kind::ShaCompress if k.controller => size_of::<CompressController<u8>>(),
        Kind::ShaCompress => NUM_SHA_COMPRESS_COLS + size_of::<CompressMemory<u8>>(),
        Kind::ShaExtend if k.controller => size_of::<Header<u8>>(),
        Kind::ShaExtend => NUM_SHA_EXTEND_COLS + size_of::<ExtendMemory<u8>>(),
        Kind::Keccak => unreachable!(),
    }
}
fn boolean<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt) {
    b.assert_zero(v.clone() * (v - AB::one_maybe()));
}

fn cell_address<AB: NativeAirBuilder>(
    b: &mut AB,
    base: &[AB::VarMaybeExt; 3],
    word: AB::VarMaybeExt,
    upper_half: AB::VarMaybeExt,
    carry: &[AB::VarMaybeExt; 2],
) -> [AB::VarMaybeExt; 3] {
    for bit in carry {
        boolean(b, bit.clone());
    }
    // The RAM chain certifies 8B alignment and all three canonical address limbs.
    [
        base[0].clone() + c::<AB>(4) * (word - upper_half) - c::<AB>(65536) * carry[0].clone(),
        base[1].clone() + carry[0].clone() - c::<AB>(65536) * carry[1].clone(),
        base[2].clone() + carry[1].clone(),
    ]
}

impl<T: AbstractField> Read<T> {
    fn select<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, word: &[T; 2]) {
        for (i, limb) in word.iter().enumerate() {
            b.assert_eq(
                limb.clone(),
                self.cell[i].clone()
                    + self.upper_half.clone() * (self.cell[i + 2].clone() - self.cell[i].clone()),
            );
        }
    }

    fn emit<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        h: &Header<T>,
        site: T,
        index: T,
        word: &[T; 2],
    ) {
        self.select(b, word);
        let address = cell_address(b, &h.schedule, index, self.upper_half.clone(), &self.carry);
        send_cell(
            b,
            h.step.clone(),
            site,
            address,
            WriteKind::Read,
            self.cell.clone(),
            self.cell.clone(),
            h.active.clone(),
        );
    }
}
impl<T: AbstractField> Write<T> {
    fn emit<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        h: &Header<T>,
        ptr: &[T; 3],
        site: T,
        index: T,
        word: &[T; 2],
    ) {
        for (i, limb) in word.iter().enumerate() {
            // Replace the selected word while forwarding the sibling unchanged.
            for (col, selected) in [
                (i, AB::one_maybe() - self.read.upper_half.clone()),
                (2 + i, self.read.upper_half.clone()),
            ] {
                let old = self.read.cell[col].clone();
                b.assert_eq(self.after[col].clone(), old.clone() + selected * (limb.clone() - old));
            }
        }
        let address = cell_address(b, ptr, index, self.read.upper_half.clone(), &self.read.carry);
        send_cell(
            b,
            h.step.clone(),
            site,
            address,
            WriteKind::SubWrite,
            self.read.cell.clone(),
            self.after.clone(),
            h.active.clone(),
        );
    }
}

fn link<AB: NativeAirBuilder>(
    b: &mut AB,
    kind: Kind,
    h: &Header<AB::VarMaybeExt>,
    round: AB::VarMaybeExt,
    state: impl IntoIterator<Item = AB::VarMaybeExt>,
    send: bool,
) {
    let tag = match kind {
        Kind::ShaExtend => Relation::ShaExtendRound,
        Kind::ShaCompress => Relation::ShaCompressRound,
        Kind::Keccak => unreachable!(),
    };
    let key = h.step.iter().chain(&h.schedule).cloned().chain([round]).chain(state);
    b.request_lookup(c::<AB>(tag as u32), key, h.active.clone(), send);
}
fn numeric<AB: NativeAirBuilder>(
    b: &mut AB,
    kind: Kind,
    h: &Header<AB::VarMaybeExt>,
    second: [AB::VarMaybeExt; 3],
) {
    boolean(b, h.active.clone());
    let register = |[lo, mid, hi]: [AB::VarMaybeExt; 3]| [lo, mid, hi, AB::zero_maybe()];
    receive(
        b,
        h.step.clone(),
        kind.code(),
        AB::zero_maybe(),
        register(h.schedule.clone()),
        register(second),
        h.active.clone(),
    );
}
fn check_word<AB: NativeAirBuilder>(
    b: &mut AB,
    word: &[AB::VarMaybeExt; 2],
    active: AB::VarMaybeExt,
) {
    slice_u16_range_precompute_lc(b, word);
    slice_u16_range_lookup(b, active, 2);
}

pub(super) fn build<AB: NativeAirBuilder<F = F>>(k: Kernel, b: &mut AB) {
    let main = b.main().to_vec();
    assert_eq!(main.len(), width(k));
    match (k.kind, k.controller) {
        (Kind::ShaExtend, true) => {
            let h: &Header<_> = main.as_slice().borrow();
            numeric(b, k.kind, h, core::array::from_fn(|_| AB::zero_maybe()));
            link(b, k.kind, h, c::<AB>(16), [], true);
            link(b, k.kind, h, c::<AB>(64), [], false);
        }
        (Kind::ShaCompress, true) => {
            let r: &CompressController<_> = main.as_slice().borrow();
            boolean(b, r.upper_half.clone());
            let h = &r.header;
            numeric(b, k.kind, h, r.state_pointer.clone());
            link(b, k.kind, h, c::<AB>(0), r.initial.iter().flatten().cloned(), true);
            link(b, k.kind, h, c::<AB>(64), r.working.iter().flatten().cloned(), false);
            for i in 0..8 {
                let half = if i % 2 == 0 {
                    r.upper_half.clone()
                } else {
                    AB::one_maybe() - r.upper_half.clone()
                };
                let w = if i == 0 {
                    r.first.at(half, [AB::zero_maybe(), AB::zero_maybe()])
                } else {
                    let slot = &r.rest[i - 1];
                    slot.update.at(half, slot.carry.clone())
                };
                w.read.select(b, &r.initial[i]);
                w.emit(
                    b,
                    h,
                    &r.state_pointer,
                    c::<AB>((64 + i) as u32),
                    c::<AB>(i as u32),
                    &r.result[i],
                );
                check_word(b, &r.result[i], h.active.clone());
                add_n_without_result_gate_constraints(
                    b,
                    &[CompactWord(r.initial[i].clone()), CompactWord(r.working[i].clone())],
                    CompactWord(r.result[i].clone()),
                    h.active.clone(),
                );
            }
        }
        (Kind::ShaExtend, false) => {
            let (core, tail) = main.split_at(NUM_SHA_EXTEND_COLS);
            let r: &ShaExtendCols<_> = core.borrow();
            let m: &ExtendMemory<_> = tail.borrow();
            let h = Header {
                active: r.is_real.clone(),
                step: [r.step_lo.clone(), r.step_hi.clone()],
                schedule: [r.w_ptr.clone(), m.pointer_upper[0].clone(), m.pointer_upper[1].clone()],
            };
            link(b, k.kind, &h, r.i.clone(), [], false);
            link(b, k.kind, &h, r.i.clone() + AB::one_maybe(), [], true);
            // Two bytes whose sum is 47 cannot wrap the base field.
            crate::bytes::air::u8_range_pair_precompute_lc(
                b,
                r.i.clone() - c::<AB>(16),
                c::<AB>(63) - r.i.clone(),
            );
            b.send(h.active.clone());
            let base_site = (r.i.clone() - c::<AB>(16)) * c::<AB>(5);
            boolean(b, m.upper_half.clone());
            b.assert_zero(m.upper_half.clone() * (AB::one_maybe() - h.active.clone()));
            let a = &r.w_i_minus_16.0;
            let next = &r.w_i_minus_15.0;
            // Site 0 reads W[i-15] and Site 2 reads W[i-16]. Site 1 is read-only.
            // When W[i-16] starts at a cell boundary, Site 0 authenticates both words.
            for (site, delta) in SHA_EXTEND_ACCESS_DELTAS[..4].iter().copied().enumerate() {
                let half = if delta % 2 == 0 {
                    m.upper_half.clone()
                } else {
                    AB::one_maybe() - m.upper_half.clone()
                };
                let index = r.i.clone() - c::<AB>(delta as u32);
                let id = base_site.clone() + c::<AB>(site as u32);
                if site % 2 == 1 {
                    let word = if site == 1 { &r.w_i_minus_2.0 } else { &r.w_i_minus_7.0 };
                    m.reads[site / 2].with_half(half).emit(b, &h, id, index, word);
                    continue;
                }
                let edge = &m.boundaries[site / 2];
                let address = cell_address(b, &h.schedule, index, half, &edge.carry);
                let mut read = |low: &[AB::VarMaybeExt; 2], high: &[AB::VarMaybeExt; 2], weight| {
                    let cell = [low[0].clone(), low[1].clone(), high[0].clone(), high[1].clone()];
                    send_cell(
                        b,
                        h.step.clone(),
                        id.clone(),
                        address.clone(),
                        WriteKind::Read,
                        cell.clone(),
                        cell,
                        weight,
                    );
                };
                if site == 0 {
                    read(a, next, h.active.clone() - m.upper_half.clone());
                    read(next, &edge.neighbor, m.upper_half.clone());
                } else {
                    read(&edge.neighbor, a, m.upper_half.clone());
                }
            }
            m.write.update.at(m.upper_half.clone(), m.write.carry.clone()).emit(
                b,
                &h,
                &h.schedule,
                base_site + c::<AB>(4),
                r.i.clone(),
                &r.w_i.0,
            );
            check_word(b, &r.w_i.0, h.active.clone());

            extend_air::precompute_computation(b, r);
            extend_air::lookup_computation(b, h.active);
            extend_air::ShaExtendAir.eval(b, core);
        }
        (Kind::ShaCompress, false) => {
            let (core, tail) = main.split_at(NUM_SHA_COMPRESS_COLS);
            let r: &ShaCompressCols<_> = core.borrow();
            let m: &CompressMemory<_> = tail.borrow();
            let h = Header {
                active: r.is_real.clone(),
                step: [r.step_lo.clone(), r.step_hi.clone()],
                schedule: [r.w_ptr.clone(), m.pointer_upper[0].clone(), m.pointer_upper[1].clone()],
            };
            let i = compress_air::round_index::<AB>(core);
            for (send, round, state) in [
                (false, i.clone(), [&r.a, &r.b, &r.c, &r.d, &r.e, &r.f, &r.g, &r.h]),
                (
                    true,
                    i.clone() + AB::one_maybe(),
                    [&r.next_a.value, &r.a, &r.b, &r.c, &r.d_add_temp1.value, &r.e, &r.f, &r.g],
                ),
            ] {
                link(b, k.kind, &h, round, state.into_iter().flat_map(|w| w.0.clone()), send);
            }
            boolean(b, m.read.upper_half.clone());
            m.read.emit(b, &h, i.clone(), i, &r.w.0);
            check_word(b, &r.w.0, h.active.clone());

            compress_air::precompute_computation(b, r);
            compress_air::lookup_computation(b, h.active);
            compress_air::ShaCompressAir.eval(b, core);
        }
        _ => unreachable!(),
    }
}
