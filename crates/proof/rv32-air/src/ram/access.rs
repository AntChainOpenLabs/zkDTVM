//! The address-ordered access stream. The origin stream supplies every first
//! effect. The remaining effects are checked against the previous word state.

use super::*;
use ::protocol::bus::{BusTuple, RamEffectTuple};

pub use rv32::native_record::RAM_ACCESS_EVENTS_PER_ROW as EVENTS_PER_ROW;
pub const CUT: usize = 7;
pub const PUBLIC_WIDTH: usize = 2 * CUT;
pub const INITIAL_CUT: CutState = CutState {
    addr: 0,
    step: u32::MAX,
    site: u16::MAX,
    after: 0,
    has_prev: false,
    in_gap: false,
    upper: 0,
    has_import: false,
    accessed: false,
};

#[repr(C)]
#[derive(AlignedBorrow, Clone, Copy, Debug, Default)]
struct State<T> {
    addr: [T; 2],
    step: [T; 2],
    site: T,
    after: [T; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Event<T> {
    first: T,
    access: T,
    write: T,
    cmp: T,
    delta: T,
    before: [T; 2],
}

#[repr(C)]
#[derive(AlignedBorrow, Clone, Copy, Debug, Default)]
struct Row<T> {
    states: [State<T>; EVENTS_PER_ROW + 1],
    events: [Event<T>; EVENTS_PER_ROW],
    prev_active: T,
}

pub const WIDTH: usize = size_of::<Row<u8>>();
const STATE: usize = size_of::<State<u8>>();
const EVENT: usize = size_of::<Event<u8>>();
const LAST_EVENT: usize = offset_of!(Row<u8>, events) + (EVENTS_PER_ROW - 1) * EVENT;
const _: () = {
    assert!(STATE == CUT);
    assert!(EVENT == 7);
    assert!(WIDTH == 64);
};

macro_rules! adjacent {
    ($($i:literal),*) => {
        &[
            $(AdjacentRelation {
                outgoing: &[(EVENTS_PER_ROW * STATE + $i, 1)],
                incoming: &[($i, 1)],
                incoming_constant: 0,
                terminal_zero: false,
            },)*
            AdjacentRelation {
                outgoing: &[(LAST_EVENT + offset_of!(Event<u8>, first), 1),
                            (LAST_EVENT + offset_of!(Event<u8>, access), 1)],
                incoming: &[(offset_of!(Row<u8>, prev_active), 1)],
                incoming_constant: 0,
                terminal_zero: false,
            },
        ]
    };
}
pub const ADJACENT: &[AdjacentRelation] = adjacent!(0, 1, 2, 3, 4, 5, 6);

pub fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[..offset_of!(Row<u8>, events)].fill(2);
    for event in widths[offset_of!(Row<u8>, events)..offset_of!(Row<u8>, prev_active)]
        .chunks_exact_mut(EVENT)
    {
        event[offset_of!(Event<u8>, delta)..].fill(2);
    }
    widths
}

impl<T: Clone> State<T> {
    fn fields(&self) -> [T; CUT] {
        [
            self.addr[0].clone(),
            self.addr[1].clone(),
            self.step[0].clone(),
            self.step[1].clone(),
            self.site.clone(),
            self.after[0].clone(),
            self.after[1].clone(),
        ]
    }
}

impl State<Val> {
    fn from_cut(cut: CutState) -> Self {
        Self {
            addr: limbs_f(cut.addr),
            step: limbs_f(cut.step),
            site: Val::from_canonical_u16(cut.site),
            after: limbs_f(cut.after),
        }
    }
}

pub fn public_cuts(start: CutState, end: CutState) -> Vec<Val> {
    State::from_cut(start).fields().into_iter().chain(State::from_cut(end).fields()).collect()
}

pub fn padding_cut(end: CutState) -> Vec<Val> {
    let mut padding = vec![Val::zero(); WIDTH];
    let state = State::from_cut(end).fields();
    for target in padding[..offset_of!(Row<u8>, events)].chunks_exact_mut(STATE) {
        target.copy_from_slice(&state);
    }
    padding
}

pub(super) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let cols = b.main().to_vec();
    let row: &Row<AB::VarMaybeExt> = cols.as_slice().borrow();
    let one = AB::one_maybe();
    let zero = AB::zero_maybe();
    let mut previous = row.prev_active.clone();
    for (i, r) in row.events.iter().enumerate() {
        let p = &row.states[i];
        let n = &row.states[i + 1];
        let first = r.first.clone();
        let access = r.access.clone();
        let active = first.clone() + access.clone();
        let empty = one.clone() - active.clone();
        b.request_lookup_mux(
            &[
                (relations::Relation::RamFirst, first.clone()),
                (relations::Relation::RamEffect, access.clone()),
            ],
            RamEffectTuple {
                step: n.step.clone(),
                site: n.site.clone(),
                address: n.addr.clone(),
                operation: r.write.clone(),
                before: r.before.clone(),
                after: n.after.clone(),
            }
            .fields(),
            false,
        );
        let delta = b.lookup_denominator(
            c::<AB>(InteractionKind::Byte as u32),
            [
                c::<AB>(ByteOpcode::U16Range as u32),
                r.delta.clone(),
                zero.clone(),
                zero.clone(),
                zero.clone(),
            ],
        );
        b.byte_lookup_opcodes(delta, &[ByteOpcode::U16Range], active.clone(), true);
        for flag in [&first, &access, &active] {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        }
        b.assert_zero(active.clone() * (one.clone() - previous));

        let cmp = r.cmp.clone();
        b.assert_zero(cmp.clone() * (cmp.clone() - one.clone()) * (cmp.clone() - c::<AB>(2)));
        b.assert_zero(first.clone() * cmp.clone() * (cmp.clone() - one.clone()));
        strict_address(b, &p.addr, &n.addr, first.clone(), &cmp, &r.delta);
        strict_time(b, &p.step, &n.step, &p.site, &n.site, access.clone(), cmp, &r.delta);

        let write = r.write.clone();
        b.assert_zero(write.clone() * (write.clone() - one.clone()) * (write.clone() - c::<AB>(2)));
        b.assert_zero((one.clone() - access.clone()) * write.clone());
        b.assert_zero(empty.clone() * (n.site.clone() - p.site.clone()));
        let half: AB::VarMaybeExt = AB::F::from_canonical_u32(2).inverse().into();
        let full = half * write.clone() * (write.clone() - one.clone());
        let access_full = access.clone() * full.clone();
        let read = access.clone() * (one.clone() - write + full);
        for limb in 0..2 {
            b.assert_zero(
                (one.clone() - first.clone()) * (n.addr[limb].clone() - p.addr[limb].clone()),
            );
            b.assert_zero(empty.clone() * (n.step[limb].clone() - p.step[limb].clone()));
            b.assert_zero(empty.clone() * (n.after[limb].clone() - p.after[limb].clone()));
            b.assert_zero((first.clone() + empty.clone()) * r.before[limb].clone());
            b.assert_zero(read.clone() * (n.after[limb].clone() - r.before[limb].clone()));
            b.assert_zero(access_full.clone() * r.before[limb].clone());
            b.assert_zero(
                (access.clone() - access_full.clone())
                    * (r.before[limb].clone() - p.after[limb].clone()),
            );
        }
        previous = active;
    }
    let first = b.is_first_row();
    let last = b.is_last_row();
    b.assert_zero(first.clone() * (row.prev_active.clone() - one));
    let public = b.public().to_vec();
    for (cut, selector, state) in
        [(0, first, &row.states[0]), (CUT, last, &row.states[EVENTS_PER_ROW])]
    {
        for (offset, value) in state.fields().into_iter().enumerate() {
            let expected: AB::VarMaybeExt = public[cut + offset].clone().into();
            b.assert_zero(selector.clone() * (value - expected));
        }
    }
}

pub(super) fn fill(
    row: &mut [Val],
    slots: &[(AccessFact, CutState, CutState)],
    bytes: &mut impl ByteRecord,
) {
    let row: &mut Row<Val> = row.borrow_mut();
    row.prev_active = Val::one();
    row.states[0] = State::from_cut(slots[0].1);
    row.states[1..].fill(State::from_cut(slots.last().unwrap().2));
    for (i, &(fact, before, after)) in slots.iter().enumerate() {
        row.states[i + 1] = State::from_cut(after);
        let dest = &mut row.events[i];
        match fact {
            AccessFact::First(_) => {
                dest.first = Val::one();
                (dest.cmp, dest.delta) = address_diff(before.addr, after.addr, bytes);
            }
            AccessFact::Later(effect) => {
                dest.access = Val::one();
                dest.write = Val::from_canonical_u8(effect.write_kind as u8);
                dest.before = limbs_f(effect.before);
                (dest.cmp, dest.delta) = if before.step == after.step {
                    (Val::from_canonical_u8(2), range16(after.site - before.site - 1, bytes))
                } else {
                    address_diff(before.step, after.step, bytes)
                };
            }
        }
    }
}
