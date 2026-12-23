//! The address-ordered access stream. The origin stream supplies every first
//! effect. Later accesses are checked against the preceding cell value.

use super::*;
use ::protocol::bus::{BusTuple, RamEffectTuple};

pub use rv64::native_record::RAM_ACCESS_EVENTS_PER_ROW as EVENTS_PER_ROW;
pub const CUT: usize = 10;
pub const CLOCK: core::ops::Range<usize> = 3..6;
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
    addr: [T; 3],
    step: [T; 2],
    site: T,
    after: [T; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Event<T> {
    first: T,
    access: T,
    write: T,
    cmp: T,
    delta: T,
    before: [T; 4],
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
    assert!(EVENT == 9);
    assert!(WIDTH == 87);
    assert!(CUT == prover_core::schema::range::MEMORY_END_WIDTH);
    assert!(offset_of!(State<u8>, step) == CLOCK.start);
    assert!(offset_of!(State<u8>, after) == CLOCK.end);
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
pub const ADJACENT: &[AdjacentRelation] = adjacent!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9);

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
            self.addr[2].clone(),
            self.step[0].clone(),
            self.step[1].clone(),
            self.site.clone(),
            self.after[0].clone(),
            self.after[1].clone(),
            self.after[2].clone(),
            self.after[3].clone(),
        ]
    }
}

impl State<Val> {
    fn from_cut(cut: CutState) -> Self {
        Self {
            addr: limbs_f(cut.addr),
            step: limbs_f(cut.step.into()),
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
    let mut holes = zero.clone();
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
        b.byte_lookup_opcodes(delta, &[ByteOpcode::U16Range], access.clone(), true);
        for flag in [&first, &access, &active] {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        }
        let hole = active.clone() * (one.clone() - previous);
        if i == 0 {
            b.assert_zero(hole);
        } else {
            holes += hole;
        }

        // RamOrigin authenticates strict address order. The first slot for
        // each address must follow the exact predecessor in its RamFirst key.
        // Only later accesses compare clocks. q=0,1,2 selects hi,lo,site.
        let q = r.cmp.clone();
        let half: AB::VarMaybeExt = AB::F::from_canonical_u32(2).inverse().into();
        let pair = q.clone() * (q.clone() - access.clone());
        b.assert_zero(pair.clone() * (q.clone() - access.clone() - access.clone()));
        let hi = n.step[1].clone() - p.step[1].clone();
        let lo = n.step[0].clone() - p.step[0].clone();
        let site = n.site.clone() - p.site.clone();
        let two = half.clone() * pair;
        // Inactive slots have q=two=0; first slots also have empty=0.
        b.assert_zero((q.clone() + empty.clone()) * hi.clone());
        b.assert_zero((two.clone() + empty.clone()) * lo.clone());
        b.assert_zero(
            r.delta.clone() + access.clone() * (one.clone() - hi) - q * lo - two * site.clone(),
        );

        let write = r.write.clone();
        let pair = write.clone() * (write.clone() - access.clone());
        b.assert_zero(pair.clone() * (write.clone() - access.clone() - access.clone()));
        b.assert_zero(empty.clone() * site);
        let full = half * pair;
        // first/access are disjoint, and non-access rows have w=0. For
        // empty/first/read/partial/full the coefficient pairs are respectively
        // (0,1), (0,0), (1,1), (1,0), (0,0).
        let needs_old = access.clone() - full.clone();
        let unchanged = one.clone() - first.clone() - write + full;
        for limb in 0..3 {
            b.assert_zero(
                (one.clone() - first.clone()) * (n.addr[limb].clone() - p.addr[limb].clone()),
            );
        }
        for limb in 0..4 {
            let mut expected = needs_old.clone() * p.after[limb].clone();
            if limb < 3 {
                expected += first.clone() * p.addr[limb].clone();
            }
            b.assert_zero(r.before[limb].clone() - expected);
            b.assert_zero(unchanged.clone() * (n.after[limb].clone() - p.after[limb].clone()));
        }
        previous = active;
    }
    // Only sums products of flags checked inside this row.
    b.assert_zero(holes);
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
                dest.before = limbs_f(before.addr);
            }
            AccessFact::Later(effect) => {
                dest.access = Val::one();
                dest.write = Val::from_canonical_u8(effect.write_kind as u8);
                dest.before = limbs_f(effect.before);
                let clock = |s: CutState| (u64::from(s.step) << 16) | u64::from(s.site);
                let ([hi, mid], delta) = address_diff(clock(before), clock(after), bytes);
                dest.cmp = hi + mid;
                dest.delta = delta;
            }
        }
    }
}
