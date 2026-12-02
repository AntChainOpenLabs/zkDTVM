//! Address-ordered RAM access and its separately authenticated provenance.
//!
//! Each new address is strictly increasing. A dynamic gap authenticates its
//! lower bound on entry and its upper bound on exit. Import and access rows
//! use the address state carried across both rows and shards.
//!
//! Constraint specification
//! Rows group chronological RAM events in canonical address order.
//! The address limbs encode an aligned field-independent byte address.
//! First accesses bind the image, an authorized hint import, or the implicit zero origin.
//! Every later access consumes the previous state of the same address.
//! Reads preserve the word and writes publish the updated word.
//! Step and site order distinguish every access within an instruction.
//! Range checks bound differences used to prove strictly increasing order.
//! Each event balances against the producer that owns its semantic effect.
//! The public cuts carry the pending address and word between units.

use ::protocol::chip::{ChipIdentity, HartChip};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};

use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use protocol::InteractionKind;
use prover_core::KoalaBear;
use prover_core::{
    engine::{
        global_rows::AdjacentRelation,
        trace::{CompressedMatrix, PaddingRow},
    },
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
};
pub use rv32::native_record::WriteKind;
use rv32::{
    byte::{ByteCounts, ByteLookupEvent, ByteRecord},
    native_record::{RamCutRecord, RamEffectRecord},
    ByteOpcode,
};

use crate::relations;

pub mod access;

type Val = KoalaBear;

pub const NAME: &str = "SortedRam";
pub const ORIGIN_NAME: &str = "RamOrigin";
pub const LOG_CAPACITY: usize = 23;
// HINT_READ takes effect after all ordinary RAM sites at its clock tick.
const IMPORT_SITE: u16 = 256;

/// State carried across adjacent rows and across shard boundaries.
pub const START_CUT: usize = 0;
pub const END_CUT: usize = CUT_WIDTH;
pub const PUBLIC_WIDTH: usize = 2 * CUT_WIDTH;

/// Single RAM access effect emitted by `Cpu` or any direct precompile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Effect {
    pub address: u32,
    pub step: u32,
    pub site: u16,
    pub write_kind: WriteKind,
    pub before: u32,
    pub after: u32,
}

impl Effect {
    pub fn compact(self) -> Result<(usize, RamEffectRecord), &'static str> {
        let site = u8::try_from(self.site).map_err(|_| "native RAM site exceeds record width")?;
        RamEffectRecord::new(
            self.address,
            self.step,
            site,
            self.write_kind,
            self.before,
            self.after,
        )
        .ok_or("native RAM address cannot be encoded")
    }

    pub fn from_record(bucket: usize, record: RamEffectRecord) -> Self {
        Self {
            address: record.address(bucket),
            step: record.step(),
            site: u16::from(record.site()),
            write_kind: record.write_kind(),
            before: record.before(),
            after: record.after(),
        }
    }
}

/// Trusted Image dictionary entry (either a static point or a dynamic gap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageEntry {
    pub is_gap: bool,
    pub lower: u32,
    pub upper: u32,
    pub value: u32,
}

/// High-level row fact fed into `Record::trace` after global `(addr, step, site)` sorting.
#[derive(Clone, Copy, Debug)]
pub enum RowFact {
    Init { address: u32, entry: ImageEntry, image_reuse: bool },
    GapExit,
    Import { address: u32, step: u32, value: u32 },
    Access(Effect),
}

#[derive(Clone, Copy, Debug)]
pub enum OriginFact {
    First { init: RowFact, effect: RowFact },
    GapExit,
}

#[derive(Clone, Copy, Debug)]
pub enum AccessFact {
    First(CutState),
    Later(Effect),
}

/// Snapshot of the running per-address state between rows / shards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutState {
    pub has_prev: bool,
    pub addr: u32,
    pub step: u32,
    pub site: u16,
    pub after: u32,
    pub in_gap: bool,
    /// In an open gap, the Image upper bound. Outside a gap, 1 marks an
    /// open static point and 0 marks the initial state or a closed gap.
    pub upper: u32,
    pub has_import: bool,
    pub accessed: bool,
}

impl From<RamCutRecord> for CutState {
    fn from(cut: RamCutRecord) -> Self {
        Self {
            has_prev: cut.flags & RamCutRecord::HAS_PREV != 0,
            addr: cut.addr,
            step: cut.step,
            site: cut.site as u16,
            after: cut.after,
            in_gap: cut.flags & RamCutRecord::IN_GAP != 0,
            upper: cut.upper,
            has_import: cut.flags & RamCutRecord::HAS_IMPORT != 0,
            accessed: cut.flags & RamCutRecord::ACCESSED != 0,
        }
    }
}

fn limbs_u16(w: u32) -> [u16; 2] {
    [w as u16, (w >> 16) as u16]
}

fn limbs_f<F: AbstractField>(w: u32) -> [F; 2] {
    limbs_u16(w).map(F::from_canonical_u16)
}

/// The origin cuts carry only address and authenticated Image coverage.
#[repr(C)]
#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
pub struct OriginState<T> {
    addr: [T; 2],
    in_gap: T,
    upper: [T; 2],
}

pub const CUT_WIDTH: usize = size_of::<OriginState<u8>>();
pub const ORIGIN_IN_GAP: usize = offset_of!(OriginState<u8>, in_gap);
const _: () = assert!(CUT_WIDTH == 5);

impl<T: Clone> OriginState<T> {
    fn fields(&self) -> [T; CUT_WIDTH] {
        [
            self.addr[0].clone(),
            self.addr[1].clone(),
            self.in_gap.clone(),
            self.upper[0].clone(),
            self.upper[1].clone(),
        ]
    }
}

impl OriginState<Val> {
    fn from_cut(cut: CutState) -> Self {
        let upper = if !cut.in_gap && cut.upper != 0 { cut.addr } else { cut.upper };
        Self { addr: limbs_f(cut.addr), in_gap: Val::from_bool(cut.in_gap), upper: limbs_f(upper) }
    }
}

#[derive(Default, Debug, Clone, Copy)]
#[repr(C)]
struct OriginEvent<T> {
    static_init: T,
    gap_enter: T,
    gap_reuse: T,
    gap_exit: T,
    import: T,
    write: T,
    cmp: T,
    cmp_lower: T,
    lower: [T; 2],
    initial: [T; 2],
    before: [T; 2],
    after: [T; 2],
    step: [T; 2],
    site: T,
    byte_a: T,
    byte_b: T,
    byte_c: T,
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
struct Row<T> {
    before: OriginState<T>,
    after: OriginState<T>,
    event: OriginEvent<T>,
}

pub const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 32);

macro_rules! adjacent {
    ($($i:literal),*) => {
        &[$(AdjacentRelation {
            outgoing: &[(CUT_WIDTH + $i, 1)],
            incoming: &[($i, 1)],
            incoming_constant: 0,
            terminal_zero: false,
        },)*]
    };
}
pub const ADJACENT: &[AdjacentRelation] = adjacent!(0, 1, 2, 3, 4);

pub fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    for state in widths[..2 * CUT_WIDTH].chunks_exact_mut(CUT_WIDTH) {
        state[..2].fill(2);
        state[3..].fill(2);
    }
    widths[2 * CUT_WIDTH + offset_of!(OriginEvent<u8>, lower)..].fill(2);
    widths
}

pub fn public_cuts(start: CutState, end: CutState) -> Vec<Val> {
    OriginState::from_cut(start)
        .fields()
        .into_iter()
        .chain(OriginState::from_cut(end).fields())
        .collect()
}

pub fn padding_cut(end: CutState) -> Vec<Val> {
    let mut padding = vec![Val::zero(); WIDTH];
    let state = OriginState::from_cut(end).fields();
    padding[..CUT_WIDTH].copy_from_slice(&state);
    padding[CUT_WIDTH..2 * CUT_WIDTH].copy_from_slice(&state);
    padding
}

#[derive(Clone, Copy, Debug)]
pub struct Air {
    pub log_capacity: usize,
    pub origin: bool,
}

impl Default for Air {
    fn default() -> Self {
        Self { log_capacity: LOG_CAPACITY, origin: false }
    }
}

impl Air {
    fn row_width(&self) -> usize {
        if self.origin {
            WIDTH
        } else {
            access::WIDTH
        }
    }
}

impl<F: Field> BaseAir<F> for Air {
    fn width(&self) -> usize {
        self.row_width()
    }
}

fn c<AB: NativeAirBuilder>(v: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(v).into()
}

impl<AB: NativeAirBuilder> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        self.row_width()
    }

    fn num_public_values(&self) -> usize {
        if self.origin {
            PUBLIC_WIDTH
        } else {
            access::PUBLIC_WIDTH
        }
    }

    fn required_max_beta_power(&self) -> usize {
        13
    }

    fn build(&self, b: &mut AB) {
        if !self.origin {
            access::build(b);
            return;
        }

        use ::protocol::bus::{BusTuple, RamEffectTuple};
        let columns = b.main().to_vec();
        let row: &Row<AB::VarMaybeExt> = columns.as_slice().borrow();
        let (p, n, r) = (&row.before, &row.after, &row.event);
        let zero = AB::zero_maybe();
        let one = AB::one_maybe();
        let image = r.static_init.clone() + r.gap_enter.clone();
        let init = image.clone() + r.gap_reuse.clone();
        let active = init.clone() + r.gap_exit.clone();
        let access = init.clone() - r.import.clone();
        b.request_lookup(
            c::<AB>(relations::Relation::Image as u32),
            RamEffectTuple {
                step: [r.gap_enter.clone(), zero.clone()],
                site: zero.clone(),
                address: r.lower.clone(),
                operation: zero.clone(),
                before: n.upper.clone(),
                after: r.initial.clone(),
            }
            .fields(),
            image.clone(),
            true,
        );
        b.request_lookup_mux(
            &[
                (relations::Relation::RamEffect, access.clone()),
                (relations::Relation::HintImport, r.import.clone()),
            ],
            RamEffectTuple {
                step: r.step.clone(),
                site: r.site.clone() - c::<AB>(IMPORT_SITE.into()) * r.import.clone(),
                address: n.addr.clone(),
                operation: r.write.clone() + c::<AB>(3) * r.import.clone(),
                before: r.before.clone(),
                after: r.after.clone(),
            }
            .fields(),
            false,
        );
        b.request_lookup(
            c::<AB>(relations::Relation::RamFirst as u32),
            RamEffectTuple {
                step: r.step.clone(),
                site: r.site.clone(),
                address: n.addr.clone(),
                operation: zero.clone(),
                before: [zero.clone(), zero.clone()],
                after: r.after.clone(),
            }
            .fields(),
            init.clone(),
            true,
        );
        let byte = c::<AB>(InteractionKind::Byte as u32);
        let u16_range = c::<AB>(ByteOpcode::U16Range as u32);
        let bit_range = c::<AB>(ByteOpcode::BitRange as u32);
        let delta = b.lookup_denominator(
            byte.clone(),
            [u16_range.clone(), r.byte_a.clone(), zero.clone(), zero.clone(), zero.clone()],
        );
        b.byte_lookup_opcodes(delta, &[ByteOpcode::U16Range], active.clone(), true);
        let second = b.lookup_denominator(
            byte.clone(),
            [
                r.gap_enter.clone() * u16_range + r.gap_reuse.clone() * bit_range.clone(),
                r.byte_b.clone(),
                zero.clone(),
                r.gap_reuse.clone() * c::<AB>(14),
                zero.clone(),
            ],
        );
        let gap = r.gap_enter.clone() + r.gap_reuse.clone();
        b.byte_lookup_opcodes(
            second,
            &[ByteOpcode::U16Range, ByteOpcode::BitRange],
            gap.clone(),
            true,
        );
        let third = b.lookup_denominator(
            byte,
            [
                bit_range,
                r.byte_c.clone(),
                zero.clone(),
                r.gap_enter.clone() * c::<AB>(14) + r.gap_reuse.clone() * c::<AB>(15),
                zero,
            ],
        );
        b.byte_lookup_opcodes(third, &[ByteOpcode::BitRange], gap.clone(), true);

        for flag in [
            &r.static_init,
            &r.gap_enter,
            &r.gap_reuse,
            &r.gap_exit,
            &r.import,
            &active,
            &r.cmp,
            &r.cmp_lower,
            &p.in_gap,
            &n.in_gap,
        ] {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        }
        b.assert_zero(r.import.clone() * (one.clone() - gap.clone()));
        b.assert_zero(image.clone() * p.in_gap.clone());
        b.assert_zero(
            (r.gap_reuse.clone() + r.gap_exit.clone()) * (one.clone() - p.in_gap.clone()),
        );
        b.assert_eq(n.in_gap.clone(), p.in_gap.clone() + r.gap_enter.clone() - r.gap_exit.clone());
        strict_address(b, &p.addr, &n.addr, init.clone(), &r.cmp, &r.byte_a);
        strict_address(b, &p.addr, &p.upper, r.gap_exit.clone(), &r.cmp, &r.byte_a);
        strict_address(b, &r.lower, &n.addr, r.gap_enter.clone(), &r.cmp_lower, &r.byte_b);
        b.assert_zero(r.gap_enter.clone() * (n.addr[0].clone() - c::<AB>(4) * r.byte_c.clone()));
        b.assert_zero(r.gap_reuse.clone() * (n.addr[0].clone() - c::<AB>(4) * r.byte_b.clone()));
        b.assert_zero(r.gap_reuse.clone() * (n.addr[1].clone() - r.byte_c.clone()));

        let write = r.write.clone();
        b.assert_zero(write.clone() * (write.clone() - one.clone()) * (write.clone() - c::<AB>(2)));
        b.assert_zero(write.clone() * (one.clone() - access.clone()));
        b.assert_zero(r.import.clone() * (r.site.clone() - c::<AB>(IMPORT_SITE.into())));
        let half: AB::VarMaybeExt = AB::F::from_canonical_u32(2).inverse().into();
        let full = half * write.clone() * (write.clone() - one.clone());
        let read = access.clone() - write + full.clone();
        for limb in 0..2 {
            b.assert_zero(
                (one.clone() - init.clone()) * (n.addr[limb].clone() - p.addr[limb].clone()),
            );
            b.assert_zero(
                (one.clone() - image.clone() - r.gap_exit.clone())
                    * (n.upper[limb].clone() - p.upper[limb].clone()),
            );
            b.assert_zero(r.static_init.clone() * (r.lower[limb].clone() - n.addr[limb].clone()));
            b.assert_zero(r.static_init.clone() * (n.upper[limb].clone() - n.addr[limb].clone()));
            b.assert_zero(r.gap_exit.clone() * n.upper[limb].clone());
            b.assert_zero(gap.clone() * r.initial[limb].clone());
            b.assert_zero(read.clone() * (r.after[limb].clone() - r.before[limb].clone()));
            b.assert_zero((full.clone() + r.import.clone()) * r.before[limb].clone());
            b.assert_zero(
                (access.clone() - full.clone())
                    * (r.before[limb].clone() - r.initial[limb].clone()),
            );
        }
        let first = b.is_first_row();
        let last = b.is_last_row();
        let public = b.public().to_vec();
        for (cut, selector, state) in [(START_CUT, first, p), (END_CUT, last, n)] {
            for (field, value) in state.fields().into_iter().enumerate() {
                let expected: AB::VarMaybeExt = public[cut + field].clone().into();
                b.assert_zero(selector.clone() * (value - expected));
            }
        }
    }
}

fn strict_time<AB: NativeAirBuilder>(
    b: &mut AB,
    from: &[AB::VarMaybeExt; 2],
    to: &[AB::VarMaybeExt; 2],
    from_site: &AB::VarMaybeExt,
    to_site: &AB::VarMaybeExt,
    enabled: AB::VarMaybeExt,
    cmp: AB::VarMaybeExt,
    delta: &AB::VarMaybeExt,
) {
    let one = AB::one_maybe();
    let half: AB::VarMaybeExt = AB::F::from_canonical_u32(2).inverse().into();
    let lo_eq = half * cmp.clone() * (cmp.clone() - one.clone());
    let hi_eq = cmp - lo_eq.clone();
    b.assert_zero(enabled.clone() * hi_eq.clone() * (to[1].clone() - from[1].clone()));
    b.assert_zero(enabled.clone() * lo_eq.clone() * (to[0].clone() - from[0].clone()));
    let difference = (one.clone() - hi_eq.clone())
        * (to[1].clone() - from[1].clone() - one.clone())
        + (hi_eq - lo_eq.clone()) * (to[0].clone() - from[0].clone() - one.clone())
        + lo_eq * (to_site.clone() - from_site.clone() - one);
    b.assert_zero(enabled * (delta.clone() - difference));
}

fn strict_address<AB: NativeAirBuilder>(
    b: &mut AB,
    lower: &[AB::VarMaybeExt; 2],
    upper: &[AB::VarMaybeExt; 2],
    enabled: AB::VarMaybeExt,
    equal_high: &AB::VarMaybeExt,
    difference: &AB::VarMaybeExt,
) {
    let one = AB::one_maybe();
    b.assert_zero(enabled.clone() * equal_high.clone() * (upper[1].clone() - lower[1].clone()));
    let expected = equal_high.clone() * (upper[0].clone() - lower[0].clone() - one.clone())
        + (one.clone() - equal_high.clone()) * (upper[1].clone() - lower[1].clone() - one);
    b.assert_zero(enabled * (difference.clone() - expected));
}

/// Apply one `RowFact` to `CutState`, returning the post-row `CutState`.
pub fn step_cut(prev: CutState, fact: RowFact) -> Result<CutState, &'static str> {
    match fact {
        RowFact::Init { address, entry, image_reuse } => {
            if prev.has_prev && address <= prev.addr {
                return Err("SortedRam address not strictly increasing");
            }
            if image_reuse {
                if !prev.in_gap || !entry.is_gap || entry.upper != prev.upper {
                    return Err("SortedRam invalid gap reuse");
                }
            } else if prev.in_gap {
                return Err("SortedRam new Image entry before gap exit");
            }
            if entry.is_gap && !(entry.lower < address && address < entry.upper && address & 3 == 0)
            {
                return Err("SortedRam address outside Image gap");
            }
            Ok(CutState {
                has_prev: true,
                addr: address,
                after: if entry.is_gap { 0 } else { entry.value },
                in_gap: entry.is_gap,
                upper: if entry.is_gap { entry.upper } else { 1 },
                ..CutState::default()
            })
        }
        RowFact::GapExit => {
            if !prev.in_gap || prev.addr >= prev.upper {
                return Err("SortedRam invalid gap exit");
            }
            Ok(CutState { in_gap: false, upper: 0, ..prev })
        }
        RowFact::Import { address, step, value } => {
            if !prev.in_gap || prev.addr != address || prev.has_import || prev.accessed {
                return Err("RAM hint origin requires fresh memory");
            }
            Ok(CutState { step, site: IMPORT_SITE, after: value, has_import: true, ..prev })
        }
        RowFact::Access(effect) => {
            if prev.upper == 0 || prev.addr != effect.address {
                return Err("SortedRam invalid Access");
            }
            if (prev.accessed || prev.has_import)
                && (effect.step, effect.site) <= (prev.step, prev.site)
            {
                return Err("SortedRam access timestamp not strictly increasing");
            }
            Ok(CutState {
                step: effect.step,
                site: effect.site,
                after: effect.after,
                accessed: true,
                ..prev
            })
        }
    }
}

fn range16(value: u16, bytes: &mut impl ByteRecord) -> Val {
    bytes.add_byte_lookup_event(ByteLookupEvent {
        opcode: ByteOpcode::U16Range,
        a1: value,
        a2: 0,
        b: 0,
        c: 0,
    });
    Val::from_canonical_u16(value)
}

fn bit_range(value: u16, bits: u8, bytes: &mut impl ByteRecord) -> Val {
    bytes.add_bit_range_check(value, bits);
    Val::from_canonical_u16(value)
}

fn address_diff(lower: u32, upper: u32, bytes: &mut impl ByteRecord) -> (Val, Val) {
    let [lo, hi] = limbs_u16(lower);
    let [next_lo, next_hi] = limbs_u16(upper);
    let same_high = hi == next_hi;
    let delta = if same_high { next_lo - lo - 1 } else { next_hi - hi - 1 };
    (Val::from_bool(same_high), range16(delta, bytes))
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub public: Vec<Val>,
    pub start: CutState,
    pub end: CutState,
    pub bytes: ByteCounts,
}

impl Record {
    pub fn origin_end(start: CutState, fact: OriginFact) -> Result<CutState, &'static str> {
        match fact {
            OriginFact::First { init, effect } => step_cut(step_cut(start, init)?, effect),
            OriginFact::GapExit => step_cut(start, RowFact::GapExit),
        }
    }

    pub fn access_end(start: CutState, fact: AccessFact) -> Result<CutState, &'static str> {
        match fact {
            AccessFact::First(cut) => Ok(cut),
            AccessFact::Later(effect) => step_cut(start, RowFact::Access(effect)),
        }
    }

    pub fn origin(facts: &[OriginFact], start: CutState) -> Result<Self, &'static str> {
        let mut cuts = Vec::with_capacity(facts.len() + 1);
        cuts.push(start);
        for &fact in facts {
            cuts.push(Self::origin_end(*cuts.last().unwrap(), fact)?);
        }
        let end = *cuts.last().unwrap();
        Self::trace(
            facts.len(),
            WIDTH,
            start,
            end,
            public_cuts(start, end),
            padding_cut(end),
            None,
            |i, slice, bytes| {
                let before = cuts[i];
                let after = cuts[i + 1];
                let row: &mut Row<Val> = slice.borrow_mut();
                row.before = OriginState::from_cut(before);
                row.after = OriginState::from_cut(after);
                let event = &mut row.event;
                match facts[i] {
                    OriginFact::First {
                        init: RowFact::Init { address, entry, image_reuse },
                        effect,
                    } => {
                        (event.cmp, event.byte_a) = address_diff(before.addr, address, bytes);
                        event.lower = limbs_f(entry.lower);
                        event.initial = limbs_f(entry.value);
                        event.step = limbs_f(after.step);
                        event.site = Val::from_canonical_u16(after.site);
                        event.after = limbs_f(after.after);
                        let low_word = (address as u16) >> 2;
                        if image_reuse {
                            event.gap_reuse = Val::one();
                            event.byte_b = bit_range(low_word, 14, bytes);
                            event.byte_c = bit_range((address >> 16) as u16, 15, bytes);
                        } else if entry.is_gap {
                            event.gap_enter = Val::one();
                            (event.cmp_lower, event.byte_b) =
                                address_diff(entry.lower, address, bytes);
                            event.byte_c = bit_range(low_word, 14, bytes);
                        } else {
                            event.static_init = Val::one();
                        }
                        match effect {
                            RowFact::Access(access) => {
                                event.write = Val::from_canonical_u8(access.write_kind as u8);
                                event.before = limbs_f(access.before);
                            }
                            RowFact::Import { .. } => event.import = Val::one(),
                            _ => unreachable!("origin must supply a first effect"),
                        }
                    }
                    OriginFact::GapExit => {
                        event.gap_exit = Val::one();
                        (event.cmp, event.byte_a) = address_diff(before.addr, before.upper, bytes);
                    }
                    OriginFact::First { .. } => unreachable!("origin must initialize its address"),
                }
            },
        )
    }

    pub fn access(facts: &[AccessFact], start: CutState) -> Result<Self, &'static str> {
        let count = facts.len();
        let mut cuts = Vec::with_capacity(count + 1);
        cuts.push(start);
        for &fact in facts {
            cuts.push(Self::access_end(*cuts.last().unwrap(), fact)?);
        }
        let end = *cuts.last().unwrap();
        Self::trace(
            count.div_ceil(access::EVENTS_PER_ROW),
            access::WIDTH,
            start,
            end,
            access::public_cuts(start, end),
            access::padding_cut(end),
            Some(count.is_multiple_of(access::EVENTS_PER_ROW)),
            |i, slice, bytes| {
                let first = access::EVENTS_PER_ROW * i;
                let n = (count - first).min(access::EVENTS_PER_ROW);
                let slots: [_; access::EVENTS_PER_ROW] = std::array::from_fn(|i| {
                    let at = first + i.min(n - 1);
                    (facts[at], cuts[at], cuts[at + 1])
                });
                access::fill(slice, &slots[..n], bytes);
            },
        )
    }

    fn trace(
        rows: usize,
        width: usize,
        start: CutState,
        end: CutState,
        public: Vec<Val>,
        padding: Vec<Val>,
        last_active: Option<bool>,
        fill: impl Fn(usize, &mut [Val], &mut super::bytes::ByteBatch<'_, '_>) + Sync,
    ) -> Result<Self, &'static str> {
        if rows == 0 {
            return Err("empty sorted RAM shard");
        }
        let height = rows.next_power_of_two();
        let stored = rows + usize::from(rows < height);
        let mut main = vec![Val::zero(); stored * width];
        let mut bytes = ByteCounts::default();
        const GRAIN: usize = 4096;
        let active_rows = &mut main[..rows * width];
        if rows <= GRAIN {
            let mut direct = super::bytes::ByteBatch::Serial(&mut bytes);
            for (row, slice) in active_rows.chunks_exact_mut(width).enumerate() {
                fill(row, slice, &mut direct);
            }
        } else {
            let batches = active_rows.par_chunks_mut(GRAIN * width).enumerate();
            super::bytes::fill_parallel(
                &mut bytes,
                batches,
                |delta, _: &mut (), (chunk_idx, chunk)| {
                    for (offset, slice) in chunk.chunks_exact_mut(width).enumerate() {
                        fill(chunk_idx * GRAIN + offset, slice, delta);
                    }
                },
            );
        }
        let padding = if rows == height {
            PaddingRow::None
        } else {
            main[rows * width..].copy_from_slice(&padding);
            if let Some(last_active) = last_active {
                main[(rows + 1) * width - 1] = Val::from_bool(last_active);
            }
            PaddingRow::General(padding)
        };

        Ok(Self {
            main: CompressedMatrix::new(RowMajorMatrix::new(main, width), padding, height),
            public,
            start,
            end,
            bytes,
        })
    }
}

impl AirSchema<Val> for Air {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(if self.origin { HartChip::RamOrigin } else { HartChip::SortedRam })
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        self.log_capacity
    }
}
