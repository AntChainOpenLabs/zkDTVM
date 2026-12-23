//! Exclusive receiver for LB, discarded LB and SB. RAM and Byte sends
//! are local to this lane.
//!
//! Constraint specification
//! The CPU supplies the step, opcode, base, immediate and register limbs.
//! Boolean carries and the three offset bits bind the aligned RAM address.
//! RAM authenticates both words. Byte lookups bound the selected halfword
//! and certify the load sign or store bytes. A store changes only the selected
//! byte. Padding has zero activity and contributes no lookup multiplicity.
//! Each lane is independent, including at shard boundaries.
use super::*;
use ::protocol::{
    bus::{BusTuple, EffectTuple, RamEffectTuple},
    chip::{ChipIdentity, HartChip},
};
pub const NAME: &str = "ByteMem";
pub const LOG_CAPACITY: usize = 21;
pub const LANES: usize = prover_core::schema::manifest::profile::Profile::ByteMem.lanes();

#[repr(C)]
#[derive(AlignedBorrow)]
struct Lane<T> {
    load: T,
    discard: T,
    store: T,
    step: [T; 2],
    base: [T; 4],
    immediate: T,
    negative: T,
    register: [T; 4],
    carry: [T; 4],
    offset: [T; 3],
    high_pair: T,
    before: [T; 4],
    after: [T; 4],
    lo: T,
    hi: T,
    sign: T,
    byte: T,
    upper: T,
}

const LANE_WIDTH: usize = size_of::<Lane<u8>>();
pub const WIDTH: usize = LANES * LANE_WIDTH;
const _: () = assert!(LANE_WIDTH == 36);
pub const STORAGE: [u8; LANE_WIDTH] = [
    1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 1,
    1, 1, 1, 1,
];
pub fn storage_widths() -> Vec<u8> {
    STORAGE.repeat(LANES)
}

/// Unpack a replay event for LB, LB into x0 or SB. The first lookup bounds
/// the selected halfword. The second checks the load sign or the store bytes.
pub fn lane(
    [header, base, register, before]: [u64; 4],
    bytes: &mut impl ByteRecord,
) -> Result<[Val; LANE_WIDTH], &'static str> {
    let tag = (header >> 32) as u16;
    let immediate = (header >> 48) as i16 as u64;
    let address = base.wrapping_add(immediate);
    let offset = (address & 7) as usize;
    let old = before.to_le_bytes()[offset];
    let after = match tag {
        1 if register == old as i8 as u64 => before,
        2 if register == 0 => before,
        3 => rv64::semantics::store(Opcode::SB, address, register, before),
        _ => return Err("invalid ByteMem event"),
    };

    let mut columns = [Val::zero(); LANE_WIDTH];
    let row: &mut Lane<Val> = columns.as_mut_slice().borrow_mut();
    row.load = Val::from_bool(tag == 1);
    row.discard = Val::from_bool(tag == 2);
    row.store = Val::from_bool(tag == 3);
    row.step = step_limbs(header as u32);
    row.immediate = Val::from_canonical_u16(immediate as u16);
    row.negative = Val::from_bool((immediate as i64) < 0);
    let mut carry = 0;
    for i in 0..4 {
        let limb = |x: u64| (x >> (16 * i)) as u16;
        row.base[i] = Val::from_canonical_u16(limb(base));
        row.register[i] = Val::from_canonical_u16(limb(register));
        carry = (u32::from(limb(base)) + u32::from(limb(immediate)) + carry) >> 16;
        row.carry[i] = Val::from_canonical_u32(carry);
        row.before[i] = Val::from_canonical_u16(limb(before));
        row.after[i] = Val::from_canonical_u16(limb(after));
    }
    for i in 0..3 {
        row.offset[i] = Val::from_bool(offset & (1 << i) != 0);
    }
    row.high_pair = row.offset[1] * row.offset[2];
    let [lo, hi] = ((before >> (8 * (offset & !1))) as u16).to_le_bytes();
    row.lo = Val::from_canonical_u8(lo);
    row.hi = Val::from_canonical_u8(hi);
    bytes.add_u8_range_check(lo, hi);
    if tag == 3 {
        let [lo, hi] = (register as u16).to_le_bytes();
        row.byte = Val::from_canonical_u8(lo);
        row.upper = Val::from_canonical_u8(hi);
        bytes.add_u8_range_check(lo, hi);
    } else {
        row.sign = Val::from_canonical_u8(old >> 7);
        row.byte = Val::from_canonical_u8(old);
        bytes.add_byte_lookup_event(ByteLookupEvent::new(
            ByteOpcode::MSB,
            u16::from(old >> 7),
            0,
            old,
            0,
        ));
    }
    Ok(columns)
}

#[derive(Copy, Clone, Debug, Default)]
pub struct Air;
impl<F: Field> BaseAir<F> for Air {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        crate::cpu::EFFECT_WIDTH + 3
    }
    fn build(&self, b: &mut AB) {
        let cols = b.main().to_vec();
        use crate::relations::Relation;
        let k = c::<AB>;
        let one = AB::one_maybe();
        let z = AB::zero_maybe();
        for lane in cols.chunks_exact(LANE_WIDTH) {
            let r: &Lane<AB::VarMaybeExt> = lane.borrow();
            let q = r.offset[0].clone() + r.offset[1].clone().double() + k(4) * r.offset[2].clone();
            let change =
                (0..4).map(|i| r.after[i].clone() - r.before[i].clone()).sum::<AB::VarMaybeExt>();
            let load = r.load.clone() + r.discard.clone();
            let store = r.store.clone();
            let active = load.clone() + store.clone();
            let tag = r.load.clone() + r.discard.clone().double() + k(3) * r.store.clone();
            let step = r.step.clone();
            let ext = k(65535) * r.negative.clone();
            let offset = [r.immediate.clone(), ext.clone(), ext.clone(), ext];
            b.request_lookup(
                k(Relation::ByteMem as u32),
                EffectTuple::rv64(
                    step.clone(),
                    tag,
                    r.base.clone(),
                    offset.clone(),
                    r.register.clone(),
                )
                .fields(),
                active.clone(),
                false,
            );
            b.request_lookup(
                k(Relation::RamEffect as u32),
                RamEffectTuple::<_, 3, 4> {
                    step,
                    site: z.clone(),
                    address: core::array::from_fn(|i| {
                        r.base[i].clone() + offset[i].clone() - k(65536) * r.carry[i].clone()
                            + if i == 0 { -q.clone() } else { r.carry[i - 1].clone() }
                    }),
                    operation: store.clone(),
                    before: r.before.clone(),
                    after: r.after.clone(),
                }
                .fields(),
                active.clone(),
                true,
            );
            let pair = k(ByteOpcode::U8Range as u32);
            let a = b.lookup_denominator(
                byte_kind::<AB>(),
                [pair.clone(), z.clone(), z.clone(), r.lo.clone(), r.hi.clone()],
            );
            b.byte_lookup_opcodes(a, &[ByteOpcode::U8Range], active.clone(), true);
            let op = pair * store.clone() + k(ByteOpcode::MSB as u32) * load.clone();
            let d = b.lookup_denominator(
                byte_kind::<AB>(),
                [op, r.sign.clone(), z.clone(), r.byte.clone(), r.upper.clone()],
            );
            b.byte_lookup_opcodes(d, &[ByteOpcode::U8Range, ByteOpcode::MSB], active.clone(), true);

            for flag in [
                r.load.clone(),
                r.discard.clone(),
                r.store.clone(),
                active.clone(),
                r.negative.clone(),
                r.carry[0].clone(),
                r.carry[1].clone(),
                r.carry[2].clone(),
                r.carry[3].clone(),
                r.offset[0].clone(),
                r.offset[1].clone(),
                r.offset[2].clone(),
            ] {
                b.assert_zero(flag.clone() * (flag - one.clone()));
            }
            // The RAM ledger certifies alignment and the 48-bit address.
            b.assert_zero(
                active.clone()
                    * (r.base[3].clone() + offset[3].clone() + r.carry[2].clone()
                        - k(65536) * r.carry[3].clone()),
            );
            b.assert_zero(r.high_pair.clone() - r.offset[1].clone() * r.offset[2].clone());
            let sel = [
                one.clone() - r.offset[1].clone() - r.offset[2].clone() + r.high_pair.clone(),
                r.offset[1].clone() - r.high_pair.clone(),
                r.offset[2].clone() - r.high_pair.clone(),
                r.high_pair.clone(),
            ];
            let half =
                (0..4).map(|i| sel[i].clone() * r.before[i].clone()).sum::<AB::VarMaybeExt>();
            b.assert_zero(active * (half - r.lo.clone() - k(256) * r.hi.clone()));
            b.assert_zero(
                load * (r.byte.clone()
                    - r.lo.clone()
                    - r.offset[0].clone() * (r.hi.clone() - r.lo.clone())),
            );
            b.assert_zero(
                store.clone() * (r.register[0].clone() - r.byte.clone() - k(256) * r.upper.clone()),
            );
            let delta = (one.clone() - r.offset[0].clone()) * (r.byte.clone() - r.lo.clone())
                + k(256) * r.offset[0].clone() * (r.byte.clone() - r.hi.clone());
            b.assert_zero(change.clone() - store * delta);
            for i in 0..4 {
                let result = if i == 0 {
                    r.byte.clone() + k(65280) * r.sign.clone()
                } else {
                    k(65535) * r.sign.clone()
                };
                b.assert_zero(r.load.clone() * (r.register[i].clone() - result));
                b.assert_zero(r.discard.clone() * r.register[i].clone());
                // Sum of the four residuals is identically zero: sum(sel)=1,
                // and change is the sum of all after-before differences.
                if i != 3 {
                    b.assert_zero(
                        r.after[i].clone() - r.before[i].clone() - sel[i].clone() * change.clone(),
                    );
                }
            }
        }
    }
}
impl AirSchema<Val> for Air {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(HartChip::ByteMem)
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        LOG_CAPACITY
    }
}

#[test]
fn byte_offsets_preserve_neighboring_bytes() {
    let mut bytes = ByteCounts::default();
    let before = 0xff01_7f80_00aa_55feu64;
    for (i, old) in before.to_le_bytes().into_iter().enumerate() {
        for (tag, register) in [(1u64, old as i8 as u64), (2, 0), (3, 0x1234)] {
            let header = (tag << 32) | 17;
            let cols = lane([header, 0x1000 + i as u64, register, before], &mut bytes).unwrap();
            let r: &Lane<Val> = cols.as_slice().borrow();
            let mut expected = before.to_le_bytes();
            if tag == 3 {
                expected[i] = 0x34;
            }
            for (limb, pair) in r.after.iter().zip(expected.chunks_exact(2)) {
                assert_eq!(*limb, Val::from_canonical_u16(u16::from_le_bytes([pair[0], pair[1]])));
            }
            assert_eq!(r.byte, Val::from_canonical_u8(expected[i]));
            assert_eq!(r.sign, Val::from_bool(tag != 3 && old >= 128));
        }
    }
}
