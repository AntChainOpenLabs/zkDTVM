use super::*;
use ::protocol::{
    bus::{BusTuple, EffectTuple},
    chip::{ChipIdentity, HartChip},
};

pub const NAME: &str = "Bitwise";
pub const LOG_CAPACITY: usize = 23;

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct Row<T> {
    pub active: T,
    pub step: [T; 2],
    pub byte_opcode: T,
    pub a: [T; 4],
    pub b: [T; 4],
    pub c: [T; 4],
}

const LANES: usize = prover_core::schema::manifest::profile::Profile::Bitwise.lanes();
const LANE_WIDTH: usize = size_of::<Row<u8>>();
pub const WIDTH: usize = LANE_WIDTH * LANES;
const _: () = assert!(WIDTH == 64);

pub fn storage_widths() -> Vec<u8> {
    let mut widths = [1u8; LANE_WIDTH];
    let step = core::mem::offset_of!(Row<u8>, step);
    widths[step..step + 2].fill(2);
    widths.repeat(LANES)
}

#[derive(Clone, Copy, Debug)]
pub struct Air {
    pub log_capacity: usize,
}

impl Default for Air {
    fn default() -> Self {
        Self { log_capacity: LOG_CAPACITY }
    }
}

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
        13
    }

    fn build(&self, builder: &mut AB) {
        let cols = builder.main().to_vec();
        for lane in cols.chunks_exact(LANE_WIDTH) {
            let r: &Row<AB::VarMaybeExt> = lane.borrow();
            let op = r.byte_opcode.clone();
            let active = r.active.clone();
            // The two opcode sets are reversed contiguous intervals.
            let opcode = c::<AB>(Opcode::AND as u32) * active.clone() - op.clone();
            let left = limbs_from_bytes::<AB>(&r.b);
            let right = limbs_from_bytes::<AB>(&r.c);
            let res = limbs_from_bytes::<AB>(&r.a);
            let z = AB::zero_maybe();
            builder.request_lookup(
                effect_kind_val::<AB>(EFFECT_BITWISE),
                EffectTuple {
                    step: r.step.clone(),
                    payload: [
                        opcode,
                        left[0].clone(),
                        left[1].clone(),
                        right[0].clone(),
                        right[1].clone(),
                        res[0].clone(),
                        res[1].clone(),
                        z.clone(),
                    ],
                }
                .fields(),
                active.clone(),
                false,
            );
            let ops = [ByteOpcode::XOR, ByteOpcode::OR, ByteOpcode::AND];
            for i in 0..4 {
                let denom = builder.lookup_denominator(
                    byte_kind::<AB>(),
                    [op.clone(), r.a[i].clone(), z.clone(), r.b[i].clone(), r.c[i].clone()],
                );
                builder.byte_lookup_opcodes(denom, &ops, active.clone(), true);
            }
            let one = AB::one_maybe();
            builder.assert_zero(active.clone() * (active.clone() - one.clone()));
            builder.assert_zero(
                op.clone() * (op.clone() - active.clone()) * (op - c::<AB>(2) * active),
            );
        }
    }
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

impl Record {
    pub fn trace(spans: &[&[AluRecord]]) -> Result<Self, &'static str> {
        let count = spans.iter().map(|span| span.len()).sum::<usize>();
        if count == 0 {
            return Err("empty Bitwise shard");
        }
        let stored = count.div_ceil(LANES);
        let height = stored.next_power_of_two();
        let mut main = vec![Val::zero(); stored * WIDTH];
        let mut bytes = ByteCounts::default();
        const GRAIN: usize = 4096;
        super::fill_spans(
            &mut bytes,
            &mut main,
            spans,
            1,
            LANE_WIDTH,
            GRAIN,
            |delta, rows, chunk| {
                for (slice, &fact) in rows.chunks_exact_mut(LANE_WIDTH).zip(chunk) {
                    let r: &mut Row<Val> = slice.borrow_mut();
                    r.step = step_limbs(fact.step);
                    let byte_op = match fact.opcode() {
                        Opcode::XOR => ByteOpcode::XOR,
                        Opcode::OR => ByteOpcode::OR,
                        Opcode::AND => ByteOpcode::AND,
                        _ => unreachable!("invalid Bitwise opcode"),
                    };
                    r.byte_opcode = Val::from_canonical_u8(byte_op as u8);
                    r.active = Val::one();
                    let ab = fact.result().to_le_bytes();
                    let bb = fact.a.to_le_bytes();
                    let cb = fact.b.to_le_bytes();
                    for i in 0..4 {
                        r.a[i] = Val::from_canonical_u8(ab[i]);
                        r.b[i] = Val::from_canonical_u8(bb[i]);
                        r.c[i] = Val::from_canonical_u8(cb[i]);
                        delta.add_byte_lookup_event(ByteLookupEvent {
                            opcode: byte_op,
                            a1: u16::from(ab[i]),
                            a2: 0,
                            b: bb[i],
                            c: cb[i],
                        });
                    }
                }
            },
        );
        let padding =
            if stored == height { PaddingRow::None } else { PaddingRow::Zero { width: WIDTH } };
        Ok(Self {
            main: CompressedMatrix::new(RowMajorMatrix::new(main, WIDTH), padding, height),
            bytes,
        })
    }
}

impl AirSchema<Val> for Air {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(HartChip::Bitwise)
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        self.log_capacity
    }
}
