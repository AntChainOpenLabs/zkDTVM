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
    pub a: [T; 8],
    pub b: [T; 8],
    pub c: [T; 8],
}

const LANES: usize = prover_core::schema::manifest::profile::Profile::Bitwise.lanes();
const LANE_WIDTH: usize = size_of::<Row<u8>>();
pub const WIDTH: usize = LANE_WIDTH * LANES;
const _: () = assert!(WIDTH == 112);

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
        crate::cpu::EFFECT_WIDTH + 3
    }

    fn build(&self, builder: &mut AB) {
        let cols = builder.main().to_vec();
        for lane in cols.chunks_exact(LANE_WIDTH) {
            let r: &Row<AB::VarMaybeExt> = lane.borrow();
            let op = r.byte_opcode.clone();
            let active = r.active.clone();
            // The two opcode sets are reversed contiguous intervals.
            // The fixed ROM binds the CPU BitwiseEffect opcode to XOR/OR/AND.
            // Its active receive therefore forces op = AND - opcode in {0,1,2}.
            // Zero-weight receives do not bind the opcode. Canonicalize below.
            let opcode = c::<AB>(Opcode::AND as u32) - op.clone();
            let left = limbs_from_bytes::<AB>(&r.b);
            let right = limbs_from_bytes::<AB>(&r.c);
            let res = limbs_from_bytes::<AB>(&r.a);
            let z = AB::zero_maybe();
            builder.request_lookup(
                effect_kind_val::<AB>(EFFECT_BITWISE),
                EffectTuple::rv64(r.step.clone(), opcode, left, right, res).fields(),
                active.clone(),
                false,
            );
            let ops = [ByteOpcode::XOR, ByteOpcode::OR, ByteOpcode::AND];
            for i in 0..8 {
                let denom = builder.lookup_denominator(
                    byte_kind::<AB>(),
                    [op.clone(), r.a[i].clone(), z.clone(), r.b[i].clone(), r.c[i].clone()],
                );
                builder.byte_lookup_opcodes(denom, &ops, active.clone(), true);
            }
            let one = AB::one_maybe();
            builder.assert_zero(active.clone() * (active.clone() - one.clone()));
            builder.assert_zero((AB::one_maybe() - active) * op);
        }
    }
}

/// One active RV64 Bitwise operation, after the CPU resolves register and immediate operands.
#[derive(Clone, Copy, Debug)]
pub struct Fact {
    step: u32,
    byte_opcode: ByteOpcode,
    left: u64,
    right: u64,
}

impl Fact {
    pub fn device_record(self) -> rv64::witness::AluRecord {
        rv64::witness::AluRecord {
            step: self.step,
            slot: self.byte_opcode as u32,
            left: self.left,
            right: self.right,
        }
    }

    pub fn new(step: u32, opcode: Opcode, left: u64, right: u64) -> Result<Self, &'static str> {
        let byte_opcode = match opcode {
            Opcode::AND => ByteOpcode::AND,
            Opcode::OR => ByteOpcode::OR,
            Opcode::XOR => ByteOpcode::XOR,
            _ => return Err("invalid Bitwise opcode"),
        };
        Ok(Self { step, byte_opcode, left, right })
    }

    fn result(self) -> u64 {
        match self.byte_opcode {
            ByteOpcode::AND => self.left & self.right,
            ByteOpcode::OR => self.left | self.right,
            ByteOpcode::XOR => self.left ^ self.right,
            _ => unreachable!("validated Bitwise fact"),
        }
    }
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

impl Record {
    pub fn trace(spans: &[&[Fact]]) -> Result<Self, &'static str> {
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
                    let byte_op = fact.byte_opcode;
                    r.byte_opcode = Val::from_canonical_u8(byte_op as u8);
                    r.active = Val::one();
                    let result = fact.result().to_le_bytes();
                    let left = fact.left.to_le_bytes();
                    let right = fact.right.to_le_bytes();
                    for i in 0..8 {
                        r.a[i] = Val::from_canonical_u8(result[i]);
                        r.b[i] = Val::from_canonical_u8(left[i]);
                        r.c[i] = Val::from_canonical_u8(right[i]);
                        delta.add_byte_lookup_event(ByteLookupEvent {
                            opcode: byte_op,
                            a1: u16::from(result[i]),
                            a2: 0,
                            b: left[i],
                            c: right[i],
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
