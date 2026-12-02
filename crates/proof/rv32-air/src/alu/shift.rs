use super::*;
use ::protocol::{
    bus::{BusTuple, EffectTuple},
    chip::{ChipIdentity, HartChip},
};

pub const NAME: &str = "Shift";
pub const LOG_CAPACITY: usize = 23;

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct Head<T> {
    pub is_sll: T,
    pub is_sra: T,
    pub bit_onehot: [T; 8],
    pub byte_onehot: [T; 4],
    pub carry_shift: T,
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct Lane<T> {
    pub active: T,
    pub step: [T; 2],
    pub b: [T; 4],
    pub right_hi: T,
    pub right_q_lo: T,
    pub right_q_hi: T,
    pub msb: T,
    pub sra_neg: T,
    pub shifted: [T; 4],
    pub quotient: [T; 4],
    pub remainder: [T; 4],
    pub result: [T; 2],
}

pub const LANES: usize = prover_core::schema::manifest::profile::Profile::Shift.lanes();
const HEAD_WIDTH: usize = size_of::<Head<u8>>();
const LANE_WIDTH: usize = size_of::<Lane<u8>>();
pub const WIDTH: usize = HEAD_WIDTH + LANE_WIDTH * LANES;
const _: () = assert!(WIDTH == 119);

pub fn storage_widths() -> Vec<u8> {
    let mut w = [1u8; LANE_WIDTH];
    let step = core::mem::offset_of!(Lane<u8>, step);
    w[step..step + 2].fill(2);
    w[core::mem::offset_of!(Lane<u8>, right_hi)] = 2;
    let result = core::mem::offset_of!(Lane<u8>, result);
    w[result..result + 2].fill(2);
    [vec![1; HEAD_WIDTH], w.repeat(LANES)].concat()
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
        {
            let cols = builder.main().to_vec();
            let (head, lanes) = cols.split_at(HEAD_WIDTH);
            let head: &Head<AB::VarMaybeExt> = head.borrow();
            let z = AB::zero_maybe();
            let bk = byte_kind::<AB>();
            let active_0 = lanes[0].clone();
            let is_srl = active_0 - head.is_sll.clone() - head.is_sra.clone();
            let opcode = head.is_sll.clone() * c::<AB>(Opcode::SLL as u32)
                + is_srl * c::<AB>(Opcode::SRL as u32)
                + head.is_sra.clone() * c::<AB>(Opcode::SRA as u32);
            let shift = head.bit_onehot.iter().chain(&head.byte_onehot).enumerate().fold(
                z.clone(),
                |acc, (i, flag)| {
                    let amount = if i < 8 { i } else { 8 * (i - 8) };
                    acc + c::<AB>(amount as u32) * flag.clone()
                },
            );
            for lane in lanes.chunks_exact(LANE_WIDTH) {
                let r: &Lane<AB::VarMaybeExt> = lane.borrow();
                let left = limbs_from_bytes::<AB>(&r.b);
                let right_lo = shift.clone()
                    + c::<AB>(32) * r.right_q_lo.clone()
                    + c::<AB>(8192) * r.right_q_hi.clone();
                // #0: EFFECT_SHIFT recv
                builder.retain_request_lookup(
                    effect_kind_val::<AB>(EFFECT_SHIFT),
                    EffectTuple {
                        step: r.step.clone(),
                        payload: [
                            opcode.clone(),
                            left[0].clone(),
                            left[1].clone(),
                            right_lo,
                            r.right_hi.clone(),
                            r.result[0].clone(),
                            r.result[1].clone(),
                            z.clone(),
                        ],
                    }
                    .fields(),
                );
                // #1: Range-check the low byte of right_q and the seven bits under msb.
                let op_u8 = c::<AB>(ByteOpcode::U8Range as u32);
                let top_low = c::<AB>(2) * (r.b[3].clone() - c::<AB>(128) * r.msb.clone());
                builder.retain_precomputed(builder.lookup_denominator(
                    bk.clone(),
                    vec![op_u8.clone(), z.clone(), z.clone(), r.right_q_lo.clone(), top_low],
                ));
                let high = builder.lookup_denominator(
                    bk.clone(),
                    [
                        c::<AB>(ByteOpcode::BitRange as u32),
                        r.right_q_hi.clone(),
                        z.clone(),
                        c::<AB>(3),
                        z.clone(),
                    ],
                );
                builder.retain_byte_lookup_opcodes(high, &[ByteOpcode::BitRange]);
                // ShrCarry also range-checks every original byte.
                for i in 0..4 {
                    builder.retain_precomputed(builder.lookup_denominator(
                        bk.clone(),
                        vec![
                            c::<AB>(ByteOpcode::ShrCarry as u32),
                            r.quotient[i].clone(),
                            r.remainder[i].clone(),
                            r.b[i].clone(),
                            head.carry_shift.clone(),
                        ],
                    ));
                }
            }
        }
        {
            let cols = builder
                .project_columns((0..WIDTH).map(RowColumn::Main))
                .row_slice(0)
                .as_ref()
                .to_vec();
            for lane in cols[HEAD_WIDTH..].chunks_exact(LANE_WIDTH) {
                let r: &Lane<AB::VarMaybeExt> = lane.borrow();
                builder.recv(r.active.clone());
                builder.send(r.active.clone());
                builder.send(r.active.clone());
                for _ in 0..4 {
                    builder.send(r.active.clone());
                }
            }
        }
        {
            let cols = builder
                .project_columns((0..WIDTH).map(RowColumn::Main))
                .row_slice(0)
                .as_ref()
                .to_vec();
            let (head, lanes) = cols.split_at(HEAD_WIDTH);
            let head: &Head<AB::VarMaybeExt> = head.borrow();
            let one = AB::one_maybe();
            let z = AB::zero_maybe();
            let active_0 = lanes[0].clone();
            let is_sr = active_0.clone() - head.is_sll.clone();
            let is_srl = is_sr.clone() - head.is_sra.clone();
            for f in [&active_0, &head.is_sll, &is_srl, &head.is_sra]
                .into_iter()
                .chain(&head.bit_onehot)
                .chain(&head.byte_onehot)
            {
                builder.assert_zero(f.clone() * (f.clone() - one.clone()));
            }
            builder.assert_eq(
                head.bit_onehot.iter().cloned().sum::<AB::VarMaybeExt>(),
                active_0.clone(),
            );
            builder.assert_eq(
                head.byte_onehot.iter().cloned().sum::<AB::VarMaybeExt>(),
                active_0.clone(),
            );
            let bit_shift = (0..8)
                .fold(z.clone(), |acc, k| acc + c::<AB>(k as u32) * head.bit_onehot[k].clone());
            let bit_zero = head.bit_onehot[0].clone();
            builder.assert_eq(
                head.carry_shift.clone(),
                bit_shift.clone()
                    + head.is_sll.clone()
                        * (c::<AB>(8) * (active_0.clone() - bit_zero.clone())
                            - c::<AB>(2) * bit_shift),
            );
            let left_mul = (0..8)
                .fold(z.clone(), |acc, k| acc + c::<AB>(1u32 << k) * head.bit_onehot[k].clone());
            let right_mul = (0..8).fold(z.clone(), |acc, k| {
                acc + c::<AB>(1u32 << (8 - k)) * head.bit_onehot[k].clone()
            });
            for (i, lane) in lanes.chunks_exact(LANE_WIDTH).enumerate() {
                let r: &Lane<AB::VarMaybeExt> = lane.borrow();
                if i != 0 {
                    builder.assert_zero(r.active.clone() * (r.active.clone() - one.clone()));
                    builder.assert_zero(r.active.clone() * (one.clone() - active_0.clone()));
                }
                builder.assert_zero(r.msb.clone() * (r.msb.clone() - one.clone()));
                builder.assert_eq(r.sra_neg.clone(), head.is_sra.clone() * r.msb.clone());
                for i in 0..4 {
                    // For SLL the carry is a quotient at the complementary shift.
                    // The zero-bit case takes the original byte from quotient[i].
                    let prev = if i == 0 { z.clone() } else { r.quotient[i - 1].clone() };
                    let left = left_mul.clone() * r.remainder[i].clone()
                        + prev.clone()
                        + bit_zero.clone() * (r.quotient[i].clone() - prev);
                    let right = r.quotient[i].clone()
                        + if i < 3 {
                            right_mul.clone() * r.remainder[i + 1].clone()
                        } else {
                            r.sra_neg.clone() * (c::<AB>(256) - right_mul.clone())
                        };
                    builder.assert_eq(
                        r.shifted[i].clone(),
                        head.is_sll.clone() * left + is_sr.clone() * right,
                    );
                }

                let fill = c::<AB>(255) * r.sra_neg.clone();
                for limb in 0..2 {
                    let mut left = z.clone();
                    let mut right = z.clone();
                    for byte in 0..2 {
                        let i = 2 * limb + byte;
                        let scale = c::<AB>(1 << (8 * byte));
                        for j in 0..4 {
                            let weight = scale.clone() * head.byte_onehot[j].clone();
                            if i >= j {
                                left = left + weight.clone() * r.shifted[i - j].clone();
                            }
                            let src =
                                if i + j < 4 { r.shifted[i + j].clone() } else { fill.clone() };
                            right = right + weight * src;
                        }
                    }
                    builder.assert_eq(
                        r.result[limb].clone(),
                        head.is_sll.clone() * left + is_sr.clone() * right,
                    );
                }
            }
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
            return Err("empty Shift shard");
        }
        if spans.iter().any(|span| span.len() % LANES != 0) {
            return Err("incomplete Shift transport row");
        }
        let stored = count.div_ceil(LANES);
        let height = stored.next_power_of_two();
        let mut main = vec![Val::zero(); stored * WIDTH];
        let mut bytes = ByteCounts::default();
        const GRAIN: usize = 1024;
        super::fill_spans(
            &mut bytes,
            &mut main,
            spans,
            LANES,
            WIDTH,
            GRAIN * LANES,
            |delta, rows, chunk| {
                for (row, group) in rows.chunks_exact_mut(WIDTH).zip(chunk.chunks_exact(LANES)) {
                    let (header, lanes) = row.split_at_mut(HEAD_WIDTH);
                    let h: &mut Head<Val> = header.borrow_mut();
                    let first = group[0];
                    let (is_sll, is_sra) = match first.opcode() {
                        Opcode::SLL => {
                            h.is_sll = Val::one();
                            (true, false)
                        }
                        Opcode::SRL => (false, false),
                        Opcode::SRA => {
                            h.is_sra = Val::one();
                            (false, true)
                        }
                        _ => unreachable!("invalid Shift opcode"),
                    };
                    let shamt = (first.b & 31) as usize;
                    let bit_shift = shamt & 7;
                    h.bit_onehot[bit_shift] = Val::one();
                    h.byte_onehot[shamt >> 3] = Val::one();
                    let carry_shift = if is_sll { (8 - bit_shift) & 7 } else { bit_shift } as u8;
                    h.carry_shift = Val::from_canonical_u8(carry_shift);
                    for (lane, &fact) in lanes.chunks_exact_mut(LANE_WIDTH).zip(group) {
                        if fact.sub_op == 0 {
                            break;
                        }
                        let r: &mut Lane<Val> = lane.borrow_mut();
                        r.active = Val::one();
                        r.step = step_limbs(fact.step);
                        let bb = fact.a.to_le_bytes();
                        r.b = bb.map(Val::from_canonical_u8);
                        let right_q = (fact.b as u16) >> 5;
                        r.right_hi = Val::from_canonical_u16((fact.b >> 16) as u16);
                        r.right_q_lo = Val::from_canonical_u8(right_q as u8);
                        r.right_q_hi = Val::from_canonical_u16(right_q >> 8);
                        delta.add_bit_range_check(right_q >> 8, 3);
                        r.msb = Val::from_canonical_u8(bb[3] >> 7);
                        if is_sra {
                            r.sra_neg = r.msb;
                        }
                        delta.add_u8_range_check(right_q as u8, (bb[3] & 127) << 1);
                        let shifted = if is_sll {
                            fact.a << bit_shift
                        } else if is_sra {
                            ((fact.a as i32) >> bit_shift) as u32
                        } else {
                            fact.a >> bit_shift
                        }
                        .to_le_bytes();
                        for i in 0..4 {
                            let (quotient, remainder) = shr_carry(bb[i], carry_shift);
                            r.shifted[i] = Val::from_canonical_u8(shifted[i]);
                            r.quotient[i] = Val::from_canonical_u8(quotient);
                            r.remainder[i] = Val::from_canonical_u8(remainder);
                            delta.add_byte_lookup_event(ByteLookupEvent {
                                opcode: ByteOpcode::ShrCarry,
                                a1: u16::from(quotient),
                                a2: remainder,
                                b: bb[i],
                                c: carry_shift,
                            });
                        }
                        r.result = step_limbs(fact.result());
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
    fn kernel_hints(&self) -> prover_core::ir::program::KernelHints {
        prover_core::ir::program::KernelHints {
            shared_lane_header: HEAD_WIDTH,
            ..Default::default()
        }
    }
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(HartChip::Shift)
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        self.log_capacity
    }
}
