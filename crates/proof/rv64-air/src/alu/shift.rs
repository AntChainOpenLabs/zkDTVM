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
    // One-hot split n and (direction, width, whole-limb distance).
    pub split: [T; 17],
    pub left: [T; 4],
    pub right: [T; 4],
    pub left_w: [T; 2],
    pub right_w: [T; 2],
    pub sra: T,
    pub sra_w: T,
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct Lane<T> {
    pub active: T,
    pub step: [T; 2],
    pub b: [T; 4],
    pub right: [T; 4],
    pub right_q: T,
    pub sign_low: T,
    pub neg: T,
    pub result_sign: T,
    pub quotient: [T; 4],
    pub remainder: [T; 4],
    pub result: [T; 4],
}

pub const LANES: usize = prover_core::schema::manifest::profile::Profile::Shift.lanes();
const HEAD_WIDTH: usize = size_of::<Head<u8>>();
const LANE_WIDTH: usize = size_of::<Lane<u8>>();
pub const WIDTH: usize = HEAD_WIDTH + LANE_WIDTH * LANES;
const _: () = assert!(HEAD_WIDTH == 31 && LANE_WIDTH == 27 && WIDTH == 139);

pub fn storage_widths() -> Vec<u8> {
    let mut widths = [2u8; LANE_WIDTH];
    widths[core::mem::offset_of!(Lane<u8>, active)] = 1;
    widths[core::mem::offset_of!(Lane<u8>, neg)] = 1;
    widths[core::mem::offset_of!(Lane<u8>, result_sign)] = 1;
    [vec![1; HEAD_WIDTH], widths.repeat(LANES)].concat()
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

// All lookup inputs remain affine. The 16-bit endpoint uses U16Range;
// a zero-bit check is a genuine BitRange request for the value zero.
fn range<AB: NativeAirBuilder>(
    b: &mut AB,
    x: AB::VarMaybeExt,
    bits: AB::VarMaybeExt,
    full: AB::VarMaybeExt,
) {
    let op = c::<AB>(ByteOpcode::BitRange as u32)
        + full.clone()
            * (c::<AB>(ByteOpcode::U16Range as u32) - c::<AB>(ByteOpcode::BitRange as u32));
    let d = b.lookup_denominator(
        byte_kind::<AB>(),
        [op, x, AB::zero_maybe(), bits - c::<AB>(16) * full, AB::zero_maybe()],
    );
    b.retain_byte_lookup_opcodes(d, &[ByteOpcode::BitRange, ByteOpcode::U16Range]);
}

impl<AB: NativeAirBuilder> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        crate::cpu::EFFECT_WIDTH + 3
    }

    fn build(&self, builder: &mut AB) {
        let sum = |v: &[AB::VarMaybeExt]| v.iter().cloned().sum::<AB::VarMaybeExt>();
        let index = |v: &[AB::VarMaybeExt]| {
            v.iter()
                .enumerate()
                .map(|(i, x)| c::<AB>(i as u32) * x.clone())
                .sum::<AB::VarMaybeExt>()
        };
        {
            let cols = builder.main().to_vec();
            let (head, lanes) = cols.split_at(HEAD_WIDTH);
            let h: &Head<AB::VarMaybeExt> = head.borrow();
            let word = sum(&h.left_w) + sum(&h.right_w);
            let left = sum(&h.left) + sum(&h.left_w);
            let sra = h.sra.clone() + h.sra_w.clone();
            let opcode = left.clone() * c::<AB>(Opcode::SLL as u32)
                + (lanes[0].clone() - left - sra.clone()) * c::<AB>(Opcode::SRL as u32)
                + sra * c::<AB>(Opcode::SRA as u32)
                + word.clone() * c::<AB>(Opcode::SLLW as u32 - Opcode::SLL as u32);
            let n = index(&h.split);
            for lane in lanes.chunks_exact(LANE_WIDTH) {
                let r: &Lane<AB::VarMaybeExt> = lane.borrow();
                builder.retain_request_lookup(
                    effect_kind_val::<AB>(EFFECT_SHIFT),
                    EffectTuple::rv64(
                        r.step.clone(),
                        opcode.clone(),
                        r.b.clone(),
                        r.right.clone(),
                        r.result.clone(),
                    )
                    .fields(),
                );
                crate::bytes::air::bit_range_precompute_lc(
                    builder,
                    r.right_q.clone(),
                    c::<AB>(10) + word.clone(),
                );
                crate::bytes::air::bit_range_precompute_lc(
                    builder,
                    r.sign_low.clone(),
                    c::<AB>(15),
                );
                crate::bytes::air::bit_range_precompute_lc(
                    builder,
                    r.result[1].clone() - c::<AB>(32768) * r.result_sign.clone(),
                    c::<AB>(15),
                );
                for i in 0..4 {
                    range::<AB>(
                        builder,
                        r.quotient[i].clone(),
                        c::<AB>(16) - n.clone(),
                        h.split[0].clone(),
                    );
                    range::<AB>(builder, r.remainder[i].clone(), n.clone(), h.split[16].clone());
                }
            }
        }
        let cols =
            builder.project_columns((0..WIDTH).map(RowColumn::Main)).row_slice(0).as_ref().to_vec();
        let (head, lanes) = cols.split_at(HEAD_WIDTH);
        for lane in lanes.chunks_exact(LANE_WIDTH) {
            builder.recv(lane[0].clone());
            for _ in 0..11 {
                builder.send(lane[0].clone());
            }
        }
        let h: &Head<AB::VarMaybeExt> = head.borrow();
        let a = lanes[0].clone();
        let one = AB::one_maybe();
        let left = sum(&h.left) + sum(&h.left_w);
        let word = sum(&h.left_w) + sum(&h.right_w);
        let right = sum(&h.right);
        let right_w = sum(&h.right_w);
        for f in h.split.iter().chain(&h.left).chain(&h.right).chain(&h.left_w).chain(&h.right_w) {
            builder.assert_zero(f.clone() * (f.clone() - one.clone()));
        }
        builder.assert_eq(sum(&h.split), a.clone());
        builder.assert_eq(left.clone() + right.clone() + right_w.clone(), a.clone());
        builder.assert_zero(h.sra.clone() * (h.sra.clone() - right));
        builder.assert_zero(h.sra_w.clone() * (h.sra_w.clone() - right_w));
        // n=16-k on left shifts and n=k on right shifts, k in 0..16.
        builder.assert_zero(
            left.clone() * h.split[0].clone() + (a.clone() - left.clone()) * h.split[16].clone(),
        );
        let n = index(&h.split);
        let whole = index(&h.left) + index(&h.right) + index(&h.left_w) + index(&h.right_w);
        let shift = c::<AB>(16) * whole + n.clone() + left * (c::<AB>(16) - n.double());
        let scale = h
            .split
            .iter()
            .enumerate()
            .map(|(i, x)| c::<AB>(1u32 << i) * x.clone())
            .sum::<AB::VarMaybeExt>();
        let radix = h
            .split
            .iter()
            .enumerate()
            .map(|(i, x)| c::<AB>(65536u32 >> i) * x.clone())
            .sum::<AB::VarMaybeExt>();
        // The same selector routes q[k] and radix * rem[k+1]. W shifts
        // stop after q[1], before the upper half of the input word.
        let mut terms = Vec::new();
        for i in 0..4 {
            let mut first = h.left[i].clone();
            let mut boundary = h.right[3 - i].clone();
            let mut fill = sum(&h.right[4 - i..]);
            let mut coeff: [_; 4] = core::array::from_fn(|k| {
                if k < i {
                    h.left[i - 1 - k].clone()
                } else {
                    h.right[k - i].clone()
                }
            });
            if i < 2 {
                first += h.left_w[i].clone();
                boundary += h.right_w[1 - i].clone();
                fill += sum(&h.right_w[2 - i..]);
                coeff[0] += if i == 0 { h.right_w[0].clone() } else { h.left_w[0].clone() };
            }
            let pad = boundary * (c::<AB>(65536) - radix.clone()) + fill * c::<AB>(65535);
            terms.push((first, coeff, pad));
        }
        for (i, lane) in lanes.chunks_exact(LANE_WIDTH).enumerate() {
            let r: &Lane<AB::VarMaybeExt> = lane.borrow();
            builder.assert_zero(r.active.clone() * (r.active.clone() - one.clone()));
            if i != 0 {
                builder.assert_zero(r.active.clone() * (one.clone() - a.clone()));
            }
            builder.assert_zero(
                r.active.clone()
                    * (r.right[0].clone()
                        - shift.clone()
                        - (c::<AB>(64) - c::<AB>(32) * word.clone()) * r.right_q.clone()),
            );
            for bit in [&r.neg, &r.result_sign] {
                builder.assert_zero(bit.clone() * (bit.clone() - one.clone()));
            }
            builder.assert_eq(
                r.sign_low.clone() + c::<AB>(32768) * r.neg.clone(),
                h.sra.clone() * r.b[3].clone() + h.sra_w.clone() * r.b[1].clone(),
            );
            let low = radix.clone() * r.remainder[0].clone();
            let mut paired = r.quotient.clone();
            for (v, rem) in paired.iter_mut().zip(&r.remainder[1..]) {
                *v += radix.clone() * rem.clone();
            }
            for (j, (first, coeff, pad)) in terms.iter().enumerate() {
                // q < 2^(16-n), r < 2^n. The RHS cannot wrap the field.
                builder.assert_eq(
                    r.b[j].clone(),
                    scale.clone() * r.quotient[j].clone() + r.remainder[j].clone(),
                );
                let mut value = pad.clone() * r.neg.clone() + first.clone() * low.clone();
                for (weight, x) in coeff.iter().zip(&paired) {
                    value += weight.clone() * x.clone();
                }
                if j < 2 {
                    value += h.right_w[1 - j].clone() * r.quotient[1].clone();
                } else {
                    value += c::<AB>(65535) * word.clone() * r.result_sign.clone();
                }
                builder.assert_eq(r.result[j].clone(), value);
            }
        }
    }
}

pub type RowFacts = [Option<Fact>; LANES];

/// A full-width RV64 shift, with register or immediate operand resolution performed by the CPU.
#[derive(Clone, Copy, Debug)]
pub struct Fact {
    step: u32,
    opcode: Opcode,
    left: u64,
    right: u64,
}

impl Fact {
    pub fn device_record(self) -> rv64::witness::AluRecord {
        rv64::witness::AluRecord {
            step: self.step,
            slot: if self.word() {
                3 + self.opcode as u32 - Opcode::SLLW as u32
            } else {
                self.opcode as u32 - Opcode::SLL as u32
            },
            left: self.left,
            right: self.right,
        }
    }

    pub fn new(step: u32, opcode: Opcode, left: u64, right: u64) -> Result<Self, &'static str> {
        use Opcode::*;
        if !matches!(opcode, SLL | SRL | SRA | SLLW | SRLW | SRAW) {
            return Err("invalid Shift opcode");
        }
        Ok(Self { step, opcode, left, right })
    }

    fn word(self) -> bool {
        matches!(self.opcode, Opcode::SLLW | Opcode::SRLW | Opcode::SRAW)
    }

    fn shamt(self) -> u32 {
        self.right as u32 & if self.word() { 31 } else { 63 }
    }

    /// Dense grouping key: three full-width directions × 64 and three W directions × 32.
    pub fn bucket(self) -> usize {
        if self.word() {
            3 * 64 + (self.opcode as usize - Opcode::SLLW as usize) * 32 + self.shamt() as usize
        } else {
            (self.opcode as usize - Opcode::SLL as usize) * 64 + self.shamt() as usize
        }
    }

    /// W results are sign extended by the caller after the shift.
    fn bit_stage(self, distance: u32) -> u64 {
        match self.opcode {
            Opcode::SLL | Opcode::SLLW => self.left << distance,
            Opcode::SRL => self.left >> distance,
            Opcode::SRA => ((self.left as i64) >> distance) as u64,
            Opcode::SRLW => u64::from((self.left as u32) >> distance),
            Opcode::SRAW => ((self.left as i32) >> distance) as u64,
            _ => unreachable!("validated Shift fact"),
        }
    }
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

impl Record {
    /// Each row contains one to four consecutive active facts sharing an opcode and
    /// effective shift. An empty shard, mixed row or gap in active lanes is rejected.
    pub fn trace(rows: &[RowFacts]) -> Result<Self, &'static str> {
        let stored = rows.len();
        if stored == 0 || stored > 1 << LOG_CAPACITY {
            return Err("invalid Shift shard height");
        }
        let height = stored.next_power_of_two();
        let mut main = vec![Val::zero(); stored * WIDTH];
        let mut bytes = ByteCounts::default();
        const GRAIN: usize = 1024;
        crate::bytes::try_fill_rows(
            &mut bytes,
            &mut main,
            rows,
            GRAIN * WIDTH,
            GRAIN,
            |bytes, (_, (output, groups))| {
                for (out, group) in output.chunks_exact_mut(WIDTH).zip(groups) {
                    let first = group[0].ok_or("empty Shift transport row")?;
                    let bucket = first.bucket();
                    let (header, lanes) = out.split_at_mut(HEAD_WIDTH);
                    let h: &mut Head<Val> = header.borrow_mut();
                    let is_sll = matches!(first.opcode, Opcode::SLL | Opcode::SLLW);
                    let is_sra = matches!(first.opcode, Opcode::SRA | Opcode::SRAW);
                    let word = first.word();
                    let shamt = first.shamt();
                    let bit_shift = shamt & 15;
                    let split = if is_sll { 16 - bit_shift } else { bit_shift };
                    h.split[split as usize] = Val::one();
                    let limb_shift = (shamt >> 4) as usize;
                    let selector = match (is_sll, word) {
                        (true, false) => &mut h.left[limb_shift],
                        (true, true) => &mut h.left_w[limb_shift],
                        (false, false) => &mut h.right[limb_shift],
                        (false, true) => &mut h.right_w[limb_shift],
                    };
                    *selector = Val::one();
                    h.sra = Val::from_bool(is_sra && !word);
                    h.sra_w = Val::from_bool(is_sra && word);
                    let mut padding = false;
                    for (lane, fact) in lanes.chunks_exact_mut(LANE_WIDTH).zip(group) {
                        let Some(fact) = fact else {
                            padding = true;
                            continue;
                        };
                        if padding || fact.bucket() != bucket {
                            return Err("invalid Shift transport group");
                        }
                        let r: &mut Lane<Val> = lane.borrow_mut();
                        r.active = Val::one();
                        r.step = step_limbs(fact.step);
                        let limbs = |value: u64| {
                            core::array::from_fn(|i| {
                                Val::from_canonical_u16((value >> (16 * i)) as u16)
                            })
                        };
                        r.b = limbs(fact.left);
                        r.right = limbs(fact.right);
                        let shift_quotient = (fact.right as u16) >> if word { 5 } else { 6 };
                        r.right_q = Val::from_canonical_u16(shift_quotient);
                        bytes.add_bit_range_check(shift_quotient, 10 + u8::from(word));
                        let sign = if !is_sra {
                            0
                        } else if word {
                            (fact.left >> 16) as u16
                        } else {
                            (fact.left >> 48) as u16
                        };
                        r.sign_low = Val::from_canonical_u16(sign & 32767);
                        r.neg = Val::from_bool(sign >= 32768);
                        bytes.add_bit_range_check(sign & 32767, 15);
                        for i in 0..4 {
                            let limb = (fact.left >> (16 * i)) as u32 & 65535;
                            let quotient = (limb >> split) as u16;
                            let remainder = (limb & ((1u32 << split) - 1)) as u16;
                            r.quotient[i] = Val::from_canonical_u16(quotient);
                            r.remainder[i] = Val::from_canonical_u16(remainder);
                            bytes.add_bit_range_check(quotient, (16 - split) as u8);
                            bytes.add_bit_range_check(remainder, split as u8);
                        }
                        let value = fact.bit_stage(shamt);
                        let result = if word { (value as i32) as u64 } else { value };
                        r.result = limbs(result);
                        r.result_sign = Val::from_bool((result as i32) < 0);
                        bytes.add_bit_range_check((result >> 16) as u16 & 0x7fff, 15);
                    }
                }
                Ok(())
            },
        )?;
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
