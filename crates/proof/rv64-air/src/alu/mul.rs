use super::*;
use crate::bytes::air::{
    bit_range_precompute_lc, slice_u8_range_lookup, slice_u8_range_precompute_lc,
};
use ::protocol::{
    bus::{BusTuple, EffectTuple},
    chip::{ChipIdentity, HartChip},
};

pub const NAME: &str = "Mul";
pub const LOG_CAPACITY: usize = 21;

#[derive(AlignedBorrow, Clone, Copy)]
#[repr(C)]
pub struct Row<T> {
    pub step: [T; 2],
    pub op: [T; 5],
    pub left: [T; 8],
    pub right: [T; 8],
    pub result: [T; 4],
    pub other: [T; 4],
    pub carry: [T; 8],
    pub left_msb: T,
    pub right_msb: T,
}

const LANES: usize = prover_core::schema::manifest::profile::Profile::Mul.lanes();
const LANE_WIDTH: usize = size_of::<Row<u8>>();
pub const WIDTH: usize = LANE_WIDTH * LANES;
const _: () = assert!(WIDTH == 164);
pub use rv64::witness::MUL_OPCODES as OPCODES;

pub fn storage_widths() -> Vec<u8> {
    let mut widths = [1; LANE_WIDTH];
    let step = core::mem::offset_of!(Row<u8>, step);
    widths[step..step + 2].fill(2);
    let results = core::mem::offset_of!(Row<u8>, result);
    widths[results..results + 16].fill(2);
    widths.repeat(LANES)
}

#[derive(Clone, Copy)]
pub struct Air {
    pub log_capacity: usize,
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
    fn build(&self, b: &mut AB) {
        {
            let main = b.main().to_vec();
            for lane in main.as_slice().chunks_exact(LANE_WIDTH) {
                let r: &Row<AB::VarMaybeExt> = lane.borrow();
                let opcode =
                    r.op.iter().zip(OPCODES).map(|(on, op)| on.clone() * c::<AB>(op as u32)).sum();
                let left = limbs_from_bytes::<AB>(&r.left);
                let right = limbs_from_bytes::<AB>(&r.right);
                let result = r.result.clone();
                b.retain_request_lookup(
                    effect_kind_val::<AB>(EFFECT_MULDIV),
                    EffectTuple::rv64(r.step.clone(), opcode, left, right, result).fields(),
                );
                let operands = r.left.iter().chain(&r.right).cloned().collect::<Vec<_>>();
                slice_u8_range_precompute_lc(b, &operands);
                for value in r.result.iter().chain(&r.other) {
                    let d = b.lookup_denominator(
                        byte_kind::<AB>(),
                        [
                            c::<AB>(ByteOpcode::U16Range as u32),
                            value.clone(),
                            AB::zero_maybe(),
                            AB::zero_maybe(),
                            AB::zero_maybe(),
                        ],
                    );
                    b.retain_byte_lookup_opcodes(d, &[ByteOpcode::U16Range]);
                }
                for carry in &r.carry {
                    bit_range_precompute_lc(b, carry.clone(), c::<AB>(12));
                }
                let top = |byte: &AB::VarMaybeExt, sign: &AB::VarMaybeExt| {
                    c::<AB>(2) * (byte.clone() - c::<AB>(128) * sign.clone())
                };
                b.retain_precomputed(b.lookup_denominator(
                    byte_kind::<AB>(),
                    vec![
                        c::<AB>(ByteOpcode::U8Range as u32),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                        top(&r.left[7], &r.left_msb),
                        top(&r.right[7], &r.right_msb),
                    ],
                ));
                bit_range_precompute_lc(
                    b,
                    r.result[1].clone() - c::<AB>(32768) * r.left_msb.clone(),
                    c::<AB>(15),
                );
            }
        }
        {
            let reserved = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            for lane in row.as_ref().chunks_exact(LANE_WIDTH) {
                let r: &Row<AB::VarMaybeExt> = lane.borrow();
                let active = r.op.iter().cloned().sum::<AB::VarMaybeExt>();
                b.recv(active.clone());
                let full = active.clone() - r.op[4].clone();
                slice_u8_range_lookup(b, active.clone(), 8);
                for i in 0..8 {
                    b.send(if i == 0 { active.clone() } else { full.clone() });
                }
                for i in 0..8 {
                    b.send(if i < 2 { active.clone() } else { full.clone() });
                }
                b.send(r.op[1].clone() + r.op[3].clone());
                b.send(r.op[4].clone());
            }
        }
        {
            let reserved = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            for lane in row.as_ref().chunks_exact(LANE_WIDTH) {
                let r: &Row<AB::VarMaybeExt> = lane.borrow();
                let active = r.op.iter().cloned().sum::<AB::VarMaybeExt>();
                for flag in r.op.iter().chain([&active, &r.left_msb, &r.right_msb]) {
                    b.assert_zero(flag.clone() * (flag.clone() - AB::one_maybe()));
                }
                let base = c::<AB>(256);
                let mask = c::<AB>(255);
                let left_sign =
                    mask.clone() * (r.op[1].clone() + r.op[3].clone()) * r.left_msb.clone();
                let right_sign = mask * r.op[1].clone() * r.right_msb.clone();
                let word = r.op[4].clone();
                let select_low = r.op[0].clone() + word.clone();
                let mut previous = AB::zero_maybe();
                let mut left_prefix = AB::zero_maybe();
                let mut right_prefix = AB::zero_maybe();
                // Packing adjacent coefficients introduces a high-high term
                // at the wrong position. Move it to the next limb exactly.
                let pair = |a: &[AB::VarMaybeExt; 8], j: usize| {
                    a[2 * j].clone() + base.clone() * a[2 * j + 1].clone()
                };
                let upper: [_; 7] = core::array::from_fn(|i: usize| {
                    (i.saturating_sub(3)..=i.min(3))
                        .map(|j| r.left[2 * j + 1].clone() * r.right[2 * (i - j) + 1].clone())
                        .sum::<AB::VarMaybeExt>()
                });
                for i in 0usize..8 {
                    let result = r.result[i % 4].clone();
                    let other = r.other[i % 4].clone();
                    let (hi, lo) = if i < 4 { (other, result) } else { (result, other) };
                    let product = hi.clone() + select_low.clone() * (lo - hi);
                    let carry = r.carry[i].clone();
                    let pairs = (i.saturating_sub(3)..=i.min(3))
                        .map(|j| pair(&r.left, j) * pair(&r.right, i - j))
                        .sum::<AB::VarMaybeExt>();
                    let current = upper.get(i).cloned().unwrap_or_else(AB::zero_maybe);
                    let raw =
                        pairs + previous - product - c::<AB>(65536) * (carry.clone() + current);
                    let mut root = if i < 2 { raw } else { (AB::one_maybe() - word.clone()) * raw };
                    if i >= 4 {
                        let k = 2 * (i - 4);
                        left_prefix = left_prefix + r.left[k].clone();
                        right_prefix = right_prefix + r.right[k].clone();
                        let even_left = left_prefix.clone();
                        let even_right = right_prefix.clone();
                        left_prefix = left_prefix + r.left[k + 1].clone();
                        right_prefix = right_prefix + r.right[k + 1].clone();
                        root = root
                            + left_sign.clone()
                                * (even_right + base.clone() * right_prefix.clone())
                            + right_sign.clone() * (even_left + base.clone() * left_prefix.clone());
                    }
                    b.assert_zero(root);
                    previous = carry + upper.get(i).cloned().unwrap_or_else(AB::zero_maybe);
                }
                for limb in &r.result[2..] {
                    b.assert_zero(
                        word.clone() * (limb.clone() - c::<AB>(65535) * r.left_msb.clone()),
                    );
                }
            }
        }
    }
}

/// A full-width multiplication request from the CPU.
#[derive(Clone, Copy, Debug)]
pub struct Fact {
    step: u32,
    slot: usize,
    left: u64,
    right: u64,
}

impl Fact {
    pub fn device_record(self) -> rv64::witness::AluRecord {
        rv64::witness::AluRecord {
            step: self.step,
            slot: self.slot as u32,
            left: self.left,
            right: self.right,
        }
    }

    pub fn new(step: u32, opcode: Opcode, left: u64, right: u64) -> Result<Self, &'static str> {
        let slot = OPCODES.iter().position(|&op| op == opcode).ok_or("invalid Mul opcode")?;
        Ok(Self { step, slot, left, right })
    }

    fn fill(self, row: &mut Row<Val>, delta: &mut crate::bytes::ByteBatch<'_, '_>) {
        let is_mulw = OPCODES[self.slot] == Opcode::MULW;
        let signed = matches!(OPCODES[self.slot], Opcode::MULH | Opcode::MULHSU);
        row.step = step_limbs(self.step);
        row.op[self.slot] = Val::one();
        let left = self.left.to_le_bytes();
        let right = self.right.to_le_bytes();
        delta.add_u8_range_checks(&left);
        delta.add_u8_range_checks(&right);
        row.left = left.map(Val::from_canonical_u8);
        row.right = right.map(Val::from_canonical_u8);
        let left_msb = left[7] >> 7;
        let right_msb = right[7] >> 7;
        row.right_msb = Val::from_canonical_u8(right_msb);
        if signed {
            delta.add_u8_range_checks(&[(left[7] & 127) << 1, (right[7] & 127) << 1]);
        }

        let mut coefficients = [0u32; 16];
        let mut left_prefix = 0;
        let mut right_prefix = 0;
        let left_sign = u32::from(signed) * u32::from(left_msb);
        let right_sign = u32::from(OPCODES[self.slot] == Opcode::MULH) * u32::from(right_msb);
        for i in 0..8 {
            for j in 0..8 {
                coefficients[i + j] += u32::from(left[i]) * u32::from(right[j]);
            }
            left_prefix += u32::from(left[i]);
            right_prefix += u32::from(right[i]);
            coefficients[8 + i] += 255 * (left_sign * right_prefix + right_sign * left_prefix);
        }
        let mut previous = 0;
        let mut product = [0u16; 8];
        for i in 0..if is_mulw { 2 } else { 8 } {
            // Even with two sign extensions, total <= 267321344 and carry <= 4079.
            let total = coefficients[2 * i] + 256 * coefficients[2 * i + 1] + previous;
            product[i] = total as u16;
            previous = total >> 16;
            row.carry[i] = Val::from_canonical_u32(previous);
            delta.add_bit_range_check(previous as u16, 12);
        }
        if is_mulw {
            let sign = product[1] >> 15;
            let extension = 0u16.wrapping_sub(sign);
            row.left_msb = Val::from_canonical_u16(sign);
            row.result =
                [product[0], product[1], extension, extension].map(Val::from_canonical_u16);
            delta.add_u16_range_check(product[0]);
            delta.add_bit_range_check(product[1] & 32767, 15);
        } else {
            row.left_msb = Val::from_canonical_u8(left_msb);
            let (low, high) = product.split_at(4);
            let (result, other) = if self.slot == 0 { (low, high) } else { (high, low) };
            row.result = core::array::from_fn(|i| Val::from_canonical_u16(result[i]));
            row.other = core::array::from_fn(|i| Val::from_canonical_u16(other[i]));
            for &limb in &product {
                delta.add_u16_range_check(limb);
            }
        }
    }
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

impl Record {
    pub fn trace(spans: &[&[Fact]]) -> Result<Self, &'static str> {
        let stored = spans.iter().map(|span| span.len()).sum::<usize>().div_ceil(LANES);
        if stored == 0 || stored > 1 << LOG_CAPACITY {
            return Err("invalid Mul shard height");
        }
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
            |delta, rows, records| {
                for (row, &fact) in rows.chunks_exact_mut(LANE_WIDTH).zip(records) {
                    fact.fill(row.borrow_mut(), delta);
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
        ChipIdentity::Hart(HartChip::Mul)
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        self.log_capacity
    }
}
