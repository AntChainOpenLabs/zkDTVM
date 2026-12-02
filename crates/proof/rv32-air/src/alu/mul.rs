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
    pub op: [T; 4],
    pub left: [T; 4],
    pub right: [T; 4],
    pub result: [T; 2],
    pub other: [T; 2],
    pub carry: [T; 4],
    pub left_msb: T,
    pub right_msb: T,
}

const LANES: usize = prover_core::schema::manifest::profile::Profile::Mul.lanes();
const LANE_WIDTH: usize = size_of::<Row<u8>>();
pub const WIDTH: usize = LANE_WIDTH * LANES;
const _: () = assert!(WIDTH == 96);
const OPCODES: [Opcode; 4] = [Opcode::MUL, Opcode::MULH, Opcode::MULHU, Opcode::MULHSU];

pub fn storage_widths() -> Vec<u8> {
    let mut widths = [1; LANE_WIDTH];
    let step = core::mem::offset_of!(Row<u8>, step);
    widths[step..step + 2].fill(2);
    let results = core::mem::offset_of!(Row<u8>, result);
    widths[results..results + 8].fill(2);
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
        13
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
                    EffectTuple {
                        step: r.step.clone(),
                        payload: [
                            opcode,
                            left[0].clone(),
                            left[1].clone(),
                            right[0].clone(),
                            right[1].clone(),
                            result[0].clone(),
                            result[1].clone(),
                            AB::zero_maybe(),
                        ],
                    }
                    .fields(),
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
                    bit_range_precompute_lc(b, carry.clone(), c::<AB>(11));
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
                        top(&r.left[3], &r.left_msb),
                        top(&r.right[3], &r.right_msb),
                    ],
                ));
            }
        }
        {
            let reserved = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            for lane in row.as_ref().chunks_exact(LANE_WIDTH) {
                let r: &Row<AB::VarMaybeExt> = lane.borrow();
                let active = r.op.iter().cloned().sum::<AB::VarMaybeExt>();
                b.recv(active.clone());
                slice_u8_range_lookup(b, active.clone(), 4);
                for _ in 0..4 {
                    b.send(active.clone());
                }
                for _ in &r.carry {
                    b.send(active.clone());
                }
                b.send(r.op[1].clone() + r.op[3].clone());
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
                let mut diagonal: [_; 8] = core::array::from_fn(|_| AB::zero_maybe());
                let mut left_prefix = AB::zero_maybe();
                let mut right_prefix = AB::zero_maybe();
                for i in 0..4 {
                    for j in 0..4 {
                        diagonal[i + j] =
                            diagonal[i + j].clone() + r.left[i].clone() * r.right[j].clone();
                    }
                    left_prefix = left_prefix + r.left[i].clone();
                    right_prefix = right_prefix + r.right[i].clone();
                    diagonal[4 + i] = diagonal[4 + i].clone()
                        + left_sign.clone() * right_prefix.clone()
                        + right_sign.clone() * left_prefix.clone();
                }
                let mut previous = AB::zero_maybe();
                for (i, coeffs) in diagonal.chunks_exact(2).enumerate() {
                    let result = r.result[i % 2].clone();
                    let other = r.other[i % 2].clone();
                    let (low, high) = if i < 2 { (other, result) } else { (result, other) };
                    let product = low.clone() + r.op[0].clone() * (high - low);
                    let carry = r.carry[i].clone();
                    b.assert_eq(
                        coeffs[0].clone() + base.clone() * coeffs[1].clone() + previous,
                        product + c::<AB>(65536) * carry.clone(),
                    );
                    previous = carry;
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
        let stored = spans.iter().map(|span| span.len()).sum::<usize>().div_ceil(LANES);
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
                for (row, &record) in rows.chunks_exact_mut(LANE_WIDTH).zip(records) {
                    let q: &mut Row<Val> = row.borrow_mut();
                    q.step = step_limbs(record.step);
                    let slot = OPCODES
                        .iter()
                        .position(|&opcode| opcode == record.opcode())
                        .expect("MUL packet opcode");
                    q.op[slot] = Val::one();
                    let left = record.a.to_le_bytes();
                    let right = record.b.to_le_bytes();
                    delta.add_u8_range_checks(&left);
                    delta.add_u8_range_checks(&right);
                    q.left = left.map(Val::from_canonical_u8);
                    q.right = right.map(Val::from_canonical_u8);
                    let left_msb = left[3] >> 7;
                    let right_msb = right[3] >> 7;
                    let left_sign = u8::from(slot == 1 || slot == 3) * left_msb;
                    let right_sign = u8::from(slot == 1) * right_msb;
                    q.left_msb = Val::from_canonical_u8(left_msb);
                    q.right_msb = Val::from_canonical_u8(right_msb);
                    if slot == 1 || slot == 3 {
                        delta.add_u8_range_checks(&[(left[3] & 127) << 1, (right[3] & 127) << 1]);
                    }
                    let mut coefficients = [0u32; 8];
                    let mut left_prefix = 0;
                    let mut right_prefix = 0;
                    for i in 0..4 {
                        for j in 0..4 {
                            coefficients[i + j] += u32::from(left[i]) * u32::from(right[j]);
                        }
                        left_prefix += u32::from(left[i]);
                        right_prefix += u32::from(right[i]);
                        coefficients[4 + i] += 255
                            * (u32::from(left_sign) * right_prefix
                                + u32::from(right_sign) * left_prefix);
                    }
                    let mut previous = 0;
                    let mut product = [0u8; 8];
                    for i in 0..4 {
                        let total = coefficients[2 * i] + 256 * coefficients[2 * i + 1] + previous;
                        product[2 * i..2 * i + 2].copy_from_slice(&(total as u16).to_le_bytes());
                        previous = total >> 16;
                        q.carry[i] = Val::from_canonical_u32(previous);
                        delta.add_bit_range_check(previous as u16, 11);
                    }
                    let (low, high) = product.split_at(4);
                    let (result, other) = if slot == 0 { (low, high) } else { (high, low) };
                    let limbs = |bytes: &[u8], delta: &mut crate::bytes::ByteBatch<'_, '_>| {
                        core::array::from_fn(|i| {
                            let v = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
                            delta.add_u16_range_check(v);
                            Val::from_canonical_u16(v)
                        })
                    };
                    q.result = limbs(result, delta);
                    q.other = limbs(other, delta);
                }
            },
        );
        let height = stored.next_power_of_two();
        Ok(Self {
            main: CompressedMatrix::new(
                RowMajorMatrix::new(main, WIDTH),
                PaddingRow::Zero { width: WIDTH },
                height,
            ),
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
