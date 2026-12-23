//! RV64 division over unsigned magnitudes with explicit W writeback.
use super::*;
use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u8_range_precompute_lc, u16_range_precompute_lc},
    gadgets::{field::lt_u16::FieldLtU16, is_zero_op_gate_constraints, IsZeroOperation},
};
use ::protocol::{
    bus::{BusTuple, EffectTuple},
    chip::{ChipIdentity, HartChip},
};
use curves::params::Length;

pub const NAME: &str = "DivRem";
pub const LOG_CAPACITY: usize = 20;
pub use rv64::witness::DIVREM_OPCODES as OPCODES;

#[derive(AlignedBorrow, Default, Debug, Clone)]
#[repr(C)]
pub struct Row<T> {
    pub active: T,
    pub step: [T; 2],
    pub op: [T; 8],
    /// Little-endian input limbs. Limbs 1 and 3 store their low 15 bits.
    pub dividend: [T; 4],
    pub divisor: [T; 4],
    /// Bits 31 and 63 complete the original inputs on the Effect bus, including for W.
    pub dividend_msb: [T; 2],
    pub divisor_msb: [T; 2],
    pub dividend_negative: T,
    pub divisor_negative: T,
    pub dividend_abs: [T; 4],
    pub divisor_abs: [T; 8],
    pub abs_carry: [[T; 3]; 2],
    pub quotient: [T; 8],
    pub remainder: [T; 4],
    pub carry: [T; 7],
    pub divisor_zero: IsZeroOperation<T>,
    pub divisor_nonzero: T,
    pub division_by_zero: T,
    pub negative: T,
    pub result: [T; 4],
    pub result_carry: [T; 4],
    pub remainder_lt: FieldLtU16<T, Length<3>>,
    pub result_msb32: T,
}

pub const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 80);

pub fn storage_widths() -> Vec<u8> {
    use core::mem::offset_of;
    let mut width = vec![1; WIDTH];
    for (start, count) in [
        (offset_of!(Row<u8>, step), 2),
        (offset_of!(Row<u8>, dividend), 4),
        (offset_of!(Row<u8>, divisor), 4),
        (offset_of!(Row<u8>, dividend_abs), 4),
        (offset_of!(Row<u8>, remainder), 4),
        (offset_of!(Row<u8>, carry), 7),
        (offset_of!(Row<u8>, result), 4),
        (offset_of!(Row<u8>, remainder_lt), 1),
    ] {
        width[start..start + count].fill(2);
    }
    width[offset_of!(Row<u8>, divisor_zero)] = 4;
    width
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

fn raw<AB: NativeAirBuilder>(
    limbs: &[AB::VarMaybeExt; 4],
    bits: &[AB::VarMaybeExt; 2],
) -> [AB::VarMaybeExt; 4] {
    let mut raw = limbs.clone();
    for (i, msb) in bits.iter().enumerate() {
        raw[2 * i + 1] = raw[2 * i + 1].clone() + c::<AB>(32768) * msb.clone();
    }
    raw
}

impl<AB: NativeAirBuilder> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        WIDTH
    }

    fn required_max_beta_power(&self) -> usize {
        crate::cpu::EFFECT_WIDTH + 3
    }

    fn build(&self, builder: &mut AB) {
        {
            let cols = builder.main().to_vec();
            let r: &Row<AB::VarMaybeExt> = cols.as_slice().borrow();
            let opcode =
                r.op.iter().zip(OPCODES).map(|(on, op)| on.clone() * c::<AB>(op as u32)).sum();
            builder.retain_request_lookup(
                effect_kind_val::<AB>(EFFECT_MULDIV),
                EffectTuple::rv64(
                    r.step.clone(),
                    opcode,
                    raw::<AB>(&r.dividend, &r.dividend_msb),
                    raw::<AB>(&r.divisor, &r.divisor_msb),
                    r.result.clone(),
                )
                .fields(),
            );
            for limb in [&r.dividend[0], &r.dividend[2], &r.divisor[0], &r.divisor[2]]
                .into_iter()
                .chain(&r.dividend_abs)
                .chain(&r.remainder)
                .chain([&r.result[0], &r.result[2], &r.result[3]])
            {
                u16_range_precompute_lc(builder, limb.clone());
            }
            for high in [&r.dividend[1], &r.dividend[3], &r.divisor[1], &r.divisor[3]] {
                bit_range_precompute_lc(builder, high.clone(), c::<AB>(15));
            }
            bit_range_precompute_lc(
                builder,
                r.result[1].clone() - c::<AB>(32768) * r.result_msb32.clone(),
                c::<AB>(15),
            );
            for carry in &r.carry {
                bit_range_precompute_lc(builder, carry.clone(), c::<AB>(11));
            }
            slice_u8_range_precompute_lc(builder, &r.divisor_abs);
            slice_u8_range_precompute_lc(builder, &r.quotient);
            r.remainder_lt.precompute(builder);
        }
        {
            let cols = builder
                .project_columns((0..WIDTH).map(RowColumn::Main))
                .row_slice(0)
                .as_ref()
                .to_vec();
            let r: &Row<AB::VarMaybeExt> = cols.as_slice().borrow();
            builder.recv(r.active.clone());
            for _ in 0..(15 + 5 + r.carry.len() + 8) {
                builder.send(r.active.clone());
            }
            FieldLtU16::<AB::VarMaybeExt, Length<3>>::lookup(builder, r.divisor_nonzero.clone());
        }
        {
            let cols = builder
                .project_columns((0..WIDTH).map(RowColumn::Main))
                .row_slice(0)
                .as_ref()
                .to_vec();
            let r: &Row<AB::VarMaybeExt> = cols.as_slice().borrow();
            let one = AB::one_maybe();
            let radix = c::<AB>(65536);
            let active = r.active.clone();
            let word = r.op[4..].iter().cloned().sum::<AB::VarMaybeExt>();
            let full = one.clone() - word.clone();
            let signed_full = r.op[0].clone() + r.op[2].clone();
            let signed_word = r.op[4].clone() + r.op[6].clone();
            let div = r.op[0].clone() + r.op[1].clone() + r.op[4].clone() + r.op[5].clone();
            let rem = active.clone() - div.clone();
            let b_neg = r.dividend_negative.clone();
            let c_neg = r.divisor_negative.clone();
            let dividend = raw::<AB>(&r.dividend, &r.dividend_msb);
            let divisor = raw::<AB>(&r.divisor, &r.divisor_msb);
            let divisor_abs = limbs_from_bytes::<AB>(&r.divisor_abs);
            for bit in [&r.active, &r.result_msb32]
                .into_iter()
                .chain(&r.dividend_msb)
                .chain(&r.divisor_msb)
                .chain(&r.op)
                .chain(r.abs_carry.iter().flatten())
                .chain(&r.result_carry)
            {
                builder.assert_zero(bit.clone() * (bit.clone() - one.clone()));
            }
            builder.assert_eq(r.op.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
            for (raw, abs, neg, msb, carry) in [
                (
                    &dividend,
                    &r.dividend_abs,
                    &r.dividend_negative,
                    &r.dividend_msb,
                    &r.abs_carry[0],
                ),
                (&divisor, &divisor_abs, &r.divisor_negative, &r.divisor_msb, &r.abs_carry[1]),
            ] {
                builder.assert_eq(
                    neg.clone(),
                    signed_full.clone() * msb[1].clone() + signed_word.clone() * msb[0].clone(),
                );
                for i in 0..4 {
                    let previous = if i == 0 { AB::zero_maybe() } else { carry[i - 1].clone() };
                    let next = if i == 3 { one.clone() } else { carry[i].clone() };
                    // A negative limb adds twice the absolute value, turning
                    // raw - abs into the two's complement sum raw + abs.
                    let t = active.clone() * (raw[i].clone() - abs[i].clone())
                        + neg.clone() * (abs[i].double() + previous - radix.clone() * next);
                    builder.assert_zero(if i < 2 {
                        t
                    } else {
                        full.clone() * t + word.clone() * abs[i].clone()
                    });
                }
                // The two's complement sum must be 2^32 on negative W inputs.
                builder.assert_zero(word.clone() * neg.clone() * (carry[1].clone() - one.clone()));
            }

            let zero = r.divisor_zero.result.clone();
            is_zero_op_gate_constraints(
                builder,
                divisor_abs.iter().cloned().sum(),
                r.divisor_zero.inverse.clone(),
                zero.clone(),
                active.clone(),
            );
            builder.assert_eq(r.divisor_nonzero.clone(), active.clone() * (one - zero.clone()));
            r.remainder_lt.eval(builder, &r.remainder, &divisor_abs, r.divisor_nonzero.clone());

            // Convolve bytes, then close each pair of coefficients with one radix-65536 carry.
            // The 11-bit carry and byte ranges keep every integer residual below the field prime.
            // As for Mul, move the upper-byte product to the next pair.
            let q = limbs_from_bytes::<AB>(&r.quotient);
            let mut previous_upper = AB::zero_maybe();
            for i in 0usize..8 {
                let terms = i.saturating_sub(3)..=i.min(3);
                let upper = terms
                    .clone()
                    .map(|j| r.quotient[2 * j + 1].clone() * r.divisor_abs[2 * (i - j) + 1].clone())
                    .sum::<AB::VarMaybeExt>();
                let pairs = terms
                    .map(|j| q[j].clone() * divisor_abs[i - j].clone())
                    .sum::<AB::VarMaybeExt>();
                let mut value = pairs + previous_upper - radix.clone() * upper.clone();
                previous_upper = upper;
                if i < 4 {
                    value = value + r.remainder[i].clone() - r.dividend_abs[i].clone();
                }
                if i > 0 {
                    value = value + r.carry[i - 1].clone();
                }
                if i < 7 {
                    value = value - radix.clone() * r.carry[i].clone();
                }
                builder.assert_zero(active.clone() * value);
            }

            // Quotient overflow wraps at the selected width.
            // For a zero divisor, DIV returns all ones and REM retains the dividend.
            let zero_div = r.division_by_zero.clone();
            builder.assert_eq(zero_div.clone(), div.clone() * zero);
            let q_neg = b_neg.clone() + c_neg.clone() - c::<AB>(2) * b_neg.clone() * c_neg;
            builder.assert_eq(
                r.negative.clone(),
                (div.clone() - zero_div.clone()) * q_neg + rem.clone() * b_neg,
            );
            let quotient = limbs_from_bytes::<AB>(&r.quotient);
            for i in 0..4 {
                let result = r.result[i].clone();
                builder.assert_zero(zero_div.clone() * (result.clone() - c::<AB>(65535)));
                // Bind DIV and REM magnitudes independently so selectors stay cubic.
                let lower_carry =
                    if i == 0 { AB::zero_maybe() } else { r.result_carry[i - 1].clone() };
                let signed_sum = r.negative.clone()
                    * (c::<AB>(2) * result.clone() + lower_carry
                        - radix.clone() * r.result_carry[i].clone());
                let residual = (active.clone() - zero_div.clone()) * result.clone()
                    - (div.clone() - zero_div.clone()) * quotient[i].clone()
                    - rem.clone() * r.remainder[i].clone()
                    - signed_sum;
                if i < 2 {
                    builder.assert_zero(residual);
                } else {
                    builder.assert_zero(full.clone() * residual);
                    builder.assert_zero(
                        word.clone() * (result - c::<AB>(65535) * r.result_msb32.clone()),
                    );
                }
            }
        }
    }
}

/// A full-width CPU division or remainder request. W retains both high input halves on the bus.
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
        let slot = OPCODES.iter().position(|&op| op == opcode).ok_or("invalid DivRem opcode")?;
        Ok(Self { step, slot, left, right })
    }
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

fn limbs(word: u64) -> [u16; 4] {
    core::array::from_fn(|i| (word >> (16 * i)) as u16)
}

impl Row<Val> {
    fn populate(&mut self, fact: Fact, bytes: &mut impl ByteRecord) {
        self.active = Val::one();
        self.step = step_limbs(fact.step);
        self.op[fact.slot] = Val::one();
        let opcode = OPCODES[fact.slot];
        let is_word = matches!(opcode, Opcode::DIVW | Opcode::DIVUW | Opcode::REMW | Opcode::REMUW);
        let signed = matches!(opcode, Opcode::DIV | Opcode::REM | Opcode::DIVW | Opcode::REMW);
        let is_division =
            matches!(opcode, Opcode::DIV | Opcode::DIVU | Opcode::DIVW | Opcode::DIVUW);
        let operand = |raw: u64| -> (bool, u64) {
            match (is_word, signed) {
                (true, true) => ((raw as i32) < 0, u64::from((raw as i32).unsigned_abs())),
                (true, false) => (false, u64::from(raw as u32)),
                (false, true) => ((raw as i64) < 0, (raw as i64).unsigned_abs()),
                (false, false) => (false, raw),
            }
        };
        let (left_neg, dividend) = operand(fact.left);
        let (right_neg, divisor) = operand(fact.right);
        self.dividend_negative = Val::from_bool(left_neg);
        self.divisor_negative = Val::from_bool(right_neg);
        let [left_carries, right_carries] = &mut self.abs_carry;
        for (input, negative, out, bits, carries) in [
            (fact.left, left_neg, &mut self.dividend, &mut self.dividend_msb, left_carries),
            (fact.right, right_neg, &mut self.divisor, &mut self.divisor_msb, right_carries),
        ] {
            let mut nonzero_prefix = false;
            for (i, limb) in limbs(input).into_iter().enumerate() {
                if i % 2 == 0 {
                    bytes.add_u16_range_check(limb);
                    out[i] = Val::from_canonical_u16(limb);
                } else {
                    bytes.add_bit_range_check(limb & 32767, 15);
                    out[i] = Val::from_canonical_u16(limb & 32767);
                    bits[i / 2] = Val::from_bool(limb >> 15 != 0);
                }
                nonzero_prefix |= limb != 0;
                if i < 3 && (!is_word || i < 2) {
                    carries[i] = Val::from_bool(negative && nonzero_prefix);
                }
            }
        }
        let (quotient, remainder) =
            if divisor == 0 { (0, dividend) } else { (dividend / divisor, dividend % divisor) };
        self.division_by_zero = Val::from_bool(is_division && divisor == 0);
        self.divisor_nonzero = Val::from_bool(divisor != 0);
        let divisor_limbs = limbs(divisor);
        self.divisor_zero.populate(divisor_limbs.iter().map(|&v| u32::from(v)).sum());
        let remainder_limbs = limbs(remainder);
        if divisor != 0 {
            self.remainder_lt.populate(&remainder_limbs, &divisor_limbs, bytes);
        }

        let negative = if is_division { divisor != 0 && left_neg != right_neg } else { left_neg };
        self.negative = Val::from_bool(negative);
        let magnitude = if is_division { quotient } else { remainder };
        let result = if is_division && divisor == 0 {
            u64::MAX
        } else if negative {
            magnitude.wrapping_neg()
        } else {
            magnitude
        };
        let result = if is_word { (result as i32) as u64 } else { result };
        let result_limbs = limbs(result);
        self.result = result_limbs.map(Val::from_canonical_u16);
        self.result_msb32 = Val::from_bool(result_limbs[1] >> 15 != 0);
        let mut nonzero_prefix = false;
        for (carry, limb) in self.result_carry.iter_mut().zip(result_limbs) {
            nonzero_prefix |= limb != 0;
            *carry = Val::from_bool(nonzero_prefix);
        }
        let dividend_limbs = limbs(dividend);
        self.dividend_abs = dividend_limbs.map(Val::from_canonical_u16);
        self.remainder = remainder_limbs.map(Val::from_canonical_u16);
        for limb in dividend_limbs.into_iter().chain(remainder_limbs).chain([
            result_limbs[0],
            result_limbs[2],
            result_limbs[3],
        ]) {
            bytes.add_u16_range_check(limb);
        }
        bytes.add_bit_range_check(result_limbs[1] & 32767, 15);
        let divisor_bytes = divisor.to_le_bytes();
        let quotient_bytes = quotient.to_le_bytes();
        self.divisor_abs = divisor_bytes.map(Val::from_canonical_u8);
        self.quotient = quotient_bytes.map(Val::from_canonical_u8);
        bytes.add_u8_range_checks(&divisor_bytes);
        bytes.add_u8_range_checks(&quotient_bytes);
        let diagonal = |k: usize| {
            (k.saturating_sub(7)..=k.min(7))
                .map(|i| u32::from(quotient_bytes[i]) * u32::from(divisor_bytes[k - i]))
                .sum::<u32>()
        };
        let mut previous = 0;
        for i in 0..8 {
            let total = diagonal(2 * i)
                + 256 * diagonal(2 * i + 1)
                + previous
                + u32::from(remainder_limbs.get(i).copied().unwrap_or(0));
            debug_assert_eq!(total as u16, dividend_limbs.get(i).copied().unwrap_or(0));
            previous = total >> 16;
            if i < 7 {
                debug_assert!(previous < 2048);
                self.carry[i] = Val::from_canonical_u32(previous);
                bytes.add_bit_range_check(previous as u16, 11);
            }
        }
        debug_assert_eq!(previous, 0);
    }
}

impl Record {
    pub fn trace(spans: &[&[Fact]]) -> Result<Self, &'static str> {
        let count = spans.iter().map(|span| span.len()).sum::<usize>();
        if count == 0 || count > 1 << LOG_CAPACITY {
            return Err("invalid DivRem shard height");
        }
        let height = count.next_power_of_two();
        let mut main = vec![Val::zero(); count * WIDTH];
        let mut bytes = ByteCounts::default();
        const GRAIN: usize = 2048;
        super::fill_spans(&mut bytes, &mut main, spans, 1, WIDTH, GRAIN, |bytes, rows, facts| {
            for (slice, &fact) in rows.chunks_exact_mut(WIDTH).zip(facts) {
                let row: &mut Row<Val> = slice.borrow_mut();
                row.populate(fact, bytes);
            }
        });
        let padding =
            if count == height { PaddingRow::None } else { PaddingRow::Zero { width: WIDTH } };
        Ok(Self {
            main: CompressedMatrix::new(RowMajorMatrix::new(main, WIDTH), padding, height),
            bytes,
        })
    }
}

impl AirSchema<Val> for Air {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(HartChip::DivRem)
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        self.log_capacity
    }
}
