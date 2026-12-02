//! RV32 division over unsigned magnitudes with explicit signed writeback.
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
use rv32::{get_quotient_and_remainder, is_signed_div_rem};

pub const NAME: &str = "DivRem";
pub const LOG_CAPACITY: usize = 20;
const OPS: [Opcode; 4] = [Opcode::DIV, Opcode::DIVU, Opcode::REM, Opcode::REMU];

#[derive(AlignedBorrow, Default, Debug, Clone)]
#[repr(C)]
pub struct Row<T> {
    active: T,
    step: [T; 2],
    op: [T; 4],
    dividend_low: T,
    divisor_low: T,
    dividend_high: T,
    divisor_high: T,
    dividend_msb: T,
    divisor_msb: T,
    dividend_negative: T,
    divisor_negative: T,
    dividend_abs: [T; 2],
    divisor_abs: [T; 4],
    abs_carry: [T; 2],
    quotient: [T; 4],
    remainder: [T; 2],
    carry: [T; 3],
    divisor_zero: IsZeroOperation<T>,
    divisor_nonzero: T,
    division_by_zero: T,
    negative: T,
    result: [T; 2],
    result_carry: [T; 2],
    remainder_lt: FieldLtU16<T, Length<1>>,
}

pub const WIDTH: usize = size_of::<Row<u8>>();

pub fn storage_widths() -> Vec<u8> {
    use core::mem::offset_of;
    let mut width = vec![1; WIDTH];
    for (start, count) in [
        (offset_of!(Row<u8>, step), 2),
        (offset_of!(Row<u8>, dividend_low), 4),
        (offset_of!(Row<u8>, dividend_abs), 2),
        (offset_of!(Row<u8>, remainder), 2),
        (offset_of!(Row<u8>, carry), 3),
        (offset_of!(Row<u8>, result), 2),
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
    low: &AB::VarMaybeExt,
    high: &AB::VarMaybeExt,
    msb: &AB::VarMaybeExt,
) -> [AB::VarMaybeExt; 2] {
    [low.clone(), high.clone() + c::<AB>(32768) * msb.clone()]
}

fn ranged<T: Clone>(r: &Row<T>) -> impl Iterator<Item = T> + '_ {
    [&r.dividend_low, &r.divisor_low]
        .into_iter()
        .chain(&r.dividend_abs)
        .chain(&r.remainder)
        .chain(&r.result)
        .cloned()
}

impl<AB: NativeAirBuilder> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        WIDTH
    }

    fn required_max_beta_power(&self) -> usize {
        16
    }

    fn build(&self, builder: &mut AB) {
        {
            let cols = builder.main().to_vec();
            let r: &Row<AB::VarMaybeExt> = cols.as_slice().borrow();
            let opcode = r.op.iter().zip(OPS).map(|(on, op)| on.clone() * c::<AB>(op as u32)).sum();
            let [b0, b1] = raw::<AB>(&r.dividend_low, &r.dividend_high, &r.dividend_msb);
            let [c0, c1] = raw::<AB>(&r.divisor_low, &r.divisor_high, &r.divisor_msb);
            builder.retain_request_lookup(
                effect_kind_val::<AB>(EFFECT_MULDIV),
                EffectTuple {
                    step: r.step.clone(),
                    payload: [
                        opcode,
                        b0,
                        b1,
                        c0,
                        c1,
                        r.result[0].clone(),
                        r.result[1].clone(),
                        AB::zero_maybe(),
                    ],
                }
                .fields(),
            );
            for limb in ranged(r) {
                u16_range_precompute_lc(builder, limb);
            }
            for high in [&r.dividend_high, &r.divisor_high] {
                bit_range_precompute_lc(builder, high.clone(), c::<AB>(15));
            }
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
            for _ in 0..(ranged(r).count() + 2 + r.carry.len() + 4) {
                builder.send(r.active.clone());
            }
            FieldLtU16::<AB::VarMaybeExt, Length<1>>::lookup(builder, r.divisor_nonzero.clone());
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
            for bit in [&r.active, &r.dividend_msb, &r.divisor_msb]
                .into_iter()
                .chain(&r.op)
                .chain(&r.abs_carry)
                .chain(&r.result_carry)
            {
                builder.assert_zero(bit.clone() * (bit.clone() - one.clone()));
            }
            let active = r.active.clone();
            builder.assert_eq(r.op.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
            let signed = r.op[0].clone() + r.op[2].clone();
            let div = r.op[0].clone() + r.op[1].clone();
            let rem = r.op[2].clone() + r.op[3].clone();
            let b_neg = r.dividend_negative.clone();
            let c_neg = r.divisor_negative.clone();
            builder.assert_eq(b_neg.clone(), signed.clone() * r.dividend_msb.clone());
            builder.assert_eq(c_neg.clone(), signed * r.divisor_msb.clone());

            let dividend = raw::<AB>(&r.dividend_low, &r.dividend_high, &r.dividend_msb);
            let divisor = raw::<AB>(&r.divisor_low, &r.divisor_high, &r.divisor_msb);
            let divisor_abs = limbs_from_bytes::<AB>(&r.divisor_abs);
            for (raw, abs, negative, carry) in [
                (&dividend, &r.dividend_abs, b_neg.clone(), r.abs_carry[0].clone()),
                (&divisor, &divisor_abs, c_neg.clone(), r.abs_carry[1].clone()),
            ] {
                for i in 0..2 {
                    builder.assert_zero(
                        (active.clone() - negative.clone()) * (raw[i].clone() - abs[i].clone()),
                    );
                }
                builder.assert_zero(
                    negative.clone()
                        * (raw[0].clone() + abs[0].clone() - radix.clone() * carry.clone()),
                );
                builder.assert_zero(
                    negative * (raw[1].clone() + abs[1].clone() + carry - radix.clone()),
                );
            }

            let zero = r.divisor_zero.result.clone();
            is_zero_op_gate_constraints(
                builder,
                divisor[0].clone() + divisor[1].clone(),
                r.divisor_zero.inverse.clone(),
                zero.clone(),
                active.clone(),
            );
            builder.assert_eq(r.divisor_nonzero.clone(), active.clone() * (one - zero.clone()));
            r.remainder_lt.eval(builder, &r.remainder, &divisor_abs, r.divisor_nonzero.clone());

            // Convolve bytes, then close each pair of coefficients with one radix-65536 carry.
            // The 11-bit carry and byte ranges keep every integer residual below the field prime.
            let product = |degree: usize| {
                (degree.saturating_sub(3)..=degree.min(3))
                    .map(|i| r.quotient[i].clone() * r.divisor_abs[degree - i].clone())
                    .sum::<AB::VarMaybeExt>()
            };
            for i in 0..4 {
                let mut value = product(2 * i) + c::<AB>(256) * product(2 * i + 1);
                if i < 2 {
                    value = value + r.remainder[i].clone() - r.dividend_abs[i].clone();
                }
                if i > 0 {
                    value = value + r.carry[i - 1].clone();
                }
                if i < 3 {
                    value = value - radix.clone() * r.carry[i].clone();
                }
                builder.assert_zero(active.clone() * value);
            }

            // Quotient overflow wraps naturally because the output uses two limbs.
            // For a zero divisor, DIV returns all ones and REM retains the dividend.
            let zero_div = r.division_by_zero.clone();
            builder.assert_eq(zero_div.clone(), div.clone() * zero);
            let q_neg = b_neg.clone() + c_neg.clone() - c::<AB>(2) * b_neg.clone() * c_neg;
            builder.assert_eq(
                r.negative.clone(),
                (div.clone() - zero_div.clone()) * q_neg + rem.clone() * b_neg,
            );
            let quotient = limbs_from_bytes::<AB>(&r.quotient);
            for i in 0..2 {
                let result = r.result[i].clone();
                builder.assert_zero(zero_div.clone() * (result.clone() - c::<AB>(65535)));
                // Bind DIV and REM magnitudes independently so selectors stay cubic.
                let lower_carry =
                    if i == 0 { AB::zero_maybe() } else { r.result_carry[i - 1].clone() };
                let signed_sum = r.negative.clone()
                    * (c::<AB>(2) * result.clone() + lower_carry
                        - radix.clone() * r.result_carry[i].clone());
                builder.assert_zero(
                    (active.clone() - zero_div.clone()) * result
                        - (div.clone() - zero_div.clone()) * quotient[i].clone()
                        - rem.clone() * r.remainder[i].clone()
                        - signed_sum,
                );
            }
        }
    }
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

fn u16s(word: u32) -> [u16; 2] {
    [word as u16, (word >> 16) as u16]
}

impl Row<Val> {
    fn populate(&mut self, fact: AluRecord, bytes: &mut impl ByteRecord) {
        self.active = Val::one();
        self.step = step_limbs(fact.step);
        let op = fact.opcode();
        let slot = OPS.iter().position(|&candidate| candidate == op).expect("DivRem opcode");
        self.op[slot] = Val::one();
        let [b0, b1] = u16s(fact.a);
        let [c0, c1] = u16s(fact.b);
        self.dividend_low = Val::from_canonical_u16(b0);
        self.divisor_low = Val::from_canonical_u16(c0);
        bytes.add_u16_range_check(b0);
        bytes.add_u16_range_check(c0);
        let mut high = |word: u16| {
            bytes.add_bit_range_check(word & 0x7fff, 15);
            (Val::from_canonical_u16(word & 0x7fff), Val::from_bool(word >> 15 != 0))
        };
        (self.dividend_high, self.dividend_msb) = high(b1);
        (self.divisor_high, self.divisor_msb) = high(c1);
        let signed = is_signed_div_rem(op);
        let b_neg = signed && b1 >> 15 != 0;
        let c_neg = signed && c1 >> 15 != 0;
        self.dividend_negative = Val::from_bool(b_neg);
        self.divisor_negative = Val::from_bool(c_neg);
        let abs = |word: u32| if signed { (word as i32).unsigned_abs() } else { word };
        let dividend = u16s(abs(fact.a));
        let divisor = abs(fact.b).to_le_bytes();
        self.dividend_abs = dividend.map(Val::from_canonical_u16);
        self.divisor_abs = divisor.map(Val::from_canonical_u8);
        self.abs_carry = [Val::from_bool(b0 != 0), Val::from_bool(c0 != 0)];
        let (q, r) = get_quotient_and_remainder(fact.a, fact.b, op);
        let quotient = abs(q).to_le_bytes();
        let remainder = u16s(abs(r));
        self.quotient = quotient.map(Val::from_canonical_u8);
        self.remainder = remainder.map(Val::from_canonical_u16);
        self.divisor_zero.populate(u32::from(c0) + u32::from(c1));
        self.divisor_nonzero = Val::from_bool(fact.b != 0);
        if fact.b != 0 {
            self.remainder_lt.populate(&remainder, &u16s(abs(fact.b)), bytes);
        }
        let div = matches!(op, Opcode::DIV | Opcode::DIVU);
        self.division_by_zero = Val::from_bool(div && fact.b == 0);
        let value = fact.result();
        let negative = if div { fact.b != 0 && b_neg != c_neg } else { b_neg };
        self.negative = Val::from_bool(negative);
        self.result = u16s(value).map(Val::from_canonical_u16);
        self.result_carry = [Val::from_bool(value as u16 != 0), Val::from_bool(value != 0)];
        for limb in dividend.into_iter().chain(remainder).chain(u16s(value)) {
            bytes.add_u16_range_check(limb);
        }
        bytes.add_u8_range_checks(&divisor);
        bytes.add_u8_range_checks(&quotient);
        let mul = u64::from(u32::from_le_bytes(quotient)) * u64::from(u32::from_le_bytes(divisor));
        // Carries are for the unnormalized folded convolution, not the product digits.
        let coefficient = |degree: usize| {
            (degree.saturating_sub(3)..=degree.min(3))
                .map(|i| u32::from(quotient[i]) * u32::from(divisor[degree - i]))
                .sum::<u32>()
        };
        let mut carry = 0;
        for (index, slot) in self.carry.iter_mut().enumerate() {
            let extra = remainder.get(index).copied().unwrap_or(0);
            carry = (coefficient(2 * index)
                + 256 * coefficient(2 * index + 1)
                + u32::from(extra)
                + carry)
                >> 16;
            *slot = Val::from_canonical_u32(carry);
            bytes.add_bit_range_check(carry as u16, 11);
        }
        debug_assert_eq!(mul + u64::from(abs(r)), u64::from(abs(fact.a)));
    }
}

impl Record {
    pub fn trace(spans: &[&[AluRecord]]) -> Result<Self, &'static str> {
        let count = spans.iter().map(|span| span.len()).sum::<usize>();
        if count == 0 {
            return Err("empty DivRem shard");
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
