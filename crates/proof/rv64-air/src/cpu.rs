//! Instruction-ordered RV64 CPU chip with Twist register file and single Effect bus.
//!
//! Constraint specification
//! Each active row executes a ROM instruction or the second step of a wide multiply.
//! The ROM lookup binds the decoded opcode, register selectors, and immediate.
//! The register interface threads the architectural read and write values.
//! Instruction flags select exactly the corresponding arithmetic or memory relation.
//! Byte and bit lookups constrain limb decompositions and signed selectors.
//! The ROM, row links, and public cuts use the absolute instruction index `PC / 4`.
//! The lowest valid fetch index is eight. Zero denotes HALT. Sequential steps add one.
//! Branches select the ROM target or fallthrough. JALR checks the aligned
//! target against the register sum. Link values remain byte addresses.
//! Non-full rows bind the low-step limb and permit a carry only at 65535.
//! CpuFull derives the step from the fixed cursor and public starting step.
//! Public cuts bind the first and last execution states to their adjacent units.

use ::protocol::chip::{ChipIdentity, HartChip};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use prover_core::{
    engine::{
        global_rows::{AdjacentRelation, LinearClaim},
        sumcheck::SumcheckTranscript,
        twist::{self, ReadColumns, RegisterColumns},
    },
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
    protocol::{Challenge, Val},
    schema::manifest::tree::NativeHasher,
    InteractionKind,
};
use rv64::{byte::ByteRecord, ByteOpcode};

pub const NAME: &str = "Cpu";
pub const FULL_NAME: &str = "CpuFull";
/// Clock width for the CpuFull layout. Proof-wide step budgets apply separately.
pub const FULL_CLOCK_BITS: usize = 31;
pub const FULL_CLOCK_LIMIT: u32 = 1 << FULL_CLOCK_BITS;
pub const LOG_CAPACITY: usize = 23;
pub const START_PC: usize = 0;
pub const END_PC: usize = 1;
pub const START_STEP: usize = 2;
pub const END_STEP: usize = 4;
pub const START_MICRO: usize = 6;
pub const END_MICRO: usize = 7;
pub const POPULATION: usize = 8;
pub const INITIAL_RF: usize = 9;
pub const FINAL_RF: usize = INITIAL_RF + 16;
pub const PUBLIC_WIDTH: usize = FINAL_RF + 16;

/// Number of fields in the trusted ROM lookup tuple (excluding `Prep[0] = is_real`).
pub const ROM_TUPLE_WIDTH: usize =
    prover_core::schema::static_provider::CatalogKind::Program.width() - 1;

pub fn rom_sentinel_denominator<E: AbstractField>(alpha: E, beta: E) -> E {
    use ::protocol::interaction::NativeLookupKey;
    alpha
        + E::from_canonical_u16(super::relations::Relation::Rom as u16)
        + beta.exp_u64((ROM_TUPLE_WIDTH + 2) as u64)
            * E::from_canonical_u32(NativeLookupKey::Request as u32)
}

/// Effect bus tuple width shared by RAM, Bitwise, Shift, Mul, DivRem, Precompile, Input, and U256Extra.
pub const EFFECT_WIDTH: usize = 15;

/// Global relation IDs emitted on the unified Effect bus.
pub const EFFECT_RAM: u32 = super::relations::Relation::RamEffect as u32;
pub const EFFECT_BITWISE: u32 = super::relations::Relation::BitwiseEffect as u32;
pub const EFFECT_SHIFT: u32 = super::relations::Relation::ShiftEffect as u32;
pub const EFFECT_MULDIV: u32 = super::relations::Relation::MulDivEffect as u32;
pub const EFFECT_NUMERIC: u32 = super::relations::Relation::NumericCall as u32;
pub const EFFECT_INPUT: u32 = super::relations::Relation::InputCall as u32;
pub const EFFECT_U256_EXTRA: u32 = super::relations::Relation::U256ExtraCall as u32;

mod ops;
pub mod record;
pub mod rom;
mod row;
pub mod witness;

pub(crate) use row::full_source;
pub use row::{ecall_main, full_columns, storage_widths, tail_columns, Row, FULL_WIDTH, WIDTH};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct ByteSlot<T> {
    pub active: T,
    pub a1: T,
    pub b: T,
    pub c: T,
}

impl<F: Field> ByteSlot<F> {
    fn set_u16(&mut self, value: u16, bytes: &mut impl ByteRecord) {
        self.active = F::one();
        self.a1 = F::from_canonical_u16(value);
        self.b = F::zero();
        self.c = F::zero();
        bytes.add_u16_range_check(value);
    }

    fn set_bit_range(&mut self, value: u16, width: u8, bytes: &mut impl ByteRecord) {
        self.active = F::one();
        self.a1 = F::from_canonical_u16(value);
        self.b = F::from_canonical_u8(width);
        self.c = F::zero();
        bytes.add_bit_range_check(value, width);
    }
}

pub const REGISTERS: usize = offset_of!(Row<u8>, registers);
const DESTINATION_HIGH: usize = REGISTERS
    + offset_of!(RegisterColumns<u8>, reads)
    + 2 * size_of::<ReadColumns<u8>>()
    + offset_of!(ReadColumns<u8>, high);
const STEP: usize = offset_of!(Row<u8>, step);
const NEXT_STEP: usize = offset_of!(Row<u8>, next_step);

impl<T: AbstractField> Row<T> {
    fn active(&self) -> T {
        self.registers.reads[2].enabled() + self.is_micro.clone()
    }
}

const PC_LINK: AdjacentRelation = AdjacentRelation {
    outgoing: &[(offset_of!(Row<u8>, next_pc), 1)],
    incoming: &[(offset_of!(Row<u8>, pc), 1)],
    incoming_constant: 0,
    terminal_zero: false,
};
pub const FULL_ADJACENT: &[AdjacentRelation] = &[PC_LINK];

pub const ADJACENT: &[AdjacentRelation] = &[
    AdjacentRelation {
        outgoing: &[
            (offset_of!(Row<u8>, is_micro), 1),
            (DESTINATION_HIGH, 1),
            (DESTINATION_HIGH + 1, 1),
            (DESTINATION_HIGH + 2, 1),
            (DESTINATION_HIGH + 3, 1),
        ],
        incoming: &[(offset_of!(Row<u8>, previous_active), 1)],
        incoming_constant: 0,
        terminal_zero: false,
    },
    PC_LINK,
    AdjacentRelation {
        outgoing: &[(NEXT_STEP, 1)],
        incoming: &[(STEP, 1)],
        incoming_constant: 0,
        terminal_zero: false,
    },
    AdjacentRelation {
        outgoing: &[(NEXT_STEP + 1, 1)],
        incoming: &[(STEP + 1, 1)],
        incoming_constant: 0,
        terminal_zero: false,
    },
    AdjacentRelation {
        outgoing: &[(offset_of!(Row<u8>, next_micro), 1)],
        incoming: &[(offset_of!(Row<u8>, is_micro), 1)],
        incoming_constant: 0,
        terminal_zero: false,
    },
];

fn limbs_f<F: AbstractField>(w: u32) -> [F; 2] {
    [F::from_canonical_u16(w as u16), F::from_canonical_u16((w >> 16) as u16)]
}

fn add_sub_limbs(a: [u16; 4], b: [u16; 4], sub: bool) -> ([u16; 4], [bool; 4]) {
    let mut carry = [false; 4];
    let mut bit = 0i32;
    let result = core::array::from_fn(|i| {
        let rhs = i32::from(b[i]) + bit;
        let sum = i32::from(a[i]) + if sub { -rhs } else { rhs };
        carry[i] = !(0..65536).contains(&sum);
        bit = i32::from(carry[i]);
        sum as u16
    });
    (result, carry)
}

#[derive(Clone, Copy)]
pub struct Air {
    pub log_capacity: usize,
    pub full: bool,
}

impl Default for Air {
    fn default() -> Self {
        Self { log_capacity: LOG_CAPACITY, full: false }
    }
}

impl Air {
    pub fn source_profile(self) -> super::SourceProfile {
        super::SourceProfile {
            mandatory: false,
            maximum_height: self.log_capacity,
            exact_height: None,
        }
    }
}

impl Air {
    fn main_width(self) -> usize {
        if self.full {
            FULL_WIDTH
        } else {
            WIDTH
        }
    }

    fn expanded_columns<T: AbstractField>(self, mut columns: Vec<T>) -> Vec<T> {
        if self.full {
            columns.resize(WIDTH, T::zero());
            for column in 0..FULL_WIDTH {
                let original = full_source(column);
                if column != original {
                    columns.swap(column, original);
                }
            }
            columns[0] = columns[4].clone(); // fetch_pc
            columns[1] = T::one(); // previous_active
            let r: &mut Row<T> = columns.as_mut_slice().borrow_mut();
            for read in &mut r.registers.reads[..2] {
                read.high[0] = T::one() - read.high[1].clone();
            }
            r.rom_c = [r.rom_b[0].clone(), T::from_canonical_u16(65535) * r.fill_b.clone()];
            r.fill_c = r.fill_b.clone();
            let add = r.is_static.clone();
            let external = r.is_ext.clone();
            r.is_static = r.registers.reads[2].enabled()
                - add
                - r.is_cmp.clone()
                - r.is_branch.clone()
                - r.is_jalr.clone()
                - external.clone();
            r.is_ext = external - r.is_mem.clone() - r.is_ecall.clone();
            let (ba, aw, bw) = r.byte_layout();
            r.byte_b.active = ba;
            r.byte_a.b = aw;
            r.byte_b.b = bw;
        } else {
            // add_family = main - other selectors - static is an involution
            // in the static column. main is zero on micro and padding rows.
            let r: &mut Row<T> = columns.as_mut_slice().borrow_mut();
            r.is_static = r.add_family();
        }
        // Twist opens the physical register value. Here restore the
        // local RHS affinely, including the sign extension. Microsteps
        // and padding have a zero ROM sentinel.
        let r: &mut Row<T> = columns.as_mut_slice().borrow_mut();
        for i in 0..4 {
            let literal = if i < 2 {
                r.rom_c[i].clone()
            } else {
                T::from_canonical_u16(65535) * r.fill_c.clone()
            };
            r.registers.reads[1].word[i] += literal;
        }
        columns
    }
}

impl BaseAir<Val> for Air {
    fn width(&self) -> usize {
        self.main_width()
    }
}

impl<AB: NativeAirBuilder<F = Val>> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        self.main_width()
    }
    fn num_public_values(&self) -> usize {
        PUBLIC_WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        ROM_TUPLE_WIDTH + 3
    }
    fn build(&self, builder: &mut AB) {
        {
            let columns = self.expanded_columns(builder.main().to_vec());
            let row: &Row<AB::VarMaybeExt> = columns.as_slice().borrow();
            // 1. ROM fetch
            use ::protocol::bus::{BusTuple, EffectTuple};
            builder.retain_request_lookup(
                c::<AB>(super::relations::Relation::Rom as u32),
                row.rom_fields(),
            );
            // 2. Unified Effect bus
            let effect = row.ext_bus.clone()
                + row.is_mem.clone() * c::<AB>(EFFECT_RAM)
                + row.ecall_b1.clone() * c::<AB>(EFFECT_NUMERIC)
                + (row.is_ecall.clone() - row.ecall_b1.clone()) * c::<AB>(EFFECT_INPUT)
                + row.is_micro.clone() * c::<AB>(EFFECT_U256_EXTRA);
            // Extend the lookup only. The operation residuals in row.rs
            // still use the original predicate, since e0 and e4 are aliased.
            let effect = if self.full {
                effect
                    + (row.add_family() - row.word_add.clone())
                        * c::<AB>(super::relations::Relation::WideHigh as u32)
            } else {
                effect
            };
            let step = if self.full {
                [
                    builder.row_index_limb(START_STEP, false),
                    builder.row_index_limb(START_STEP, true),
                ]
            } else {
                row.step.clone()
            };
            builder.retain_cpu_effect_lookup(
                effect,
                EffectTuple { step, payload: row.effect.clone() }.fields(),
            );
            // 3 & 4. Unified Byte A & Byte B slots
            let byte_kind = c::<AB>(InteractionKind::Byte as u32);
            let add = row.add_family();
            let a_u16 = add.clone() + row.ordered_compare() - row.cmp_signed_hi.clone();
            let a_bit = row.byte_a.active.clone() - a_u16.clone();
            let b_u16 = add - row.word_add.clone() + row.is_jalr.clone();
            let b_bit = row.word_add.clone() + row.cmp_signed_hi.clone() + row.is_byte.clone();
            for (slot, range, bits) in [(&row.byte_a, a_u16, a_bit), (&row.byte_b, b_u16, b_bit)] {
                let opcode = c::<AB>(ByteOpcode::U16Range as u32) * range
                    + c::<AB>(ByteOpcode::BitRange as u32) * bits;
                let denom = builder.lookup_denominator(
                    byte_kind.clone(),
                    [opcode, slot.a1.clone(), AB::zero_maybe(), slot.b.clone(), slot.c.clone()],
                );
                builder.retain_byte_lookup_opcodes(
                    denom,
                    &[ByteOpcode::U16Range, ByteOpcode::BitRange],
                );
            }
            if !self.full {
                for limb in &row.effect[..2] {
                    crate::bytes::air::u16_range_precompute_lc(builder, limb.clone());
                }
                crate::bytes::air::u16_range_precompute_lc(builder, row.step[0].clone());
            }
        }
        {
            let columns = self.expanded_columns(
                builder
                    .project_columns((0..self.main_width()).map(RowColumn::Main))
                    .row_slice(0)
                    .as_ref()
                    .to_vec(),
            );
            let row: &Row<AB::VarMaybeExt> = columns.as_slice().borrow();
            builder.send(AB::one_maybe());
            builder.send(
                row.is_mem.clone()
                    + row.is_ext.clone()
                    + row.is_ecall.clone()
                    + row.is_micro.clone()
                    + if self.full {
                        row.add_family() - row.word_add.clone()
                    } else {
                        AB::zero_maybe()
                    },
            );
            builder.send(row.byte_a.active.clone());
            builder.send(row.byte_b.active.clone());
            if !self.full {
                let wide_add = row.add_family() - row.word_add.clone();
                builder.send(wide_add.clone());
                builder.send(wide_add);
                builder.send(row.active());
            }
        }
        {
            let columns = self.expanded_columns(
                builder
                    .project_columns((0..self.main_width()).map(RowColumn::Main))
                    .row_slice(0)
                    .as_ref()
                    .to_vec(),
            );
            let row: &Row<AB::VarMaybeExt> = columns.as_slice().borrow();
            constrain_row(builder, row, self.full);
            let first = builder.is_first_row();
            let last = builder.is_last_row();
            let public = builder.public().to_vec();
            let pv = |i: usize| -> AB::VarMaybeExt { public[i].clone().into() };
            builder.assert_zero(first.clone() * (row.pc.clone() - pv(START_PC)));
            builder.assert_zero(last.clone() * (row.next_pc.clone() - pv(END_PC)));
            if !self.full {
                let one = AB::one_maybe();
                builder.assert_zero(first.clone() * (row.active() - one.clone()));
                builder.assert_zero(first.clone() * (row.previous_active.clone() - one));
                builder.assert_zero(first.clone() * (row.is_micro.clone() - pv(START_MICRO)));
                builder.assert_zero(last.clone() * (row.next_micro.clone() - pv(END_MICRO)));
                for i in 0..2 {
                    builder.assert_zero(first.clone() * (row.step[i].clone() - pv(START_STEP + i)));
                    builder
                        .assert_zero(last.clone() * (row.next_step[i].clone() - pv(END_STEP + i)));
                }
            }
        }
    }
}

fn c<AB: NativeAirBuilder>(constant: u32) -> AB::VarMaybeExt {
    AB::F::from_canonical_u32(constant).into()
}

fn constrain_row<AB: NativeAirBuilder>(b: &mut AB, r: &Row<AB::VarMaybeExt>, full: bool) {
    let one = AB::one_maybe();
    let [left, right, old] = &r.registers.reads;
    let main = old.enabled();
    let live = if full {
        b.assert_zero(main.clone() - one.clone());
        one.clone()
    } else {
        r.active()
    };
    for flag in [&r.byte_a.active, &r.byte_b.active] {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
    }
    // Full projection injects (pc,1,0,0) and the main gate above enforces main=1.
    if !full {
        for flag in [&live, &r.previous_active, &main, &r.is_micro] {
            b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
        }
        b.assert_zero(r.fetch_pc.clone() - main * r.pc.clone());
        b.assert_zero(live.clone() * (one.clone() - r.previous_active.clone()));
    }
    let mask = c::<AB>(65535);
    let literal = |low: &[AB::VarMaybeExt; 2], sign: &AB::VarMaybeExt, i: usize| {
        if i < 2 {
            low[i].clone()
        } else {
            mask.clone() * sign.clone()
        }
    };
    let write = r.registers.write.clone();
    // The ROM partitions local writebacks. ECALL and external operations
    // keep their own bindings. A discarded write always keeps the old word.
    let link = r.is_static.clone() + r.is_jalr.clone();
    let add = r.add_family();
    let local = link.clone() + add.clone() + r.is_cmp.clone() + r.is_mem.clone();
    let word = r.word_access();
    let sign = r.byte_b.a1.clone();
    let half = r.byte_a.a1.clone() + c::<AB>(32768) * sign.clone();
    let high = mask.clone()
        * (r.word_add.clone() * r.scratch[4].clone()
            + (r.is_mem.clone() - r.is_double.clone() - r.is_byte.clone()) * sign.clone());
    for i in 0..4 {
        let lhs = literal(&r.rom_b, &r.fill_b, i);
        let rhs = literal(&r.rom_c, &r.fill_c, i);
        let result = r.registers.after[i].clone();
        b.assert_zero((live.clone() - left.enabled()) * (left.word[i].clone() - lhs.clone()));
        b.assert_zero((live.clone() - right.enabled()) * (right.word[i].clone() - rhs));
        let jalr_link = match i {
            0 => r.target_or_opcode.clone(),
            1 => r.rom_b[1].clone(),
            _ => AB::zero_maybe(),
        };
        // ROM forces exactly one summand to zero on every static write:
        // copies read rs with B=0, constants read x0 with B=the result.
        // The signed selector carries bit 32 only on static and JALR rows.
        let pc_carry = if i == 2 { link.clone() * r.is_signed.clone() } else { AB::zero_maybe() };
        let expected = pc_carry
            + r.is_static.clone() * (lhs + left.word[i].clone())
            + r.is_jalr.clone() * jalr_link
            + r.is_double.clone() * r.effect[5 + i].clone()
            + match i {
                0 => {
                    add.clone() * r.byte_a.a1.clone()
                        + r.is_cmp.clone() * r.effect[4].clone()
                        + r.is_byte.clone() * r.byte_a.a1.clone()
                        + r.is_half.clone() * half.clone()
                        + word.clone() * r.scratch[6].clone()
                }
                1 => {
                    add.clone() * (sign.clone() + c::<AB>(32768) * r.scratch[4].clone())
                        + r.is_half.clone() * mask.clone() * sign.clone()
                        + word.clone() * half.clone()
                }
                _ => (add.clone() - r.word_add.clone()) * r.effect[i - 2].clone() + high.clone(),
            };
        // Numeric ECALL preserves x5 even when write is set.
        b.assert_zero(
            (one.clone() - write.clone() + r.ecall_b1.clone())
                * (result.clone() - old.word[i].clone())
                + write.clone() * (local.clone() * result - expected),
        );
    }
    r.eval_arithmetic_and_compare(|v| b.assert_zero(v));
    r.eval_memory_constraints(|v| b.assert_zero(v));
    r.eval_call_and_external_bindings(full, |v| b.assert_zero(v));
    if !full {
        let inc = live.clone() - r.next_micro.clone();
        let carry = r.next_step[1].clone() - r.step[1].clone();
        b.assert_zero(carry.clone() * (carry.clone() - inc.clone()));
        b.assert_zero(carry.clone() * (r.step[0].clone() - mask));
        b.assert_zero(r.next_step[0].clone() - r.step[0].clone() + c::<AB>(65536) * carry - inc);
    }
    let jump = r.is_static.clone() + r.is_branch.clone() * r.effect[12].clone();
    let halt = r.is_ecall.clone() * r.scratch[4].clone();
    let seq = live.clone() - r.is_jalr.clone() - jump.clone() - halt - r.next_micro.clone();
    // The JALR sum already exposes bits 2..15 and 16..31.
    let target = r.byte_a.a1.clone() + c::<AB>(16384) * r.byte_b.a1.clone();
    b.assert_zero(
        r.next_pc.clone()
            - (one - live + r.next_micro.clone()) * r.pc.clone()
            - seq * (r.pc.clone() + c::<AB>(1))
            - jump * r.target_or_opcode.clone()
            - r.is_jalr.clone() * target,
    );
    r.eval_byte_constraints(full, |v| b.assert_zero(v));
}

pub fn public_cuts(
    start_pc: u32,
    end_pc: u32,
    initial: &twist::Cut<Val>,
    final_: &twist::Cut<Val>,
) -> Result<[Val; PUBLIC_WIDTH], &'static str> {
    if !rv64::semantics::decoded::valid_pc(u64::from(start_pc))
        || (end_pc != 0 && !rv64::semantics::decoded::valid_pc(u64::from(end_pc)))
    {
        return Err("invalid Cpu byte PC");
    }
    let position = |cut: &twist::Cut<Val>| {
        let [a, b] = cut.step.map(|x| x.as_canonical_u32());
        let micro = cut.microstep.as_canonical_u32();
        if a > 65535 || b > 65535 || micro > 1 || cut.words[0] != [Val::zero(); twist::WORD_LIMBS] {
            return Err("invalid Cpu endpoint");
        }
        Ok(u64::from(a | (b << 16)) + u64::from(micro))
    };
    let population = position(final_)?
        .checked_sub(position(initial)?)
        .filter(|n| *n < u64::from(Val::ORDER_U32))
        .ok_or("invalid Cpu step range")? as u32;
    let mut public = [Val::zero(); PUBLIC_WIDTH];
    public[START_PC] = Val::from_canonical_u32(start_pc / 4);
    public[END_PC] = Val::from_canonical_u32(end_pc / 4);
    public[START_STEP..END_STEP].copy_from_slice(&initial.step);
    public[END_STEP..START_MICRO].copy_from_slice(&final_.step);
    public[START_MICRO] = initial.microstep;
    public[END_MICRO] = final_.microstep;
    public[POPULATION] = Val::from_canonical_u32(population);
    public[INITIAL_RF..FINAL_RF].copy_from_slice(&initial.digest(&mut NativeHasher)?);
    public[FINAL_RF..].copy_from_slice(&final_.digest(&mut NativeHasher)?);
    Ok(public)
}

/// Both raw register endpoints are committed by the public RF digests.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct RegistersProof {
    pub initial: twist::Cut<Val>,
    pub final_: twist::Cut<Val>,
    pub polynomial: twist::Proof<Challenge>,
}

impl RegistersProof {
    pub fn prove(
        main: prover_core::engine::raw::Rows<'_, Val>,
        public: &[Val],
        initial: twist::Cut<Val>,
        final_: twist::Cut<Val>,
        tape: &mut impl SumcheckTranscript<Challenge>,
    ) -> Result<(Self, [LinearClaim<Challenge>; 2]), &'static str> {
        Self::check_cuts(public, &initial, &final_)?;
        let (polynomial, claims) = twist::prove_original(
            main.height(),
            |row, column| main.get(row, REGISTERS + column),
            &initial.words,
            &final_.words,
            tape,
        )?;
        Ok((Self { initial, final_, polynomial }, claims.main_openings(0, REGISTERS)))
    }

    pub fn replay(
        &self,
        public: &[Val],
        height: usize,
        tape: &mut impl SumcheckTranscript<Challenge>,
    ) -> Result<[LinearClaim<Challenge>; 2], &'static str> {
        Self::check_cuts(public, &self.initial, &self.final_)?;
        let ext = |word: [Val; twist::WORD_LIMBS]| word.map(Challenge::from_base);
        let claims = twist::replay(
            height,
            &self.polynomial,
            &self.initial.words.map(ext),
            &self.final_.words.map(ext),
            tape,
            |left, right| if left == right { Ok(()) } else { Err("Cpu Twist equation") },
        )?;
        Ok(claims.main_openings(0, REGISTERS))
    }

    pub fn check_cuts(
        public: &[Val],
        initial: &twist::Cut<Val>,
        final_: &twist::Cut<Val>,
    ) -> Result<(), &'static str> {
        if public.len() != PUBLIC_WIDTH {
            return Err("Cpu public width");
        }
        for (cut, step, micro, digest) in [
            (initial, START_STEP, START_MICRO, INITIAL_RF),
            (final_, END_STEP, END_MICRO, FINAL_RF),
        ] {
            if cut.step != public[step..step + 2]
                || cut.microstep != public[micro]
                || cut.words[0] != [Val::zero(); twist::WORD_LIMBS]
                || cut.digest(&mut NativeHasher)? != public[digest..digest + 16]
            {
                return Err("Cpu register endpoint");
            }
        }
        Ok(())
    }
}

impl AirSchema<Val> for Air {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(if self.full { HartChip::CpuFull } else { HartChip::Cpu })
    }
    fn kernel_hints(&self) -> prover_core::ir::program::KernelHints {
        prover_core::ir::program::KernelHints { full_cubic: self.full, ..Default::default() }
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        self.log_capacity
    }
    fn terminal_step_count(&self) -> Option<(usize, Vec<usize>)> {
        let destination =
            REGISTERS + offset_of!(RegisterColumns<u8>, reads) + 2 * size_of::<ReadColumns<u8>>();
        let high = destination + offset_of!(ReadColumns<u8>, high);
        Some((POPULATION, (high..high + 2).collect()))
    }
}
