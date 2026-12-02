//! Instruction-ordered narrow CPU chip with Twist register file and single Effect bus.
//!
//! Constraint specification
//! Each active row executes a ROM instruction or the second step of a wide multiply.
//! The ROM lookup binds the decoded opcode, register selectors, and immediate.
//! The register interface threads the architectural read and write values.
//! Instruction flags select exactly the corresponding arithmetic or memory relation.
//! Byte and bit lookups constrain limb decompositions and signed selectors.
//! Branch and jump constraints select the next PC from the certified operands.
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
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    engine::{
        global_rows::{AdjacentRelation, LinearClaim},
        sumcheck::SumcheckTranscript,
        trace::{CompressedMatrix, PaddingRow},
        twist::{self, ReadColumns, RegisterColumns},
    },
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
    protocol::{Challenge, Val},
    schema::{
        manifest::tree::NativeHasher,
        static_provider::{PROGRAM_ROM_PC_COLUMN, PROGRAM_ROM_TARGET_COLUMN},
    },
    InteractionKind,
};
use rv32::{
    byte::{ByteCounts, ByteLookupEvent, ByteRecord},
    native_record::CpuStepRecord,
    syscalls::SyscallCode,
    ByteOpcode, Inst, Opcode, Operands, ValueSource,
};

pub const NAME: &str = "Cpu";
pub const FULL_NAME: &str = "CpuFull";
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

/// Number of fields in the trusted ROM lookup tuple (excluding Prep[0] = is_real).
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
pub const EFFECT_WIDTH: usize = 10;

/// Global relation IDs emitted on the unified Effect bus.
pub const EFFECT_RAM: u32 = super::relations::Relation::RamEffect as u32;
pub const EFFECT_BITWISE: u32 = super::relations::Relation::BitwiseEffect as u32;
pub const EFFECT_SHIFT: u32 = super::relations::Relation::ShiftEffect as u32;
pub const EFFECT_MULDIV: u32 = super::relations::Relation::MulDivEffect as u32;
pub const EFFECT_NUMERIC: u32 = super::relations::Relation::NumericCall as u32;
pub const EFFECT_INPUT: u32 = super::relations::Relation::InputCall as u32;
pub const EFFECT_U256_EXTRA: u32 = super::relations::Relation::U256ExtraCall as u32;

const U256_SYSCALL_LO: u32 = (SyscallCode::U256XU2048_MUL as u32) & 0xffff;
const U256_SYSCALL_HI: u32 = (SyscallCode::U256XU2048_MUL as u32) >> 16;

#[derive(Clone, Copy, Debug, Default)]
pub struct RomFlags {
    pub is_add: bool,
    pub is_cmp: bool,
    pub is_mem: bool,
    pub is_branch: bool,
    pub is_static: bool,
    pub is_jalr: bool,
    pub is_ext: bool,
    pub is_ecall: bool,
    pub is_sub: bool,
    pub is_signed: bool,
    pub is_store: bool,
    pub is_byte: bool,
    pub is_half: bool,
    pub is_eq: bool,
    pub invert: bool,
    pub ext_bus: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct RomRow {
    pub pc: u32,
    pub opcode: u8,
    pub op_a: u8,
    pub op_b: [u16; 2],
    pub op_c: [u16; 2],
    pub op_a_0: bool,
    pub imm_b: bool,
    pub imm_c: bool,
    pub static_val: [u16; 2],
    pub static_target: u32,
    pub flags: RomFlags,
}

impl RomRow {
    pub fn from_inst(pc: u32, instruction: Inst) -> Self {
        use Operands::*;
        let source = |value| match value {
            ValueSource::Register(reg) => (reg as u32, false),
            ValueSource::Immediate(literal) => (literal, true),
        };
        let (op_a, op_b, op_c, imm_b, imm_c) = match instruction.operands {
            Binary { destination, left, right } => {
                let (b, imm_b) = source(left);
                let (c, imm_c) = source(right);
                (destination as u8, b, c, imm_b, imm_c)
            }
            Load { destination: first, base, offset }
            | Store { source: first, base, offset }
            | Branch { left: first, right: base, offset }
            | Jump { destination: first, base: Some(base), offset } => {
                (first as u8, base as u32, offset, false, true)
            }
            Jump { destination, base: None, offset } => (destination as u8, offset, 0, true, true),
            // Both immediate lanes participate in the AUIPC lookup.
            PcRelative { destination, offset } => (destination as u8, offset, offset, true, true),
            GuestCall => (5, 10, 11, false, false),
            Breakpoint => (0, 0, 0, false, false),
            Unimplemented => (0, 0, 0, true, true),
        };
        let opcode = instruction.kind;
        let limbs_u16 = |w: u32| [w as u16, (w >> 16) as u16];
        let mut flags = RomFlags::default();
        let mut static_val = [0u16; 2];
        let mut static_target = pc.wrapping_add(4);
        match opcode {
            Opcode::ADD => {
                flags.is_add = true;
            }
            Opcode::SUB => {
                flags.is_add = true;
                flags.is_sub = true;
            }
            Opcode::SLT => {
                flags.is_cmp = true;
                flags.is_signed = true;
            }
            Opcode::SLTU => {
                flags.is_cmp = true;
            }
            Opcode::LB => {
                flags.is_mem = true;
                flags.is_byte = true;
                flags.is_signed = true;
            }
            Opcode::LBU => {
                flags.is_mem = true;
                flags.is_byte = true;
            }
            Opcode::LH => {
                flags.is_mem = true;
                flags.is_half = true;
                flags.is_signed = true;
            }
            Opcode::LHU => {
                flags.is_mem = true;
                flags.is_half = true;
            }
            Opcode::LW => {
                flags.is_mem = true;
            }
            Opcode::SB => {
                flags.is_mem = true;
                flags.is_store = true;
                flags.is_byte = true;
            }
            Opcode::SH => {
                flags.is_mem = true;
                flags.is_store = true;
                flags.is_half = true;
            }
            Opcode::SW => {
                flags.is_mem = true;
                flags.is_store = true;
            }
            Opcode::BEQ => {
                flags.is_branch = true;
                flags.is_eq = true;
                static_target = pc.wrapping_add(op_c);
            }
            Opcode::BNE => {
                flags.is_branch = true;
                flags.is_eq = true;
                flags.invert = true;
                static_target = pc.wrapping_add(op_c);
            }
            Opcode::BLT => {
                flags.is_branch = true;
                flags.is_signed = true;
                static_target = pc.wrapping_add(op_c);
            }
            Opcode::BGE => {
                flags.is_branch = true;
                flags.is_signed = true;
                flags.invert = true;
                static_target = pc.wrapping_add(op_c);
            }
            Opcode::BLTU => {
                flags.is_branch = true;
                static_target = pc.wrapping_add(op_c);
            }
            Opcode::BGEU => {
                flags.is_branch = true;
                flags.invert = true;
                static_target = pc.wrapping_add(op_c);
            }
            Opcode::AUIPC => {
                flags.is_static = true;
                static_val = limbs_u16(pc.wrapping_add(op_b));
            }
            Opcode::JAL => {
                flags.is_static = true;
                static_val = limbs_u16(pc.wrapping_add(4));
                static_target = pc.wrapping_add(op_b);
            }
            Opcode::JALR => {
                flags.is_jalr = true;
                static_val = limbs_u16(pc.wrapping_add(4));
            }
            Opcode::XOR | Opcode::OR | Opcode::AND => {
                flags.is_ext = true;
                flags.ext_bus = EFFECT_BITWISE;
            }
            Opcode::SLL | Opcode::SRL | Opcode::SRA => {
                flags.is_ext = true;
                flags.ext_bus = EFFECT_SHIFT;
            }
            Opcode::MUL
            | Opcode::MULH
            | Opcode::MULHU
            | Opcode::MULHSU
            | Opcode::DIV
            | Opcode::DIVU
            | Opcode::REM
            | Opcode::REMU => {
                flags.is_ext = true;
                flags.ext_bus = EFFECT_MULDIV;
            }
            Opcode::ECALL => {
                flags.is_ecall = true;
            }
            Opcode::EBREAK | Opcode::UNIMP => {}
        }
        // External ALU operations have no effects when the result is discarded.
        // Keep the operand selectors and use ordinary sequential writeback.
        if op_a == 0 && flags.is_ext {
            flags.is_ext = false;
            flags.is_static = true;
            flags.ext_bus = 0;
        }
        Self {
            pc,
            opcode: opcode as u8,
            op_a,
            op_b: limbs_u16(op_b),
            op_c: limbs_u16(op_c),
            op_a_0: op_a == 0,
            imm_b,
            imm_c,
            static_val,
            static_target,
            flags,
        }
    }

    pub fn rom_fields<F: Field>(&self) -> [F; ROM_TUPLE_WIDTH] {
        let f = &self.flags;
        assert!(
            if f.is_ext {
                matches!(f.ext_bus, EFFECT_BITWISE | EFFECT_SHIFT | EFFECT_MULDIV)
            } else {
                f.ext_bus == 0
            },
            "ROM external effect bus"
        );
        assert!(
            u8::from(f.is_mem) + u8::from(f.is_ext) + u8::from(f.is_ecall) <= 1,
            "ROM effect classes must be mutually exclusive"
        );
        let supported = f.is_add
            || f.is_cmp
            || f.is_mem
            || f.is_branch
            || f.is_static
            || f.is_jalr
            || f.is_ext
            || f.is_ecall;
        let [b0, b1] = self.rom_b();
        let [c0, c1] = self.rom_c();
        let header = [
            F::from_canonical_u8(if supported { 1 } else { 2 }),
            F::zero(),
            F::zero(),
            F::from_canonical_u16(b0),
            F::from_canonical_u16(b1),
            F::from_canonical_u16(c0),
            F::from_canonical_u16(c1),
            F::from_bool(!f.is_store && !f.is_branch && !self.op_a_0),
            F::from_bool(f.is_cmp),
            F::from_bool(f.is_mem),
            F::from_bool(f.is_branch),
            F::from_bool(f.is_static),
            F::from_bool(f.is_jalr),
            F::from_bool(f.is_ext),
            F::from_bool(f.is_ecall),
            F::from_bool(f.is_sub || f.invert),
            F::from_bool(f.is_signed),
            F::from_bool(f.is_store),
            F::from_bool(f.is_byte),
            F::from_bool(f.is_half),
            F::from_bool(f.is_eq),
            F::from_canonical_u32(f.ext_bus),
        ];
        assert!(!header[0].is_zero(), "ROM fetch tag is reserved for the sentinel");
        let mut tuple = std::array::from_fn(|_| F::zero());
        tuple[..header.len()].clone_from_slice(&header);
        tuple[PROGRAM_ROM_PC_COLUMN - 1] = F::from_canonical_u32(self.pc);
        tuple[PROGRAM_ROM_TARGET_COLUMN - 1] = F::from_canonical_u32(self.target_or_opcode());
        let reads = [
            (if self.imm_b { 0 } else { self.op_b[0] as u8 }, !self.imm_b),
            (if self.imm_c { 0 } else { self.op_c[0] as u8 }, !self.imm_c),
            (self.op_a, true),
        ];
        for (fields, (register, enabled)) in tuple[header.len()..].chunks_exact_mut(8).zip(reads) {
            let g = usize::from(register);
            fields[..4].clone_from_slice(&std::array::from_fn::<_, 4, _>(|i| {
                F::from_bool(enabled && g >> 3 == i)
            }));
            fields[4..7].clone_from_slice(&std::array::from_fn::<_, 3, _>(|i| {
                F::from_bool((g >> 1) & 3 == i + 1)
            }));
            fields[7] = F::from_bool(g & 1 != 0);
        }
        tuple
    }

    fn rom_b(&self) -> [u16; 2] {
        // Static instructions do not use an immediate B operand. JALR reads B
        // from a register, leaving these two limbs available for writeback.
        if self.flags.is_static || self.flags.is_jalr {
            self.static_val
        } else if self.imm_b {
            self.op_b
        } else {
            [0; 2]
        }
    }

    fn rom_c(&self) -> [u16; 2] {
        if self.imm_c {
            self.op_c
        } else {
            [0; 2]
        }
    }

    fn target_or_opcode(&self) -> u32 {
        if self.flags.is_ext {
            u32::from(self.opcode)
        } else if self.flags.is_static || self.flags.is_branch {
            self.canonical_static_target()
        } else {
            0
        }
    }

    fn canonical_static_target(&self) -> u32 {
        if rv32::semantics::is_valid_word_address(self.static_target) {
            self.static_target
        } else {
            1
        }
    }

    pub fn device_record(self) -> rv32::native_record::CpuRomRecord {
        use rv32::native_record::CpuRomRecord;
        let f = self.flags;
        let flags = [
            self.imm_b,
            self.imm_c,
            f.is_add,
            f.is_cmp,
            f.is_mem,
            f.is_branch,
            f.is_static,
            f.is_jalr,
            f.is_ext,
            f.is_ecall,
            f.is_sub,
            f.is_signed,
            f.is_store,
            f.is_byte,
            f.is_half,
            f.is_eq,
            f.invert,
        ]
        .into_iter()
        .enumerate()
        .map(|(i, bit)| u32::from(bit) << i)
        .sum();
        CpuRomRecord {
            op_b: join_limbs(self.op_b),
            op_c: join_limbs(self.op_c),
            static_value: join_limbs(self.static_val),
            static_target: self.canonical_static_target(),
            flags,
            opcode_and_rd: u32::from(self.opcode) | (u32::from(self.op_a) << 8),
            ext_bus: f.ext_bus,
        }
    }
}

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

    fn set_u8_pair(&mut self, b: u8, c: u8, bytes: &mut impl ByteRecord) {
        self.active = F::one();
        self.a1 = F::zero();
        self.b = F::from_canonical_u8(b);
        self.c = F::from_canonical_u8(c);
        bytes.add_u8_range_check(b, c);
    }

    fn set_msb(&mut self, msb: u8, byte: u8, bytes: &mut impl ByteRecord) {
        self.active = F::one();
        self.a1 = F::from_canonical_u8(msb);
        self.b = F::from_canonical_u8(byte);
        self.c = F::zero();
        bytes.add_byte_lookup_event(ByteLookupEvent::new(
            ByteOpcode::MSB,
            u16::from(msb),
            0,
            byte,
            0,
        ));
    }
}

/// Compare, memory/JALR, and ECALL are disjoint ROM instruction classes.
/// The two inverse cells use field storage, followed by four limb cells.
#[repr(C)]
#[derive(AlignedBorrow)]
struct CompareScratch<T> {
    hi_inv: T,
    lo_inv: T,
    lhs_lo: T,
    rhs_lo: T,
    min_hi: T,
    max_hi: T,
    hi_eq: T,
    lo_eq: T,
    eq: T,
    lt: T,
    s_lo: T,
    s_hi: T,
    branch_choice: T,
}

#[repr(C)]
#[derive(AlignedBorrow)]
struct MemoryScratch<T> {
    carry: [T; 2],
    sel_half: T,
    store_half: T,
    unused_limb: [T; 2],
    addr_b0: T,
    addr_b1: T,
    unused_effect: [T; 5],
}

#[repr(C)]
#[derive(AlignedBorrow)]
struct EcallScratch<T> {
    halt_inv: T,
    u256_inv: T,
    is_halt: T,
    unused: [T; OP_SCRATCH_WIDTH - 3],
}

const OP_SCRATCH_WIDTH: usize = size_of::<CompareScratch<u8>>();
const _: () = assert!(size_of::<MemoryScratch<u8>>() == OP_SCRATCH_WIDTH);
const OP_SCRATCH: usize = offset_of!(Row<u8>, op_scratch);
const EFFECT_SCRATCH: [usize; 7] = [4, 5, 9, 10, 11, 12, 8];
const EFFECT_VALUES: usize = EFFECT_WIDTH - 2;

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct Row<T> {
    // Control, time, and adjacency.
    pub fetch_pc: T,
    pub previous_active: T,
    pub is_micro: T,
    pub next_micro: T,
    pub pc: T,
    pub next_pc: T,
    pub step: [T; 2],
    pub next_step: [T; 2],

    // Twist register file (33 cols)
    pub registers: RegisterColumns<T>,

    // Trusted ROM decoder flags. Register-read enables distinguish immediates.
    pub target_or_opcode: T,
    pub rom_op_b: [T; 2],
    pub rom_op_c: [T; 2],
    pub is_cmp: T,
    pub is_mem: T,
    pub is_branch: T,
    pub is_static: T,
    pub is_jalr: T,
    pub is_ext: T,
    pub is_ecall: T,
    pub sub_or_invert: T,
    pub is_signed: T,
    pub is_store: T,
    pub is_byte: T,
    pub is_half: T,
    pub is_eq: T,
    pub ext_bus: T,

    // Lookup multiplicities and cross-family control must stay affine.
    pub cmp_u16_lo: T,
    pub cmp_signed_hi: T,
    pub is_sb_row: T,
    pub ecall_b1: T,

    pub op_scratch: [T; OP_SCRATCH_WIDTH],

    // The other Effect values share the compare scratch columns.
    pub effect_tail: [T; EFFECT_VALUES - EFFECT_SCRATCH.len()],

    // Combined Byte A and Byte B slots use eight columns.
    pub byte_a: ByteSlot<T>,
    pub byte_b: ByteSlot<T>,
}

pub const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 88);
pub const FULL_WIDTH: usize = WIDTH - 8;
const _: () = assert!(FULL_WIDTH == 80 && FULL_WIDTH.is_multiple_of(8));
// Keep the register and PC columns at the same coordinates in both AIRs.
pub const FULL_PREFIX: [usize; 10] = [80, 81, 82, 83, 4, 5, 84, 85, 86, 87];
const _: () = assert!(FULL_WIDTH == offset_of!(Row<u8>, byte_a));
pub const REGISTERS: usize = offset_of!(Row<u8>, registers);
const DESTINATION_HIGH: usize = REGISTERS
    + offset_of!(RegisterColumns<u8>, reads)
    + 2 * size_of::<ReadColumns<u8>>()
    + offset_of!(ReadColumns<u8>, high);
const STEP: usize = offset_of!(Row<u8>, step);
const NEXT_STEP: usize = offset_of!(Row<u8>, next_step);

impl<T: Clone> Row<T> {
    fn effect_values(&self) -> [T; EFFECT_VALUES] {
        std::array::from_fn(|i| match EFFECT_SCRATCH.get(i) {
            Some(&column) => self.op_scratch[column].clone(),
            None => self.effect_tail[i - EFFECT_SCRATCH.len()].clone(),
        })
    }
}

impl<T: AbstractField> Row<T> {
    fn active(&self) -> T {
        self.is_micro.clone() + self.registers.reads[2].enabled()
    }

    fn is_add(&self) -> T {
        self.registers.reads[2].enabled()
            - self.is_cmp.clone()
            - self.is_mem.clone()
            - self.is_branch.clone()
            - self.is_static.clone()
            - self.is_jalr.clone()
            - self.is_ext.clone()
            - self.is_ecall.clone()
    }

    fn cmp_need_lt(&self) -> T {
        // The ROM only sets is_eq on equality branches.
        self.is_cmp.clone() + self.is_branch.clone() - self.is_eq.clone()
    }

    fn set_effect(&mut self, values: [T; EFFECT_VALUES]) {
        for (&column, value) in EFFECT_SCRATCH.iter().zip(&values) {
            self.op_scratch[column] = value.clone();
        }
        self.effect_tail.clone_from_slice(&values[EFFECT_SCRATCH.len()..]);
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

pub fn storage_widths() -> Vec<u8> {
    let mut w = vec![1u8; WIDTH];
    for c in [
        offset_of!(Row<u8>, pc),
        offset_of!(Row<u8>, next_pc),
        offset_of!(Row<u8>, fetch_pc),
        offset_of!(Row<u8>, target_or_opcode),
        OP_SCRATCH + offset_of!(CompareScratch<u8>, hi_inv),
        OP_SCRATCH + offset_of!(CompareScratch<u8>, lo_inv),
    ] {
        w[c] = 4;
    }
    for (start, len) in [
        (offset_of!(Row<u8>, step), 2),
        (offset_of!(Row<u8>, next_step), 2),
        (REGISTERS + offset_of!(RegisterColumns<u8>, reads) + offset_of!(ReadColumns<u8>, word), 2),
        (
            REGISTERS
                + offset_of!(RegisterColumns<u8>, reads)
                + size_of::<ReadColumns<u8>>()
                + offset_of!(ReadColumns<u8>, word),
            2,
        ),
        (
            REGISTERS
                + offset_of!(RegisterColumns<u8>, reads)
                + 2 * size_of::<ReadColumns<u8>>()
                + offset_of!(ReadColumns<u8>, word),
            2,
        ),
        (REGISTERS + offset_of!(RegisterColumns<u8>, after), 2),
        (offset_of!(Row<u8>, rom_op_b), 2),
        (offset_of!(Row<u8>, rom_op_c), 2),
        (OP_SCRATCH + offset_of!(CompareScratch<u8>, lhs_lo), 4),
        (offset_of!(Row<u8>, effect_tail), EFFECT_VALUES - EFFECT_SCRATCH.len()),
        (offset_of!(Row<u8>, byte_a) + offset_of!(ByteSlot<u8>, a1), 1),
        (offset_of!(Row<u8>, byte_b) + offset_of!(ByteSlot<u8>, a1), 1),
    ] {
        w[start..start + len].fill(2);
    }
    for column in EFFECT_SCRATCH {
        w[OP_SCRATCH + column] = 2;
    }
    for port in 0..3 {
        let read = REGISTERS
            + offset_of!(RegisterColumns<u8>, reads)
            + port * size_of::<ReadColumns<u8>>();
        w[read..read + offset_of!(ReadColumns<u8>, word)].fill(0);
    }
    w[REGISTERS + offset_of!(RegisterColumns<u8>, write)] = 0;
    w[offset_of!(Row<u8>, is_cmp)..offset_of!(Row<u8>, ext_bus)].fill(0);
    w[offset_of!(Row<u8>, cmp_u16_lo)..offset_of!(Row<u8>, ecall_b1)].fill(0);
    w[offset_of!(Row<u8>, byte_a) + offset_of!(ByteSlot<u8>, active)] = 0;
    w[offset_of!(Row<u8>, byte_b) + offset_of!(ByteSlot<u8>, active)] = 0;
    w
}

/// Narrow fact describing one row of the instruction-ordered CPU stream.
#[derive(Clone, Copy, Debug)]
enum RowFact {
    Main {
        step: u32,
        pc: u32,
        next_pc: u32,
        left: u32,
        right: u32,
        result: u32,
        op_a_before: u32,
        mem_before: u32,
        mem_after: u32,
    },
    U256Micro {
        step: u32,
        pc: u32,
        lo_ptr: u32,
        hi_ptr: u32,
    },
}

fn limbs_u16(w: u32) -> [u16; 2] {
    [w as u16, (w >> 16) as u16]
}

fn limbs_f<F: AbstractField>(w: u32) -> [F; 2] {
    limbs_u16(w).map(F::from_canonical_u16)
}

pub fn full_storage_widths() -> Vec<u8> {
    let widths = storage_widths();
    (0..FULL_WIDTH)
        .map(|column| widths[FULL_PREFIX.get(column).copied().unwrap_or(column)])
        .collect()
}

impl<F: Field> Row<F> {
    fn write_fact(
        &mut self,
        fact: RowFact,
        rom: Option<RomRow>,
        bytes: &mut impl ByteRecord,
    ) -> Result<(), &'static str> {
        let operand = |register: u8, word: u32, enabled| twist::Operand {
            register,
            enabled,
            value: limbs_f(word),
        };
        match fact {
            RowFact::U256Micro { step, pc, lo_ptr, hi_ptr } => {
                self.previous_active = F::one();
                self.is_micro = F::one();
                self.pc = F::from_canonical_u32(pc);
                self.next_pc = F::from_canonical_u32(pc.wrapping_add(4));
                self.step = limbs_f(step);
                self.next_step = limbs_f(step.checked_add(1).ok_or("CPU step overflow")?);
                self.registers.write_row(twist::Row {
                    reads: [
                        operand(12, lo_ptr, true),
                        operand(13, hi_ptr, true),
                        operand(0, 0, false),
                    ],
                    write: None,
                });
                let lo = limbs_f(lo_ptr);
                let hi = limbs_f(hi_ptr);
                self.set_effect([
                    lo[0],
                    lo[1],
                    hi[0],
                    hi[1],
                    F::zero(),
                    F::zero(),
                    F::zero(),
                    F::zero(),
                ]);
                Ok(())
            }
            RowFact::Main {
                step,
                pc,
                next_pc,
                left,
                right,
                result,
                op_a_before,
                mem_before,
                mem_after,
            } => {
                let rom = rom.expect("CPU main row ROM");
                let f = rom.flags;

                self.fetch_pc = F::from_canonical_u32(pc);
                self.previous_active = F::one();
                self.pc = F::from_canonical_u32(pc);
                self.next_pc = F::from_canonical_u32(next_pc);
                self.step = limbs_f(step);

                // Populate ROM fields.
                self.target_or_opcode = F::from_canonical_u32(rom.target_or_opcode());
                self.rom_op_b = rom.rom_b().map(F::from_canonical_u16);
                self.rom_op_c = rom.rom_c().map(F::from_canonical_u16);
                self.is_cmp = F::from_bool(f.is_cmp);
                self.is_mem = F::from_bool(f.is_mem);
                self.is_branch = F::from_bool(f.is_branch);
                self.is_static = F::from_bool(f.is_static);
                self.is_jalr = F::from_bool(f.is_jalr);
                self.is_ext = F::from_bool(f.is_ext);
                self.is_ecall = F::from_bool(f.is_ecall);
                self.sub_or_invert = F::from_bool(f.is_sub || f.invert);
                self.is_signed = F::from_bool(f.is_signed);
                self.is_store = F::from_bool(f.is_store);
                self.is_byte = F::from_bool(f.is_byte);
                self.is_half = F::from_bool(f.is_half);
                self.is_eq = F::from_bool(f.is_eq);
                self.ext_bus = F::from_canonical_u32(f.ext_bus);

                // Register operands and writeback.
                let writes_rd = !f.is_store && !f.is_branch && !rom.op_a_0;
                let r0_reg = if rom.imm_b { 0 } else { rom.op_b[0] as u8 };
                let r1_reg = if rom.imm_c { 0 } else { rom.op_c[0] as u8 };
                let r0_val = if rom.imm_b { join_limbs(rom.rom_b()) } else { left };
                let r1_val = if rom.imm_c { join_limbs(rom.op_c) } else { right };
                let r2_val = if rom.op_a_0 { 0 } else { op_a_before };
                let write_val = if writes_rd { Some(limbs_f(result)) } else { None };
                self.registers.write_row(twist::Row {
                    reads: [
                        operand(r0_reg, r0_val, !rom.imm_b),
                        operand(r1_reg, r1_val, !rom.imm_c),
                        operand(rom.op_a, r2_val, true),
                    ],
                    write: write_val,
                });

                // Shared adder/subtractor for ADD/SUB, Load/Store, JALR.
                if f.is_add || f.is_mem || f.is_jalr {
                    let [left_lo, left_hi] = limbs_u16(r0_val).map(u32::from);
                    let [right_lo, right_hi] = limbs_u16(r1_val).map(u32::from);
                    let carry = if f.is_sub {
                        let low = left_lo < right_lo;
                        [low, left_hi < right_hi + u32::from(low)]
                    } else {
                        let low = left_lo + right_lo >= 65536;
                        [low, left_hi + right_hi + u32::from(low) >= 65536]
                    };
                    let mem: &mut MemoryScratch<F> = self.op_scratch.as_mut_slice().borrow_mut();
                    mem.carry = carry.map(F::from_bool);
                    let out = if f.is_sub {
                        r0_val.wrapping_sub(r1_val)
                    } else {
                        r0_val.wrapping_add(r1_val)
                    };
                    let [o0, o1] = limbs_u16(out);
                    if f.is_add {
                        self.byte_a.set_u16(o0, bytes);
                        self.byte_b.set_u16(o1, bytes);
                    } else if f.is_jalr {
                        let b0_bit = o0 & 1;
                        let target_lo = o0 & !1;
                        if target_lo & 3 != 0 {
                            return Err("misaligned JALR target");
                        }
                        let q = target_lo >> 2;
                        mem.addr_b0 = F::from_canonical_u16(b0_bit);
                        self.byte_a.set_bit_range(q, 14, bytes);
                        self.byte_b.set_u16(o1, bytes);
                    } else {
                        let b0_bit = o0 & 1;
                        let b1_bit = (o0 >> 1) & 1;
                        let aligned_lo = o0 & !3;
                        mem.addr_b0 = F::from_canonical_u16(b0_bit);
                        mem.addr_b1 = F::from_canonical_u16(b1_bit);
                        let full_overwrite = f.is_store && !f.is_byte && !f.is_half;
                        let mem_before = if full_overwrite { 0 } else { mem_before };
                        let sel_half =
                            if b1_bit == 0 { mem_before as u16 } else { (mem_before >> 16) as u16 };
                        let sub_lo = sel_half as u8;
                        let sub_hi = (sel_half >> 8) as u8;
                        let sel_byte = if b0_bit == 0 { sub_lo } else { sub_hi };
                        mem.sel_half = F::from_canonical_u16(sel_half);
                        let need_sub_split = f.is_byte || (f.is_half && f.is_signed && !f.is_store);
                        if need_sub_split {
                            self.byte_a.set_u8_pair(sub_lo, sub_hi, bytes);
                        }
                        if f.is_store {
                            self.is_sb_row = F::from_bool(f.is_byte);
                            if f.is_byte {
                                let s0 = r2_val as u8;
                                let s1 = (r2_val >> 8) as u8;
                                let mod_half = if b0_bit == 0 {
                                    u16::from(s0) | (u16::from(sub_hi) << 8)
                                } else {
                                    u16::from(sub_lo) | (u16::from(s0) << 8)
                                };
                                mem.store_half = F::from_canonical_u16(mod_half);
                                self.byte_b.set_u8_pair(s0, s1, bytes);
                            } else if f.is_half {
                                mem.store_half = F::from_canonical_u16(r2_val as u16);
                            }
                        } else if f.is_byte || f.is_half {
                            mem.store_half = F::from_canonical_u16(sel_half);
                            if f.is_signed {
                                let sign_byte = if f.is_byte { sel_byte } else { sub_hi };
                                self.byte_b.set_msb(sign_byte >> 7, sign_byte, bytes);
                            } else if f.is_byte {
                                self.byte_b.b = F::from_canonical_u8(sel_byte);
                            }
                        }
                        let before = limbs_f(mem_before);
                        let after = limbs_f(mem_after);
                        self.set_effect([
                            F::zero(),
                            F::from_canonical_u16(aligned_lo),
                            F::from_canonical_u16(o1),
                            self.is_store + F::from_bool(full_overwrite),
                            before[0],
                            before[1],
                            after[0],
                            after[1],
                        ]);
                    }
                }

                // Shared comparison for SLT/SLTU and Branch.
                if f.is_cmp || f.is_branch {
                    let cmp: &mut CompareScratch<F> = self.op_scratch.as_mut_slice().borrow_mut();
                    let (lhs, rhs) = if f.is_cmp { (r0_val, r1_val) } else { (r2_val, r0_val) };
                    let [a0, a1] = limbs_u16(lhs);
                    let [b0, b1] = limbs_u16(rhs);
                    cmp.lhs_lo = F::from_canonical_u16(a0);
                    cmp.rhs_lo = F::from_canonical_u16(b0);
                    let hi_eq = a1 == b1;
                    let lo_eq = a0 == b0;
                    cmp.hi_eq = F::from_bool(hi_eq);
                    cmp.hi_inv = (F::from_canonical_u16(a1) - F::from_canonical_u16(b1))
                        .try_inverse()
                        .unwrap_or(F::zero());
                    cmp.lo_eq = F::from_bool(lo_eq);
                    cmp.lo_inv = (F::from_canonical_u16(a0) - F::from_canonical_u16(b0))
                        .try_inverse()
                        .unwrap_or(F::zero());
                    cmp.eq = F::from_bool(hi_eq && lo_eq);
                    let lt = if f.is_signed { (lhs as i32) < (rhs as i32) } else { lhs < rhs };
                    cmp.lt = F::from_bool(lt);
                    let (min_hi, max_hi) = if lt { (a1, b1) } else { (b1, a1) };
                    cmp.min_hi = F::from_canonical_u16(min_hi);
                    cmp.max_hi = F::from_canonical_u16(max_hi);
                    let raw = if f.is_eq { hi_eq && lo_eq } else { lt };
                    cmp.branch_choice = F::from_bool(f.is_branch && (raw ^ f.invert));
                    let need_lt = f.is_cmp || (f.is_branch && !f.is_eq);
                    if need_lt {
                        if hi_eq {
                            self.cmp_u16_lo = F::one();
                            let diff = if lt { b0 - a0 - 1 } else { a0 - b0 };
                            self.byte_a.set_u16(diff, bytes);
                        } else if !f.is_signed {
                            let diff = max_hi - min_hi - 1;
                            self.byte_a.set_u16(diff, bytes);
                        } else {
                            self.cmp_signed_hi = F::one();
                            let s_lo = min_hi >> 15;
                            let s_hi = max_hi >> 15;
                            cmp.s_lo = F::from_canonical_u16(s_lo);
                            cmp.s_hi = F::from_canonical_u16(s_hi);
                            let v1 = if s_lo == 1 { min_hi - 32768 } else { max_hi };
                            let v2 = if s_lo != s_hi { max_hi } else { max_hi - min_hi - 1 };
                            self.byte_a.set_bit_range(v1, 15, bytes);
                            self.byte_b.set_bit_range(v2, 15, bytes);
                        }
                    }
                }

                // External ALU (Bitwise, Shift, Mul, DivRem).
                if f.is_ext {
                    let l = limbs_f(r0_val);
                    let r = limbs_f(r1_val);
                    let res = limbs_f(result);
                    self.set_effect([
                        self.target_or_opcode,
                        l[0],
                        l[1],
                        r[0],
                        r[1],
                        res[0],
                        res[1],
                        F::zero(),
                    ]);
                }

                // ECALL (Input/System calls & direct Precompiles & U256 microstep trigger).
                let mut is_u256 = false;
                if f.is_ecall {
                    let call: &mut EcallScratch<F> = self.op_scratch.as_mut_slice().borrow_mut();
                    let [code_lo, _code_hi] = limbs_u16(r2_val);
                    let b0 = code_lo as u8;
                    let b1 = (code_lo >> 8) as u8;
                    if b1 > 1 {
                        return Err("unsupported ECALL selector byte 1");
                    }
                    let is_halt = r2_val == 0;
                    is_u256 = r2_val == SyscallCode::U256XU2048_MUL as u32;
                    self.ecall_b1 = F::from_canonical_u8(b1);
                    call.is_halt = F::from_bool(is_halt);
                    call.halt_inv =
                        F::from_canonical_u16(code_lo).try_inverse().unwrap_or(F::zero());
                    call.u256_inv = (F::from_canonical_u16(code_lo)
                        - F::from_canonical_u32(U256_SYSCALL_LO))
                    .try_inverse()
                    .unwrap_or(F::zero());
                    self.byte_a.set_bit_range(u16::from(b0), 8, bytes);
                    let c_l = limbs_f(r2_val);
                    let a0 = limbs_f(r0_val);
                    let a1 = limbs_f(r1_val);
                    let res = limbs_f(result);
                    self.set_effect([c_l[0], c_l[1], a0[0], a0[1], a1[0], a1[1], res[0], res[1]]);
                }

                if is_u256 {
                    self.next_micro = F::one();
                    self.next_pc = F::from_canonical_u32(pc);
                    self.next_step = limbs_f(step);
                } else {
                    self.next_micro = F::zero();
                    self.next_step = limbs_f(step.checked_add(1).ok_or("CPU step overflow")?);
                }
                Ok(())
            }
        }
    }

    fn write_padding(&mut self, pc: F, step: [F; 2], previous_active: bool) {
        self.previous_active = F::from_bool(previous_active);
        self.pc = pc;
        self.next_pc = pc;
        self.step = step;
        self.next_step = step;
    }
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
            for (column, &original) in FULL_PREFIX.iter().enumerate() {
                if column != original {
                    columns.swap(column, original);
                }
            }
            columns[0] = columns[4].clone(); // fetch_pc
            columns[1] = T::one(); // previous_active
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
            let header = [
                row.registers.reads[2].enabled(),
                row.fetch_pc.clone(),
                row.target_or_opcode.clone(),
                row.rom_op_b[0].clone(),
                row.rom_op_b[1].clone(),
                row.rom_op_c[0].clone(),
                row.rom_op_c[1].clone(),
                row.registers.write.clone(),
                row.is_cmp.clone(),
                row.is_mem.clone(),
                row.is_branch.clone(),
                row.is_static.clone(),
                row.is_jalr.clone(),
                row.is_ext.clone(),
                row.is_ecall.clone(),
                row.sub_or_invert.clone(),
                row.is_signed.clone(),
                row.is_store.clone(),
                row.is_byte.clone(),
                row.is_half.clone(),
                row.is_eq.clone(),
                row.ext_bus.clone(),
            ];
            // Microsteps read x12 and x13. Removing their fixed selectors
            // puts microsteps and padding on the same all-zero ROM tuple.
            use ::protocol::bus::{BusTuple, EffectTuple, RomFetchTuple};
            let register_selectors = core::array::from_fn(|index| {
                let port = index / 8;
                let bit = index % 8;
                let read = &row.registers.reads[port];
                let value = match bit {
                    0..4 => read.high[bit].clone(),
                    4..7 => read.middle[bit - 4].clone(),
                    _ => read.low.clone(),
                };
                if (port < 2 && matches!(bit, 1 | 5)) || (port == 1 && bit == 7) {
                    value - row.is_micro.clone()
                } else {
                    value
                }
            });
            let rom = RomFetchTuple { instruction: header, register_selectors };
            builder.retain_request_lookup(
                c::<AB>(super::relations::Relation::Rom as u32),
                rom.fields(),
            );
            // 2. Unified Effect bus
            let effect = row.ext_bus.clone()
                + row.is_mem.clone() * c::<AB>(EFFECT_RAM)
                + row.ecall_b1.clone() * c::<AB>(EFFECT_NUMERIC)
                + (row.is_ecall.clone() - row.ecall_b1.clone()) * c::<AB>(EFFECT_INPUT)
                + row.is_micro.clone() * c::<AB>(EFFECT_U256_EXTRA);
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
                EffectTuple { step, payload: row.effect_values() }.fields(),
            );
            // 3 & 4. Unified Byte A & Byte B slots
            let byte_kind = c::<AB>(InteractionKind::Byte as u32);
            let add = row.is_add();
            let a_bit = row.is_jalr.clone() + row.is_ecall.clone() + row.cmp_signed_hi.clone();
            let a_u16 = add.clone() + row.cmp_need_lt() - row.cmp_signed_hi.clone();
            let a_u8 = row.byte_a.active.clone() - a_bit.clone() - a_u16.clone();
            let b_u16 = add + row.is_jalr.clone();
            let b_bit = row.cmp_signed_hi.clone();
            let b_u8 = row.is_sb_row.clone();
            let b_msb = row.byte_b.active.clone() - b_u16.clone() - b_bit.clone() - b_u8.clone();
            let u16_op = c::<AB>(ByteOpcode::U16Range as u32);
            let bit_op = c::<AB>(ByteOpcode::BitRange as u32);
            let u8_op = c::<AB>(ByteOpcode::U8Range as u32);
            let byte_a_ops: &[ByteOpcode] =
                &[ByteOpcode::U16Range, ByteOpcode::BitRange, ByteOpcode::U8Range];
            let byte_b_ops: &[ByteOpcode] =
                &[ByteOpcode::U16Range, ByteOpcode::BitRange, ByteOpcode::U8Range, ByteOpcode::MSB];
            for (slot, opcode, opcodes) in [
                (
                    &row.byte_a,
                    u16_op.clone() * a_u16 + bit_op.clone() * a_bit + u8_op.clone() * a_u8,
                    byte_a_ops,
                ),
                (
                    &row.byte_b,
                    u16_op * b_u16
                        + bit_op * b_bit
                        + u8_op * b_u8
                        + c::<AB>(ByteOpcode::MSB as u32) * b_msb,
                    byte_b_ops,
                ),
            ] {
                let denom = builder.lookup_denominator(
                    byte_kind.clone(),
                    [opcode, slot.a1.clone(), AB::zero_maybe(), slot.b.clone(), slot.c.clone()],
                );
                builder.retain_byte_lookup_opcodes(denom, opcodes);
            }
            if !self.full {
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
                    + row.is_micro.clone(),
            );
            builder.send(row.byte_a.active.clone());
            builder.send(row.byte_b.active.clone());
            if !self.full {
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
    let zero = AB::zero_maybe();
    let cmp: &CompareScratch<AB::VarMaybeExt> = r.op_scratch.as_slice().borrow();
    let mem: &MemoryScratch<AB::VarMaybeExt> = r.op_scratch.as_slice().borrow();
    let call: &EcallScratch<AB::VarMaybeExt> = r.op_scratch.as_slice().borrow();
    let ep = r.effect_values();
    let before = &ep[4..6];
    let after = &ep[6..8];
    let [p0, p1, p2] = &r.registers.reads;
    let read_destination = p2.enabled();
    if full {
        b.assert_eq(read_destination.clone(), one.clone());
    }
    let is_main = if full { &one } else { &read_destination };
    let active = is_main.clone() + r.is_micro.clone();
    let imm_b = active.clone() - p0.enabled();
    let imm_c = active.clone() - p1.enabled();
    // Executable ROM entries have exactly one class. Unsupported entries
    // have a different fetch tag from the one emitted by an instruction row.
    let is_add = r.is_add();
    let ba = &r.byte_a;
    let bb = &r.byte_b;
    let cmp_active = r.is_cmp.clone() + r.is_branch.clone();
    let addr_active = r.is_mem.clone() + r.is_jalr.clone();
    let jalr_q = &r.byte_a.a1;
    let bool_assert = |b: &mut AB, x: &AB::VarMaybeExt| {
        b.assert_zero(x.clone() * (x.clone() - AB::one_maybe()));
    };

    // 1. Row lifecycle & booleans
    for flag in [
        &active,
        &r.previous_active,
        is_main,
        &r.is_micro,
        &r.next_micro,
        &r.ecall_b1,
        &r.byte_a.active,
        &r.byte_b.active,
    ] {
        bool_assert(b, flag);
    }
    for flag in [&cmp.hi_eq, &cmp.lo_eq, &cmp.eq, &cmp.lt, &cmp.s_lo, &cmp.s_hi] {
        b.assert_zero(cmp_active.clone() * flag.clone() * (flag.clone() - one.clone()));
    }
    for flag in [&mem.addr_b0, &mem.addr_b1] {
        b.assert_zero(addr_active.clone() * flag.clone() * (flag.clone() - one.clone()));
    }
    b.assert_eq(r.fetch_pc.clone(), is_main.clone() * r.pc.clone());
    b.assert_zero(active.clone() * (one.clone() - r.previous_active.clone()));

    // 2. Twist RF selectors, enables, and operand binding
    for i in 0..2 {
        // ROM authenticates the write enable. Twist starts x0 at zero
        // and the authenticated destination port never enables a write to x0.
        b.assert_zero(
            (one.clone() - r.registers.write.clone())
                * (r.registers.after[i].clone() - p2.word[i].clone()),
        );
        // Register selectors come from the ROM. Immediate ports carry the
        // authenticated limbs used by the instruction.
        b.assert_zero(imm_b.clone() * (p0.word[i].clone() - r.rom_op_b[i].clone()));
        b.assert_zero(imm_c.clone() * (p1.word[i].clone() - r.rom_op_c[i].clone()));
    }

    // 3. Wrapping two-limb arithmetic. Its output limbs are already
    // present in Byte (ADD/SUB/JALR) or in the RAM request and offset bits.
    let byte_out = [ba.a1.clone(), bb.a1.clone()];
    let ram_out =
        [ep[1].clone() + c::<AB>(2) * mem.addr_b1.clone() + mem.addr_b0.clone(), ep[2].clone()];
    let jalr_out = [c::<AB>(4) * jalr_q.clone() + mem.addr_b0.clone(), bb.a1.clone()];
    let arithmetic = is_add.clone() + r.is_mem.clone() + r.is_jalr.clone();
    let subtract = is_add.clone() * r.sub_or_invert.clone();
    let mut carry_in = zero.clone();
    for i in 0..2 {
        let carry_out = mem.carry[i].clone();
        let left = p0.word[i].clone();
        b.assert_zero(arithmetic.clone() * carry_out.clone() * (carry_out.clone() - one.clone()));
        // SUB changes left - output into output - left. The carry then represents a borrow.
        b.assert_zero(
            arithmetic.clone()
                * (left.clone() + p1.word[i].clone() + carry_in
                    - c::<AB>(65536) * carry_out.clone())
                - is_add.clone() * byte_out[i].clone()
                - r.is_mem.clone() * ram_out[i].clone()
                - r.is_jalr.clone() * jalr_out[i].clone()
                + c::<AB>(2) * subtract.clone() * (byte_out[i].clone() - left),
        );
        carry_in = carry_out;
    }
    for (i, val) in byte_out.into_iter().enumerate() {
        b.assert_zero(
            is_add.clone() * r.registers.write.clone() * (r.registers.after[i].clone() - val),
        );
    }

    // 4. Static rd (AUIPC / JAL) and JALR link writeback
    let static_rd = r.is_static.clone() + r.is_jalr.clone();
    for i in 0..2 {
        b.assert_zero(
            static_rd.clone()
                * r.registers.write.clone()
                * (r.registers.after[i].clone() - r.rom_op_b[i].clone()),
        );
    }
    // 5. Shared comparison (SLT/SLTU & Branch)
    b.assert_zero(r.is_cmp.clone() * (cmp.lhs_lo.clone() - p0.word[0].clone()));
    b.assert_zero(r.is_branch.clone() * (cmp.lhs_lo.clone() - p2.word[0].clone()));
    b.assert_zero(r.is_cmp.clone() * (cmp.rhs_lo.clone() - p1.word[0].clone()));
    b.assert_zero(r.is_branch.clone() * (cmp.rhs_lo.clone() - p0.word[0].clone()));

    let lhs_hi = r.is_cmp.clone() * p0.word[1].clone() + r.is_branch.clone() * p2.word[1].clone();
    let rhs_hi = r.is_cmp.clone() * p1.word[1].clone() + r.is_branch.clone() * p0.word[1].clone();

    // IsZero(lhs_hi - rhs_hi) and IsZero(lhs_lo - rhs_lo)
    let diff_hi = lhs_hi - rhs_hi;
    let diff_lo = cmp.lhs_lo.clone() - cmp.rhs_lo.clone();
    b.assert_zero(cmp.hi_eq.clone() * diff_hi.clone());
    b.assert_zero(
        diff_hi * cmp.hi_inv.clone() - cmp_active.clone() * (one.clone() - cmp.hi_eq.clone()),
    );
    b.assert_zero(cmp_active.clone() * cmp.lo_eq.clone() * diff_lo.clone());
    b.assert_zero(
        cmp_active.clone() * (diff_lo * cmp.lo_inv.clone() - (one.clone() - cmp.lo_eq.clone())),
    );
    b.assert_zero(cmp_active.clone() * (cmp.eq.clone() - cmp.hi_eq.clone() * cmp.lo_eq.clone()));

    // Ordered high limbs for < check (degree 3)
    b.assert_zero(
        r.is_cmp.clone()
            * (cmp.min_hi.clone()
                - cmp.lt.clone() * p0.word[1].clone()
                - (one.clone() - cmp.lt.clone()) * p1.word[1].clone()),
    );
    b.assert_zero(
        r.is_branch.clone()
            * (cmp.min_hi.clone()
                - cmp.lt.clone() * p2.word[1].clone()
                - (one.clone() - cmp.lt.clone()) * p0.word[1].clone()),
    );
    b.assert_zero(
        r.is_cmp.clone()
            * (cmp.max_hi.clone()
                - cmp.lt.clone() * p1.word[1].clone()
                - (one.clone() - cmp.lt.clone()) * p0.word[1].clone()),
    );
    b.assert_zero(
        r.is_branch.clone()
            * (cmp.max_hi.clone()
                - cmp.lt.clone() * p0.word[1].clone()
                - (one.clone() - cmp.lt.clone()) * p2.word[1].clone()),
    );

    let cmp_need_lt = r.cmp_need_lt();
    b.assert_eq(r.cmp_u16_lo.clone(), cmp_need_lt.clone() * cmp.hi_eq.clone());
    b.assert_eq(
        r.cmp_signed_hi.clone(),
        cmp_need_lt.clone() * (one.clone() - cmp.hi_eq.clone()) * r.is_signed.clone(),
    );
    // Signed high-limb sign invariant: cannot have min_hi >= 0 and max_hi < 0.
    b.assert_zero(r.cmp_signed_hi.clone() * (one.clone() - cmp.s_lo.clone()) * cmp.s_hi.clone());
    // Writeback for SLT/SLTU
    b.assert_zero(
        r.is_cmp.clone()
            * r.registers.write.clone()
            * (r.registers.after[0].clone() - cmp.lt.clone()),
    );
    b.assert_zero(r.is_cmp.clone() * r.registers.write.clone() * r.registers.after[1].clone());
    // ROM's equality flag is zero outside branches.
    let raw_condition =
        r.is_branch.clone() * cmp.lt.clone() + r.is_eq.clone() * (cmp.eq.clone() - cmp.lt.clone());
    let branch_taken = r.is_branch.clone() * cmp.branch_choice.clone();
    let invert_branch = r.is_branch.clone() * r.sub_or_invert.clone();
    b.assert_zero(
        branch_taken.clone() - raw_condition.clone() - invert_branch
            + c::<AB>(2) * r.sub_or_invert.clone() * raw_condition,
    );

    // 6. Load / Store alignment, sub-word extract/merge, and writeback (all degree <= 3)
    let is_word = r.is_mem.clone() - r.is_byte.clone() - r.is_half.clone();
    let is_load = r.is_mem.clone() - r.is_store.clone();
    b.assert_zero((is_word.clone() + r.is_half.clone()) * mem.addr_b0.clone());
    b.assert_zero(is_word.clone() * mem.addr_b1.clone());

    // Load preserves memory word: mem_after == mem_before
    for i in 0..2 {
        b.assert_zero(is_load.clone() * (after[i].clone() - before[i].clone()));
    }
    // Selected 16-bit halfword and byte split
    b.assert_zero(
        r.is_mem.clone()
            * (mem.sel_half.clone()
                - (one.clone() - mem.addr_b1.clone()) * before[0].clone()
                - mem.addr_b1.clone() * before[1].clone()),
    );
    let need_sub_split = r.is_byte.clone() + r.is_half.clone() * r.is_signed.clone();
    b.assert_zero(
        need_sub_split.clone()
            * (mem.sel_half.clone() - ba.b.clone() - c::<AB>(256) * ba.c.clone()),
    );
    let load_byte = r.is_byte.clone() - r.is_sb_row.clone();
    b.assert_zero(
        load_byte
            * (bb.b.clone()
                - (one.clone() - mem.addr_b0.clone()) * ba.b.clone()
                - mem.addr_b0.clone() * ba.c.clone()),
    );
    b.assert_zero(r.is_mem.clone() * (one.clone() - r.is_signed.clone()) * bb.a1.clone());

    // Load writeback: registers.write is already 0 on stores and on rd == x0.
    b.assert_zero(
        r.registers.write.clone()
            * is_word.clone()
            * (r.registers.after[0].clone() - before[0].clone()),
    );
    b.assert_zero(
        r.registers.write.clone()
            * is_word.clone()
            * (r.registers.after[1].clone() - before[1].clone()),
    );
    b.assert_zero(
        r.registers.write.clone()
            * r.is_half.clone()
            * (r.registers.after[0].clone() - mem.sel_half.clone()),
    );
    b.assert_zero(
        r.registers.write.clone()
            * r.is_half.clone()
            * (r.registers.after[1].clone() - c::<AB>(65535) * bb.a1.clone()),
    );
    b.assert_zero(
        r.registers.write.clone()
            * r.is_byte.clone()
            * (r.registers.after[0].clone() - bb.b.clone() - c::<AB>(0xff00) * bb.a1.clone()),
    );
    b.assert_zero(
        r.registers.write.clone()
            * r.is_byte.clone()
            * (r.registers.after[1].clone() - c::<AB>(65535) * bb.a1.clone()),
    );

    // Store writeback to mem_after: SW, SH, SB
    b.assert_eq(r.is_sb_row.clone(), r.is_store.clone() * r.is_byte.clone());
    let sub_word = r.is_half.clone() + r.is_byte.clone();
    let is_sw = r.is_store.clone() * (one.clone() - sub_word.clone());
    for (i, before) in before.iter().enumerate() {
        b.assert_zero(is_sw.clone() * before.clone());
        b.assert_zero(is_sw.clone() * (after[i].clone() - p2.word[i].clone()));
    }
    b.assert_zero(
        r.is_sb_row.clone()
            * (p2.word[0].clone() - r.byte_b.b.clone() - c::<AB>(256) * r.byte_b.c.clone()),
    );
    b.assert_zero(
        r.is_store.clone() * r.is_half.clone() * (mem.store_half.clone() - p2.word[0].clone()),
    );
    let mod_half = (one.clone() - mem.addr_b0.clone())
        * (bb.b.clone() + c::<AB>(256) * ba.c.clone())
        + mem.addr_b0.clone() * (ba.b.clone() + c::<AB>(256) * bb.b.clone());
    b.assert_zero(r.is_sb_row.clone() * (mem.store_half.clone() - mod_half));

    b.assert_zero(
        sub_word.clone()
            * (one.clone() - mem.addr_b1.clone())
            * (after[0].clone() - mem.store_half.clone()),
    );
    b.assert_zero(sub_word.clone() * mem.addr_b1.clone() * (after[0].clone() - before[0].clone()));
    b.assert_zero(
        sub_word.clone()
            * (one.clone() - mem.addr_b1.clone())
            * (after[1].clone() - before[1].clone()),
    );
    b.assert_zero(sub_word * mem.addr_b1.clone() * (after[1].clone() - mem.store_half.clone()));

    // 7. ECALL dispatch
    let halt = r.is_ecall.clone() * call.is_halt.clone();
    b.assert_zero(halt.clone() * (call.is_halt.clone() - one.clone()));
    b.assert_zero(r.next_micro.clone() * (one.clone() - r.is_ecall.clone()));
    b.assert_zero(r.ecall_b1.clone() * (one.clone() - r.is_ecall.clone()));
    b.assert_zero(
        r.is_ecall.clone()
            * (p2.word[0].clone() - r.byte_a.a1.clone() - c::<AB>(256) * r.ecall_b1.clone()),
    );
    b.assert_zero(halt.clone() * p2.word[0].clone());
    b.assert_zero(halt.clone() * p2.word[1].clone());
    b.assert_zero(
        r.is_ecall.clone()
            * (p2.word[0].clone() * call.halt_inv.clone() - one.clone() + call.is_halt.clone()),
    );
    b.assert_zero(r.next_micro.clone() * (p2.word[0].clone() - c::<AB>(U256_SYSCALL_LO)));
    b.assert_zero(r.next_micro.clone() * (p2.word[1].clone() - c::<AB>(U256_SYSCALL_HI)));
    let not_u256_ecall = r.is_ecall.clone() - r.next_micro.clone();
    b.assert_zero(
        not_u256_ecall
            * ((p2.word[0].clone() - c::<AB>(U256_SYSCALL_LO)) * call.u256_inv.clone()
                - one.clone()),
    );
    // Direct precompiles (byte1 == 1) preserve x5.
    for i in 0..2 {
        b.assert_zero(r.ecall_b1.clone() * (r.registers.after[i].clone() - p2.word[i].clone()));
    }

    // 8. PC, step, and microstep progression
    if !full {
        let step_inc = active.clone() - r.next_micro.clone();
        let advance_high = r.next_step[1].clone() - r.step[1].clone();
        b.assert_zero(advance_high.clone() * (advance_high.clone() - step_inc.clone()));
        b.assert_zero(advance_high.clone() * (r.step[0].clone() - c::<AB>(65535)));
        b.assert_eq(
            r.next_step[0].clone() + advance_high * c::<AB>(65536),
            r.step[0].clone() + step_inc,
        );
    }

    let seq_pc = r.pc.clone() + c::<AB>(4);
    let jalr_pc = c::<AB>(4) * jalr_q.clone() + c::<AB>(65536) * bb.a1.clone();
    let use_static_target = r.is_static.clone() + branch_taken;
    let use_seq = active.clone()
        - r.is_jalr.clone()
        - use_static_target.clone()
        - halt.clone()
        - r.next_micro.clone();
    let expected_next_pc = (one.clone() - active + r.next_micro.clone()) * r.pc.clone()
        + use_seq * seq_pc
        + use_static_target * r.target_or_opcode.clone()
        + r.is_jalr.clone() * jalr_pc;
    b.assert_eq(r.next_pc.clone(), expected_next_pc);

    // 9. Unified Effect slot constraints
    let ram_vals = [
        zero.clone(),
        ep[1].clone(),
        ep[2].clone(),
        r.is_store.clone() + is_sw,
        before[0].clone(),
        before[1].clone(),
        after[0].clone(),
        after[1].clone(),
    ];
    let ext_vals = [
        r.target_or_opcode.clone(),
        p0.word[0].clone(),
        p0.word[1].clone(),
        p1.word[0].clone(),
        p1.word[1].clone(),
        r.registers.after[0].clone(),
        r.registers.after[1].clone(),
        zero.clone(),
    ];
    let ecall_vals = [
        p2.word[0].clone(),
        p2.word[1].clone(),
        p0.word[0].clone(),
        p0.word[1].clone(),
        p1.word[0].clone(),
        p1.word[1].clone(),
        r.registers.after[0].clone(),
        r.registers.after[1].clone(),
    ];
    let micro_vals = [
        p0.word[0].clone(),
        p0.word[1].clone(),
        p1.word[0].clone(),
        p1.word[1].clone(),
        zero.clone(),
        zero.clone(),
        zero.clone(),
        zero.clone(),
    ];
    for i in 0..EFFECT_VALUES {
        b.assert_zero(r.is_mem.clone() * (ep[i].clone() - ram_vals[i].clone()));
        b.assert_zero(r.is_ext.clone() * (ep[i].clone() - ext_vals[i].clone()));
        b.assert_zero(r.is_ecall.clone() * (ep[i].clone() - ecall_vals[i].clone()));
        b.assert_zero(r.is_micro.clone() * (ep[i].clone() - micro_vals[i].clone()));
    }

    // 10. Unified Byte A & Byte B slot constraints (all degree <= 3)
    let cmp_u16 = cmp_need_lt.clone() - r.cmp_signed_hi.clone();
    let cmp_u16_hi = cmp_u16.clone() - r.cmp_u16_lo.clone();
    let load_sign = r.is_mem.clone() * r.is_signed.clone();

    // Byte A active
    b.assert_eq(
        ba.active.clone(),
        is_add.clone()
            + r.is_jalr.clone()
            + need_sub_split.clone()
            + cmp_need_lt
            + r.is_ecall.clone(),
    );
    // Byte B active
    b.assert_eq(
        bb.active.clone(),
        is_add.clone()
            + r.is_jalr.clone()
            + r.is_sb_row.clone()
            + load_sign.clone()
            + r.cmp_signed_hi.clone(),
    );

    // ADD -> Byte A = U16Range(alu_out[0]), Byte B = U16Range(alu_out[1])
    b.assert_zero(is_add.clone() * ba.b.clone());
    b.assert_zero(is_add.clone() * ba.c.clone());
    b.assert_zero(is_add.clone() * bb.b.clone());
    b.assert_zero(is_add * bb.c.clone());

    // JALR -> Byte A = BitRange(14)(jalr_q), Byte B = U16Range(alu_out[1])
    b.assert_zero(r.is_jalr.clone() * (ba.b.clone() - c::<AB>(14)));
    b.assert_zero(r.is_jalr.clone() * ba.c.clone());
    b.assert_zero(r.is_jalr.clone() * bb.b.clone());
    b.assert_zero(r.is_jalr.clone() * bb.c.clone());

    // Sub-word split -> Byte A = U8Range(sub_lo, sub_hi)
    b.assert_zero(need_sub_split.clone() * ba.a1.clone());

    // SB -> Byte B = U8Range(store_b_lo, store_b_hi)
    b.assert_zero(r.is_sb_row.clone() * bb.a1.clone());

    // LB / LH -> Byte B = MSB(sub_sign, sign_byte)
    b.assert_zero(r.is_half.clone() * r.is_signed.clone() * (bb.b.clone() - ba.c.clone()));
    b.assert_zero(load_sign * bb.c.clone());

    // ECALL -> Byte A = BitRange(8)(ecall_b0)
    b.assert_zero(r.is_ecall.clone() * (ba.b.clone() - c::<AB>(8)));
    b.assert_zero(r.is_ecall.clone() * ba.c.clone());

    // Comparison Byte A (U16Range when hi_eq or unsigned)
    b.assert_zero(cmp_u16.clone() * ba.b.clone());
    b.assert_zero(cmp_u16 * ba.c.clone());
    let cmp_lo_expected = cmp.lt.clone() * (cmp.rhs_lo.clone() - cmp.lhs_lo.clone() - one.clone())
        + (one.clone() - cmp.lt.clone()) * (cmp.lhs_lo.clone() - cmp.rhs_lo.clone());
    b.assert_zero(r.cmp_u16_lo.clone() * (ba.a1.clone() - cmp_lo_expected));
    b.assert_zero(
        cmp_u16_hi * (ba.a1.clone() - (cmp.max_hi.clone() - cmp.min_hi.clone() - one.clone())),
    );

    // Comparison signed high-limb unequal -> Byte A = BitRange(15)(v1), Byte B = BitRange(15)(v2)
    let v1 = cmp.s_lo.clone() * (cmp.min_hi.clone() - c::<AB>(32768))
        + (one.clone() - cmp.s_lo.clone()) * cmp.max_hi.clone();
    let s_diff = cmp.s_lo.clone() - cmp.s_hi.clone();
    let v2 = s_diff.clone() * cmp.max_hi.clone()
        + (one - s_diff) * (cmp.max_hi.clone() - cmp.min_hi.clone() - AB::one_maybe());
    b.assert_zero(r.cmp_signed_hi.clone() * (ba.a1.clone() - v1));
    b.assert_zero(r.cmp_signed_hi.clone() * (ba.b.clone() - c::<AB>(15)));
    b.assert_zero(r.cmp_signed_hi.clone() * ba.c.clone());
    b.assert_zero(r.cmp_signed_hi.clone() * (bb.a1.clone() - v2));
    b.assert_zero(r.cmp_signed_hi.clone() * (bb.b.clone() - c::<AB>(15)));
    b.assert_zero(r.cmp_signed_hi.clone() * bb.c.clone());
}

fn join_limbs([lo, hi]: [u16; 2]) -> u32 {
    u32::from(lo) | (u32::from(hi) << 16)
}

fn expand_step(
    record: CpuStepRecord,
    step: u32,
    next_pc: u32,
    rom_table: &[RomRow],
    pc_base: u32,
) -> Result<(RowFact, Option<RomRow>), &'static str> {
    let pc = pc_base + 4 * record.pc_idx;
    if record.is_micro() {
        return Ok((RowFact::U256Micro { step, pc, lo_ptr: record.r0, hi_ptr: record.r1 }, None));
    }
    let rom = *rom_table.get(record.pc_idx as usize).ok_or("CPU record outside ROM")?;
    let left = if rom.imm_b { join_limbs(rom.op_b) } else { record.r0 };
    let right = if rom.imm_c { join_limbs(rom.op_c) } else { record.r1 };
    let old = record.mem_or_res;
    let f = rom.flags;
    let mut mem_before = 0;
    let mut mem_after = 0;
    let result = if f.is_mem {
        mem_before = old;
        let shift = 8 * (left.wrapping_add(right) & 3);
        let shifted = old >> shift;
        if f.is_store {
            let word = record.r2_before;
            mem_after = if f.is_byte {
                (old & !(255 << shift)) | ((word & 255) << shift)
            } else if f.is_half {
                (old & !(65535 << shift)) | ((word & 65535) << shift)
            } else {
                mem_before = 0;
                word
            };
            0
        } else {
            mem_after = old;
            match (f.is_byte, f.is_half, f.is_signed) {
                (true, _, true) => shifted as i8 as i32 as u32,
                (true, _, false) => shifted & 255,
                (_, true, true) => shifted as i16 as i32 as u32,
                (_, true, false) => shifted & 65535,
                _ => old,
            }
        }
    } else if f.is_add {
        if f.is_sub {
            left.wrapping_sub(right)
        } else {
            left.wrapping_add(right)
        }
    } else if f.is_cmp {
        u32::from(if f.is_signed { (left as i32) < (right as i32) } else { left < right })
    } else if f.is_static || f.is_jalr {
        join_limbs(rom.static_val)
    } else {
        old
    };
    Ok((
        RowFact::Main {
            step,
            pc,
            next_pc,
            left: record.r0,
            right: record.r1,
            result,
            op_a_before: record.r2_before,
            mem_before,
            mem_after,
        },
        Some(rom),
    ))
}

pub struct Record {
    pub main: CompressedMatrix<Val>,
    pub public: [Val; PUBLIC_WIDTH],
    pub bytes: ByteCounts,
}

pub fn device_witness_spec(
    pc_base: u32,
    end_pc: u32,
    initial: &twist::Cut<Val>,
    final_: &twist::Cut<Val>,
) -> rv32::witness::CpuWitnessSpec {
    let step = |cut: &twist::Cut<Val>| join_limbs(cut.step.map(|x| x.as_canonical_u32() as u16));
    rv32::witness::CpuWitnessSpec {
        pc_base,
        end_pc,
        first_step: step(initial),
        end_step: step(final_),
        u256_code: SyscallCode::U256XU2048_MUL as u32,
        full: 0,
    }
}

pub fn padding_cut(end_pc: u32, final_: &twist::Cut<Val>) -> Vec<Val> {
    let mut cached = vec![Val::zero(); WIDTH];
    let repeated: &mut Row<Val> = cached.as_mut_slice().borrow_mut();
    repeated.write_padding(Val::from_canonical_u32(end_pc), final_.step, false);
    cached
}

pub fn public_cuts(
    start_pc: u32,
    end_pc: u32,
    initial: &twist::Cut<Val>,
    final_: &twist::Cut<Val>,
) -> Result<[Val; PUBLIC_WIDTH], &'static str> {
    let spec = device_witness_spec(0, end_pc, initial, final_);
    let start = u64::from(spec.first_step) + u64::from(initial.microstep.as_canonical_u32());
    let end = u64::from(spec.end_step) + u64::from(final_.microstep.as_canonical_u32());
    let population = (end - start) as u32;
    let mut public = [Val::zero(); PUBLIC_WIDTH];
    public[START_PC] = Val::from_canonical_u32(start_pc);
    public[END_PC] = Val::from_canonical_u32(end_pc);
    public[START_STEP..END_STEP].copy_from_slice(&initial.step);
    public[END_STEP..START_MICRO].copy_from_slice(&final_.step);
    public[START_MICRO] = initial.microstep;
    public[END_MICRO] = final_.microstep;
    public[POPULATION] = Val::from_canonical_u32(population);
    public[INITIAL_RF..FINAL_RF].copy_from_slice(&initial.digest(&mut NativeHasher)?);
    public[FINAL_RF..].copy_from_slice(&final_.digest(&mut NativeHasher)?);
    Ok(public)
}

impl Record {
    pub fn trace(
        records: &[CpuStepRecord],
        rom: &[RomRow],
        pc_base: u32,
        end_pc: u32,
        initial: &twist::Cut<Val>,
        final_: &twist::Cut<Val>,
        full: bool,
    ) -> Result<Self, &'static str> {
        let count = records.len();
        if count == 0 {
            return Err("empty CPU unit");
        }
        let height = count.next_power_of_two();
        let stored = count + usize::from(count < height);
        let width = if full { FULL_WIDTH } else { WIDTH };
        let mut main = vec![Val::zero(); stored * width];
        let mut bytes = ByteCounts::default();
        const GRAIN: usize = 4096;
        let start_step = join_limbs(initial.step.map(|x| x.as_canonical_u32() as u16));
        let mut chunk_steps = Vec::new();
        if !full {
            let mut step = start_step;
            chunk_steps.reserve(count.div_ceil(GRAIN));
            for chunk in records.chunks(GRAIN) {
                chunk_steps.push(step);
                for record in chunk {
                    step += u32::from(record.advances_step());
                }
            }
        }
        super::bytes::try_fill_rows(
            &mut bytes,
            &mut main[..count * width],
            records,
            GRAIN * width,
            GRAIN,
            |delta, (tile, (rows, chunk))| -> Result<(), &'static str> {
                let mut step =
                    if full { start_step + (tile * GRAIN) as u32 } else { chunk_steps[tile] };
                for (i, (row_slice, &record)) in rows.chunks_exact_mut(width).zip(chunk).enumerate()
                {
                    let next_pc = records
                        .get(tile * GRAIN + i + 1)
                        .map_or(end_pc, |next| pc_base + 4 * next.pc_idx);
                    let mut wide = [Val::zero(); WIDTH];
                    let columns = if full { wide.as_mut_slice() } else { &mut *row_slice };
                    let row: &mut Row<Val> = columns.borrow_mut();
                    let (fact, rom) = expand_step(record, step, next_pc, rom, pc_base)?;
                    row.write_fact(fact, rom, delta)?;
                    if !full {
                        delta.add_u16_range_check(step as u16);
                    }
                    if full {
                        for (column, &source) in FULL_PREFIX.iter().enumerate() {
                            row_slice[column] = wide[source];
                        }
                        row_slice[FULL_PREFIX.len()..]
                            .copy_from_slice(&wide[FULL_PREFIX.len()..FULL_WIDTH]);
                    }
                    step += u32::from(record.advances_step());
                }
                Ok(())
            },
        )?;
        let start_pc = main[offset_of!(Row<u8>, pc)];
        let end_pc = main[(count - 1) * width + offset_of!(Row<u8>, next_pc)];
        let padding = if count == height {
            PaddingRow::None
        } else {
            let last: &Row<Val> = main[(count - 1) * width..count * width].borrow();
            let next_step = last.next_step;
            if !last.next_micro.is_zero() {
                return Err("CPU unit with padding cannot end mid-microstep");
            }
            let pad_first: &mut Row<Val> = main[count * WIDTH..].borrow_mut();
            pad_first.write_padding(end_pc, next_step, true);
            PaddingRow::General(padding_cut(end_pc.as_canonical_u32(), final_))
        };
        let public =
            public_cuts(start_pc.as_canonical_u32(), end_pc.as_canonical_u32(), initial, final_)?;
        Ok(Self {
            main: CompressedMatrix::new(RowMajorMatrix::new(main, width), padding, height),
            public,
            bytes,
        })
    }
}

/// Raw endpoint witnesses travel with the Twist polynomial proof. The CPU
/// descriptor commits to both digests before this prover samples its tape.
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
        let ext = |word: [Val; 2]| word.map(Challenge::from_base);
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
                || cut.words[0] != [Val::zero(); 2]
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
        Some((POPULATION, (high..high + 4).collect()))
    }
}
