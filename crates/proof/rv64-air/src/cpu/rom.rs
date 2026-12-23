//! RV64 ProgramDictionary rows. The same authenticated instruction columns
//! feed the CPU witness and the 50-field dictionary tuple.

use core::borrow::BorrowMut;

use p3_field::Field;
use prover_core::engine::twist::{Operand, Row as RegisterRow};
use rv64::{semantics::decoded::valid_pc, Inst, Opcode, Operands, ValueSource};

use super::{Row, WIDTH};

pub const INVALID_STATIC_TARGET: u32 = 1;
pub const PROGRAM_PREPROCESSED_WIDTH: usize =
    prover_core::schema::static_provider::CatalogKind::Program.width();
pub const ROM_TUPLE_WIDTH: usize = PROGRAM_PREPROCESSED_WIDTH - 1;
const _: () = assert!(ROM_TUPLE_WIDTH == 26 + 3 * 8);

fn static_target(pc: u32, displacement: u32) -> u32 {
    u32::try_from(i64::from(pc) + i64::from(displacement as i32))
        .ok()
        .filter(|pc| valid_pc(u64::from(*pc)))
        .map(|pc| pc / 4)
        .unwrap_or(INVALID_STATIC_TARGET)
}

#[derive(Clone, Copy, Debug, Default)]
struct RomFlags {
    is_add: bool,
    is_cmp: bool,
    is_mem: bool,
    is_branch: bool,
    is_static: bool,
    is_jalr: bool,
    is_ext: bool,
    is_ecall: bool,
    is_sub: bool,
    is_signed: bool,
    is_store: bool,
    is_byte: bool,
    is_half: bool,
    is_eq: bool,
    invert: bool,
    ext_bus: u32,
}

impl RomFlags {
    fn new(op: Opcode, discard: bool) -> Self {
        use Opcode::*;
        let mut flags = Self::default();
        match op {
            ADD | ADDW | SUB | SUBW => {
                flags.is_add = true;
                flags.is_sub = matches!(op, SUB | SUBW);
            }
            SLT | SLTU => {
                flags.is_cmp = true;
                flags.is_signed = op == SLT;
            }
            LB | LBU | LH | LHU | LW | LWU | LD | SB | SH | SW | SD => {
                flags.is_mem = true;
                flags.is_store = matches!(op, SB | SH | SW | SD);
                flags.is_byte = matches!(op, LB | LBU | SB);
                flags.is_half = matches!(op, LH | LHU | SH);
                flags.is_signed = matches!(op, LB | LH | LW);
            }
            BEQ | BNE | BLT | BGE | BLTU | BGEU => {
                flags.is_branch = true;
                flags.is_eq = matches!(op, BEQ | BNE);
                flags.is_signed = matches!(op, BLT | BGE);
                flags.invert = matches!(op, BNE | BGE | BGEU);
            }
            AUIPC | JAL => flags.is_static = true,
            JALR => flags.is_jalr = true,
            XOR | OR | AND => flags.ext_bus = crate::cpu::EFFECT_BITWISE,
            SLL | SRL | SRA | SLLW | SRLW | SRAW => flags.ext_bus = crate::cpu::EFFECT_SHIFT,
            MUL | MULH | MULHU | MULHSU | DIV | DIVU | REM | REMU | MULW | DIVW | DIVUW | REMW
            | REMUW => flags.ext_bus = crate::cpu::EFFECT_MULDIV,
            ECALL => flags.is_ecall = true,
            EBREAK | UNIMP => {}
        }
        // Only external ALU results can be discarded without a bus request.
        if flags.ext_bus != 0 {
            if discard {
                flags.is_static = true;
                flags.ext_bus = 0;
            } else {
                flags.is_ext = true;
            }
        }
        flags
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RomRow {
    pc: u32,
    flags: RomFlags,
    word_add: bool,
    double: bool,
    supported: bool,
    pub(crate) reads: [(u8, bool); 3],
    canonical_left: bool,
    pub(crate) write: bool,
    pub(crate) b: u64,
    pub(crate) c: u64,
    pub(crate) target_or_opcode: u32,
}

impl RomRow {
    /// Build the dictionary entry at a canonical instruction PC. The input is
    /// an instruction from the trusted decoder, independent of runtime values.
    pub fn new(pc: u32, inst: Inst) -> Result<Self, &'static str> {
        if !valid_pc(u64::from(pc)) {
            return Err("invalid RV64 dictionary PC");
        }
        use Opcode::*;
        let op = inst.kind;
        use Operands::*;
        let source = |value| match value {
            ValueSource::Register(reg) => (reg as u32, false),
            ValueSource::Immediate(literal) => (literal, true),
        };
        let (first, b, c, imm_b, imm_c) = match inst.operands {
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
        let mut flags = RomFlags::new(op, first == 0);
        let reads = [
            (if imm_b { 0 } else { b as u8 }, !imm_b),
            (if imm_c { 0 } else { c as u8 }, !imm_c),
            (first, true),
        ];
        let literal = |x: u32| i64::from(x as i32) as u64;
        // Static writeback is the limbwise sum of ROM B and the left Twist
        // word. Copies have zero B, constants read x0. Keep the unmodified
        // operands above for validating the original integer operation.
        let fixed = rv64::semantics::decoded::static_wide_result(inst);
        let copy = rv64::semantics::decoded::copy_wide(inst);
        if fixed.is_some() || copy {
            flags.is_static = true;
            flags.is_add = false;
            flags.is_sub = false;
        }
        let rom_b = match op {
            AUIPC => u64::from(pc).wrapping_add(literal(b)),
            JAL | JALR => u64::from(pc) + 4,
            _ if flags.is_static => fixed.unwrap_or(0), // includes discarded external results
            _ if imm_b => literal(b),
            _ => 0,
        };
        // Static PC-relative results and links can carry into bit 32. These
        // rows never select signed arithmetic, so ROM can reuse that flag.
        if flags.is_static || flags.is_jalr {
            flags.is_signed = rom_b >> 32 == 1;
        }
        let literal_b =
            if flags.is_signed && flags.is_static { rom_b as u32 as u64 } else { rom_b };
        // The transfer is mandatory even for a discarded load. Decide
        // writeback before replacing the local memory selector.
        let write = !flags.is_store && !flags.is_branch && first != 0;
        let canonical_left = flags.is_static && !copy && reads[0].0 != 0 && write;
        let target_or_opcode = if matches!(op, LB | SB) {
            flags = RomFlags {
                is_ext: true,
                ext_bus: crate::relations::Relation::ByteMem as u32,
                ..Default::default()
            };
            if op == SB {
                3
            } else if write {
                1
            } else {
                2
            }
        } else if flags.is_jalr {
            rom_b as u16 as u32
        } else if flags.is_ext {
            op as u32
        } else if flags.is_branch {
            static_target(pc, c)
        } else if op == JAL {
            static_target(pc, b)
        } else if flags.is_static {
            static_target(pc, 4)
        } else {
            0
        };
        // Static B and dynamic C share the low limb and extension bit.
        // The middle limb doubles as the high half of a JALR link.
        // Canonicalize only unused operands. Never truncate a live operand.
        let imm = if imm_c { literal(c) } else { 0 };
        let s = if flags.is_static { literal_b >> 32 } else { imm >> 32 };
        let lo = if flags.is_static { rom_b as u16 } else { imm as u16 };
        let mid = if flags.is_static || flags.is_jalr { (rom_b >> 16) as u16 } else { 0 };
        let packed_b = (s << 32) | (u64::from(mid) << 16) | u64::from(lo);
        let packed_c = (if s != 0 { !0xffffu64 } else { 0 }) | u64::from(lo);
        // Static copies use the left port alone. Other supported operations have
        // a real left source. The right projection adds ROM C to a real
        // register read, so a register operand must have zero C.
        if !matches!(op, EBREAK | UNIMP)
            && ((reads[1].1 && packed_c != 0)
                || (copy && (packed_b != 0 || !reads[0].1 || reads[0].0 == 0 || !write))
                || !matches!(s, 0 | 0xffff_ffff)
                || (flags.is_static && packed_b != literal_b)
                || (flags.is_jalr && rom_b > 1 << 32)
                || (!flags.is_static && (!reads[0].1 || imm != packed_c)))
        {
            return Err("RV64 operand cannot be represented in the shared ROM fields");
        }
        Ok(Self {
            pc,
            flags,
            word_add: matches!(op, ADDW | SUBW),
            double: matches!(op, LD | SD),
            supported: !matches!(op, EBREAK | UNIMP),
            reads,
            canonical_left,
            write,
            b: packed_b,
            c: packed_c,
            target_or_opcode,
        })
    }

    pub(crate) fn twist_reads(&self) -> [(u8, bool); 3] {
        let mut reads = self.reads;
        if self.canonical_left {
            // Same-source SUB is zero for every operand. The right port
            // still authenticates the source, and the old port is unchanged.
            reads[0] = (0, false);
        }
        reads
    }

    pub fn device_record(&self) -> rv64::native_record::CpuRomRecord {
        let f = self.flags;
        let flags = [
            f.is_cmp,
            f.is_branch,
            f.is_static,
            f.is_jalr,
            f.is_ext,
            f.is_ecall,
            f.is_sub || f.invert,
            f.is_signed,
            f.is_eq,
            self.word_add,
            f.is_mem,
            f.is_store,
            f.is_byte,
            f.is_half,
            self.double,
            self.write,
        ];
        let ports = self.twist_reads().iter().enumerate().fold(0, |bits, (i, &(reg, enabled))| {
            bits | ((u32::from(reg) | (u32::from(enabled) << 5)) << (6 * i))
        });
        rv64::native_record::CpuRomRecord {
            b: self.b,
            c: self.c,
            target: self.target_or_opcode,
            ports,
            flags: flags
                .iter()
                .enumerate()
                .fold(0, |bits, (i, &flag)| bits | (u32::from(flag) << i)),
            bus: f.ext_bus,
        }
    }

    pub(crate) fn write_columns<F: Field>(&self, row: &mut Row<F>) {
        let f = self.flags;
        row.target_or_opcode = F::from_canonical_u32(self.target_or_opcode);
        row.rom_b = super::limbs_f(self.b as u32);
        row.rom_c = super::limbs_f(self.c as u32);
        row.fill_b = F::from_bool(self.b >> 32 != 0);
        row.fill_c = F::from_bool(self.c >> 32 != 0);
        row.registers.write = F::from_bool(self.write);
        row.is_cmp = F::from_bool(f.is_cmp);
        row.is_branch = F::from_bool(f.is_branch);
        row.is_static = F::from_bool(f.is_static);
        row.is_jalr = F::from_bool(f.is_jalr);
        row.is_ext = F::from_bool(f.is_ext);
        row.is_ecall = F::from_bool(f.is_ecall);
        row.sub_or_invert = F::from_bool(f.is_sub || f.invert);
        row.is_signed = F::from_bool(f.is_signed);
        row.is_eq = F::from_bool(f.is_eq);
        row.ext_bus = F::from_canonical_u32(f.ext_bus);
        row.word_add = F::from_bool(self.word_add);
        row.is_mem = F::from_bool(f.is_mem);
        row.is_store = F::from_bool(f.is_store);
        row.is_byte = F::from_bool(f.is_byte);
        row.is_half = F::from_bool(f.is_half);
        row.is_double = F::from_bool(self.double);
    }

    /// Preprocessed row: real flag then the exact tuple received by the
    /// dictionary. Padding and microstep requests use a separately accounted zero sentinel.
    pub fn preprocessed<F: Field>(&self) -> [F; PROGRAM_PREPROCESSED_WIDTH] {
        let mut main = [F::zero(); WIDTH];
        let row: &mut Row<F> = main.as_mut_slice().borrow_mut();
        let reads = self.twist_reads().map(|(register, _)| Operand {
            register,
            enabled: true,
            value: [F::zero(); 4],
        });
        row.registers.write_row(RegisterRow { reads, write: None });
        self.write_columns(row);
        row.fetch_pc = F::from_canonical_u32(self.pc / 4);
        let mut fields = row.rom_fields();
        if !self.supported {
            fields[0] = F::from_canonical_u8(2);
        }
        let mut prep = [F::zero(); PROGRAM_PREPROCESSED_WIDTH];
        prep[0] = F::one();
        prep[1..].copy_from_slice(&fields);
        prep
    }
}
