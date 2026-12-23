//! RV64IM opcodes and mnemonics.

use std::fmt::Display;

use enum_map::Enum;
use serde::{Deserialize, Serialize};

pub use protocol::ByteOpcode;

/// Decoded RV64IM operation. Register and immediate forms share an opcode.
/// The decoded operands distinguish ADD from ADDI, for example.
#[allow(non_camel_case_types)]
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord, Enum,
)]
#[repr(u8)]
pub enum Opcode {
    /// rd ← rs1 + rs2, pc ← pc + 4
    ADD = 0,
    /// rd ← rs1 - rs2, pc ← pc + 4
    SUB = 1,
    /// rd ← rs1 ^ rs2, pc ← pc + 4
    XOR = 2,
    /// rd ← rs1 | rs2, pc ← pc + 4
    OR = 3,
    /// rd ← rs1 & rs2, pc ← pc + 4
    AND = 4,
    /// rd ← rs1 << rs2, pc ← pc + 4
    SLL = 5,
    /// rd ← rs1 >> rs2 (logical), pc ← pc + 4
    SRL = 6,
    /// rd ← rs1 >> rs2 (arithmetic), pc ← pc + 4
    SRA = 7,
    /// rd ← (rs1 < rs2) ? 1 : 0 (signed), pc ← pc + 4
    SLT = 8,
    /// rd ← (rs1 < rs2) ? 1 : 0 (unsigned), pc ← pc + 4
    SLTU = 9,
    /// rd ← low64(rs1 * rs2), pc ← pc + 4
    MUL = 10,
    /// rd ← high64(signed(rs1) * signed(rs2)), pc ← pc + 4
    MULH = 11,
    /// rd ← high64(unsigned(rs1) * unsigned(rs2)), pc ← pc + 4
    MULHU = 12,
    /// rd ← high64(signed(rs1) * unsigned(rs2)), pc ← pc + 4
    MULHSU = 13,
    /// rd ← rs1 / rs2 (signed), pc ← pc + 4
    DIV = 14,
    /// rd ← rs1 / rs2 (unsigned), pc ← pc + 4
    DIVU = 15,
    /// rd ← rs1 % rs2 (signed), pc ← pc + 4
    REM = 16,
    /// rd ← rs1 % rs2 (unsigned), pc ← pc + 4
    REMU = 17,
    /// rd ← sx(m8(rs1 + imm)), pc ← pc + 4
    LB = 18,
    /// rd ← sx(m16(rs1 + imm)), pc ← pc + 4
    LH = 19,
    /// rd ← sx(m32(rs1 + imm)), pc ← pc + 4
    LW = 20,
    /// rd ← zx(m8(rs1 + imm)), pc ← pc + 4
    LBU = 21,
    /// rd ← zx(m16(rs1 + imm)), pc ← pc + 4
    LHU = 22,
    /// m8(rs1 + imm) ← `rs2[7:0]`, pc ← pc + 4
    SB = 23,
    /// m16(rs1 + imm) ← `rs2[15:0]`, pc ← pc + 4
    SH = 24,
    /// m32(rs1 + imm) ← `rs2[31:0]`, pc ← pc + 4
    SW = 25,
    /// pc ← pc + ((rs1 == rs2) ? imm : 4)
    BEQ = 26,
    /// pc ← pc + ((rs1 != rs2) ? imm : 4)
    BNE = 27,
    /// pc ← pc + ((rs1 < rs2) ? imm : 4) (signed)
    BLT = 28,
    /// pc ← pc + ((rs1 >= rs2) ? imm : 4) (signed)
    BGE = 29,
    /// pc ← pc + ((rs1 < rs2) ? imm : 4) (unsigned)
    BLTU = 30,
    /// pc ← pc + ((rs1 >= rs2) ? imm : 4) (unsigned)
    BGEU = 31,
    /// rd ← pc + 4, pc ← pc + imm
    JAL = 32,
    /// rd ← pc + 4, pc ← (rs1 + imm) & ∼1
    JALR = 33,
    /// rd ← pc + imm, pc ← pc + 4
    AUIPC = 34,
    /// Invoke a guest syscall.
    ECALL = 35,
    /// Report a guest breakpoint.
    EBREAK = 36,
    /// Unimplemented instruction.
    UNIMP = 37,
    /// Add low words and sign-extend the result.
    ADDW = 38,
    /// Subtract low words and sign-extend the result.
    SUBW = 39,
    /// Load an unsigned 32-bit word.
    LWU = 40,
    /// Shift the low word left and sign-extend the result.
    SLLW = 41,
    /// Logically shift the low word right and sign-extend the result.
    SRLW = 42,
    /// Arithmetically shift the low word right and sign-extend the result.
    SRAW = 43,
    /// Multiply low words and sign-extend the result.
    MULW = 44,
    /// Load a 64-bit doubleword.
    LD = 45,
    /// Store a 64-bit doubleword.
    SD = 46,
    /// Signed low-word division with sign-extended result.
    DIVW = 47,
    /// Unsigned low-word division with sign-extended result.
    DIVUW = 48,
    /// Signed low-word remainder with sign-extended result.
    REMW = 49,
    /// Unsigned low-word remainder with sign-extended result.
    REMUW = 50,
}

impl Opcode {
    /// Decode the instruction identifier shared with the native translator
    /// in `rv64tox86/opcode.h`. Unassigned identifiers return `None`.
    #[must_use]
    pub const fn from_u8(value: u8) -> Option<Self> {
        Some(match value {
            0 => Self::ADD,
            1 => Self::SUB,
            2 => Self::XOR,
            3 => Self::OR,
            4 => Self::AND,
            5 => Self::SLL,
            6 => Self::SRL,
            7 => Self::SRA,
            8 => Self::SLT,
            9 => Self::SLTU,
            10 => Self::MUL,
            11 => Self::MULH,
            12 => Self::MULHU,
            13 => Self::MULHSU,
            14 => Self::DIV,
            15 => Self::DIVU,
            16 => Self::REM,
            17 => Self::REMU,
            18 => Self::LB,
            19 => Self::LH,
            20 => Self::LW,
            21 => Self::LBU,
            22 => Self::LHU,
            23 => Self::SB,
            24 => Self::SH,
            25 => Self::SW,
            26 => Self::BEQ,
            27 => Self::BNE,
            28 => Self::BLT,
            29 => Self::BGE,
            30 => Self::BLTU,
            31 => Self::BGEU,
            32 => Self::JAL,
            33 => Self::JALR,
            34 => Self::AUIPC,
            35 => Self::ECALL,
            36 => Self::EBREAK,
            37 => Self::UNIMP,
            38 => Self::ADDW,
            39 => Self::SUBW,
            40 => Self::LWU,
            41 => Self::SLLW,
            42 => Self::SRLW,
            43 => Self::SRAW,
            44 => Self::MULW,
            45 => Self::LD,
            46 => Self::SD,
            47 => Self::DIVW,
            48 => Self::DIVUW,
            49 => Self::REMW,
            50 => Self::REMUW,
            _ => return None,
        })
    }

    /// Get the mnemonic for the opcode.
    #[must_use]
    pub const fn mnemonic(&self) -> &str {
        match self {
            Opcode::ADD => "add",
            Opcode::SUB => "sub",
            Opcode::XOR => "xor",
            Opcode::OR => "or",
            Opcode::AND => "and",
            Opcode::SLL => "sll",
            Opcode::SRL => "srl",
            Opcode::SRA => "sra",
            Opcode::SLT => "slt",
            Opcode::SLTU => "sltu",
            Opcode::LB => "lb",
            Opcode::LH => "lh",
            Opcode::LW => "lw",
            Opcode::LBU => "lbu",
            Opcode::LHU => "lhu",
            Opcode::SB => "sb",
            Opcode::SH => "sh",
            Opcode::SW => "sw",
            Opcode::BEQ => "beq",
            Opcode::BNE => "bne",
            Opcode::BLT => "blt",
            Opcode::BGE => "bge",
            Opcode::BLTU => "bltu",
            Opcode::BGEU => "bgeu",
            Opcode::JAL => "jal",
            Opcode::JALR => "jalr",
            Opcode::AUIPC => "auipc",
            Opcode::ECALL => "ecall",
            Opcode::EBREAK => "ebreak",
            Opcode::MUL => "mul",
            Opcode::MULH => "mulh",
            Opcode::MULHU => "mulhu",
            Opcode::MULHSU => "mulhsu",
            Opcode::DIV => "div",
            Opcode::DIVU => "divu",
            Opcode::REM => "rem",
            Opcode::REMU => "remu",
            Opcode::UNIMP => "unimp",
            Opcode::ADDW => "addw",
            Opcode::SUBW => "subw",
            Opcode::LWU => "lwu",
            Opcode::SLLW => "sllw",
            Opcode::SRLW => "srlw",
            Opcode::SRAW => "sraw",
            Opcode::MULW => "mulw",
            Opcode::LD => "ld",
            Opcode::SD => "sd",
            Opcode::DIVW => "divw",
            Opcode::DIVUW => "divuw",
            Opcode::REMW => "remw",
            Opcode::REMUW => "remuw",
        }
    }
}

impl Display for Opcode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.mnemonic())
    }
}

#[test]
fn opcode_identifiers_round_trip() {
    for value in 0..=u8::MAX {
        let index = usize::from(value);
        if index < Opcode::LENGTH {
            let opcode = Opcode::from_usize(index);
            assert_eq!(opcode as u8, value);
            assert_eq!(Opcode::from_u8(value), Some(opcode));
        } else {
            assert_eq!(Opcode::from_u8(value), None);
        }
    }
}
