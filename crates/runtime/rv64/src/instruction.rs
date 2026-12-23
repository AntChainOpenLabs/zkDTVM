//! Execution-native RV64IM operations.
//!
//! The engine decodes once into semantic operands.

use core::fmt::Debug;

use serde::{Deserialize, Serialize};

use crate::{ArchitecturalRegister, Opcode};

/// A value consumed by an arithmetic operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ValueSource {
    Register(ArchitecturalRegister),
    Immediate(u32),
}

/// Semantic operands for one decoded operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Operands {
    Binary { destination: ArchitecturalRegister, left: ValueSource, right: ValueSource },
    Load { destination: ArchitecturalRegister, base: ArchitecturalRegister, offset: u32 },
    Store { source: ArchitecturalRegister, base: ArchitecturalRegister, offset: u32 },
    Branch { left: ArchitecturalRegister, right: ArchitecturalRegister, offset: u32 },
    Jump { destination: ArchitecturalRegister, base: Option<ArchitecturalRegister>, offset: u32 },
    PcRelative { destination: ArchitecturalRegister, offset: u32 },
    GuestCall,
    Breakpoint,
    Unimplemented,
}

/// One predecoded RV64IM operation in execution-native form.
#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inst {
    pub kind: Opcode,
    pub operands: Operands,
}

impl Inst {
    /// Construct a semantic instruction from decoded register and immediate fields.
    #[must_use]
    pub const fn new(
        kind: Opcode,
        first: u8,
        second: u32,
        third: u32,
        second_is_immediate: bool,
        third_is_immediate: bool,
    ) -> Self {
        let first_register = ArchitecturalRegister::from_u8(first);
        let operands = match kind {
            Opcode::ADD
            | Opcode::SUB
            | Opcode::XOR
            | Opcode::OR
            | Opcode::AND
            | Opcode::SLL
            | Opcode::SRL
            | Opcode::SRA
            | Opcode::SLT
            | Opcode::SLTU
            | Opcode::MUL
            | Opcode::MULH
            | Opcode::MULHU
            | Opcode::MULHSU
            | Opcode::DIV
            | Opcode::DIVU
            | Opcode::REM
            | Opcode::REMU
            | Opcode::ADDW
            | Opcode::SUBW
            | Opcode::SLLW
            | Opcode::SRLW
            | Opcode::SRAW
            | Opcode::MULW
            | Opcode::DIVW
            | Opcode::DIVUW
            | Opcode::REMW
            | Opcode::REMUW => Operands::Binary {
                destination: first_register,
                left: if second_is_immediate {
                    ValueSource::Immediate(second)
                } else {
                    ValueSource::Register(ArchitecturalRegister::from_u8(second as u8))
                },
                right: if third_is_immediate {
                    ValueSource::Immediate(third)
                } else {
                    ValueSource::Register(ArchitecturalRegister::from_u8(third as u8))
                },
            },
            Opcode::LB
            | Opcode::LH
            | Opcode::LW
            | Opcode::LBU
            | Opcode::LHU
            | Opcode::LWU
            | Opcode::LD => Operands::Load {
                destination: first_register,
                base: ArchitecturalRegister::from_u8(second as u8),
                offset: third,
            },
            Opcode::SB | Opcode::SH | Opcode::SW | Opcode::SD => Operands::Store {
                source: first_register,
                base: ArchitecturalRegister::from_u8(second as u8),
                offset: third,
            },
            Opcode::BEQ | Opcode::BNE | Opcode::BLT | Opcode::BGE | Opcode::BLTU | Opcode::BGEU => {
                Operands::Branch {
                    left: first_register,
                    right: ArchitecturalRegister::from_u8(second as u8),
                    offset: third,
                }
            }
            Opcode::JAL => {
                Operands::Jump { destination: first_register, base: None, offset: second }
            }
            Opcode::JALR => Operands::Jump {
                destination: first_register,
                base: Some(ArchitecturalRegister::from_u8(second as u8)),
                offset: third,
            },
            Opcode::AUIPC => Operands::PcRelative { destination: first_register, offset: second },
            Opcode::ECALL => Operands::GuestCall,
            Opcode::EBREAK => Operands::Breakpoint,
            Opcode::UNIMP => Operands::Unimplemented,
        };
        Self { kind, operands }
    }
}

impl Debug for Inst {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(formatter, "{} {:?}", self.kind.mnemonic(), self.operands)
    }
}
