//! Pure RV32 value semantics shared by the fast and tracked runtimes.

use crate::{ArchitecturalRegister, Opcode, RunError};

/// Architectural word addresses exclude registers and must fit the proof field.
#[inline]
pub fn is_valid_word_address(addr: u32) -> bool {
    addr.is_multiple_of(4)
        && addr > ArchitecturalRegister::X31 as u32
        && addr < abi::consts::KOALABEAR_PRIME
}

#[inline]
pub(crate) fn alu(operation: Opcode, left: u32, right: u32) -> u32 {
    match operation {
        Opcode::ADD => left.wrapping_add(right),
        Opcode::SUB => left.wrapping_sub(right),
        Opcode::XOR => left ^ right,
        Opcode::OR => left | right,
        Opcode::AND => left & right,
        Opcode::SLL => left.wrapping_shl(right),
        Opcode::SRL => left.wrapping_shr(right),
        Opcode::SRA => (left as i32).wrapping_shr(right) as u32,
        Opcode::SLT => u32::from((left as i32) < (right as i32)),
        Opcode::SLTU => u32::from(left < right),
        Opcode::MUL => left.wrapping_mul(right),
        Opcode::MULH => (((left as i32) as i64).wrapping_mul((right as i32) as i64) >> 32) as u32,
        Opcode::MULHU => ((left as u64).wrapping_mul(right as u64) >> 32) as u32,
        Opcode::MULHSU => (((left as i32) as i64).wrapping_mul(right as i64) >> 32) as u32,
        Opcode::DIV => {
            if right == 0 {
                u32::MAX
            } else {
                (left as i32).wrapping_div(right as i32) as u32
            }
        }
        Opcode::DIVU => {
            if right == 0 {
                u32::MAX
            } else {
                left.wrapping_div(right)
            }
        }
        Opcode::REM => {
            if right == 0 {
                left
            } else {
                (left as i32).wrapping_rem(right as i32) as u32
            }
        }
        Opcode::REMU => {
            if right == 0 {
                left
            } else {
                left.wrapping_rem(right)
            }
        }
        _ => unreachable!("non-ALU operation {operation:?}"),
    }
}

#[inline]
pub(crate) fn load(operation: Opcode, address: u32, aligned_word: u32) -> Result<u32, RunError> {
    match operation {
        Opcode::LB => Ok(((aligned_word >> ((address % 4) * 8)) & 0xff) as i8 as i32 as u32),
        Opcode::LH if address.is_multiple_of(2) => {
            Ok(((aligned_word >> (((address / 2) % 2) * 16)) & 0xffff) as i16 as i32 as u32)
        }
        Opcode::LW if address.is_multiple_of(4) => Ok(aligned_word),
        Opcode::LBU => Ok((aligned_word >> ((address % 4) * 8)) & 0xff),
        Opcode::LHU if address.is_multiple_of(2) => {
            Ok((aligned_word >> (((address / 2) % 2) * 16)) & 0xffff)
        }
        Opcode::LH | Opcode::LW | Opcode::LHU => {
            Err(RunError::InvalidMemoryAccess(operation, address))
        }
        _ => unreachable!("non-load operation {operation:?}"),
    }
}

#[inline]
pub(crate) fn store(
    operation: Opcode,
    address: u32,
    source: u32,
    previous_word: u32,
) -> Result<u32, RunError> {
    match operation {
        Opcode::SB => {
            let shift = (address % 4) * 8;
            Ok(((source & 0xff) << shift) | (previous_word & !(0xff << shift)))
        }
        Opcode::SH if address.is_multiple_of(2) => {
            let shift = ((address / 2) % 2) * 16;
            Ok(((source & 0xffff) << shift) | (previous_word & !(0xffff << shift)))
        }
        Opcode::SW if address.is_multiple_of(4) => Ok(source),
        Opcode::SH | Opcode::SW => Err(RunError::InvalidMemoryAccess(operation, address)),
        _ => unreachable!("non-store operation {operation:?}"),
    }
}

#[inline]
pub(crate) fn branch(operation: Opcode, left: u32, right: u32) -> bool {
    match operation {
        Opcode::BEQ => left == right,
        Opcode::BNE => left != right,
        Opcode::BLT => (left as i32) < (right as i32),
        Opcode::BGE => (left as i32) >= (right as i32),
        Opcode::BLTU => left < right,
        Opcode::BGEU => left >= right,
        _ => unreachable!("non-branch operation {operation:?}"),
    }
}

#[inline]
pub(crate) fn jump(operation: Opcode, pc: u32, base: u32, offset: u32) -> (u32, u32) {
    let link = pc.wrapping_add(4);
    let target = match operation {
        Opcode::JAL => pc.wrapping_add(offset),
        Opcode::JALR => base.wrapping_add(offset) & !1,
        _ => unreachable!("non-jump operation {operation:?}"),
    };
    (link, target)
}

#[inline]
pub(crate) const fn pc_relative(pc: u32, offset: u32) -> u32 {
    pc.wrapping_add(offset)
}
