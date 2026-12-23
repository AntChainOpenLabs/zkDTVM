//! RV64IM instruction semantics.

use crate::{ArchitecturalRegister, Opcode, RunError};

#[inline]
fn alu_word(op: Opcode, a: u32, b: u32) -> u32 {
    use Opcode::*;
    match op {
        ADDW => a.wrapping_add(b),
        SUBW => a.wrapping_sub(b),
        SLLW => a.wrapping_shl(b),
        SRLW => a.wrapping_shr(b),
        SRAW => (a as i32).wrapping_shr(b) as u32,
        MULW => a.wrapping_mul(b),
        DIVW | DIVUW if b == 0 => u32::MAX,
        REMW | REMUW if b == 0 => a,
        DIVW => (a as i32).wrapping_div(b as i32) as u32,
        DIVUW => a / b,
        REMW => (a as i32).wrapping_rem(b as i32) as u32,
        REMUW => a % b,
        _ => unreachable!("not a word operation {op:?}"),
    }
}

#[inline]
pub const fn sext(value: u32) -> u64 {
    value as i32 as u64
}

/// W operations use the low 32 bits of each operand and sign-extend the result.
#[inline]
pub fn alu(operation: Opcode, left: u64, right: u64) -> u64 {
    binary_result(operation, left, right).expect("non-ALU operation")
}

#[inline]
fn binary_result(op: Opcode, a: u64, b: u64) -> Option<u64> {
    use Opcode::*;
    Some(match op {
        ADD => a.wrapping_add(b),
        SUB => a.wrapping_sub(b),
        XOR => a ^ b,
        OR => a | b,
        AND => a & b,
        SLL => a.wrapping_shl(b as u32),
        SRL => a.wrapping_shr(b as u32),
        SRA => (a as i64).wrapping_shr(b as u32) as u64,
        SLT => u64::from((a as i64) < (b as i64)),
        SLTU => u64::from(a < b),
        MUL => a.wrapping_mul(b),
        MULH => ((i128::from(a as i64) * i128::from(b as i64)) >> 64) as u64,
        MULHSU => ((i128::from(a as i64) * i128::from(b)) >> 64) as u64,
        MULHU => ((u128::from(a) * u128::from(b)) >> 64) as u64,
        DIV | DIVU if b == 0 => u64::MAX,
        REM | REMU if b == 0 => a,
        DIV => (a as i64).wrapping_div(b as i64) as u64,
        DIVU => a / b,
        REM => (a as i64).wrapping_rem(b as i64) as u64,
        REMU => a % b,
        ADDW | SUBW | SLLW | SRLW | SRAW | MULW | DIVW | DIVUW | REMW | REMUW => {
            sext(alu_word(op, a as u32, b as u32))
        }
        _ => return None,
    })
}

#[inline]
pub fn branch(operation: Opcode, left: u64, right: u64) -> bool {
    branch_taken(operation, left, right).expect("non-branch operation")
}

#[inline]
fn branch_taken(op: Opcode, a: u64, b: u64) -> Option<bool> {
    use Opcode::*;
    Some(match op {
        BEQ => a == b,
        BNE => a != b,
        BLT => (a as i64) < (b as i64),
        BGE => (a as i64) >= (b as i64),
        BLTU => a < b,
        BGEU => a >= b,
        _ => return None,
    })
}

/// Check before indexing memory or narrowing a byte offset into a native mapping.
#[inline]
pub fn cell_address(operation: Opcode, address: u64) -> Result<u64, RunError> {
    use Opcode::*;
    let mask = match operation {
        LB | LBU | SB => 0,
        LH | LHU | SH => 1,
        LW | LWU | SW => 3,
        LD | SD => 7,
        _ => return Err(RunError::InvalidMemoryAccess64(operation, address)),
    };
    // Natural alignment keeps the entire access in one cell and within 48 bits.
    if !(32..1 << 48).contains(&address) || address & mask != 0 {
        return Err(RunError::InvalidMemoryAccess64(operation, address));
    }
    Ok(address & !7)
}

#[inline]
pub fn load(operation: Opcode, address: u64, cell: u64) -> u64 {
    let value = cell >> ((address & 7) * 8);
    match operation {
        Opcode::LB => value as i8 as u64,
        Opcode::LH => value as i16 as u64,
        Opcode::LW => value as i32 as u64,
        Opcode::LBU => value & 0xff,
        Opcode::LHU => value & 0xffff,
        Opcode::LWU => value & 0xffff_ffff,
        Opcode::LD => value,
        _ => unreachable!("non-load operation {operation:?}"),
    }
}

#[inline]
pub fn store(operation: Opcode, address: u64, source: u64, before: u64) -> u64 {
    let shift = (address & 7) * 8;
    let mask = match operation {
        Opcode::SB => 0xff,
        Opcode::SH => 0xffff,
        Opcode::SW => 0xffff_ffff,
        Opcode::SD => return source,
        _ => unreachable!("non-store operation {operation:?}"),
    } << shift;
    (before & !mask) | ((source << shift) & mask)
}

/// Decode operands and validate addresses before committing the witness.
pub mod decoded {
    use super::*;
    use crate::{Inst, Operands, ValueSource};

    /// Return the ROM constant for an immediate added to zero or a register
    /// subtracted from itself. ROM B stores the low word and a uniform high fill.
    #[inline]
    pub fn static_wide_result(inst: Inst) -> Option<u64> {
        use ValueSource::{Immediate, Register};
        let Operands::Binary { left, right, .. } = inst.operands else {
            return None;
        };
        match (inst.kind, left, right) {
            (Opcode::ADD, Immediate(0) | Register(ArchitecturalRegister::X0), Immediate(x)) => {
                Some(sext(x))
            }
            (Opcode::SUB, Register(a), Register(b)) if a == b => Some(0),
            _ => None,
        }
    }

    /// Recognize ADDI with a zero immediate and nonzero register indices.
    /// A register containing zero at runtime cannot substitute for the immediate.
    #[inline]
    pub fn copy_wide(inst: Inst) -> bool {
        matches!(inst, Inst {
            kind: Opcode::ADD,
            operands: Operands::Binary {
                destination,
                left: ValueSource::Register(source),
                right: ValueSource::Immediate(0),
            },
            ..
        } if source != ArchitecturalRegister::X0 && destination != ArchitecturalRegister::X0)
    }

    /// Decode the raw HALT argument before checking the exit status.
    /// The public exit code is a zero-extended u32 in x10.
    pub fn halt_exit_code(a0: u64) -> Option<u32> {
        u32::try_from(a0).ok()
    }

    /// Decode a COMMIT update to one of the eight public digest words.
    /// Check the full index before narrowing. Only the low word of x11 is written.
    pub fn commit_digest_word(index: u64, word: u64) -> Option<(usize, u32)> {
        if index >= 8 {
            return None;
        }
        Some((index as usize, word as u32))
    }

    /// Evaluate a decoded binary operation or AUIPC, including the RV64 LUI
    /// lowering. The returned value is the arithmetic result even for rd=x0.
    pub fn alu(
        instruction: Inst,
        pc: u64,
        mut read: impl FnMut(ArchitecturalRegister) -> u64,
    ) -> Option<u64> {
        use Opcode::*;
        if let Operands::PcRelative { offset, .. } = instruction.operands {
            return (instruction.kind == AUIPC).then(|| pc.wrapping_add(sext(offset)));
        }
        let Operands::Binary { left, right, .. } = instruction.operands else {
            return None;
        };
        let mut value = |source| match source {
            ValueSource::Register(register) => read(register),
            ValueSource::Immediate(bits) => sext(bits),
        };
        let b = value(right);
        let a = value(left);
        binary_result(instruction.kind, a, b)
    }

    /// Calculate rs1 + sext(offset) modulo 2^64. Returns an effective byte
    /// address only for a naturally aligned access in the admitted RAM range.
    pub fn memory_address(instruction: Inst, base: u64) -> Option<u64> {
        let offset = match instruction.operands {
            Operands::Load { offset, .. } | Operands::Store { offset, .. } => offset,
            _ => return None,
        };
        let address = base.wrapping_add(sext(offset));
        cell_address(instruction.kind, address).ok()?;
        Some(address)
    }

    /// Read a little-endian subword from the cell at address & !7, extending
    /// it according to the load opcode. Invalid addresses or opcodes return None.
    pub fn load(op: Opcode, address: u64, cell: u64) -> Option<u64> {
        use Opcode::*;
        cell_address(op, address).ok()?;
        matches!(op, LB | LBU | LH | LHU | LW | LWU | LD).then(|| super::load(op, address, cell))
    }

    /// Replace the selected bytes in a little-endian 8-byte cell. SD covers
    /// the whole cell. Invalid addresses or opcodes return None.
    pub fn store(op: Opcode, address: u64, source: u64, previous: u64) -> Option<u64> {
        cell_address(op, address).ok()?;
        matches!(op, Opcode::SB | Opcode::SH | Opcode::SW | Opcode::SD)
            .then(|| super::store(op, address, source, previous))
    }

    /// RV64IM fetches aligned words in the low 4 GiB. Zero denotes HALT.
    pub fn valid_pc(pc: u64) -> bool {
        (32..1 << 32).contains(&pc) && pc.is_multiple_of(4)
    }

    /// Check only the selected successor. An untaken branch advances by four bytes.
    pub fn branch(
        instruction: Inst,
        pc: u64,
        mut read: impl FnMut(ArchitecturalRegister) -> u64,
    ) -> Option<u64> {
        let Operands::Branch { left, right, offset } = instruction.operands else {
            return None;
        };
        let b = read(right);
        let a = read(left);
        let taken = branch_taken(instruction.kind, a, b)?;
        let target = pc.wrapping_add(if taken { sext(offset) } else { 4 });
        valid_pc(target).then_some(target)
    }

    /// Return the integer link and jump target for JAL/JALR. JALR clears
    /// bit zero after the 64-bit addition. Check alignment and bounds before
    /// converting the target to the proof field.
    pub fn jump(
        instruction: Inst,
        pc: u64,
        mut read: impl FnMut(ArchitecturalRegister) -> u64,
    ) -> Option<(u64, u64)> {
        let Operands::Jump { base, offset, .. } = instruction.operands else {
            return None;
        };
        let target = match (instruction.kind, base) {
            (Opcode::JAL, None) => pc.wrapping_add(sext(offset)),
            (Opcode::JALR, Some(register)) => read(register).wrapping_add(sext(offset)) & !1,
            _ => return None,
        };
        valid_pc(target).then_some((pc.wrapping_add(4), target))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Opcode::*;

    // Use widened integers for signed division and mask shift distances explicitly.
    fn reference(op: Opcode, a: u64, b: u64) -> u64 {
        let x = i128::from(a as i64);
        let y = i128::from(b as i64);
        let lo = i64::from(a as i32);
        let rhs = i64::from(b as i32);
        let word = match op {
            ADDW => lo + rhs,
            SUBW => lo - rhs,
            MULW => lo * rhs,
            DIVW | DIVUW if rhs == 0 => -1,
            REMW | REMUW if rhs == 0 => lo,
            DIVW => lo / rhs,
            REMW => lo % rhs,
            DIVUW => i64::from(a as u32 / b as u32),
            REMUW => i64::from(a as u32 % b as u32),
            SLLW => lo << (b & 31),
            SRLW => i64::from((a as u32) >> (b & 31)),
            SRAW => lo >> (b & 31),
            DIV | DIVU if b == 0 => return u64::MAX,
            REM | REMU if b == 0 => return a,
            DIV => return (x / y) as u64,
            DIVU => return a / b,
            REM => return (x % y) as u64,
            REMU => return a % b,
            SLL => return a << (b & 63),
            SRL => return a >> (b & 63),
            SRA => return (x >> (b & 63)) as u64,
            MULH => return ((x * y) >> 64) as u64,
            MULHU => return ((u128::from(a) * u128::from(b)) >> 64) as u64,
            MULHSU => return ((x * i128::from(b)) >> 64) as u64,
            _ => unreachable!(),
        };
        word as i32 as u64
    }

    #[test]
    fn arithmetic_boundaries() {
        let min = 1u64 << 63;
        let max = u64::MAX;
        assert_eq!(alu(MULH, min, max), 0);
        assert_eq!(alu(MULHSU, min, max), min);
        assert_eq!(alu(MULHU, max, max), max - 1);
        assert_eq!(alu(DIV, min, max), min);
        assert_eq!(alu(REM, min, max), 0);
        for op in [DIV, DIVU, DIVW, DIVUW] {
            assert_eq!(alu(op, min, 0), max);
        }
        assert_eq!(alu(REMU, min, 0), min);
        assert_eq!(alu(REMW, min + 3, 1 << 32), 3);
        assert_eq!(alu(REMUW, 0x8000_0001, 0), 0xffff_ffff_8000_0001);
        assert_eq!(alu(DIVUW, 0xffff_ffff, 1), max);
        assert_eq!(alu(DIVW, 0x8000_0000, max), 0xffff_ffff_8000_0000);
        assert_eq!(alu(SLLW, 1, 63), 0xffff_ffff_8000_0000);
        assert_eq!(alu(SLL, 1, 63), min);
        assert_eq!(alu(SRA, min, 127), max);
        assert!(branch(BLT, min, 0));
        assert!(!branch(BLTU, min, 0));
    }

    #[test]
    fn scalar_and_instruction_semantics_agree() {
        use crate::Inst;
        let operands = [0, 1, 31, 32, 63, 64, 127, 1 << 31, 1 << 32, 1 << 63, u64::MAX];
        for op in [
            ADDW, SUBW, MULW, DIVW, DIVUW, REMW, REMUW, SLLW, SRLW, SRAW, DIV, DIVU, REM, REMU,
            SLL, SRL, SRA, MULH, MULHU, MULHSU,
        ] {
            let inst = Inst::new(op, 3, 1, 2, false, false);
            for a in operands {
                for b in operands {
                    let expected = reference(op, a, b);
                    assert_eq!(alu(op, a, b), expected);
                    assert_eq!(
                        decoded::alu(inst, 0, |r| if r as usize == 1 { a } else { b }),
                        Some(expected),
                        "{op:?} {a} {b}"
                    );
                }
            }
        }
        for addr in [0, 31, 32, 35, 36, 1 << 32, (1 << 48) - 8, (1 << 48) - 1, 1 << 48, u64::MAX] {
            for op in [LB, LBU, LH, LHU, LW, LWU, LD, SB, SH, SW, SD] {
                let inst = Inst::new(op, 3, 1, 0, false, true);
                let width = match op {
                    LB | LBU | SB => 1,
                    LH | LHU | SH => 2,
                    LW | LWU | SW => 4,
                    _ => 8,
                };
                let valid = (32..1u64 << 48).contains(&addr) && addr % width == 0;
                assert_eq!(cell_address(op, addr).ok(), valid.then_some(addr & !7));
                assert_eq!(decoded::memory_address(inst, addr), valid.then_some(addr));
                let cell = 0x80ff_1234_89ab_cdefu64;
                let start = (addr & 7) as usize;
                let len = width as usize;
                if matches!(op, SB | SH | SW | SD) {
                    let expected = valid.then(|| {
                        let mut bytes = cell.to_le_bytes();
                        bytes[start..start + len].copy_from_slice(&0x4001u64.to_le_bytes()[..len]);
                        u64::from_le_bytes(bytes)
                    });
                    assert_eq!(decoded::store(op, addr, 0x4001, cell), expected);
                    assert_eq!(decoded::load(op, addr, cell), None);
                } else {
                    let expected = valid.then(|| {
                        let bytes = cell.to_le_bytes();
                        let sign = matches!(op, LB | LH | LW) && bytes[start + len - 1] >= 128;
                        let mut out = [if sign { 255 } else { 0 }; 8];
                        out[..len].copy_from_slice(&bytes[start..start + len]);
                        u64::from_le_bytes(out)
                    });
                    assert_eq!(decoded::load(op, addr, cell), expected);
                    assert_eq!(decoded::store(op, addr, 0, cell), None);
                }
            }
        }
    }

    #[test]
    fn invalid_decoded_operations_do_not_execute() {
        use crate::Inst;
        let mut inst = Inst::new(ADD, 3, 1, 2, false, false);
        inst.kind = BEQ;
        assert_eq!(decoded::alu(inst, 32, |_| 1), None);
        let mut branch = Inst::new(BEQ, 1, 2, 8, false, true);
        assert_eq!(decoded::branch(branch, 0xffff_fffc, |_| 1), None);
        branch.kind = ADD;
        assert_eq!(decoded::branch(branch, 32, |_| 1), None);
        assert_eq!(decoded::load(ADD, 32, 0), None);
        assert_eq!(decoded::store(ADD, 32, 0, 0), None);
    }

    #[test]
    fn partial_cell_and_domain_boundaries() {
        let last = (1 << 48) - 8;
        assert_eq!(cell_address(LWU, last + 4).unwrap(), last);
        assert!(cell_address(LD, last + 4).is_err());
        assert!(cell_address(LB, 1 << 48).is_err());
        assert!(cell_address(SB, 31).is_err());
        let after = store(SW, last + 4, 0x8000_0000, 0x1234);
        assert_eq!(load(LW, last + 4, after), 0xffff_ffff_8000_0000);
        assert_eq!(load(LWU, last + 4, after), 0x8000_0000);
        assert_eq!(load(LHU, last, after), 0x1234);
        assert_eq!(store(SB, last + 7, 0xff, after), 0xff00_0000_0000_1234);
    }
}
