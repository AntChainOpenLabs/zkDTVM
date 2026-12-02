// Copyright 2021 Gregory Chadwick <mail@gregchadwick.co.uk>
// Licensed under the Apache License Version 2.0, with LLVM Exceptions, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Modified for zkDTVM: decode directly into the loader's RV32 operation representation,
// retaining the original instruction acceptance and signed-immediate rules.

use crate::{ImageError, Inst, Opcode};

/// Decode one word into the execution operands consumed by the RV32 engine.
fn decode(word: u32) -> Option<Inst> {
    use Opcode::*;
    let rd = ((word >> 7) & 31) as u8;
    let rs1 = (word >> 15) & 31;
    let rs2 = (word >> 20) & 31;
    let funct3 = (word >> 12) & 7;
    let funct7 = word >> 25;
    let immediate = ((word as i32) >> 20) as u32;
    let unimp = || Inst::new(UNIMP, 0, 0, 0, true, true);
    Some(match word & 0x7f {
        0x33 => {
            let kind = match (funct3, funct7) {
                (0, 0) => ADD,
                (0, 1) => MUL,
                (0, 32) => SUB,
                (1, 0) => SLL,
                (1, 1) => MULH,
                (2, 0) => SLT,
                (2, 1) => MULHSU,
                (3, 0) => SLTU,
                (3, 1) => MULHU,
                (4, 0) => XOR,
                (4, 1) => DIV,
                (5, 0) => SRL,
                (5, 1) => DIVU,
                (5, 32) => SRA,
                (6, 0) => OR,
                (6, 1) => REM,
                (7, 0) => AND,
                (7, 1) => REMU,
                _ => return None,
            };
            Inst::new(kind, rd, rs1, rs2, false, false)
        }
        0x13 => {
            let kind = match funct3 {
                0 => ADD,
                // The established SLLI decoder accepts every funct7.
                1 => SLL,
                2 => SLT,
                3 => SLTU,
                4 => XOR,
                5 => match funct7 {
                    0 => SRL,
                    32 => SRA,
                    _ => return None,
                },
                6 => OR,
                7 => AND,
                _ => unreachable!(),
            };
            let value = if funct3 == 1 || funct3 == 5 { rs2 } else { immediate };
            Inst::new(kind, rd, rs1, value, false, true)
        }
        0x03 => {
            let kind = match funct3 {
                0 => LB,
                1 => LH,
                2 => LW,
                4 => LBU,
                5 => LHU,
                _ => return None,
            };
            Inst::new(kind, rd, rs1, immediate, false, true)
        }
        0x23 => {
            let kind = match funct3 {
                0 => SB,
                1 => SH,
                2 => SW,
                _ => return None,
            };
            let value = (((word as i32) >> 25) << 5) as u32 | ((word >> 7) & 31);
            Inst::new(kind, rs2 as u8, rs1, value, false, true)
        }
        0x63 => {
            let kind = match funct3 {
                0 => BEQ,
                1 => BNE,
                4 => BLT,
                5 => BGE,
                6 => BLTU,
                7 => BGEU,
                _ => return None,
            };
            let value = (((word as i32) >> 31) << 12) as u32
                | ((word >> 20) & 0x7e0)
                | ((word >> 7) & 0x1e)
                | ((word & 0x80) << 4);
            Inst::new(kind, rs1 as u8, rs2, value, false, true)
        }
        0x37 => Inst::new(ADD, rd, 0, word & 0xffff_f000, true, true),
        0x17 => Inst::new(AUIPC, rd, word & 0xffff_f000, word & 0xffff_f000, true, true),
        0x6f => {
            let value = (((word as i32) >> 31) << 20) as u32
                | (word & 0xff000)
                | ((word & 0x100000) >> 9)
                | ((word >> 20) & 0x7fe);
            Inst::new(JAL, rd, value, 0, true, true)
        }
        // JALR intentionally retains the original permissive funct3 handling.
        0x67 => Inst::new(JALR, rd, rs1, immediate, false, true),
        0x0f if funct3 == 0 => unimp(),
        0x73 => match funct3 {
            0 if rd == 0 && rs1 == 0 => match word >> 20 {
                0 => Inst::new(ECALL, 5, 10, 11, false, false),
                1 => Inst::new(EBREAK, 0, 0, 0, false, false),
                0x105 | 0x302 => unimp(),
                _ => return None,
            },
            1 | 2 | 3 | 5 | 6 | 7 => unimp(),
            _ => return None,
        },
        _ => return None,
    })
}

/// Decode the instruction words, preserving the address of any unrecognized encoding.
pub(crate) fn transpile(words: &[u32], pc_base: u32) -> Result<Vec<Inst>, ImageError> {
    words
        .iter()
        .enumerate()
        .map(|(index, &word)| {
            decode(word).ok_or(ImageError::Instruction {
                index,
                pc: pc_base.wrapping_add(index as u32 * 4),
                word,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Copy, Debug)]
    struct InstructionSignature {
        name: &'static str,
        opcode: Opcode,
        imm_b: bool,
        imm_c: bool,
    }

    impl InstructionSignature {
        const fn new(name: &'static str, opcode: Opcode, imm_b: bool, imm_c: bool) -> Self {
            Self { name, opcode, imm_b, imm_c }
        }

        fn matches(self, instruction: &Inst) -> bool {
            let immediate = |source| matches!(source, crate::ValueSource::Immediate(_));
            let (first, second) = match instruction.operands {
                crate::Operands::Binary { left, right, .. } => (immediate(left), immediate(right)),
                crate::Operands::Load { .. }
                | crate::Operands::Store { .. }
                | crate::Operands::Branch { .. }
                | crate::Operands::Jump { base: Some(_), .. } => (false, true),
                crate::Operands::Jump { base: None, .. }
                | crate::Operands::PcRelative { .. }
                | crate::Operands::Unimplemented => (true, true),
                crate::Operands::GuestCall | crate::Operands::Breakpoint => (false, false),
            };
            instruction.kind == self.opcode && first == self.imm_b && second == self.imm_c
        }
    }

    #[test]
    fn unrecognized_word_reports_its_program_address() {
        let error = transpile(&[0x0000_0013, 0xffff_ffff], 0x1000).unwrap_err();
        assert!(matches!(
            error,
            ImageError::Instruction { index: 1, pc: 0x1004, word: 0xffff_ffff }
        ));
        // EBREAK remains distinct from recognized instructions lowered to UNIMP.
        assert_eq!(transpile(&[0x0010_0073], 0x1000).unwrap()[0].kind, Opcode::EBREAK);
        assert_eq!(transpile(&[0x1050_0073], 0x1000).unwrap()[0].kind, Opcode::UNIMP);
    }

    #[test]
    fn signed_immediate_boundaries() {
        for (word, immediate) in [
            (0x7fff8b93, 2047i32),
            (0x8003e693, -2048),
            (0x7f219fa3, 2047),
            (0x81f78023, -2048),
            (0x7f51cfe3, 4094),
            (0x80e50063, -4096),
            (0x7ffff06f, 0xffffe),
            (0x80000fef, -0x100000),
        ] {
            let op = decode(word).unwrap();
            let offset = match op.operands {
                crate::Operands::Binary {
                    right: crate::ValueSource::Immediate(offset), ..
                }
                | crate::Operands::Store { offset, .. }
                | crate::Operands::Branch { offset, .. }
                | crate::Operands::Jump { offset, .. } => offset,
                operands => panic!("expected an immediate, got {operands:?}"),
            };
            assert_eq!(offset, immediate as u32);
        }
    }

    #[test]
    fn decodes_every_rv32im_integer_variant() {
        use Opcode::*;

        const REGISTER: (bool, bool) = (false, false);
        const IMMEDIATE: (bool, bool) = (false, true);
        const UPPER: (bool, bool) = (true, true);

        let register = REGISTER;
        let immediate = IMMEDIATE;
        let upper = UPPER;
        let expected = [
            InstructionSignature::new("add", ADD, register.0, register.1),
            InstructionSignature::new("sub", SUB, register.0, register.1),
            InstructionSignature::new("sll", SLL, register.0, register.1),
            InstructionSignature::new("slt", SLT, register.0, register.1),
            InstructionSignature::new("sltu", SLTU, register.0, register.1),
            InstructionSignature::new("xor", XOR, register.0, register.1),
            InstructionSignature::new("srl", SRL, register.0, register.1),
            InstructionSignature::new("sra", SRA, register.0, register.1),
            InstructionSignature::new("or", OR, register.0, register.1),
            InstructionSignature::new("and", AND, register.0, register.1),
            InstructionSignature::new("addi", ADD, immediate.0, immediate.1),
            InstructionSignature::new("slli", SLL, immediate.0, immediate.1),
            InstructionSignature::new("slti", SLT, immediate.0, immediate.1),
            InstructionSignature::new("sltiu", SLTU, immediate.0, immediate.1),
            InstructionSignature::new("xori", XOR, immediate.0, immediate.1),
            InstructionSignature::new("srli", SRL, immediate.0, immediate.1),
            InstructionSignature::new("srai", SRA, immediate.0, immediate.1),
            InstructionSignature::new("ori", OR, immediate.0, immediate.1),
            InstructionSignature::new("andi", AND, immediate.0, immediate.1),
            InstructionSignature::new("lui", ADD, upper.0, upper.1),
            InstructionSignature::new("auipc", AUIPC, upper.0, upper.1),
            InstructionSignature::new("beq", BEQ, immediate.0, immediate.1),
            InstructionSignature::new("bne", BNE, immediate.0, immediate.1),
            InstructionSignature::new("blt", BLT, immediate.0, immediate.1),
            InstructionSignature::new("bge", BGE, immediate.0, immediate.1),
            InstructionSignature::new("bltu", BLTU, immediate.0, immediate.1),
            InstructionSignature::new("bgeu", BGEU, immediate.0, immediate.1),
            InstructionSignature::new("lb", LB, immediate.0, immediate.1),
            InstructionSignature::new("lbu", LBU, immediate.0, immediate.1),
            InstructionSignature::new("lh", LH, immediate.0, immediate.1),
            InstructionSignature::new("lhu", LHU, immediate.0, immediate.1),
            InstructionSignature::new("lw", LW, immediate.0, immediate.1),
            InstructionSignature::new("sb", SB, immediate.0, immediate.1),
            InstructionSignature::new("sh", SH, immediate.0, immediate.1),
            InstructionSignature::new("sw", SW, immediate.0, immediate.1),
            InstructionSignature::new("jal", JAL, upper.0, upper.1),
            InstructionSignature::new("jalr", JALR, immediate.0, immediate.1),
            InstructionSignature::new("mul", MUL, register.0, register.1),
            InstructionSignature::new("mulh", MULH, register.0, register.1),
            InstructionSignature::new("mulhu", MULHU, register.0, register.1),
            InstructionSignature::new("mulhsu", MULHSU, register.0, register.1),
            InstructionSignature::new("div", DIV, register.0, register.1),
            InstructionSignature::new("divu", DIVU, register.0, register.1),
            InstructionSignature::new("rem", REM, register.0, register.1),
            InstructionSignature::new("remu", REMU, register.0, register.1),
        ];

        let words = [
            0x003100b3, 0x403100b3, 0x003110b3, 0x003120b3, 0x003130b3, 0x003140b3, 0x003150b3,
            0x403150b3, 0x003160b3, 0x003170b3, 0x00310093, 0x00311093, 0x00312093, 0x00313093,
            0x00314093, 0x00315093, 0x40315093, 0x00316093, 0x00317093, 0x123450b7, 0x12345097,
            0x00310463, 0x00311463, 0x00314463, 0x00315463, 0x00316463, 0x00317463, 0x00410083,
            0x00414083, 0x00411083, 0x00415083, 0x00412083, 0x00310223, 0x00311223, 0x00312223,
            0x008000ef, 0x008100e7, 0x023100b3, 0x023110b3, 0x023130b3, 0x023120b3, 0x023140b3,
            0x023150b3, 0x023160b3, 0x023170b3,
        ];
        let instructions = transpile(&words, 0x1000).unwrap();
        assert_eq!(instructions.len(), expected.len());
        for (signature, instruction) in expected.into_iter().zip(&instructions) {
            assert!(
                signature.matches(instruction),
                "{} decoded as {instruction:?}",
                signature.name
            );
        }
    }
}
