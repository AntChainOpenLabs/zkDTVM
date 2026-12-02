#ifndef RV2X86_OPCODE_H
#define RV2X86_OPCODE_H

#include <cstdint>

namespace rv2x86 {

/// Numeric instruction identifiers shared by the translator and raw execution records.
enum class Opcode: uint8_t {
    /// rd = rs1 + rs2; pc = pc + 4.
    ADD = 0,
    /// rd = rs1 - rs2; pc = pc + 4.
    SUB = 1,
    /// rd = rs1 ^ rs2; pc = pc + 4.
    XOR = 2,
    /// rd = rs1 | rs2; pc = pc + 4.
    OR = 3,
    /// rd = rs1 & rs2; pc = pc + 4.
    AND = 4,
    /// rd = rs1 << rs2; pc = pc + 4.
    SLL = 5,
    /// rd = rs1 >> rs2 (logical); pc = pc + 4.
    SRL = 6,
    /// rd = rs1 >> rs2 (arithmetic); pc = pc + 4.
    SRA = 7,
    /// rd = (rs1 < rs2) ? 1 : 0 (signed); pc = pc + 4.
    SLT = 8,
    /// rd = (rs1 < rs2) ? 1 : 0 (unsigned); pc = pc + 4.
    SLTU = 9,
    /// rd = low bits of rs1 * rs2; pc = pc + 4.
    MUL = 10,
    /// rd = high bits of signed rs1 * signed rs2; pc = pc + 4.
    MULH = 11,
    /// rd = high bits of unsigned rs1 * unsigned rs2; pc = pc + 4.
    MULHU = 12,
    /// rd = high bits of signed rs1 * unsigned rs2; pc = pc + 4.
    MULHSU = 13,
    /// rd = rs1 / rs2 (signed); pc = pc + 4.
    DIV = 14,
    /// rd = rs1 / rs2 (unsigned); pc = pc + 4.
    DIVU = 15,
    /// rd = rs1 % rs2 (signed); pc = pc + 4.
    REM = 16,
    /// rd = rs1 % rs2 (unsigned); pc = pc + 4.
    REMU = 17,
    /// rd = sign_extend(load8(rs1 + imm)); pc = pc + 4.
    LB = 18,
    /// rd = sign_extend(load16(rs1 + imm)); pc = pc + 4.
    LH = 19,
    /// rd = load32(rs1 + imm); pc = pc + 4.
    LW = 20,
    /// rd = zero_extend(load8(rs1 + imm)); pc = pc + 4.
    LBU = 21,
    /// rd = zero_extend(load16(rs1 + imm)); pc = pc + 4.
    LHU = 22,
    /// store8(rs1 + imm, rs2[7:0]); pc = pc + 4.
    SB = 23,
    /// store16(rs1 + imm, rs2[15:0]); pc = pc + 4.
    SH = 24,
    /// store32(rs1 + imm, rs2[31:0]); pc = pc + 4.
    SW = 25,
    /// pc = pc + ((rs1 == rs2) ? imm : 4).
    BEQ = 26,
    /// pc = pc + ((rs1 != rs2) ? imm : 4).
    BNE = 27,
    /// pc = pc + ((rs1 < rs2) ? imm : 4) using signed comparison.
    BLT = 28,
    /// pc = pc + ((rs1 >= rs2) ? imm : 4) using signed comparison.
    BGE = 29,
    /// pc = pc + ((rs1 < rs2) ? imm : 4) using unsigned comparison.
    BLTU = 30,
    /// pc = pc + ((rs1 >= rs2) ? imm : 4) using unsigned comparison.
    BGEU = 31,
    /// rd = pc + 4; pc = pc + imm.
    JAL = 32,
    /// rd = pc + 4; pc = (rs1 + imm) & ~1.
    JALR = 33,
    /// rd = pc + imm; pc = pc + 4.
    AUIPC = 34,
    /// Transfer control to the operating system.
    ECALL = 35,
    /// Transfer control to the debugger.
    EBREAK = 36,
    /// Unimplemented instruction.
    UNIMP = 37,
};

} // namespace rv2x86

#endif // RV2X86_OPCODE_H
