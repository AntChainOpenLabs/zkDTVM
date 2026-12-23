#ifndef RV64TOX86_OPCODE_H
#define RV64TOX86_OPCODE_H

#include <cstdint>

namespace rv64tox86 {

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
    /// rd = sign_extend(load32(rs1 + imm)); pc = pc + 4.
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
    /// Return to the host to execute the guest system call.
    ECALL = 35,
    /// Report a breakpoint to the host.
    EBREAK = 36,
    /// Unimplemented instruction.
    UNIMP = 37,
    /// rd = sign_extend((rs1 + rs2)[31:0]).
    ADDW = 38,
    /// rd = sign_extend((rs1 - rs2)[31:0]).
    SUBW = 39,
    /// rd = zero_extend(load32(rs1 + imm)).
    LWU = 40,
    /// rd = sign_extend((rs1 << rs2[4:0])[31:0]).
    SLLW = 41,
    /// rd = sign_extend(rs1[31:0] >> rs2[4:0]) (logical).
    SRLW = 42,
    /// rd = sign_extend(rs1[31:0] >> rs2[4:0]) (arithmetic).
    SRAW = 43,
    /// rd = sign_extend((rs1 * rs2)[31:0]).
    MULW = 44,
    /// rd = load64(rs1 + imm).
    LD = 45,
    /// store64(rs1 + imm, rs2).
    SD = 46,
    /// rd = sign_extend(rs1[31:0] / rs2[31:0]) (signed).
    DIVW = 47,
    /// rd = sign_extend(rs1[31:0] / rs2[31:0]) (unsigned).
    DIVUW = 48,
    /// rd = sign_extend(rs1[31:0] % rs2[31:0]) (signed).
    REMW = 49,
    /// rd = sign_extend(rs1[31:0] % rs2[31:0]) (unsigned).
    REMUW = 50,
};

} // namespace rv64tox86

#endif // RV64TOX86_OPCODE_H
