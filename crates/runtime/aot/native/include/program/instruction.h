# ifndef _INSTRUCTION_H_
# define _INSTRUCTION_H_

# include <cstdint>
# include <rv64tox86/opcode.h>

namespace rv64tox86 {

/// Normalized RV64 operands consumed by the native assembly generators.
struct Instruction {
    Opcode opcode;
    uint32_t op_a;
    uint32_t op_b;
    uint32_t op_c;
    bool imm_b;
    bool imm_c;
    /// Steps left in the current block, including this instruction. Set during translation.
    uint8_t block_remaining = 0;
};

} // namespace rv64tox86

# endif // _INSTRUCTION_H_
