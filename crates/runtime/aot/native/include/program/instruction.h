# ifndef _INSTRUCTION_H_
# define _INSTRUCTION_H_

# include <cstdint>
# include <rv2x86/opcode.h>

namespace rv2x86 {

/// Normalized RV32 operands consumed by the native assembly generators.
struct Instruction {
    Opcode opcode;
    uint32_t op_a;
    uint32_t op_b;
    uint32_t op_c;
    bool imm_b;
    bool imm_c;
};

} // namespace rv2x86

# endif // _INSTRUCTION_H_
