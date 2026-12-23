# ifndef _SRC_H_
# define _SRC_H_

# include <cstdint>

# include "../../x86_arch.h"

namespace rv64tox86 {

/// Operand source used by translators after constant folding decides between immediates and registers.
struct Src {
    bool is_imm;
    union {
        uint32_t imm;
        X86Reg reg;
    };

    inline Src() {}
    inline Src(uint32_t _imm): is_imm(true), imm(_imm) {}
    inline Src(X86Reg _reg): is_imm(false), reg(_reg) {}
};

/// Register allocation used by generated instruction snippets.
static const X86Reg a_default_reg = X86Reg::RAX;
static const X86Reg b_default_reg = X86Reg::R8;
static const X86Reg c_default_reg = X86Reg::RCX;

static const X86Reg mul_operand_reg = X86Reg::RAX;
static const X86Reg mul_result_reg[] = { X86Reg::RAX, X86Reg::RDX };

static const X86Reg div_operand_reg[] = { X86Reg::RAX, X86Reg::RDX };
static const X86Reg div_quotient_reg = X86Reg::RAX;
static const X86Reg div_remainder_reg = X86Reg::RDX;

static const X86Reg pc_next_default_reg = X86Reg::RBX;

static const X86Reg memory_address_reg = X86Reg::RBX;

static const X86Reg temp_reg[] = { X86Reg::R10, X86Reg::R11 };
static const X86Reg executor_context_reg = X86Reg::R12;

static const X86Reg function_parameter_reg[] = { X86Reg::RDI, X86Reg::RSI, X86Reg::RDX, X86Reg::RCX };
static const X86Reg function_return_value_reg = X86Reg::RAX;

} // namespace rv64tox86

# endif // _SRC_H_
