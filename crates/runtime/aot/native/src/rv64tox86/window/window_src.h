# ifndef _WINDOW_SRC_H_
# define _WINDOW_SRC_H_

# include <lib.h>
# include <program/instruction.h>

# include "../../x86_arch.h"
# include "../common/util.h"
# include "../../x86_format/x86_formator.h"

namespace rv64tox86 {

# define LOAD_IMM(r) \
static inline uint32_t CONCAT(load_imm_, r)(const Instruction &inst) { \
    return CONCAT(inst.op_, r); \
}

LOAD_IMM(b)
LOAD_IMM(c)

# define DEFAULT_COND [] () {return true;}

# define LOAD_REG(r) \
template<typename Callable, typename OutputIt> \
static inline Src CONCAT(load_reg_, r)(X86Formator<OutputIt> &formator, const Instruction &inst, X86Reg default_reg, Callable &&cond) { \
    uint32_t op = CONCAT(inst.op_, r); \
    if (op == 0) { \
        return Src(0); \
    } else { \
        if (cond()) formator._mov(xlen).src(RISCV_REG(op)).dst(default_reg); \
        return Src(default_reg); \
    } \
} \
template<typename OutputIt> \
static inline Src CONCAT(load_reg_, r)(X86Formator<OutputIt> &formator, const Instruction &inst, X86Reg default_reg) { \
    return CONCAT(load_reg_, r)(formator, inst, default_reg, DEFAULT_COND); \
}

LOAD_REG(a)
LOAD_REG(b)
LOAD_REG(c)

# define LOAD(r) \
template<typename Callable, typename OutputIt> \
static inline Src CONCAT(load_, r)(X86Formator<OutputIt> &formator, const Instruction &inst, X86Reg default_reg, Callable &&cond) { \
    if (CONCAT(inst.imm_, r)) return Src(CONCAT(load_imm_, r)(inst)); \
     else return CONCAT(load_reg_, r)(formator, inst, default_reg, cond); \
} \
template<typename OutputIt> \
static inline Src CONCAT(load_, r)(X86Formator<OutputIt> &formator, const Instruction &inst, X86Reg default_reg) { \
    return CONCAT(load_, r)(formator, inst, default_reg, DEFAULT_COND); \
}

LOAD(c)

# define STORE_SRC(r) \
template<typename OutputIt> \
static inline void CONCAT(store_src_, r)(X86Formator<OutputIt> &formator, const Instruction &inst, const Src &src) { \
    uint32_t op = CONCAT(inst.op_, r); \
    if (op != 0) { \
        if (src.is_imm) { \
            formator._mov(xlen).src(signed_immediate(src.imm)).dst(RISCV_REG(op)); \
        } else { \
            formator._mov(xlen).src(src.reg).dst(RISCV_REG(op)); \
        } \
    } \
}

STORE_SRC(a)

# define STORE_IMM(r) \
template<typename OutputIt> \
static inline void CONCAT(store_imm_, r)(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t src) { \
    uint32_t op = CONCAT(inst.op_, r); \
    if (op != 0) { \
        formator._mov(xlen).src(signed_immediate(src)).dst(RISCV_REG(op)); \
    } \
}

STORE_IMM(a)

} // namespace rv64tox86

# endif // _WINDOW_SRC_H_
