# ifndef _ALU_INST_H_
# define _ALU_INST_H_

# include "window_src.h"
# include <stdexcept>
# include "window.h"

namespace rv64tox86 {

template<typename OutputIt>
static inline void format_add(X86Formator<OutputIt> &formator, const Instruction &inst) {
    if (inst.op_a != 0) {
        if (inst.imm_b) {
            uint32_t a_src = inst.op_c;
            store_imm_a(formator, inst, a_src);
        } else if (inst.imm_c) {
            if (inst.op_a == inst.op_b) {
                if (inst.op_c != 0) {
                    if (inst.op_c == 1) {
                        formator._inc(xlen).dst(RISCV_REG(inst.op_a));
                    } else if (inst.op_c == (uint32_t)-1) {
                        formator._dec(xlen).dst(RISCV_REG(inst.op_a));
                    } else {
                        formator._add(xlen).src(inst.op_c).dst(RISCV_REG(inst.op_a));
                    }
                }
            } else {
                Src b_src = load_reg_b(formator, inst, b_default_reg);
                uint32_t c_src = load_imm_c(inst);
                Src a_src;
                if (b_src.is_imm) {
                    a_src = Src(c_src);
                } else {
                    a_src = b_src;
                    if (c_src != 0) {
                        if (c_src == 1) {
                            formator._inc(xlen).dst(b_src.reg);
                        } else if (c_src == (uint32_t)-1) {
                            formator._dec(xlen).dst(b_src.reg);
                        } else {
                            formator._add(xlen).src(c_src).dst(b_src.reg);
                        }
                    }
                }
                store_src_a(formator, inst, a_src);
            }
        } else if (inst.op_a == inst.op_b) {
            Src c_src = load_reg_c(formator, inst, c_default_reg);
            if (!c_src.is_imm) {
                formator._add(xlen).src(c_src.reg).dst(RISCV_REG(inst.op_a));
            }
        } else if (inst.op_a == inst.op_c) {
            Src b_src = load_reg_b(formator, inst, b_default_reg);
            if (!b_src.is_imm) {
                formator._add(xlen).src(b_src.reg).dst(RISCV_REG(inst.op_a));
            }
        } else {
            Src b_src = load_reg_b(formator, inst, b_default_reg);
            Src c_src;
            if (inst.op_b == inst.op_c) {
                c_src = b_src;
            } else {
                c_src = load_reg_c(formator, inst, c_default_reg);
            }
            Src a_src;
            if (b_src.is_imm) {
                a_src = c_src;
            } else {
                a_src = b_src;
                if (!c_src.is_imm) {
                    formator._add(xlen).src(c_src.reg).dst(b_src.reg);
                }
            }
            store_src_a(formator, inst, a_src);
        }
    }
}

template<typename OutputIt>
static inline void format_sub(X86Formator<OutputIt> &formator, const Instruction &inst) {
    if (inst.op_a != 0) {
        if (inst.op_b == inst.op_c) {
            uint32_t a_src = 0;
            store_imm_a(formator, inst, a_src);
        } else if (inst.op_a == inst.op_b) {
            Src c_src = load_reg_c(formator, inst, c_default_reg);
            if (!c_src.is_imm) {
                formator._sub(xlen).src(c_src.reg).dst(RISCV_REG(inst.op_a));
            }
        } else {
            Src b_src = load_reg_b(formator, inst, b_default_reg);
            if (b_src.is_imm) {
                if (inst.op_a == inst.op_c) {
                    formator._neg(xlen).dst(RISCV_REG(inst.op_a));
                } else {
                    Src c_src = load_reg_c(formator, inst, c_default_reg);
                    Src a_src = c_src;
                    if (!c_src.is_imm) {
                        formator._neg(xlen).dst(c_src.reg);
                    }
                    store_src_a(formator, inst, a_src);
                }
            } else {
                Src c_src = load_reg_c(formator, inst, c_default_reg);
                Src a_src = b_src;
                if (!c_src.is_imm) {
                    formator._sub(xlen).src(c_src.reg).dst(b_src.reg);
                }
                store_src_a(formator, inst, a_src);
            }
        }
    }
}

# define FORMAT_SHIFT_INST(op_name, op_asm) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst) { \
    if (inst.op_a != 0) { \
        if (inst.op_a == inst.op_b) { \
            Src c_src = load_c(formator, inst, c_default_reg); \
            if (c_src.is_imm) { \
                if (c_src.imm != 0) { \
                    formator.CONCAT(_, op_asm)(xlen).src(c_src.imm).dst(RISCV_REG(inst.op_a)); \
                } \
            } else { \
                formator.CONCAT(_, op_asm)(xlen).src_cl().dst(RISCV_REG(inst.op_a)); \
            } \
        } else { \
            Src b_src; \
            if (!inst.imm_c && inst.op_b == inst.op_c) { \
                b_src = load_reg_b(formator, inst, c_default_reg); \
            } else { \
                b_src = load_reg_b(formator, inst, b_default_reg); \
            } \
            Src a_src; \
            if (b_src.is_imm) { \
                a_src = Src(0); \
            } else { \
                a_src = b_src; \
                Src c_src; \
                if (!inst.imm_c && inst.op_b == inst.op_c) { \
                    c_src = b_src; \
                } else { \
                    c_src = load_c(formator, inst, c_default_reg); \
                } \
                if (c_src.is_imm) { \
                    if(c_src.imm != 0) { \
                        formator.CONCAT(_, op_asm)(xlen).src(c_src.imm).dst(b_src.reg); \
                    } \
                } else { \
                    formator.CONCAT(_, op_asm)(xlen).src_cl().dst(b_src.reg); \
                } \
            } \
            store_src_a(formator, inst, a_src); \
        } \
    } \
}

FORMAT_SHIFT_INST(sll, shl)
FORMAT_SHIFT_INST(srl, shr)
FORMAT_SHIFT_INST(sra, sar)

enum class LogicResult {
    ALL_ZERO, ALL_ONE, NO_CHANGE, INV,
};

# define FORMAT_LOGIC_INST(op_name, op_asm, all_zero_result, all_one_result, identical_result) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst) { \
    if (inst.op_a != 0) { \
        if (!inst.imm_c && inst.op_b == inst.op_c) { \
            if (identical_result == LogicResult::ALL_ZERO) { \
                uint32_t a_src = 0; \
                store_imm_a(formator, inst, a_src); \
            } else /* NO_CHANGE */ if (inst.op_a != inst.op_b) { \
                Src b_src = load_reg_b(formator, inst, b_default_reg); \
                Src a_src = b_src; \
                store_src_a(formator, inst, a_src); \
            } \
        } else if (inst.op_a == inst.op_b) { \
            Src c_src = load_c(formator, inst, c_default_reg); \
            if (c_src.is_imm) { \
                if (c_src.imm == 0) { \
                    if (all_zero_result == LogicResult::ALL_ZERO) { \
                        uint32_t a_src = 0; \
                        store_imm_a(formator, inst, a_src); \
                    } /* NO_CHANGE */ \
                } else if(c_src.imm == (uint32_t)-1) { \
                    if (all_one_result == LogicResult::ALL_ONE) { \
                        uint32_t a_src = 0xFFFFFFFFU; \
                        store_imm_a(formator, inst, a_src); \
                    } else if (all_one_result == LogicResult::INV) { \
                        formator._not(xlen).dst(RISCV_REG(inst.op_a)); \
                    } /* NO_CHANGE */ \
                } else { \
                    formator.CONCAT(_, op_asm)(xlen).src(c_src.imm).dst(RISCV_REG(inst.op_a)); \
                } \
            } else { \
                formator.CONCAT(_, op_asm)(xlen).src(c_src.reg).dst(RISCV_REG(inst.op_a)); \
            } \
        } else if (!inst.imm_c && inst.op_a == inst.op_c) { \
            Src b_src = load_reg_b(formator, inst, b_default_reg); \
            if (b_src.is_imm) { \
                if (all_zero_result == LogicResult::ALL_ZERO) { \
                    uint32_t a_src = 0; \
                    store_imm_a(formator, inst, a_src); \
                } /* NO_CHANGE */ \
            } else { \
                formator.CONCAT(_, op_asm)(xlen).src(b_src.reg).dst(RISCV_REG(inst.op_a)); \
            } \
        } else { \
            Src b_src = load_reg_b(formator, inst, b_default_reg, [&] () { \
                if (inst.op_c == 0) {\
                    if (all_zero_result == LogicResult::ALL_ZERO) { \
                        return false; \
                    } else { /* NO_CHANGE */ \
                        return true; \
                    } \
                } else if (inst.imm_c && inst.op_c == (uint32_t)-1) { \
                    if (all_one_result == LogicResult::ALL_ONE) { \
                        return false; \
                    } else { /* NO_CHANGE, INV */ \
                        return true; \
                    } \
                } else { \
                    return true; \
                } \
            }); \
            Src c_src = load_c(formator, inst, c_default_reg, [&] () { \
                if (inst.op_b == 0) {\
                    if (all_zero_result == LogicResult::ALL_ZERO) { \
                        return false; \
                    } else { /* NO_CHANGE */ \
                        return true; \
                    } \
                } else { \
                    return true; \
                } \
            }); \
            Src a_src; \
            if (b_src.is_imm) { \
                if (all_zero_result == LogicResult::ALL_ZERO) { \
                    a_src = Src(0); \
                } else { /* NO_CHANGE */ \
                    a_src = c_src; \
                } \
            } else if (c_src.is_imm) { \
                if (c_src.imm == 0) { \
                    if (all_zero_result == LogicResult::ALL_ZERO) { \
                        a_src = Src(0); \
                    } else { /* NO_CHANGE */ \
                        a_src = b_src; \
                    } \
                } else if(c_src.imm == (uint32_t)-1) { \
                    if (all_one_result == LogicResult::ALL_ONE) { \
                        a_src = Src(0xFFFFFFFFU); \
                    } else if (all_one_result == LogicResult::NO_CHANGE) { \
                        a_src = b_src; \
                    } else { /* INV */ \
                        a_src = b_src; \
                        formator._not(xlen).dst(b_src.reg); \
                    } \
                } else { \
                    a_src = b_src; \
                    formator.CONCAT(_, op_asm)(xlen).src(c_src.imm).dst(b_src.reg); \
                } \
            } else { \
                a_src = b_src; \
                formator.CONCAT(_, op_asm)(xlen).src(c_src.reg).dst(b_src.reg); \
            } \
            store_src_a(formator, inst, a_src); \
        } \
    } \
}

FORMAT_LOGIC_INST(and, and, LogicResult::ALL_ZERO, LogicResult::NO_CHANGE, LogicResult::NO_CHANGE)
FORMAT_LOGIC_INST(or, or, LogicResult::NO_CHANGE, LogicResult::ALL_ONE, LogicResult::NO_CHANGE)
FORMAT_LOGIC_INST(xor, xor, LogicResult::NO_CHANGE, LogicResult::INV, LogicResult::ALL_ZERO)

# define FORMAT_CMP_INST(op_name, is_unsigned) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst) { \
    Src a_src; \
    if (inst.op_a != 0) { \
        if (!inst.imm_c && inst.op_b == inst.op_c) { \
            a_src = Src(0); \
        } else { \
            Src c_src = load_c(formator, inst, c_default_reg); \
            if (c_src.is_imm && is_unsigned && c_src.imm == 0) { \
                a_src = Src(0); \
            } else { \
                Src b_src = load_reg_b(formator, inst, b_default_reg); \
                if (b_src.is_imm) { \
                    if (c_src.is_imm) { \
                        if (is_unsigned) { \
                            a_src = Src((uint32_t)(0 < c_src.imm)); \
                        } else { \
                            a_src = Src((uint32_t)(0 < (int32_t)(c_src.imm))); \
                        } \
                    } else { \
                        a_src = Src(a_default_reg); \
                        formator._xor(X86Width::L).src(a_default_reg).dst(a_default_reg); \
                        formator._test(xlen).src(c_src.reg).dst(c_src.reg); \
                        formator._set(is_unsigned ? X86Flag::NZ : X86Flag::G).dst(a_default_reg); \
                    } \
                } else { \
                    a_src = Src(a_default_reg); \
                    formator._xor(X86Width::L).src(a_default_reg).dst(a_default_reg); \
                    if (c_src.is_imm) { \
                        if (c_src.imm == 0) { \
                            formator._test(xlen).src(b_src.reg).dst(b_src.reg); \
                            formator._set(is_unsigned ? X86Flag::B : X86Flag::L).dst(a_default_reg); \
                        } else if (is_unsigned && c_src.imm == 1) { \
                            formator._test(xlen).src(b_src.reg).dst(b_src.reg); \
                            formator._set(X86Flag::Z).dst(a_default_reg); \
                        } else { \
                            formator._cmp(xlen).src(c_src.imm).dst(b_src.reg); \
                            formator._set(is_unsigned ? X86Flag::B : X86Flag::L).dst(a_default_reg); \
                        } \
                    } else { \
                        formator._cmp(xlen).src(c_src.reg).dst(b_src.reg); \
                        formator._set(is_unsigned ? X86Flag::B : X86Flag::L).dst(a_default_reg); \
                    } \
                } \
            } \
        } \
    } \
    store_src_a(formator, inst, a_src); \
}

FORMAT_CMP_INST(slt, false)
FORMAT_CMP_INST(sltu, true)

template<typename OutputIt>
static inline void format_auipc(X86Formator<OutputIt> &formator,const Instruction &inst, uint32_t pc) {
    uint32_t b_src = load_imm_b(inst);
    if (inst.op_a != 0) {
        formator._mov(xlen).src(pc + signed_immediate(b_src)).dst(a_default_reg);
        store_src_a(formator, inst, Src(a_default_reg));
    }
}

// W instructions sign-extend the low 32 bits, even for shifts by zero and unsigned division.
template<typename OutputIt>
static inline void format_word(X86Formator<OutputIt> &out, const Instruction &inst) {
    if (!inst.op_a) return;
    const auto width = X86Width::L;
    if (inst.imm_c) {
        if (!inst.op_c) {
            out._movs(width, xlen).src(RISCV_REG(inst.op_b)).dst(X86Reg::RAX);
        } else {
            out._mov(width).src(RISCV_REG(inst.op_b)).dst(X86Reg::RAX);
            switch (inst.opcode) {
                case Opcode::ADDW: out._add(width).src(inst.op_c).dst(X86Reg::RAX); break;
                case Opcode::SLLW: out._shl(width).src(inst.op_c).dst(X86Reg::RAX); break;
                case Opcode::SRLW: out._shr(width).src(inst.op_c).dst(X86Reg::RAX); break;
                case Opcode::SRAW: out._sar(width).src(inst.op_c).dst(X86Reg::RAX); break;
                default: throw std::invalid_argument("invalid W immediate");
            }
            out._custom("\tcltq");
        }
        store_src_a(out, inst, Src(X86Reg::RAX));
        return;
    }
    out._mov(width).src(RISCV_REG(inst.op_b)).dst(X86Reg::RAX);
    out._mov(width).src(RISCV_REG(inst.op_c)).dst(X86Reg::RCX);
    switch (inst.opcode) {
        case Opcode::ADDW: out._add(width).src(X86Reg::RCX).dst(X86Reg::RAX); break;
        case Opcode::SUBW: out._sub(width).src(X86Reg::RCX).dst(X86Reg::RAX); break;
        case Opcode::SLLW: out._custom("\tshll %cl, %eax"); break;
        case Opcode::SRLW: out._custom("\tshrl %cl, %eax"); break;
        case Opcode::SRAW: out._custom("\tsarl %cl, %eax"); break;
        case Opcode::MULW: out._custom("\timull %ecx, %eax"); break;
        default: {
            const bool quotient = inst.opcode == Opcode::DIVW || inst.opcode == Opcode::DIVUW;
            const bool signed_op = inst.opcode == Opcode::DIVW || inst.opcode == Opcode::REMW;
            // A zero divisor yields an all-ones quotient and the dividend as remainder.
            out._custom("\ttestl %ecx, %ecx\n\tjnz 1f");
            if (quotient) out._custom("\tmovl $-1, %eax");
            out._custom("\tjmp 3f\n1:");
            if (signed_op) {
                // Handle -1 separately so INT32_MIN / -1 cannot trap on x86.
                out._custom("\tcmpl $-1, %ecx\n\tjne 2f");
                out._custom(quotient ? "\tnegl %eax" : "\txorl %eax, %eax");
                out._custom("\tjmp 3f\n2:\n\tcltd\n\tidivl %ecx");
            } else {
                out._custom("\txorl %edx, %edx\n\tdivl %ecx");
            }
            if (!quotient) out._custom("\tmovl %edx, %eax");
            out._custom("3:");
        }
    }
    out._custom("\tcltq");
    store_src_a(out, inst, Src(X86Reg::RAX));
}

} // namespace rv64tox86

# endif // _ALU_INST_H_
