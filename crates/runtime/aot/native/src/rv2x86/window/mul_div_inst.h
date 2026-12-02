# ifndef _MUL_DIV_INST_H_
# define _MUL_DIV_INST_H_

# include "window_src.h"
# include "window.h"

namespace rv2x86 {

// mul, mulh, mulhu, mulhsu, div, divu, rem, remu

# define FORMAT_MUL_INST(op_name, op_asm, a_reg) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst) { \
    Src a_src; \
    if (inst.op_a != 0) { \
        if (inst.op_b == 0 || inst.op_c == 0) { \
            a_src = Src(0); \
        } else { \
            a_src = Src(a_reg); \
            formator._mov(X86Width::L).src(RISCV_REG(inst.op_b)).dst(mul_operand_reg); \
            if (inst.op_b == inst.op_c) { \
                formator.CONCAT(_, op_asm)(X86Width::L).src(mul_operand_reg); \
            } else { \
                formator.CONCAT(_, op_asm)(X86Width::L).src(RISCV_REG(inst.op_c)); \
            } \
        } \
    } \
    store_src_a(formator, inst, a_src); \
}

FORMAT_MUL_INST(mul, imul, mul_result_reg[0])
FORMAT_MUL_INST(mulh, imul, mul_result_reg[1])
FORMAT_MUL_INST(mulhu, mul, mul_result_reg[1])

template<typename OutputIt>
static inline void format_mulhsu(X86Formator<OutputIt> &formator, const Instruction &inst) {
    Src a_src;
    if (inst.op_a != 0) {
        Src c_src = load_reg_c(formator, inst, c_default_reg, [&] () {
            if (inst.op_b == 0) {
                return false;
            } else {
                return true;
            }
        });
        Src b_src;
        if (inst.op_b == 0) {
            b_src = Src(0);
        } else {
            b_src = Src(mul_operand_reg);
            if (inst.op_b == inst.op_c) {
                formator._movs(X86Width::L, X86Width::Q).src(c_src.reg).dst(mul_operand_reg);
            } else if (inst.op_c != 0) {
                formator._movs(X86Width::L, X86Width::Q).src(RISCV_REG(inst.op_b)).dst(mul_operand_reg);
            }
        }
        if (b_src.is_imm || c_src.is_imm) {
            a_src = Src(0);
        } else {
            a_src = Src(mul_result_reg[0]);
            formator._imul(X86Width::Q).src(c_src.reg);
            formator._shr(X86Width::Q).src(32).dst(mul_result_reg[0]);
        }
    }
    store_src_a(formator, inst, a_src);
}

# define FORMAT_DIV_REM_INST(op_name, op_asm, is_signed, is_div) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc) { \
    if (inst.op_a != 0) { \
        if (inst.op_b == inst.op_c) { \
            if (is_div) { \
                if (inst.op_c == 0) { \
                    uint32_t a_src = 0xFFFFFFFFU; \
                    store_imm_a(formator, inst, a_src); \
                } else { \
                    Src c_src = load_reg_c(formator, inst, c_default_reg, [] { return true; }); \
                    uint32_t a_src; \
                    formator._test(X86Width::L).src(c_src.reg).dst(c_src.reg); \
                    formator._j(X86Flag::Z).dst(_prefix(window_inst_label).chain(pc).chain("c_is_zero")); \
                    a_src = 1; \
                    store_imm_a(formator, inst, a_src); \
                    formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
                    formator._label(_prefix(window_inst_label).chain(pc).chain("c_is_zero")); \
                    a_src = 0xFFFFFFFFU; \
                    store_imm_a(formator, inst, a_src); \
                    formator._label(_prefix(window_inst_label).chain(pc).chain("done")); \
                } \
            } else { \
                uint32_t a_src = 0; \
                store_imm_a(formator, inst, a_src); \
            } \
        } else { \
            Src b_src = load_reg_b(formator, inst, div_operand_reg[0], [&] () { \
                if (inst.op_c == 0) { \
                    return !is_div && inst.op_a != inst.op_b; \
                } else { \
                    return true; \
                } \
            }); \
            Src c_src = load_reg_c(formator, inst, c_default_reg, [&] () { \
                if (inst.op_b == 0) { \
                    return is_div; \
                } else { \
                    return true; \
                } \
            }); \
            if (c_src.is_imm) { \
                if (is_div) { \
                    uint32_t a_src = 0xFFFFFFFFU; \
                    store_imm_a(formator, inst, a_src); \
                } else if (inst.op_a != inst.op_b) { \
                    Src a_src = b_src; \
                    store_src_a(formator, inst, a_src); \
                } \
            } else { \
                if (!is_div && b_src.is_imm) { \
                    uint32_t a_src = 0; \
                    store_imm_a(formator, inst, a_src); \
                } else { \
                    formator._test(X86Width::L).src(c_src.reg).dst(c_src.reg); \
                    formator._j(X86Flag::Z).dst(_prefix(window_inst_label).chain(pc).chain("c_is_zero")); \
                    Src a_src; \
                    if (b_src.is_imm) { \
                        a_src = Src(0); \
                    } else { \
                        if (is_signed) { \
                            formator._cmp(X86Width::L).src(0xFFFFFFFFU).dst(c_src.reg); \
                            formator._j(X86Flag::Z).dst(_prefix(window_inst_label).chain(pc).chain("c_is_neg_1")); \
                            formator._cltd(); \
                        } else { \
                            formator._xor(X86Width::L).src(div_operand_reg[1]).dst(div_operand_reg[1]); \
                        } \
                        formator.CONCAT(_, op_asm)(X86Width::L).src(c_src.reg); \
                        if (is_div) { \
                            a_src = Src(div_quotient_reg); \
                        } else { \
                            a_src = Src(div_remainder_reg); \
                        } \
                    } \
                    store_src_a(formator, inst, a_src); \
                    formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
                    if (is_signed && !b_src.is_imm) { \
                        formator._label(_prefix(window_inst_label).chain(pc).chain("c_is_neg_1")); \
                        if (is_div) { \
                            formator._neg(X86Width::L).dst(b_src.reg); \
                            a_src = b_src; \
                        } else { \
                            a_src = Src(0); \
                        } \
                        store_src_a(formator, inst, a_src); \
                        formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
                    } \
                    formator._label(_prefix(window_inst_label).chain(pc).chain("c_is_zero")); \
                    if (is_div) { \
                        a_src = Src(0xFFFFFFFFU); \
                    } else { \
                        a_src = b_src; \
                    } \
                    store_src_a(formator, inst, a_src); \
                    formator._label(_prefix(window_inst_label).chain(pc).chain("done")); \
                } \
            } \
        } \
    } \
}

FORMAT_DIV_REM_INST(div, idiv, true, true)
FORMAT_DIV_REM_INST(divu, div, false, true)
FORMAT_DIV_REM_INST(rem, idiv, true, false)
FORMAT_DIV_REM_INST(remu, div, false, false)

} // namespace rv2x86

# endif // _MUL_DIV_INST_H_
