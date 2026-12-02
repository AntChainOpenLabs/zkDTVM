# ifndef _BRANCH_INST_H_
# define _BRANCH_INST_H_

# include "window_src.h"
# include "window.h"

namespace rv2x86 {

// beq, bne, blt, bge, bltu, bgeu

enum class BranchResult {
    ALWAYS_TAKEN, ALWAYS_NOT_TAKEN, UNDETERMINED,
};

# define FORMAT_BRANCH_INST(op_name, op_flag, ex_op_flag, eq_branch, b_zero_branch) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, uint32_t inst_start_addr, uint64_t inst_end_addr) { \
    uint32_t c_src = load_imm_c(inst); \
    uint32_t pc_next = pc + sizeof(uint32_t); \
    uint32_t pc_branch = pc + c_src; \
    if (pc_next != pc_branch) { \
        bool pc_branch_valid = PC_CHECK(pc_branch, inst_start_addr, inst_end_addr); \
        if (inst.op_a == inst.op_b) { \
            if (eq_branch == BranchResult::ALWAYS_TAKEN) { \
                if (pc_branch_valid) { \
                    formator._jmp(_prefix(window_inst_label).chain(pc_branch)); \
                } else { \
                    invalid_pc_next_exit(formator, pc, Src(pc_branch)); \
                } \
            } \
        } else { \
            Src b_src = load_reg_b(formator, inst, b_default_reg); \
            Src a_src = load_reg_a(formator, inst, a_default_reg, [&] () { \
                if (inst.op_b == 0) { \
                    if (b_zero_branch == BranchResult::UNDETERMINED) { \
                        return true; \
                    } else { \
                        return false; \
                    } \
                } else { \
                    return true; \
                } \
            }); \
            if (a_src.is_imm) { \
                formator._test(X86Width::L).src(b_src.reg).dst(b_src.reg); \
                if (pc_branch_valid) { \
                    formator._j(ex_op_flag).dst(_prefix(window_inst_label).chain(pc_branch)); \
                } else { \
                    formator._j(ex_op_flag).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next")); \
                    formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
                    formator._label(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next")); \
                    invalid_pc_next_exit(formator, pc, Src(pc_branch)); \
                    formator._label(_prefix(window_inst_label).chain(pc).chain("done")); \
                } \
            } else { \
                if (b_src.is_imm && b_zero_branch == BranchResult::ALWAYS_TAKEN) { \
                    if (pc_branch_valid) { \
                        formator._jmp(_prefix(window_inst_label).chain(pc_branch)); \
                    } else { \
                        invalid_pc_next_exit(formator, pc, Src(pc_branch)); \
                    } \
                } else if (b_src.is_imm && b_zero_branch == BranchResult::ALWAYS_NOT_TAKEN) { \
                } else { \
                    if (b_src.is_imm) { \
                        formator._test(X86Width::L).src(a_src.reg).dst(a_src.reg); \
                    } else { \
                        formator._cmp(X86Width::L).src(b_src.reg).dst(a_src.reg); \
                    } \
                    if (pc_branch_valid) { \
                        formator._j(op_flag).dst(_prefix(window_inst_label).chain(pc_branch)); \
                    } else { \
                        formator._j(op_flag).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next")); \
                        formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
                        formator._label(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next")); \
                        invalid_pc_next_exit(formator, pc, Src(pc_branch)); \
                        formator._label(_prefix(window_inst_label).chain(pc).chain("done")); \
                    } \
                } \
            } \
        } \
    } \
}

FORMAT_BRANCH_INST(beq, X86Flag::E, X86Flag::E, BranchResult::ALWAYS_TAKEN, BranchResult::UNDETERMINED)
FORMAT_BRANCH_INST(bne, X86Flag::NE, X86Flag::NE, BranchResult::ALWAYS_NOT_TAKEN, BranchResult::UNDETERMINED)
FORMAT_BRANCH_INST(blt, X86Flag::L, X86Flag::G, BranchResult::ALWAYS_NOT_TAKEN, BranchResult::UNDETERMINED)
FORMAT_BRANCH_INST(bge, X86Flag::GE, X86Flag::LE, BranchResult::ALWAYS_TAKEN, BranchResult::UNDETERMINED)
FORMAT_BRANCH_INST(bltu, X86Flag::B, X86Flag::A, BranchResult::ALWAYS_NOT_TAKEN, BranchResult::ALWAYS_NOT_TAKEN)
FORMAT_BRANCH_INST(bgeu, X86Flag::AE, X86Flag::BE, BranchResult::ALWAYS_TAKEN, BranchResult::ALWAYS_TAKEN)

} // namespace rv2x86

# endif // _BRANCH_INST_H_
