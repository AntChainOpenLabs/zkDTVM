# ifndef _JUMP_INST_H_
# define _JUMP_INST_H_

# include "window_src.h"
# include "window.h"

namespace rv2x86 {

// jal, jalr

template<typename OutputIt>
static inline void format_jal(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, uint32_t inst_start_addr, uint64_t inst_end_addr) {
    uint32_t b_src = load_imm_b(inst);
    uint32_t a_src = pc + sizeof(uint32_t);
    uint32_t pc_next = pc + b_src;
    bool pc_next_valid = PC_CHECK(pc_next, inst_start_addr, inst_end_addr);

    if (pc_next_valid) {
        store_imm_a(formator, inst, a_src);
        if (pc_next != (uint32_t)(pc + sizeof(uint32_t))) {
            formator._jmp(_prefix(window_inst_label).chain(pc_next));
        }
    } else {
        invalid_pc_next_exit(formator, pc, Src(pc_next));
    }
}

template<typename OutputIt>
static inline Src get_pc_next(X86Formator<OutputIt> &formator, const Src& b_src, uint32_t c_src) {
    Src pc_next;
    if (b_src.is_imm) {
        pc_next = Src(c_src & ~1U);
    } else {
        pc_next = b_src;
        if (c_src != 0) {
            formator._add(X86Width::L).src(c_src).dst(pc_next.reg);
        }
        formator._and(X86Width::L).src(0xFFFFFFFEU).dst(pc_next.reg);
    }
    return pc_next;
}

template<typename OutputIt>
static inline void format_jalr(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, uint32_t inst_start_addr, uint64_t inst_end_addr) {
    Src b_src = load_reg_b(formator, inst, b_default_reg);
    uint32_t c_src = load_imm_c(inst);
    uint32_t a_src = pc + sizeof(uint32_t);
    Src pc_next = get_pc_next(formator, b_src, c_src);

    if (pc_next.is_imm) {
        bool pc_next_valid = PC_CHECK(pc_next.imm, inst_start_addr, inst_end_addr);
        if (pc_next_valid) {
            store_imm_a(formator, inst, a_src);
            if (pc_next.imm != (uint32_t)(pc + sizeof(uint32_t))) {
                formator._jmp(_prefix(window_inst_label).chain(pc_next.imm));
            }
        } else {
            invalid_pc_next_exit(formator, pc, pc_next);
        }
    } else {
        store_imm_a(formator, inst, a_src);

        {
            // pc_next % sizeof(uint32_t) == 0 ?
            formator._test(X86Width::L).src(sizeof(uint32_t) - 1).dst(pc_next.reg);
            formator._j(X86Flag::NZ).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));

            // pc_next >= inst_start_addr ?
            if (inst_start_addr > 0) {
                formator._cmp(X86Width::L).src(inst_start_addr).dst(pc_next.reg);
                formator._j(X86Flag::B).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));
            }

            // pc_next < inst_end_addr ?
            if (inst_end_addr < 0x100000000LU) {
                formator._cmp(X86Width::L).src(inst_end_addr).dst(pc_next.reg);
                formator._j(X86Flag::AE).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));
            }
        }

        // jump to pc_next
        formator._lea(X86Width::Q).src(_rip(_prefix(window_inst_label_table))).dst(temp_reg[0]);
        formator._lea(X86Width::Q).src(_rip(_prefix(start_label))).dst(temp_reg[1]);
        if(inst_start_addr < 0x40000000) {
            formator._add(X86Width::Q).src(_base(temp_reg[0]).index(pc_next.reg).scale(2).offset(-(int32_t)(inst_start_addr * 2))).dst(temp_reg[1]);
        } else {
            formator._sub(X86Width::L).src(inst_start_addr).dst(pc_next.reg);
            formator._add(X86Width::Q).src(_base(temp_reg[0]).index(pc_next.reg).scale(2)).dst(temp_reg[1]);
        }
        formator._jmp(temp_reg[1]);

        {
            // invalid pc
            formator._label(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));
            invalid_pc_next_exit(formator, pc, pc_next);
        }
    }
}

} // namespace rv2x86

# endif // _JUMP_INST_H_
