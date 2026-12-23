# ifndef _JUMP_INST_H_
# define _JUMP_INST_H_

# include "window_src.h"
# include "window.h"

namespace rv64tox86 {

template<typename OutputIt>
static inline void store_link(X86Formator<OutputIt> &out, const Instruction &inst, uint32_t pc) {
    if (!inst.op_a) return;
    // The link can reach 4 GiB even though the instruction PC fits in 32 bits.
    const GuestWord link = GuestWord(pc) + 4;
    if (link > 0x7fffffffU) {
        out._mov(xlen).src(link).dst(a_default_reg);
        store_src_a(out, inst, Src(a_default_reg));
    } else {
        store_imm_a(out, inst, uint32_t(link));
    }
}

template<typename OutputIt>
static inline void format_jal(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, uint32_t inst_start_addr, uint64_t inst_end_addr) {
    uint32_t b_src = load_imm_b(inst);
    GuestWord pc_next = pc + signed_immediate(b_src);
    bool pc_next_valid = PC_CHECK(pc_next, inst_start_addr, inst_end_addr);

    if (pc_next_valid) {
        store_link(formator, inst, pc);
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
            formator._add(xlen).src(c_src).dst(pc_next.reg);
        }
        formator._and(xlen).src(0xFFFFFFFEU).dst(pc_next.reg);
    }
    return pc_next;
}

template<typename OutputIt>
static inline void format_jalr(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, uint32_t inst_start_addr, uint64_t inst_end_addr) {
    Src b_src = load_reg_b(formator, inst, b_default_reg);
    uint32_t c_src = load_imm_c(inst);
    Src pc_next = get_pc_next(formator, b_src, c_src);

    if (pc_next.is_imm) {
        bool pc_next_valid = int32_t(c_src) >= 0 && PC_CHECK(pc_next.imm, inst_start_addr, inst_end_addr);
        if (pc_next_valid) {
            store_link(formator, inst, pc);
            if (pc_next.imm != (uint32_t)(pc + sizeof(uint32_t))) {
                formator._jmp(_prefix(window_inst_label).chain(pc_next.imm));
            }
        } else {
            invalid_pc_next_exit(formator, pc, pc_next);
        }
    } else {
        store_link(formator, inst, pc);

        {
            formator._test(X86Width::L).src(sizeof(uint32_t) - 1).dst(pc_next.reg);
            formator._j(X86Flag::NZ).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));

            // Check high bits before narrowing. x86-64 sign-extends cmpq immediates.
            formator._mov(X86Width::Q).src(pc_next.reg).dst(temp_reg[0]);
            formator._shr(X86Width::Q).src(32).dst(temp_reg[0]);
            formator._j(X86Flag::NZ).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));

            if (inst_start_addr > 0) {
                formator._cmp(X86Width::L).src(inst_start_addr).dst(pc_next.reg);
                formator._j(X86Flag::B).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));
            }

            if (inst_end_addr < 0x100000000LU) {
                formator._cmp(X86Width::L).src(inst_end_addr).dst(pc_next.reg);
                formator._j(X86Flag::AE).dst(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));
            }
        }

        // Each four-byte guest instruction has an eight-byte dispatch entry.
        formator._lea(X86Width::Q).src(_rip(_prefix(window_inst_label_table))).dst(temp_reg[0]);
        formator._lea(X86Width::Q).src(_rip(_prefix(start_label))).dst(temp_reg[1]);
        if (inst_start_addr < 0x40000000) {
            formator._add(X86Width::Q).src(_base(temp_reg[0]).index(pc_next.reg).scale(2).offset(-(int32_t)(inst_start_addr * 2))).dst(temp_reg[1]);
        } else {
            formator._sub(X86Width::L).src(inst_start_addr).dst(pc_next.reg);
            formator._add(X86Width::Q).src(_base(temp_reg[0]).index(pc_next.reg).scale(2)).dst(temp_reg[1]);
        }
        formator._jmp(temp_reg[1]);

        {
            formator._label(_prefix(window_inst_label).chain(pc).chain("invalid_pc_next"));
            invalid_pc_next_exit(formator, pc, pc_next);
        }
    }
}

} // namespace rv64tox86

# endif // _JUMP_INST_H_
