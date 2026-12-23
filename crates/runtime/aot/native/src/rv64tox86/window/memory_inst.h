# ifndef _MEMORY_INST_H_
# define _MEMORY_INST_H_

# include "window_src.h"
# include "window.h"

namespace rv64tox86 {

template<typename OutputIt>
static inline Src get_memory_address(X86Formator<OutputIt> &formator, const Src& b_src, uint32_t c_src) {
    Src memory_address;
    if (b_src.is_imm) {
        memory_address = Src(c_src);
    } else {
        if (c_src == 0) {
            memory_address = b_src;
        } else {
            memory_address = Src(memory_address_reg);
            formator._lea(xlen).src(_base(b_src.reg).offset(c_src)).dst(memory_address_reg);
        }
    }
    return memory_address;
}

// Hand high addresses to Rust before recording the access or saving the old cell.
template<typename OutputIt>
static inline void check_high_address(X86Formator<OutputIt> &out, uint32_t pc, X86Reg address) {
    out._mov(X86Width::Q).src(address).dst(temp_reg[0]);
    out._shr(X86Width::Q).src(32).dst(temp_reg[0]);
    out._j(X86Flag::NZ).dst(_prefix(window_inst_label).chain(pc).chain("sparse"));
}

template<typename OutputIt>
static inline void pause_high_address(X86Formator<OutputIt> &out, const Instruction &inst, uint32_t pc) {
    out._label(_prefix(window_inst_label).chain(pc).chain("sparse"));
    // Block entry charged the entire block. Restore this instruction and the rest.
    out._add(X86Width::L).src(inst.block_remaining).dst(window_budget_reg);
    window_pause(out, pc, window_stop_high_address, exit_label);
}

# define FORMAT_LOAD_INST(op_name, op_asm, width) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, const AsmFormatConfig &config) { \
    bool valid_inst = true; \
    Src a_src; \
    { \
        Src b_src = load_reg_b(formator, inst, b_default_reg); \
        uint32_t c_src = load_imm_c(inst); \
        Src memory_address = get_memory_address(formator, b_src, c_src); \
        a_src = Src(a_default_reg); \
        if (memory_address.is_imm) { \
            bool memory_address_valid = MEMORY_ADDRESS_CHECK(signed_immediate(memory_address.imm), width, config); \
            if (memory_address_valid) { \
                window_track_word(formator, memory_address, pc, true, false, width == X86Width::Q); \
                if (inst.op_a != 0 && width != X86Width::Q) { \
                    formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(memory_offset)).dst(temp_reg[0]); \
                    formator.CONCAT(_, op_asm)(width, inst.opcode == Opcode::LWU ? X86Width::L : xlen).src(_base(temp_reg[0]).offset(memory_address.imm)).dst(a_default_reg); \
                } \
            } else { \
                invalid_memory_address_exit(formator, pc, memory_address); \
                valid_inst = false; \
            } \
        } else { \
            { \
                check_high_address(formator, pc, memory_address.reg); \
                if ((size_t)width > (size_t)X86Width::B) { \
                    formator._test(X86Width::L).src(((size_t)1 << (size_t)width) - 1).dst(memory_address.reg); \
                    formator._j(X86Flag::NZ).dst(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
                } \
                if (config.range.lower_bound > 0) { \
                    formator._cmp(X86Width::L).src(config.range.lower_bound).dst(memory_address.reg); \
                    formator._j(X86Flag::B).dst(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
                } \
                if (config.range.higher_bound < 0x100000000LU) { \
                    formator._cmp(X86Width::L).src(config.range.higher_bound).dst(memory_address.reg); \
                    formator._j(X86Flag::AE).dst(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
                } \
            } \
            window_track_word(formator, memory_address, pc, true, false, width == X86Width::Q); \
            if (inst.op_a != 0 && width != X86Width::Q) { \
                formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(memory_offset)).dst(temp_reg[0]); \
                formator.CONCAT(_, op_asm)(width, inst.opcode == Opcode::LWU ? X86Width::L : xlen).src(_base(temp_reg[0]).index(memory_address.reg)).dst(a_default_reg); \
            } \
            formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
            pause_high_address(formator, inst, pc); \
            formator._label(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
            invalid_memory_address_exit(formator, pc, memory_address); \
            formator._label(_prefix(window_inst_label).chain(pc).chain("done")); \
        } \
    } \
    if (valid_inst) { \
        store_src_a(formator, inst, a_src); \
    } \
}

FORMAT_LOAD_INST(lb, movs, X86Width::B)
FORMAT_LOAD_INST(lh, movs, X86Width::W)
FORMAT_LOAD_INST(lw, movs, X86Width::L)
FORMAT_LOAD_INST(lbu, movz, X86Width::B)
FORMAT_LOAD_INST(lhu, movz, X86Width::W)
FORMAT_LOAD_INST(ld, movs, X86Width::Q)
FORMAT_LOAD_INST(lwu, movz, X86Width::L)

# define FORMAT_STORE_INST(op_name, width, opcode) \
template<typename OutputIt> \
static inline void CONCAT(format_, op_name)(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, const AsmFormatConfig &config) { \
    Src b_src = load_reg_b(formator, inst, b_default_reg); \
    uint32_t c_src = load_imm_c(inst); \
    Src memory_address = get_memory_address(formator, b_src, c_src); \
    if (memory_address.is_imm) { \
        bool memory_address_valid = MEMORY_ADDRESS_CHECK(signed_immediate(memory_address.imm), width, config); \
        if (memory_address_valid) { \
            window_track_word(formator, memory_address, pc, opcode != Opcode::SD, true); \
            Src a_src = load_reg_a(formator, inst, a_default_reg); \
            formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(memory_offset)).dst(temp_reg[0]); \
            if (a_src.is_imm) { \
                formator._mov(width).src(0).dst(_base(temp_reg[0]).offset(memory_address.imm)); \
            } else { \
                formator._mov(width).src(a_src.reg).dst(_base(temp_reg[0]).offset(memory_address.imm)); \
            } \
        } else { \
            invalid_memory_address_exit(formator, pc, memory_address); \
        } \
    } else { \
        { \
            check_high_address(formator, pc, memory_address.reg); \
            if ((size_t)width > (size_t)X86Width::B) { \
                formator._test(X86Width::L).src(((size_t)1 << (size_t)width) - 1).dst(memory_address.reg); \
                formator._j(X86Flag::NZ).dst(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
            } \
            if (config.range.lower_bound > 0) { \
                formator._cmp(X86Width::L).src(config.range.lower_bound).dst(memory_address.reg); \
                formator._j(X86Flag::B).dst(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
            } \
            if (config.range.higher_bound < 0x100000000LU) { \
                formator._cmp(X86Width::L).src(config.range.higher_bound).dst(memory_address.reg); \
                formator._j(X86Flag::AE).dst(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
            } \
        } \
        window_track_word(formator, memory_address, pc, opcode != Opcode::SD, true); \
        Src a_src; \
        if (inst.op_a == inst.op_b) { \
            a_src = b_src; \
        } else { \
            a_src = load_reg_a(formator, inst, a_default_reg); \
        } \
        formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(memory_offset)).dst(temp_reg[0]); \
        if (a_src.is_imm) { \
            formator._mov(width).src(0).dst(_base(temp_reg[0]).index(memory_address.reg)); \
        } else { \
            formator._mov(width).src(a_src.reg).dst(_base(temp_reg[0]).index(memory_address.reg)); \
        } \
        formator._jmp(_prefix(window_inst_label).chain(pc).chain("done")); \
        pause_high_address(formator, inst, pc); \
        formator._label(_prefix(window_inst_label).chain(pc).chain("invalid_memory_address")); \
        invalid_memory_address_exit(formator, pc, memory_address); \
        formator._label(_prefix(window_inst_label).chain(pc).chain("done")); \
    } \
}

FORMAT_STORE_INST(sb, X86Width::B, Opcode::SB)
FORMAT_STORE_INST(sh, X86Width::W, Opcode::SH)
FORMAT_STORE_INST(sw, X86Width::L, Opcode::SW)
FORMAT_STORE_INST(sd, X86Width::Q, Opcode::SD)

} // namespace rv64tox86

# endif // _MEMORY_INST_H_
