#pragma once

#include <rv64tox86/executor_entry.h>

#include "util.h"

namespace rv64tox86 {

static const X86Reg old_word_cursor_reg = X86Reg::R13;
static const X86Reg protection_reg = X86Reg::R14;
static const X86Reg bucket_counts_reg = X86Reg::R15;
static const X86Reg window_budget_reg = X86Reg::RBP;
static constexpr uint32_t window_stop_short_block = 1;
static constexpr uint32_t window_stop_call = 2;
static constexpr uint32_t window_stop_high_address = 3;

// A qword store with an immediate sign-extends bit 31. Materialize high PCs
// in a register so that pausing at 0x80000000 preserves the byte address.
template<typename OutputIt>
static inline void store_pc(X86Formator<OutputIt> &out, GuestWord pc) {
    if (pc > 0x7fffffffU) {
        out._mov(xlen).src(pc).dst(temp_reg[0]);
        out._mov(xlen).src(temp_reg[0]).dst(EXECUTOR_WINDOW(pc));
    } else {
        out._mov(xlen).src(pc).dst(EXECUTOR_WINDOW(pc));
    }
}

template<typename OutputIt>
static inline void window_pause(
    X86Formator<OutputIt> &out, uint32_t pc, uint32_t stop, const char *exit_label) {
    store_pc(out, pc);
    out._mov(X86Width::L).src(stop).dst(EXECUTOR_WINDOW(stop));
    out._mov(X86Width::L).src(window_budget_reg).dst(EXECUTOR_WINDOW(steps_left));
    out._mov(X86Width::Q).src(old_word_cursor_reg).dst(EXECUTOR_WINDOW(old_words));
    out._xor(X86Width::L).src(function_return_value_reg).dst(function_return_value_reg);
    out._jmp(_prefix(exit_label));
}

template<typename OutputIt>
static inline void window_track_word(
    X86Formator<OutputIt> &out, Src address, uint32_t pc, bool save_old, bool writes,
    bool load_double = false) {
    if (load_double) {
        out._mov(X86Width::Q).src(EXECUTOR_WINDOW(memory_offset)).dst(temp_reg[0]);
        if (address.is_imm) {
            out._mov(xlen).src(_base(temp_reg[0]).offset(address.imm)).dst(a_default_reg);
        } else {
            out._mov(xlen).src(_base(temp_reg[0]).index(address.reg)).dst(a_default_reg);
        }
    }
    out._test(X86Width::Q).src(protection_reg).dst(protection_reg);
    out._j(X86Flag::Z).dst(_prefix("untracked_word").chain(pc));
    if (address.is_imm) out._mov(X86Width::L).src(address.imm).dst(X86Reg::RDI);
    else out._mov(X86Width::L).src(address.reg).dst(X86Reg::RDI);
    // Each 64-bit protection word covers 64 eight-byte cells.
    out._custom("\tmovl %edi, %esi\n\tshrl $9, %esi");
    out._custom("\tmovl %edi, %r11d\n\tshrl $3, %r11d");
    out._custom("\tmovl $1, %r10d\n\tshlxq %r11, %r10, %r10");
    out._custom("\torq %r10, (%r14,%rsi,8)");
    if (writes) {
        // The dirty bitmap follows the 64 MiB word-protection bitmap.
        out._custom("\tmovl %edi, %esi\n\tshrl $19, %esi");
        out._custom("\tmovl %edi, %r11d\n\tshrl $13, %r11d");
        out._custom("\tmovl $1, %r10d\n\tshlxq %r11, %r10, %r10");
        out._custom("\torq %r10, 67108864(%r14,%rsi,8)");
    }
    out._mov(X86Width::L).src(X86Reg::RDI).dst(X86Reg::RSI);
    out._shr(X86Width::L).src(25).dst(X86Reg::RSI);
    out._inc(X86Width::L).dst(_base(bucket_counts_reg).index(X86Reg::RSI).scale(sizeof(uint32_t)));
    if (save_old) {
        if (load_double) {
            out._mov(xlen).src(a_default_reg).dst(_base(old_word_cursor_reg));
        } else {
            out._and(X86Width::L).src(~7u).dst(X86Reg::RDI);
            out._mov(X86Width::Q).src(EXECUTOR_WINDOW(memory_offset)).dst(temp_reg[0]);
            out._mov(xlen).src(_base(temp_reg[0]).index(X86Reg::RDI)).dst(X86Reg::RSI);
            out._mov(xlen).src(X86Reg::RSI).dst(_base(old_word_cursor_reg));
        }
        out._add(X86Width::Q).src(sizeof(GuestWord)).dst(old_word_cursor_reg);
    }
    out._label(_prefix("untracked_word").chain(pc));
}

inline bool window_block_end(Opcode op) {
    return (op >= Opcode::BEQ && op <= Opcode::JALR) ||
        op == Opcode::ECALL || op == Opcode::EBREAK || op == Opcode::UNIMP;
}

inline int window_alu_family(Opcode op) {
    if (op >= Opcode::SLLW && op <= Opcode::SRAW) return 1;
    if (op == Opcode::MULW) return 2;
    if (op >= Opcode::DIVW && op <= Opcode::REMUW) return 3;
    if (op >= Opcode::XOR && op <= Opcode::AND) return 0;
    if (op >= Opcode::SLL && op <= Opcode::SRA) return 1;
    if (op >= Opcode::MUL && op <= Opcode::MULHSU) return 2;
    if (op >= Opcode::DIV && op <= Opcode::REMU) return 3;
    return -1;
}

} // namespace rv64tox86
