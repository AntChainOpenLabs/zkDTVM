# ifndef _ASM_H_
# define _ASM_H_

# include <cstdint>
# include <cstddef>

# include <rv2x86/executor_entry.h>
# include <program/normalized.h>

# include "src.h"
# include "util.h"
# include "inst_label.h"
# include "window.h"
# include "../../x86_format/x86_formator.h"

namespace rv2x86 {

static const char executor_entry_label[] = "executor_window_entry";
static const char start_label[] = "executor_start";
static const char exit_label[] = "executor_exit";

static const char ebreak_exit_label[] = "executor_ebreak_exit";
static const char unimp_exit_label[] = "executor_unimp_exit";
static const char pc_out_of_range_exit_label[] = "executor_pc_out_of_range_exit";
static const char invalid_pc_next_exit_label[] = "executor_invalid_pc_next_exit";
static const char invalid_memory_address_exit_label[] = "executor_invalid_memory_address_exit";
static const char invalid_window_entry_exit_label[] = "executor_invalid_window_entry_exit";

/// Emit the window entry and dispatch to the requested guest PC.
template<typename OutputIt>
static inline void format_emulator_entry(X86Formator<OutputIt> &formator, uint32_t inst_start_addr, uint64_t inst_end_addr) {
    formator._global_label(_prefix(executor_entry_label));
    formator._label(_prefix(start_label));
    formator._push(X86Width::Q).src(X86Reg::RBX);
    formator._push(X86Width::Q).src(X86Reg::RBP);
    formator._push(X86Width::Q).src(X86Reg::R12);
    formator._push(X86Width::Q).src(X86Reg::R13);
    formator._push(X86Width::Q).src(X86Reg::R14);
    formator._push(X86Width::Q).src(X86Reg::R15);
    formator._sub(X86Width::Q).src(8).dst(X86Reg::RSP);

    formator._mov(X86Width::Q).src(function_parameter_reg[0]).dst(executor_context_reg);
    formator._mov(X86Width::L).src(EXECUTOR_WINDOW(pc)).dst(pc_next_default_reg);
    formator._test(X86Width::L).src(3).dst(pc_next_default_reg);
    formator._j(X86Flag::NZ).dst(_prefix(invalid_window_entry_exit_label));
    formator._sub(X86Width::L).src(inst_start_addr).dst(pc_next_default_reg);
    formator._cmp(X86Width::L).src(uint32_t(inst_end_addr - inst_start_addr)).dst(pc_next_default_reg);
    formator._j(X86Flag::AE).dst(_prefix(invalid_window_entry_exit_label));
    formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(old_words)).dst(old_word_cursor_reg);
    formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(protection)).dst(protection_reg);
    formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(bucket_counts)).dst(bucket_counts_reg);
    formator._mov(X86Width::L).src(EXECUTOR_WINDOW(steps_left)).dst(window_budget_reg);
    formator._lea(X86Width::Q).src(_rip(_prefix(window_inst_label_table))).dst(temp_reg[0]);
    formator._lea(X86Width::Q).src(_rip(_prefix(start_label))).dst(temp_reg[1]);
    formator._add(X86Width::Q).src(_base(temp_reg[0]).index(pc_next_default_reg).scale(2)).dst(temp_reg[1]);
    formator._jmp(temp_reg[1]);
}

/// Emit the common generated executor epilogue and all shared exit-code labels.
template<typename OutputIt>
static inline void format_emulator_exit(X86Formator<OutputIt> &formator) {
    formator._label(_prefix(exit_label));
    formator._add(X86Width::Q).src(8).dst(X86Reg::RSP);
    formator._pop(X86Width::Q).dst(X86Reg::R15);
    formator._pop(X86Width::Q).dst(X86Reg::R14);
    formator._pop(X86Width::Q).dst(X86Reg::R13);
    formator._pop(X86Width::Q).dst(X86Reg::R12);
    formator._pop(X86Width::Q).dst(X86Reg::RBP);
    formator._pop(X86Width::Q).dst(X86Reg::RBX);
    formator._ret();

    formator._label(_prefix(ebreak_exit_label));
    formator._mov(X86Width::L).src((uint32_t)ExecutorExitCode::EBREAK).dst(function_return_value_reg);
    formator._jmp(_prefix(exit_label));

    formator._label(_prefix(unimp_exit_label));
    formator._mov(X86Width::L).src((uint32_t)ExecutorExitCode::UNIMP).dst(function_return_value_reg);
    formator._jmp(_prefix(exit_label));

    formator._label(_prefix(pc_out_of_range_exit_label));
    formator._mov(X86Width::L).src((uint32_t)ExecutorExitCode::PC_OUT_OF_RANGE).dst(function_return_value_reg);
    formator._jmp(_prefix(exit_label));

    formator._label(_prefix(invalid_pc_next_exit_label));
    formator._mov(X86Width::L).src((uint32_t)ExecutorExitCode::INVALID_PC_NEXT).dst(function_return_value_reg);
    formator._jmp(_prefix(exit_label));

    formator._label(_prefix(invalid_memory_address_exit_label));
    formator._mov(X86Width::L).src((uint32_t)ExecutorExitCode::INVALID_MEMORY_ADDRESS).dst(function_return_value_reg);
    formator._jmp(_prefix(exit_label));

    formator._label(_prefix(invalid_window_entry_exit_label));
    formator._mov(X86Width::L).src((uint32_t)ExecutorExitCode::INVALID_WINDOW_ENTRY).dst(function_return_value_reg);
    formator._jmp(_prefix(exit_label));
}

/// Emit an exit path for an EBREAK instruction at pc.
template<typename OutputIt>
static inline void ebreak_exit(X86Formator<OutputIt> &formator, uint32_t pc) {
    formator._mov(X86Width::L).src(pc).dst(EXECUTOR_WINDOW(pc));
    formator._jmp(_prefix(ebreak_exit_label));
}

/// Emit an exit path for an unsupported instruction at pc.
template<typename OutputIt>
static inline void unimp_exit(X86Formator<OutputIt> &formator, uint32_t pc) {
    formator._mov(X86Width::L).src(pc).dst(EXECUTOR_WINDOW(pc));
    formator._jmp(_prefix(unimp_exit_label));
}

/// Emit an exit path for falling outside the translated instruction segment.
template<typename OutputIt>
static inline void pc_out_of_range_exit(X86Formator<OutputIt> &formator, uint32_t pc) {
    formator._mov(X86Width::L).src(pc).dst(EXECUTOR_WINDOW(pc));
    formator._jmp(_prefix(pc_out_of_range_exit_label));
}

/// Emit an exit path that stores pc and the invalid next PC in ExecutorWindow.
template<typename OutputIt>
static inline void invalid_pc_next_exit(X86Formator<OutputIt> &formator, uint32_t pc, const Src &pc_next) {
    if (pc_next.is_imm) {
        uint64_t data = (uint64_t)pc | ((uint64_t)(pc_next.imm) << 32);
        if ((int64_t)data < 0x80000000L && (int64_t)data >= -0x80000000L) {
            formator._mov(X86Width::Q).src(data).dst(EXECUTOR_WINDOW(pc));
        } else {
            formator._mov(X86Width::Q).src(data).dst(temp_reg[0]);
            formator._mov(X86Width::Q).src(temp_reg[0]).dst(EXECUTOR_WINDOW(pc));
        }
    } else {
        formator._mov(X86Width::L).src(pc).dst(EXECUTOR_WINDOW(pc));
        formator._mov(X86Width::L).src(pc_next.reg).dst(EXECUTOR_WINDOW(exit_message));
    }
    formator._jmp(_prefix(invalid_pc_next_exit_label));
}

/// Emit an exit path that stores pc and the invalid memory address in ExecutorWindow.
template<typename OutputIt>
static inline void invalid_memory_address_exit(X86Formator<OutputIt> &formator, uint32_t pc, const Src &memory_address) {
    if (memory_address.is_imm) {
        uint64_t data = (uint64_t)pc | ((uint64_t)(memory_address.imm) << 32);
        if ((int64_t)data < 0x80000000L && (int64_t)data >= -0x80000000L) {
            formator._mov(X86Width::Q).src(data).dst(EXECUTOR_WINDOW(pc));
        } else {
            formator._mov(X86Width::Q).src(data).dst(temp_reg[0]);
            formator._mov(X86Width::Q).src(temp_reg[0]).dst(EXECUTOR_WINDOW(pc));
        }
    } else {
        formator._mov(X86Width::L).src(pc).dst(EXECUTOR_WINDOW(pc));
        formator._mov(X86Width::L).src(memory_address.reg).dst(EXECUTOR_WINDOW(exit_message));
    }
    formator._jmp(_prefix(invalid_memory_address_exit_label));
}

} // namespace rv2x86

# endif // _ASM_H_
