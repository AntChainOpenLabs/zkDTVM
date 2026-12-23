# include <string>
# include <vector>

# include <lib.h>
# include <rv64tox86/asm_format.h>

# include "common/asm.h"
# include "common/inst_label.h"
# include "window/window_format_inst.h"
# include "window/window.h"
# include "../x86_format/x86_formator.h"

namespace rv64tox86 {

template<typename OutputIt>
void asm_format(OutputIt out, Program program, const AsmFormatConfig &config) {
    X86Formator<OutputIt> formator = X86Formator(out);

    log_info("start to generate x86 assembly");

    formator._custom(".section .note.GNU-stack,\"\",@progbits");

    auto &instructions = program.instructions;
    const uint32_t base = program.base_pc;
    const uint64_t inst_end_addr = uint64_t(base) + sizeof(uint32_t) * instructions.size();

    formator._custom(".section .text");
    format_emulator_entry(formator, base, inst_end_addr);
    format_emulator_exit(formator);
    log_info("generated {} and {}", start_label, exit_label);

    uint32_t length = 0;
    for (size_t next = instructions.size(); next; --next) {
        const size_t i = next - 1;
        if (window_block_end(instructions[i].opcode) || length == 64) length = 0;
        instructions[i].block_remaining = ++length;
    }
    uint32_t pc = base;
    for (size_t i = 0; i < instructions.size(); i++, pc += sizeof(uint32_t)) {
        const auto &inst = instructions[i];
        window_format_inst(formator, inst, pc, config, base, inst_end_addr);
        if (inst.block_remaining == 1 && i + 1 < instructions.size()) {
            formator._jmp(_prefix(window_inst_label).chain(pc + sizeof(uint32_t)));
        }
    }
    window_format_pc_out_of_range(formator, inst_end_addr);
    pc = base;
    for (const auto &inst : instructions) {
        const uint32_t length = inst.block_remaining;
        formator._label(_prefix(window_inst_label).chain(pc));
        formator._cmp(X86Width::L).src(length).dst(window_budget_reg);
        formator._j(X86Flag::B).dst(_prefix(window_inst_label).chain(pc).chain("short"));
        formator._sub(X86Width::L).src(length).dst(window_budget_reg);
        formator._jmp(_prefix(window_inst_label).chain(pc).chain("body"));
        formator._label(_prefix(window_inst_label).chain(pc).chain("short"));
        window_pause(formator, pc, window_stop_short_block, exit_label);
        pc += sizeof(uint32_t);
    }

    formator._custom(".section .rodata");
    formator._align(8, 0);
    formator._label(_prefix(window_inst_label_table));
    pc = base;
    for (size_t i = 0; i < instructions.size(); i++, pc += sizeof(uint32_t)) {
        formator._data(X86Width::Q).label(_prefix(window_inst_label).chain(pc).relative_to(_prefix(start_label)));
    }
}

template void asm_format(std::back_insert_iterator<std::string> out, Program program, const AsmFormatConfig &config);

} // namespace rv64tox86
