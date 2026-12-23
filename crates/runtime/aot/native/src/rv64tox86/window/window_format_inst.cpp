# include <string>

# include <program/instruction.h>

# include "window_src.h"
# include "window.h"
# include "window_format_inst.h"
# include "alu_inst.h"
# include "mul_div_inst.h"
# include "branch_inst.h"
# include "jump_inst.h"
# include "memory_inst.h"

namespace rv64tox86 {

template<typename OutputIt>
void window_format_inst(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc,
                        const AsmFormatConfig &config, uint32_t inst_start_addr,
                        uint64_t inst_end_addr) {
    formator._label(_prefix(window_inst_label).chain(pc).chain("body"));
    if (inst.opcode == Opcode::ECALL) {
        // The host owns the call and consumes this guest step.
        formator._inc(X86Width::L).dst(window_budget_reg);
        window_pause(formator, pc, window_stop_call, exit_label);
        return;
    }
    const int family = window_alu_family(inst.opcode);
    if (family >= 0 && inst.op_a != 0) {
        formator._test(X86Width::Q).src(protection_reg).dst(protection_reg);
        formator._j(X86Flag::Z).dst(_prefix(window_inst_label).chain(pc).chain("alu_ready"));
        formator._mov(X86Width::Q).src(EXECUTOR_WINDOW(alu_counts)).dst(temp_reg[0]);
        formator._inc(X86Width::L).dst(_base(temp_reg[0]).offset(4 * family));
        formator._label(_prefix(window_inst_label).chain(pc).chain("alu_ready"));
    }

    switch (inst.opcode) {
        case Opcode::ADDW:
        case Opcode::SUBW:
        case Opcode::SLLW:
        case Opcode::SRLW:
        case Opcode::SRAW:
        case Opcode::MULW:
        case Opcode::DIVW:
        case Opcode::DIVUW:
        case Opcode::REMW:
        case Opcode::REMUW: format_word(formator, inst); break;
        case Opcode::ADD: format_add(formator, inst); break;
        case Opcode::SUB: format_sub(formator, inst); break;
        case Opcode::XOR: format_xor(formator, inst); break;
        case Opcode::OR: format_or(formator, inst); break;
        case Opcode::AND: format_and(formator, inst); break;
        case Opcode::SLL: format_sll(formator, inst); break;
        case Opcode::SRL: format_srl(formator, inst); break;
        case Opcode::SRA: format_sra(formator, inst); break;
        case Opcode::SLT: format_slt(formator, inst); break;
        case Opcode::SLTU: format_sltu(formator, inst); break;
        case Opcode::MUL: format_mul(formator, inst); break;
        case Opcode::MULH: format_mulh(formator, inst); break;
        case Opcode::MULHU: format_mulhu(formator, inst); break;
        case Opcode::MULHSU: format_mulhsu(formator, inst); break;
        case Opcode::DIV: format_div(formator, inst, pc); break;
        case Opcode::DIVU: format_divu(formator, inst, pc); break;
        case Opcode::REM: format_rem(formator, inst, pc); break;
        case Opcode::REMU: format_remu(formator, inst, pc); break;
        case Opcode::LB: format_lb(formator, inst, pc, config); break;
        case Opcode::LH: format_lh(formator, inst, pc, config); break;
        case Opcode::LW: format_lw(formator, inst, pc, config); break;
        case Opcode::LWU: format_lwu(formator, inst, pc, config); break;
        case Opcode::LD: format_ld(formator, inst, pc, config); break;
        case Opcode::SD: format_sd(formator, inst, pc, config); break;
        case Opcode::LBU: format_lbu(formator, inst, pc, config); break;
        case Opcode::LHU: format_lhu(formator, inst, pc, config); break;
        case Opcode::SB: format_sb(formator, inst, pc, config); break;
        case Opcode::SH: format_sh(formator, inst, pc, config); break;
        case Opcode::SW: format_sw(formator, inst, pc, config); break;
        case Opcode::BEQ: format_beq(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::BNE: format_bne(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::BLT: format_blt(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::BGE: format_bge(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::BLTU: format_bltu(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::BGEU: format_bgeu(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::JAL: format_jal(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::JALR: format_jalr(formator, inst, pc, inst_start_addr, inst_end_addr); break;
        case Opcode::AUIPC: format_auipc(formator, inst, pc); break;
        case Opcode::ECALL: break; // Handled by the window boundary above.
        case Opcode::EBREAK: ebreak_exit(formator, pc); break;
        case Opcode::UNIMP: unimp_exit(formator, pc); break;
    }
}

template void window_format_inst(X86Formator<std::back_insert_iterator<std::string>> &formator,
                                 const Instruction &inst, uint32_t pc,
                                 const AsmFormatConfig &config, uint32_t inst_start_addr,
                                 uint64_t inst_end_addr);

} // namespace rv64tox86
