# ifndef _WINDOW_ASM_FORMAT_H_
# define _WINDOW_ASM_FORMAT_H_

# include <cstdint>

# include <program/instruction.h>
# include <rv64tox86/asm_format.h>

# include "../../x86_format/x86_formator.h"

namespace rv64tox86 {

/// Emit window x86 for one decoded instruction at pc.
template<typename OutputIt>
void window_format_inst(X86Formator<OutputIt> &formator, const Instruction &inst, uint32_t pc, const AsmFormatConfig &config, uint32_t inst_start_addr, uint64_t inst_end_addr);

} // namespace rv64tox86

# endif // _WINDOW_ASM_FORMAT_H_
