# ifndef _WINDOW_INST_H_
# define _WINDOW_INST_H_

# include "../common/asm.h"
# include "../../x86_format/x86_formator.h"

namespace rv2x86 {

/// Emit the window label that reports PC_OUT_OF_RANGE for table fallthrough.
template<typename OutputIt>
static inline void window_format_pc_out_of_range(X86Formator<OutputIt> &formator, uint32_t pc) {
    formator._label(_prefix(window_inst_label).chain("pc_out_of_range"));
    pc_out_of_range_exit(formator, pc);
}

} // namespace rv2x86

# endif // _WINDOW_INST_H_
