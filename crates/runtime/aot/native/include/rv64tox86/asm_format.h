# ifndef _ASM_FORMAT_H_
# define _ASM_FORMAT_H_

# include <string>

# include <program/normalized.h>

namespace rv64tox86 {

/// Address range supported by the fixed-window executor.
struct AsmFormatConfig {
    MemoryRange range;
};

/// Format the loaded program as x86-64 AT&T assembly and append it through out.
template<typename OutputIt>
void asm_format(OutputIt out, Program program, const AsmFormatConfig &config);

} // namespace rv64tox86

# endif // _ASM_FORMAT_H_
