# ifndef _UTIL_H_
# define _UTIL_H_

# include <cstdint>
# include <cstddef>

# include <program/instruction.h>
# include <program/normalized.h>
# include <rv64tox86/executor_entry.h>

# include "src.h"
# include "../../x86_format/x86_formator.h"

namespace rv64tox86 {

# define PC_CHECK(pc, addr_start, addr_end) (((pc) % sizeof(uint32_t) == 0) && ((pc) >= (addr_start)) && ((pc) < (addr_end)))
# define MEMORY_ADDRESS_CHECK(addr, width, config) (((addr) % ((size_t)1 << (size_t)(width)) == 0) && ((addr) >= config.range.lower_bound) && ((addr) < config.range.higher_bound))

# define EXECUTOR_WINDOW(member) _base(executor_context_reg).offset(offsetof(ExecutorWindow, member))
# define RISCV_REG(reg_idx) _base(executor_context_reg).offset(offsetof(ExecutorWindow, registers) + (reg_idx) * sizeof(GuestWord))

inline constexpr X86Width xlen = X86Width::Q;

inline GuestWord signed_immediate(uint32_t value) {
    return static_cast<GuestWord>(static_cast<int32_t>(value));
}

} // namespace rv64tox86

# endif // _UTIL_H_
