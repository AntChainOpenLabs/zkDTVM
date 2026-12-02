# ifndef _X86_FORMATOR_H_
# define _X86_FORMATOR_H_

# include <lib.h>

# include "x86_arch_format.h"
# include "x86_label_format.h"
# include "x86_memory_access_format.h"
# include "x86_double_src_inst_format.h"
# include "x86_single_src_inst_format.h"
# include "x86_data_format.h"

# define FORMAT_INST(op) \
inline CONCAT(x86_format::_, op)<OutputIt> CONCAT(_, op)(X86Width width) { \
    return CONCAT(x86_format::_, op)<OutputIt> { out, width }; \
}

# define FORMAT_MOVZS(op) \
inline CONCAT(x86_format::_, op)<OutputIt> CONCAT(_, op)(X86Width src_width, X86Width dst_width) { \
    return CONCAT(x86_format::_, op)<OutputIt> { out, src_width, dst_width }; \
}

# define FORMAT_J_SET(op) \
inline CONCAT(x86_format::_, op)<OutputIt> CONCAT(_, op)(X86Flag flag) { \
    return CONCAT(x86_format::_, op)<OutputIt> { out, flag }; \
}

# define FORMAT_JMP(op) \
template<typename L> \
inline void CONCAT(_, op)(x86_format::X86Label<L> label) { \
    fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) " {}\n"), label); \
} \
inline void CONCAT(_, op)(X86Reg reg) { \
    fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) " *%{}\n"), reg_as_str(reg, X86Width::Q)); \
} \
template<typename M> \
inline void CONCAT(_, op)(x86_format::X86MemoryAccess<M> access) { \
    fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) " *{}\n"), access.width(X86Width::Q)); \
}

/// Streaming formatter for the subset of x86-64 AT&T assembly emitted by rv2x86.
template<typename OutputIt>
struct X86Formator {
    OutputIt out;

    inline X86Formator(OutputIt _out): out(_out) {}

    /// Emit a local assembly label.
    template<typename L>
    inline void _label(x86_format::X86Label<L> label) {
        fmt::format_to(out, FMT_COMPILE("{}:\n"), label);
    }

    /// Emit a global assembly label and mark it as externally visible.
    template<typename L>
    inline void _global_label(x86_format::X86Label<L> label) {
        fmt::format_to(out, FMT_COMPILE(".global {0}\n{0}:\n"), label);
    }

    FORMAT_INST(mov)
    FORMAT_INST(push)
    FORMAT_INST(pop)
    FORMAT_INST(add)
    FORMAT_INST(sub)
    FORMAT_INST(neg)
    FORMAT_INST(lea)
    FORMAT_INST(inc)
    FORMAT_INST(dec)
    FORMAT_INST(and)
    FORMAT_INST(or)
    FORMAT_INST(xor)
    FORMAT_INST(not)
    FORMAT_INST(shl)
    FORMAT_INST(shr)
    FORMAT_INST(sar)
    FORMAT_INST(mul)
    FORMAT_INST(imul)
    FORMAT_INST(div)
    FORMAT_INST(idiv)
    FORMAT_INST(cmp)
    FORMAT_INST(test)

    FORMAT_MOVZS(movz)
    FORMAT_MOVZS(movs)

    FORMAT_J_SET(j)
    FORMAT_J_SET(set)

    FORMAT_JMP(jmp)

    inline void _ret() {
        fmt::format_to(out, FMT_COMPILE("\tret\n"));
    }

    inline void _cltd() {
        fmt::format_to(out, FMT_COMPILE("\tcltd\n"));
    }

    inline void _align(size_t boundary, uint8_t fill) {
        fmt::format_to(out, FMT_COMPILE(".align {}, {:#x}\n"), boundary, (uint32_t)fill);
    }

    inline x86_format::_data<OutputIt> _data(X86Width width) {
        return x86_format::_data<OutputIt> { out, width };
    }

    inline void _custom(const char *custom) {
        fmt::format_to(out, FMT_COMPILE("{}\n"), custom);
    }
};

# endif // _X86_FORMATOR_H_
