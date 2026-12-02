# ifndef _X86_SINGLE_SRC_INST_FORMAT_H_
# define _X86_SINGLE_SRC_INST_FORMAT_H_

# include <cstdint>

# include <lib.h>

# include <fmt/core.h>
# include <fmt/compile.h>

# include "x86_arch_format.h"
# include "x86_label_format.h"
# include "x86_memory_access_format.h"

# define GEN_SINGLE_DST_INST(op) \
template<typename OutputIt> \
struct CONCAT(_, op) { \
    OutputIt out; \
    X86Width width; \
    inline CONCAT(_, op)(OutputIt _out, X86Width _width): out(_out), width(_width) {} \
    inline void dst(X86Reg reg) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} %{}\n"), width_as_char(width), reg_as_str(reg, width)); \
    } \
    template<typename M> \
    inline void dst(X86MemoryAccess<M> access) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} {}\n"), width_as_char(width), access.width(X86Width::Q)); \
    }  \
};

# define GEN_SINGLE_SRC_INST(op) \
template<typename OutputIt> \
struct CONCAT(_, op) { \
    OutputIt out; \
    X86Width width; \
    inline CONCAT(_, op)(OutputIt _out, X86Width _width): out(_out), width(_width) {} \
    inline void src(X86Reg reg) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} %{}\n"), width_as_char(width), reg_as_str(reg, width)); \
    } \
    template<typename M> \
    inline void src(X86MemoryAccess<M> access) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} {}\n"), width_as_char(width), access.width(X86Width::Q)); \
    }  \
};

namespace x86_format {
    GEN_SINGLE_DST_INST(inc)
    GEN_SINGLE_DST_INST(dec)
    GEN_SINGLE_DST_INST(neg)
    GEN_SINGLE_DST_INST(not)
    GEN_SINGLE_DST_INST(pop)
    GEN_SINGLE_SRC_INST(mul)
    GEN_SINGLE_SRC_INST(imul)
    GEN_SINGLE_SRC_INST(div)
    GEN_SINGLE_SRC_INST(idiv)

    template<typename OutputIt>
    struct _push {
        OutputIt out;
        X86Width width;
        inline void src(int32_t imm) {
            fmt::format_to(out, FMT_COMPILE("\tpush{} ${:#x}\n"), width_as_char(width), imm);
        }
        inline void src(X86Reg reg) {
            fmt::format_to(out, FMT_COMPILE("\tpush{} %{}\n"), width_as_char(width), reg_as_str(reg, width));
        }
        template<typename M>
        inline void src(X86MemoryAccess<M> access) {
            fmt::format_to(out, FMT_COMPILE("\tpush{} {}\n"), width_as_char(width), access.width(X86Width::Q));
        }
    };

    template<typename OutputIt>
    struct _j {
        OutputIt out;
        X86Flag flag;
        template<typename L>
        inline void dst(X86Label<L> label) {
            fmt::format_to(out, FMT_COMPILE("\tj{} {}\n"), flag_as_str(flag), label);
        }
    };

    template<typename OutputIt>
    struct _set {
        OutputIt out;
        X86Flag flag;
        inline void dst(X86Reg reg) {
            fmt::format_to(out, FMT_COMPILE("\tset{} %{}\n"), flag_as_str(flag), reg_as_str(reg, X86Width::B));
        }
    };
}

# endif // _X86_SINGLE_SRC_INST_FORMAT_H_