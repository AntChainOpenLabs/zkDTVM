# ifndef _X86_DOUBLE_SRC_INST_FORMAT_H_
# define _X86_DOUBLE_SRC_INST_FORMAT_H_

# include <cstdint>

# include <lib.h>

# include <fmt/core.h>
# include <fmt/compile.h>

# include "x86_arch_format.h"
# include "x86_label_format.h"
# include "x86_memory_access_format.h"

# define GEN_DOUBLE_SRC_INST(op, imm_type) \
template<typename OutputIt, typename Src> \
struct CONCAT(CONCAT(_, op), _src) {}; \
template<typename OutputIt> \
struct  CONCAT(CONCAT(_, op), _src)<OutputIt, imm_type> { \
    OutputIt out; \
    X86Width width; \
    imm_type imm; \
    inline void dst(X86Reg reg) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} ${:#x}, %{}\n"), width_as_char(width), imm, reg_as_str(reg, width)); \
    } \
    template<typename M> \
    inline void dst(X86MemoryAccess<M> access) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} ${:#x}, {}\n"), width_as_char(width), imm, access.width(X86Width::Q)); \
    } \
}; \
template<typename OutputIt> \
struct CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> { \
    OutputIt out; \
    X86Width width; \
    X86Reg reg; \
    inline void dst(X86Reg dst) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} %{}, %{}\n"), width_as_char(width), reg_as_str(reg, width), reg_as_str(dst, width)); \
    } \
    template<typename M> \
    inline void dst(X86MemoryAccess<M> access) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} %{}, {}\n"), width_as_char(width), reg_as_str(reg, width), access.width(X86Width::Q)); \
    } \
}; \
template<typename OutputIt, typename M> \
struct CONCAT(CONCAT(_, op), _src)<OutputIt, X86MemoryAccess<M>> { \
    OutputIt out; \
    X86Width width; \
    X86MemoryAccess<M> access; \
    inline void dst(X86Reg reg) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} {}, %{}\n"), width_as_char(width), access.width(X86Width::Q), reg_as_str(reg, width)); \
    } \
}; \
template<typename OutputIt> \
struct CONCAT(_, op) { \
    OutputIt out; \
    X86Width width; \
    inline CONCAT(_, op)(OutputIt _out, X86Width _width): out(_out), width(_width) {} \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, imm_type> src(imm_type imm) { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, imm_type> { out, width, imm }; \
    } \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> src(X86Reg reg) { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> { out, width, reg }; \
    } \
    template<typename M> \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, X86MemoryAccess<M>> src(X86MemoryAccess<M> access) { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, X86MemoryAccess<M>> { out, width, access }; \
    }  \
};

# define GEN_SHIFT_INST(op) \
template<typename OutputIt, typename Src> \
struct CONCAT(CONCAT(_, op), _src) {}; \
template<typename OutputIt> \
struct  CONCAT(CONCAT(_, op), _src)<OutputIt, uint32_t> { \
    OutputIt out; \
    X86Width width; \
    uint32_t imm; \
    inline void dst(X86Reg reg) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} ${:#x}, %{}\n"), width_as_char(width), imm, reg_as_str(reg, width)); \
    } \
    template<typename M> \
    inline void dst(X86MemoryAccess<M> access) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} ${:#x}, {}\n"), width_as_char(width), imm, access.width(X86Width::Q)); \
    } \
}; \
template<typename OutputIt> \
struct CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> { \
    OutputIt out; \
    X86Width width; \
    inline void dst(X86Reg dst) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} %{}, %{}\n"), width_as_char(width), reg_as_str(X86Reg::RCX, X86Width::B), reg_as_str(dst, width)); \
    } \
    template<typename M> \
    inline void dst(X86MemoryAccess<M> access) { \
        fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{} %{}, {}\n"), width_as_char(width), reg_as_str(X86Reg::RCX, X86Width::B), access.width(X86Width::Q)); \
    } \
}; \
template<typename OutputIt> \
struct CONCAT(_, op) { \
    OutputIt out; \
    X86Width width; \
    inline CONCAT(_, op)(OutputIt _out, X86Width _width): out(_out), width(_width) {} \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, uint32_t> src(uint32_t imm) { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, uint32_t> { out, width, imm }; \
    } \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> src_cl() { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> { out, width }; \
    } \
};

# define GEN_MOVZS_INST(op) \
template<typename OutputIt, typename Src> \
struct CONCAT(CONCAT(_, op), _src) {}; \
template<typename OutputIt> \
struct CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> { \
    OutputIt out; \
    X86Width src_width; \
    X86Width dst_width; \
    X86Reg reg; \
    inline void dst(X86Reg dst) { \
        if ((size_t)src_width >= (size_t)dst_width) { \
            fmt::format_to(out, FMT_COMPILE("\tmov{} %{}, %{}\n"), width_as_char(dst_width), reg_as_str(reg, dst_width), reg_as_str(dst, dst_width)); \
        } else { \
            fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{}{} %{}, %{}\n"), width_as_char(src_width), width_as_char(dst_width), reg_as_str(reg, src_width), reg_as_str(dst, dst_width)); \
        } \
    } \
}; \
template<typename OutputIt, typename M> \
struct CONCAT(CONCAT(_, op), _src)<OutputIt, X86MemoryAccess<M>> { \
    OutputIt out; \
    X86Width src_width; \
    X86Width dst_width; \
    X86MemoryAccess<M> access; \
    inline void dst(X86Reg reg) { \
        if ((size_t)src_width >= (size_t)dst_width) { \
            fmt::format_to(out, FMT_COMPILE("\tmov{} {}, %{}\n"), width_as_char(dst_width), access.width(X86Width::Q), reg_as_str(reg, dst_width)); \
        } else { \
            fmt::format_to(out, FMT_COMPILE("\t" TOSTRING(op) "{}{} {}, %{}\n"), width_as_char(src_width), width_as_char(dst_width), access.width(X86Width::Q), reg_as_str(reg, dst_width)); \
        } \
    } \
}; \
template<typename OutputIt> \
struct CONCAT(_, op) { \
    OutputIt out; \
    X86Width src_width; \
    X86Width dst_width; \
    inline CONCAT(_, op)(OutputIt _out, X86Width _src_width, X86Width _dst_width): out(_out), src_width(_src_width), dst_width(_dst_width) {} \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> src(X86Reg reg) { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, X86Reg> { out, src_width, dst_width, reg }; \
    } \
    template<typename M> \
    inline CONCAT(CONCAT(_, op), _src)<OutputIt, X86MemoryAccess<M>> src(X86MemoryAccess<M> access) { \
        return CONCAT(CONCAT(_, op), _src)<OutputIt, X86MemoryAccess<M>> { out, src_width, dst_width, access }; \
    }  \
};

namespace x86_format {
    GEN_DOUBLE_SRC_INST(mov, uint64_t)
    GEN_DOUBLE_SRC_INST(add, int32_t)
    GEN_DOUBLE_SRC_INST(sub, int32_t)
    GEN_DOUBLE_SRC_INST(and, int32_t)
    GEN_DOUBLE_SRC_INST(or, int32_t)
    GEN_DOUBLE_SRC_INST(xor, int32_t)
    GEN_DOUBLE_SRC_INST(cmp, int32_t)
    GEN_DOUBLE_SRC_INST(test, int32_t)

    GEN_SHIFT_INST(shl)
    GEN_SHIFT_INST(shr)
    GEN_SHIFT_INST(sar)

    GEN_MOVZS_INST(movz)
    GEN_MOVZS_INST(movs)

    template<typename OutputIt, typename M>
    struct _lea_src {
        OutputIt out;
        X86Width width;
        X86MemoryAccess<M> access;
        inline void dst(X86Reg reg) {
            fmt::format_to(out, FMT_COMPILE("\tlea{} {}, %{}\n"), width_as_char(width), access.width(width), reg_as_str(reg, width));
        }
    };
    template<typename OutputIt>
    struct _lea {
        OutputIt out;
        X86Width width;
        inline _lea(OutputIt _out, X86Width _width): out(_out), width(_width) {}
        template<typename M>
        inline _lea_src<OutputIt, M> src(X86MemoryAccess<M> access) {
            return _lea_src<OutputIt, M> { out, width, access };
        } 
    };

}

# endif // _X86_DOUBLE_SRC_INST_FORMAT_H_
