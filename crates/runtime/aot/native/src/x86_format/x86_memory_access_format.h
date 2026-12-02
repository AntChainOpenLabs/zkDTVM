# ifndef _X86_MEMORY_ACCESS_FORMAT_H_
# define _X86_MEMORY_ACCESS_FORMAT_H_

# include <cstdint>

# include <fmt/core.h>
# include <fmt/compile.h>

# include "x86_arch_format.h"
# include "x86_label_format.h"

namespace x86_format {
    /// Type-level representation of an x86 AT&T memory operand.
    template<typename M>
    struct X86MemoryAccess {};

    struct _base {};
    struct _base_offset {};
    struct _base_index {};
    struct _base_index_offset {};
    struct _base_index_scale {};
    struct _base_index_scale_offset {};
    template<typename L>
    struct _rip {};

    /// Memory operand paired with the width needed to format register names.
    template<typename M>
    struct X86MemoryAccessWithWidth {
        X86MemoryAccess<M> access;
        X86Width width;
    };

    template <>
    struct X86MemoryAccess<_base_index_scale_offset> {
        X86Reg base;
        X86Reg index;
        uint32_t scale;
        int32_t _offset;
        inline X86MemoryAccess<_base_index_scale_offset> offset(int32_t offset) {
            return X86MemoryAccess<_base_index_scale_offset> { base, index, scale, _offset + offset };
        }
        inline X86MemoryAccessWithWidth<_base_index_scale_offset> width(X86Width width) {
            return X86MemoryAccessWithWidth<_base_index_scale_offset> { *this, width };
        }
    };

    template <>
    struct X86MemoryAccess<_base_index_scale> {
        X86Reg base;
        X86Reg index;
        uint32_t scale;
        inline X86MemoryAccess<_base_index_scale_offset> offset(int32_t offset) {
            return X86MemoryAccess<_base_index_scale_offset> { base, index, scale, offset };
        }
        inline X86MemoryAccessWithWidth<_base_index_scale> width(X86Width width) {
            return X86MemoryAccessWithWidth<_base_index_scale> { *this, width };
        }
    };

    template <>
    struct X86MemoryAccess<_base_index_offset> {
        X86Reg base;
        X86Reg index;
        int32_t _offset;
        inline X86MemoryAccess<_base_index_offset> offset(int32_t offset) {
            return X86MemoryAccess<_base_index_offset> { base, index, _offset + offset };
        }
        inline X86MemoryAccess<_base_index_scale_offset> scale(uint32_t scale) {
            return X86MemoryAccess<_base_index_scale_offset> { base, index, scale, _offset };
        }
        inline X86MemoryAccessWithWidth<_base_index_offset> width(X86Width width) {
            return X86MemoryAccessWithWidth<_base_index_offset> { *this, width };
        }
    };

    template <>
    struct X86MemoryAccess<_base_index> {
        X86Reg base;
        X86Reg index;
        inline X86MemoryAccess<_base_index_offset> offset(int32_t offset) {
            return X86MemoryAccess<_base_index_offset> { base, index, offset };
        }
        inline X86MemoryAccess<_base_index_scale> scale(uint32_t scale) {
            return X86MemoryAccess<_base_index_scale> { base, index, scale };
        }
        inline X86MemoryAccessWithWidth<_base_index> width(X86Width width) {
            return X86MemoryAccessWithWidth<_base_index> { *this, width };
        }
    };

    template <>
    struct X86MemoryAccess<_base_offset> {
        X86Reg base;
        int32_t _offset;
        inline X86MemoryAccess<_base_offset> offset(int32_t offset) {
            return X86MemoryAccess<_base_offset> { base, _offset + offset };
        }
        inline X86MemoryAccess<_base_index_offset> index(X86Reg index) {
            return X86MemoryAccess<_base_index_offset> { base, index, _offset };
        }
        inline X86MemoryAccessWithWidth<_base_offset> width(X86Width width) {
            return X86MemoryAccessWithWidth<_base_offset> { *this, width };
        }
    };

    template <>
    struct X86MemoryAccess<_base> {
        X86Reg base;
        inline X86MemoryAccess<_base_offset> offset(int32_t offset) {
            return X86MemoryAccess<_base_offset> { base, offset };
        }
        inline X86MemoryAccess<_base_index> index(X86Reg index) {
            return X86MemoryAccess<_base_index> { base, index };
        }
        inline X86MemoryAccessWithWidth<_base> width(X86Width width) {
            return X86MemoryAccessWithWidth<_base> { *this, width };
        }
    };

    template<typename L>
    struct X86MemoryAccess<_rip<L>> {
        X86Label<L> label;
        inline X86MemoryAccessWithWidth<_rip<L>> width(X86Width width) {
            return X86MemoryAccessWithWidth<_rip<L>> { *this, width };
        }
    };
}

namespace fmt {
    template<>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_base>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_base> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("(%{})"), reg_as_str(access.access.base, access.width));
        }
    };

    template<>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_base_offset>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_base_offset> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("{:#x}(%{})"), access.access._offset, reg_as_str(access.access.base, access.width));
        }
    };

    template<>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_base_index>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_base_index> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("(%{}, %{})"), reg_as_str(access.access.base, access.width), reg_as_str(access.access.index, access.width));
        }
    };

    template<>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_base_index_offset>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_base_index_offset> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("{:#x}(%{}, %{})"), access.access._offset, reg_as_str(access.access.base, access.width), reg_as_str(access.access.index, access.width));
        }
    };

    template<>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_base_index_scale>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_base_index_scale> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("(%{}, %{}, {})"), reg_as_str(access.access.base, access.width), reg_as_str(access.access.index, access.width), access.access.scale);
        }
    };

    template<>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_base_index_scale_offset>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_base_index_scale_offset> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("{:#x}(%{}, %{}, {})"), access.access._offset, reg_as_str(access.access.base, access.width), reg_as_str(access.access.index, access.width), access.access.scale);
        }
    };

    template<typename L>
    struct formatter<x86_format::X86MemoryAccessWithWidth<x86_format::_rip<L>>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86MemoryAccessWithWidth<x86_format::_rip<L>> &access, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("{}(%{})"), access.access.label, rip_as_str(access.width));
        }
    };
}

/// Start a memory operand from a base register.
static inline x86_format::X86MemoryAccess<x86_format::_base> _base(X86Reg reg) {
    return x86_format::X86MemoryAccess<x86_format::_base> { reg };
}
/// Start a RIP-relative memory operand from a label.
template<typename L>
static inline x86_format::X86MemoryAccess<x86_format::_rip<L>> _rip(x86_format::X86Label<L> label) {
    return x86_format::X86MemoryAccess<x86_format::_rip<L>> { label };
}

# endif // _X86_MEMORY_ACCESS_FORMAT_H_
