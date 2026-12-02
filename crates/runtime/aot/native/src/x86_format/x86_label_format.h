# ifndef _X86_LABEL_FORMAT_H_
# define _X86_LABEL_FORMAT_H_

# include <cstdint>

# include <fmt/core.h>
# include <fmt/compile.h>

namespace x86_format {
    /// Type-level label builder used to compose stable assembly symbols.
    template<typename L> struct X86Label {};
    
    template<typename... Labels> struct _labels {};

    /// Label expression rendered as "label - relative" for table offsets.
    template<typename L, typename R> 
    struct X86RelativeLabel {
        X86Label<L> label;
        X86Label<R> relative;
    };

    template<typename L, typename... Labels>
    struct X86Label<_labels<L, Labels...>> {
        X86Label<_labels<Labels...>> labels;
        L label;
        template<typename P>
        inline typename std::enable_if<
            std::is_same_v<P, uint8_t> ||
            std::is_same_v<P, uint16_t> ||
            std::is_same_v<P, uint32_t> ||
            std::is_same_v<P, uint64_t> ||
            std::is_same_v<P, size_t> ||
            std::is_same_v<P, char> ||
            std::is_same_v<P, const char *>
            , X86Label<_labels<P, L, Labels...>>>::type
            chain(P postfix) {
            return X86Label<_labels<P, L, Labels...>> { *this, postfix };
        }
        template<typename R>
        inline X86RelativeLabel<_labels<L, Labels...>, R> relative_to(X86Label<R> relative) {
            return X86RelativeLabel<_labels<L, Labels...>, R> { *this, relative };
        }
    };
}

namespace fmt {
    template<typename L, typename... Labels>
    struct formatter<x86_format::X86Label<x86_format::_labels<L, Labels...>>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86Label<x86_format::_labels<L, Labels...>> &label, FormatorContext &ctx) {
            if constexpr (
                std::is_same_v<L, uint8_t> ||
                std::is_same_v<L, uint16_t> ||
                std::is_same_v<L, uint32_t> ||
                std::is_same_v<L, uint64_t> ||
                std::is_same_v<L, size_t>
            ) {
                if constexpr (sizeof...(Labels) == 0) {
                    return format_to(ctx.out(), FMT_COMPILE("{:x}"), label.label);
                } else {
                    return format_to(ctx.out(), FMT_COMPILE("{}_{:x}"), label.labels, label.label);
                }
            } else {
                if constexpr (sizeof...(Labels) == 0) {
                    return format_to(ctx.out(), FMT_COMPILE("{}"), label.label);
                } else {
                    return format_to(ctx.out(), FMT_COMPILE("{}_{}"), label.labels, label.label);
                }
            }
        }
    };

    template<typename L, typename R>
    struct formatter<x86_format::X86RelativeLabel<L, R>> {
        constexpr auto parse(format_parse_context &ctx) {
            return ctx.begin();
        }
        template<typename FormatorContext>
        auto format(const x86_format::X86RelativeLabel<L, R> &label, FormatorContext &ctx) {
            return format_to(ctx.out(), FMT_COMPILE("{} - {}"), label.label, label.relative);
        }
    };
}

/// Start a composed x86 label with a string prefix.
static inline x86_format::X86Label<x86_format::_labels<const char *>> _prefix(const char *prefix) {
    return x86_format::X86Label<x86_format::_labels<const char *>> { x86_format::X86Label<x86_format::_labels<>> {}, prefix };
}

# endif // _X86_LABEL_FORMAT_H_
