# ifndef _X86_DATA_FORMAT_H_
# define _X86_DATA_FORMAT_H_

# include <cstdint>
# include <cstddef>
# include <string>

# include <lib.h>

# include <fmt/core.h>
# include <fmt/compile.h>
# include <fmt/format.h>

# include "x86_arch_format.h"
# include "x86_label_format.h"

namespace x86_format {
    template<typename OutputIt> 
    struct _data {
        OutputIt out;
        X86Width width;
        template<typename L, typename R>
        inline void label(X86RelativeLabel<L, R> label) {
            fmt::format_to(out, FMT_COMPILE("\t.{} {}\n"), width_as_str(width), label);
        }
    };
}

# endif // _X86_DATA_FORMAT_H_
