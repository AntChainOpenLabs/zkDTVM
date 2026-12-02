# ifndef _X86_ARCH_FORMAT_H_
# define _X86_ARCH_FORMAT_H_

# include <cstdint>
# include <cstddef>

# include "../x86_arch.h"

static const char *x86_regs[][16] = {
    {
        "al", "bl", "cl", "dl", "dil", "sil", "r8b", "r9b",
        "r10b", "r11b", "r12b", "r13b", "r14b", "r15b", "spl", "bpl",
    },
    {
        "ax", "bx", "cx", "dx", "di", "si", "r8w", "r9w",
        "r10w", "r11w", "r12w", "r13w", "r14w", "r15w", "sp", "bp",
    },
    {
        "eax", "ebx", "ecx", "edx", "edi", "esi", "r8d", "r9d",
        "r10d", "r11d", "r12d", "r13d", "r14d", "r15d", "esp", "ebp",
    },
    {
        "rax", "rbx", "rcx", "rdx", "rdi", "rsi", "r8", "r9",
        "r10", "r11", "r12", "r13", "r14", "r15", "rsp", "rbp",
    },
};

static inline const char *reg_as_str(X86Reg reg, X86Width width) {
    return x86_regs[(size_t)width][(size_t)reg];
}

static const char *x86_rip_reg[] = {
    "", "ip", "eip", "rip",
};

static inline const char *rip_as_str(X86Width width) {
    return x86_rip_reg[(size_t)width];
}

static const char *x86_width[] = {
    "byte", "word", "long", "quad"
};

static inline const char *width_as_str(X86Width width) {
    return x86_width[(size_t)width];
}

static inline char width_as_char(X86Width width) {
    return x86_width[(size_t)width][0];
}

static const char *x86_flags[] = {
    "e", "ne", "l", "le", "g", "ge", "b", "be", "a", "ae", "z", "nz",
};

static inline const char *flag_as_str(X86Flag flag) {
    return x86_flags[(size_t)flag];
}

# endif // _X86_ARCH_FORMAT_H_