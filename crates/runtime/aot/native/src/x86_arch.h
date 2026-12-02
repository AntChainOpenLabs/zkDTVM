# ifndef _X86_ARCH_H_
# define _X86_ARCH_H_

# include <cstdint>
# include <cstddef>

enum class X86Reg: size_t {
    RAX = 0, // caller-saved
    RBX = 1, // callee-saved
    RCX = 2, // caller-saved
    RDX = 3, // caller-saved
    RDI = 4, // caller-saved
    RSI = 5, // caller-saved
    R8 = 6, // caller-saved
    R9 = 7, // caller-saved
    R10 = 8, // caller-saved
    R11 = 9, // caller-saved
    R12 = 10, // callee-saved
    R13 = 11, // callee-saved
    R14 = 12, // callee-saved
    R15 = 13, // callee-saved
    RSP = 14, // callee-saved
    RBP = 15, // callee-saved
};

enum class X86Width: size_t {
    B = 0,
    W = 1,
    L = 2,
    Q = 3,
};

enum class X86Flag: size_t {
    E = 0,
    NE = 1,
    L = 2,
    LE = 3,
    G = 4,
    GE = 5,
    B = 6,
    BE = 7,
    A = 8,
    AE = 9,
    Z = 10,
    NZ = 11,
};

# endif // _X86_ARCH_H_