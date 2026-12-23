#ifndef RV64TOX86_NORMALIZED_H
#define RV64TOX86_NORMALIZED_H

#include <cstdint>
#include <iosfwd>
#include <vector>

#include <program/instruction.h>

namespace rv64tox86 {

/// Half-open low-memory address range used by generated runtime checks.
struct MemoryRange {
    uint64_t lower_bound;
    uint64_t higher_bound;
};

inline bool check_memory_range(const MemoryRange &range) {
    return range.lower_bound % sizeof(uint32_t) == 0 &&
           range.higher_bound % sizeof(uint32_t) == 0 &&
           range.lower_bound < range.higher_bound &&
           range.higher_bound <= 0x100000000LU;
}

/// Executable extent decoded by the Rust ELF loader.
struct Program {
    uint32_t base_pc;
    std::vector<Instruction> instructions;
};

Program read_normalized_program(std::istream &input);

} // namespace rv64tox86

#endif
