#pragma once

#include <cstddef>
#include <cstdint>

namespace rv2x86 {

struct ExecutorWindow {
    uint32_t pc;
    uint32_t exit_message;
    uint32_t registers[32];
    uint32_t *memory_offset;
    uint32_t *old_words;
    uint64_t *protection;
    uint32_t *bucket_counts;
    uint32_t *alu_counts;
    uint32_t steps_left;
    uint32_t stop;
};

static_assert(sizeof(ExecutorWindow) == 184 && alignof(ExecutorWindow) == 8);
static_assert(offsetof(ExecutorWindow, exit_message) == 4);
static_assert(offsetof(ExecutorWindow, memory_offset) == 136);
static_assert(offsetof(ExecutorWindow, old_words) == 144);
static_assert(offsetof(ExecutorWindow, steps_left) == 176);

enum class ExecutorExitCode : uint32_t {
    SUCCESS = 0,
    EBREAK = 2,
    UNIMP = 3,
    PC_OUT_OF_RANGE = 4,
    INVALID_PC_NEXT = 5,
    INVALID_MEMORY_ADDRESS = 6,
    INVALID_WINDOW_ENTRY = 10,
};

} // namespace rv2x86
