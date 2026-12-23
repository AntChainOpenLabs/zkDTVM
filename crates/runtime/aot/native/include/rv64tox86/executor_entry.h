#pragma once

#include <cstddef>
#include <cstdint>

namespace rv64tox86 {

using GuestWord = uint64_t;

struct ExecutorWindow {
    GuestWord pc;
    uint32_t exit_message;
    GuestWord registers[32];
    GuestWord *memory_offset;
    GuestWord *old_words;
    uint64_t *protection;
    uint32_t *bucket_counts;
    uint32_t *alu_counts;
    uint32_t steps_left;
    uint32_t stop;
};

static_assert(sizeof(ExecutorWindow) == 320 && alignof(ExecutorWindow) == 8);
static_assert(offsetof(ExecutorWindow, exit_message) == sizeof(GuestWord));
static_assert(offsetof(ExecutorWindow, memory_offset) == 272);
static_assert(offsetof(ExecutorWindow, old_words) == 280);
static_assert(offsetof(ExecutorWindow, steps_left) == 312);

enum class ExecutorExitCode : uint32_t {
    SUCCESS = 0,
    EBREAK = 2,
    UNIMP = 3,
    PC_OUT_OF_RANGE = 4,
    INVALID_PC_NEXT = 5,
    INVALID_MEMORY_ADDRESS = 6,
    INVALID_WINDOW_ENTRY = 10,
};

} // namespace rv64tox86
