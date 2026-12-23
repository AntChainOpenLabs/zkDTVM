use crate::window::ExecutorWindow;

/// Corresponds to `ExecutorExitCode` in `native/include/rv64tox86/executor_entry.h`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutorExitCode {
    SUCCESS = 0,
    EBREAK = 2,
    UNIMP = 3,
    PC_OUT_OF_RANGE = 4,
    INVALID_PC_NEXT = 5,
    INVALID_MEMORY_ADDRESS = 6,
    INVALID_WINDOW_ENTRY = 10,
}

// The symbol identifies the window context layout expected by the generated code.
pub const EXECUTOR_ENTRY_LABEL: &str = "executor_rv64_window_entry";
pub type ExecutorEntryFn = unsafe extern "C" fn(*mut ExecutorWindow) -> ExecutorExitCode;
