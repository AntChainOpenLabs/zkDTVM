use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::Opcode;

/// Errors returned by guest execution and replay.
#[derive(Error, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum RunError {
    /// The constrained epoch/clock domain is exhausted before HALT.
    #[error("execution epoch/clock domain exhausted")]
    ExecutionTimeExhausted,

    /// The execution failed with a non-zero exit code.
    #[error("execution failed with exit code {0}")]
    HaltWithNonZeroExitCode(u32),

    #[error("invalid RV64 memory access for opcode {0} and address {1:#x}")]
    InvalidMemoryAccess64(Opcode, u64),

    #[error("misaligned instruction target {0:#010x}")]
    MisalignedInstruction(u64),

    /// The execution failed with an unimplemented syscall.
    #[error("unimplemented syscall {0}")]
    UnsupportedSyscall(u32),

    /// The execution failed with a breakpoint.
    #[error("breakpoint encountered")]
    Breakpoint(),

    /// The execution failed with an exceeded cycle limit.
    #[error("exceeded cycle limit of {0}")]
    ExceededCycleLimit(u64),

    /// The execution failed because syscall arguments were invalid.
    #[error("invalid syscall usage: {0}")]
    InvalidSyscallUsage(u64),

    /// The execution failed with an unimplemented feature.
    #[error("got unimplemented as opcode")]
    Unimplemented(),

    /// A guest output or oracle request exceeds the host's configured resource budget.
    #[error("host I/O budget exceeded")]
    HostIoLimitExceeded,

    #[error("guest oracle: {0}")]
    Oracle(String),

    #[error("RV64 capture storage limit exceeded")]
    CaptureLimit,
}
