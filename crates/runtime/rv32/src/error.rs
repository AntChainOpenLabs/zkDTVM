use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::Opcode;

/// Errors that tracked and fast RV32 execution can return.
#[derive(Error, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub enum RunError {
    /// The constrained epoch/clock domain is exhausted before HALT.
    #[error("execution epoch/clock domain exhausted")]
    ExecutionTimeExhausted,
    /// The execution failed with a non-zero exit code.
    #[error("execution failed with exit code {0}")]
    HaltWithNonZeroExitCode(u32),

    /// The execution failed with an invalid memory access.
    #[error("invalid memory access for opcode {0} and address {1}")]
    InvalidMemoryAccess(Opcode, u32),

    #[error("misaligned instruction target {0:#010x}")]
    MisalignedInstruction(u32),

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
}
