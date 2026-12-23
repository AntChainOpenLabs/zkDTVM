//! RV64 execution, guest services and capture.

mod context;
mod io;
mod report;
pub mod rv64;
pub mod syscalls;

pub use ::rv64::{ArchitecturalRegister, Image, Inst, Opcode, Operands, RunError, ValueSource};
pub use context::ExecutionConfig;
pub use report::RunReport;

#[cfg(test)]
mod fp2_runtime;
#[cfg(test)]
mod guest_memory_address_errors;
#[cfg(test)]
mod integer_runtime;
#[cfg(test)]
mod keccak_runtime;
#[cfg(test)]
mod test;
