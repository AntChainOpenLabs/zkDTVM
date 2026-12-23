//! Decoded RV64IM images, instruction semantics, and proof-facing records.

pub mod byte;
mod error;
pub mod execution;
pub mod field_op;
mod image;
mod instruction;
mod loader;
pub mod native_record;
mod opcode;
pub mod precompile_layout;
mod register;
pub mod semantics;
pub mod syscalls;
pub mod witness;

pub use error::RunError;
pub use image::{Image, ImageError};
pub use instruction::{Inst, Operands, ValueSource};
pub use opcode::*;
pub use register::ArchitecturalRegister;
