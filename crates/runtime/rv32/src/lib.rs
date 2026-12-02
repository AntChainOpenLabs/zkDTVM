//! Decoded RV32 images, instruction semantics, and proof-facing records.

pub mod byte;
mod error;
pub mod execution;
pub mod field_op;
mod image;
mod image_memory;
mod instruction;
mod loader;
pub mod native_record;
mod opcode;
pub mod precompile_layout;
mod register;
pub mod semantics;
mod stepper;
pub mod syscalls;
mod utils;
pub mod witness;

pub use error::RunError;
pub use image::{Image, ImageError};
pub use image_memory::{MemoryImage, MemorySegment};
pub use instruction::{Inst, Operands, ValueSource};
pub use opcode::*;
pub use register::ArchitecturalRegister;
pub use stepper::{CompletedStep, ExecHook, GuestCallResult, Stepper};
pub use utils::*;
