//! CUDA kernels compiled from trusted AIR programs.

mod analyze;
mod cache;
mod codegen;
mod emit;
mod module;

pub use cache::CubinCache;
pub use codegen::{uses_boolean_basis, uses_paired_basis};
pub use module::*;

use prover_core::KoalaBear as F;
pub type E = p3_field::extension::QuinticTrinomialExtensionField<F>;
