//! An end-to-end-prover implementation for the zkDTVM RISC-V zkVM.
//!
//! Hart proves chip-family units, and recursion combines their proofs into a single Seal.

#![allow(clippy::new_without_default)]
#![allow(clippy::collapsible_else_if)]

pub(crate) mod alu;
pub mod application;
mod backend;
pub mod bridge;
mod byte;
pub(crate) mod core;
#[doc(hidden)]
pub mod diagnostics;
mod dictionary;
pub(crate) mod hash;
pub(crate) mod input;
pub(crate) mod memory;
pub(crate) mod numeric;
pub mod packet;
pub(crate) mod packing;
pub mod pipeline;
pub mod proof;
mod reader;
pub(crate) mod static_keys;
mod unit;
pub(crate) mod window;
