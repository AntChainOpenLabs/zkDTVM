//! BLAKE3 compression and authenticated sources for the recursive verifier.
//!
//! Each active compression row identifies a BLAKE3 invocation and its schedule position.
//! Chunk and tree rows supply the counter, flags, and message block.
//! The compression rows constrain the G rounds over 32-bit little-endian words.
//! Byte and split lookups bind XOR and rotations to their word decompositions.
//! Fixed tables supply the IV and permutation schedule.

#![forbid(unsafe_code)]

pub mod blake3;
pub mod byte;
pub mod canonical;
mod constants;
pub mod sampler;
pub mod transcript;

pub use constants::{G_INDICES, IV};
