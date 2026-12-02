//! Rust FFI for CUDA arithmetic and PCS operations.
//!
//! - `common`: linear combinations, equality evaluations and reductions.
//! - `compact`: lane-packed matrix commitments and openings.
//! - `iopp`: batched leaf queries and shared authentication paths.
//! - `ntt`: extension-column conversion and Reed–Solomon encoding.
//! - `stacking`: stacked matrices and functional opening reductions.
//! - `terminal`: terminal AIR evaluation and reductions.

pub mod common;
pub mod compact;
pub mod iopp;
pub mod ntt;
pub mod stacking;

pub mod terminal;
