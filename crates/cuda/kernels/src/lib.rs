//! CUDA runtime ownership and WHIR PCS kernel bindings.
//!
//! The `cuda` feature enables kernels for the KoalaBear quintic extension.

#[cfg(feature = "cuda")]
pub mod cudart;

/// WHIR PCS GPU operations and their FFI bindings.
#[cfg(feature = "cuda")]
pub mod ops;

#[cfg(feature = "cuda")]
pub mod blake3;
#[cfg(feature = "cuda")]
pub mod blake3_witness;
#[cfg(feature = "cuda")]
pub mod cpu_witness;
#[cfg(feature = "cuda")]
pub mod cuda_sum;
#[cfg(feature = "cuda")]
pub mod jit;
#[cfg(feature = "cuda")]
pub mod keccak_witness;
#[cfg(feature = "cuda")]
pub mod matrix;
#[cfg(feature = "cuda")]
pub mod matrix_utils;
#[cfg(feature = "cuda")]
pub mod ntt_mle;
#[cfg(feature = "cuda")]
pub mod pcs_commit;
#[cfg(feature = "cuda")]
pub mod ram_witness;
#[cfg(feature = "cuda")]
pub mod sumcheck;
#[cfg(all(test, feature = "cuda"))]
pub mod test_field;

// Field type re-export.
pub use prover_core::KoalaBear;
