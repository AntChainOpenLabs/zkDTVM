//! Execute, prove, and verify RV64 applications.
//!
//! The default build provides portable, allocator-backed Seal verification.
//! Enable the `cpu` or `cuda` feature for local execution and proving.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

use alloc::vec::Vec;

pub use zkdtvm_verifier::{
    OutputHash, Receipt, SealKey, SealMode, VerifiedSeal, Verifier, VerifyError,
};

/// Version of this SDK package.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Ordered input frames consumed by the guest's hint interface.
#[derive(Clone, Debug, Default)]
pub struct Input {
    frames: Vec<Vec<u8>>,
}

impl Input {
    /// Start with no input frames.
    pub const fn new() -> Self {
        Self { frames: Vec::new() }
    }

    /// Use already serialized frames in the supplied order.
    pub fn from_frames(frames: Vec<Vec<u8>>) -> Self {
        Self { frames }
    }

    /// Return the ordered raw frames for a lower-level runtime.
    pub fn into_frames(self) -> Vec<Vec<u8>> {
        self.frames
    }

    /// Append one input frame. A zero-byte frame is distinct from the end of input.
    pub fn write_frame(&mut self, frame: impl Into<Vec<u8>>) -> &mut Self {
        self.frames.push(frame.into());
        self
    }

    /// Append one frame containing a little-endian `u32`.
    pub fn write_u32(&mut self, value: u32) -> &mut Self {
        self.write_frame(value.to_le_bytes())
    }

    /// Append a value using the bincode encoding used by the guest codec.
    #[cfg(feature = "codec")]
    pub fn write<T: serde::Serialize>(&mut self, value: &T) -> Result<&mut Self, ProveError> {
        Ok(self.write_frame(bincode::serialize(value)?))
    }
}

/// Include a guest binary exported by `zkdtvm_build::build_program`.
#[macro_export]
macro_rules! include_elf {
    ($name:literal) => {
        include_bytes!(env!(concat!("ZKDTVM_ELF_", $name)))
    };
}

/// Authenticate a bare Seal and the supplied public bytes against a trusted key.
#[cfg(feature = "std")]
pub fn verify_seal(key: &SealKey, seal: &[u8], public: &[u8]) -> Result<VerifiedSeal, VerifyError> {
    Verifier::new()?.verify_seal(key, seal, Some(public))
}

/// Authenticate the Seal and public bytes in a serialized receipt against a trusted key.
#[cfg(feature = "std")]
pub fn verify_receipt(key: &SealKey, receipt: &[u8]) -> Result<VerifiedSeal, VerifyError> {
    Verifier::new()?.verify_receipt_bytes(key, receipt).map(|(seal, _)| seal)
}

/// Resource and execution errors raised during proof generation.
#[cfg(feature = "std")]
#[derive(Debug, thiserror::Error)]
pub enum ProverError {
    #[error("{0}")]
    Generation(String),
    #[error("CUDA proof worker is unavailable")]
    WorkerUnavailable,
    #[error("CUDA proof worker ended without a result")]
    WorkerStopped,
    #[error("{0}")]
    Resources(&'static str),
}

/// Invalid guest images and interpreter errors.
#[cfg(feature = "cpu")]
#[derive(Debug, thiserror::Error)]
pub enum ExecutionError {
    #[error(transparent)]
    Image(#[from] rv64::ImageError),
    #[error(transparent)]
    Guest(#[from] rv64::RunError),
}

#[cfg(feature = "cuda")]
#[derive(Debug, thiserror::Error)]
#[error("CUDA {phase} failed (code {code}, bytes {bytes:?}): {source}")]
pub struct CudaPhaseError {
    pub phase: &'static str,
    pub code: u32,
    pub bytes: Option<usize>,
    #[source]
    pub source: cuda_backend::device::RuntimeError,
}

#[cfg(feature = "cuda")]
impl CudaPhaseError {
    fn new(phase: &'static str, source: cuda_backend::device::RuntimeError) -> Self {
        Self { phase, code: source.error_number, bytes: source.allocation_bytes, source }
    }
}

#[cfg(feature = "std")]
#[derive(Debug, thiserror::Error)]
pub enum ProveError {
    #[error("invalid proving configuration: {0}")]
    InvalidConfig(String),
    #[error("program preparation failed: {0}")]
    Prepare(String),
    #[cfg(feature = "cpu")]
    #[error("guest execution failed: {0}")]
    Execute(#[from] ExecutionError),
    #[error("proof generation failed: {0}")]
    Prove(#[from] ProverError),
    #[cfg(feature = "cuda")]
    #[error(transparent)]
    Cuda(#[from] CudaPhaseError),
    #[error(transparent)]
    Verify(#[from] VerifyError),
    #[cfg(feature = "codec")]
    #[error("failed to encode an input frame: {0}")]
    Codec(#[from] bincode::Error),
}

#[cfg(feature = "cpu")]
mod config;
#[cfg(feature = "cuda")]
mod gpu;
#[cfg(feature = "cpu")]
mod host;

#[cfg(feature = "cpu")]
pub use config::CpuConfig;
#[cfg(feature = "cuda")]
pub use config::GpuConfig;
#[cfg(feature = "cpu")]
pub use host::{derive_seal_key, execute, execute_with_debug, App, ExecutionReport, Prover};
