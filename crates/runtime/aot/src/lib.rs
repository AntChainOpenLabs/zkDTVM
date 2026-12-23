#![allow(non_camel_case_types)]

//! Native RV64 window translation, loading, and replay.
//!
//! The matching ABI headers and compiler source live in this crate's `native/` directory. The
//! selected compiler/toolchain binaries are content-fingerprinted by [`AotCacheKey`]; that
//! fingerprint, together with these checked-in `repr(C)` definitions, is the ABI provenance
//! authority.

mod compile;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod dynlib;
#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
#[path = "dynlib_unsupported.rs"]
mod dynlib;
mod executor_entry;
mod normalized;
pub mod runner;
pub mod window;

pub use compile::*;
pub use dynlib::*;
pub use executor_entry::*;

/// Failure at the boundary between an artifact path and a loaded AOT program.
#[derive(Debug, thiserror::Error)]
pub enum LoadProgramError {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[error("expected absolute RV64 artifact path")]
    RelativePath,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[error("native RV64 windows require BMI2 on the x86-64 host")]
    MissingBmi2,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[error("cannot open AOT artifact {path}: {source}")]
    Library {
        path: String,
        #[source]
        source: libloading::Error,
    },
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[error("AOT artifact {path} has no symbol {symbol}: {source}")]
    Symbol {
        path: String,
        symbol: &'static str,
        #[source]
        source: libloading::Error,
    },
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    #[error("AOT dynamic loading requires Linux x86-64: {path}")]
    Unsupported { path: String },
}
