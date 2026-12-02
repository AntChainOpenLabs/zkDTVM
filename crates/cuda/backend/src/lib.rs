//! AirSet-independent CUDA backend for staged zkDTVM proofs.
//!
//! The `cuda` feature enables proving over the KoalaBear quintic extension.
//!
//! The concrete base and challenge aliases are defined in pcs_config;
//! the generic suite challenge is fixed to the degree-five KoalaBear extension
//! used by the PCS and CUDA kernels.

#[cfg(feature = "cuda")]
pub mod device;
#[cfg(feature = "cuda")]
mod eq_basis;
#[cfg(feature = "cuda")]
pub mod gkr;
#[cfg(feature = "cuda")]
pub mod pcs_commit;
#[cfg(feature = "cuda")]
pub mod pcs_config;
#[cfg(feature = "cuda")]
pub mod pcs_open;
#[cfg(feature = "cuda")]
pub mod reduction;
#[cfg(feature = "cuda")]
mod row_eval;
#[cfg(feature = "cuda")]
pub mod staged_backend;
#[cfg(feature = "cuda")]
pub(crate) mod twist;

/// Active challenge extension degree.
pub const EXT_DEGREE: usize = 5;
