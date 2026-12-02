//! Pure, inspectable zkDTVM protocol semantics.
//!
//! This crate intentionally contains no proof objects, PCS data, traces, keys,
//! scheduler state, or resource policy.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bus;
pub mod chip;
#[cfg(feature = "p3")]
pub mod interaction;
#[cfg(feature = "p3")]
pub mod k1_comb;
pub mod pins;
pub mod revision;
pub mod sha256;

#[cfg(feature = "p3")]
pub use interaction::*;
pub use pins::*;
