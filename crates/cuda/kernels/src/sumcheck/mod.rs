//! Sumcheck eq-polynomial pyramid FFI.

use crate::cudart::binding::{cudaError_t, cudaStream_t};
use std::ffi::c_void;

unsafe extern "C" {
    /// Build an equality-polynomial pyramid with layer `r` at offset `2^r - 1`.
    ///
    /// # Safety
    /// `eq_challenges` must hold `num_rounds` readable `QuinticExt` values and
    /// `eq_polys` must hold `2^(num_rounds + 1) - 1` exclusively writable values.
    /// Counts and offsets must fit in `u32`. The buffers must be disjoint, aligned
    /// and valid on the stream's device until the launch completes.
    pub unsafe fn build_eq_polynomial_pyramid_cuda(
        num_rounds: u32,
        eq_challenges: *const c_void,
        eq_polys: *mut c_void,
        prepend: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;

    /// Build the pyramid in append order, with layer `split` at the start of `upper`.
    ///
    /// # Safety
    /// The challenge length, device, alignment, lifetime and `u32` offset requirements
    /// of [`build_eq_polynomial_pyramid_cuda`] apply.
    /// For `9 < split <= num_rounds`, `lower` needs `2^split - 1` elements and `upper` needs
    /// `2^(num_rounds + 1) - 2^split`. Both outputs must be exclusively writable,
    /// disjoint from each other and disjoint from the challenges.
    pub unsafe fn build_eq_split_cuda(
        num_rounds: u32,
        eq_challenges: *const c_void,
        lower: *mut c_void,
        split: u32,
        upper: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
}
