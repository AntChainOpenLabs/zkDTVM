//! Sumcheck eq-polynomial pyramid FFI.

use crate::cudart::binding::cudaStream_t;
use std::ffi::c_void;

unsafe extern "C" {
    /// Build the equality-polynomial pyramid in one device buffer; implemented by
    /// cuda/sumcheck/eq_poly.cu. # Safety
    /// `eq_challenges` reads `num_rounds` device QuinticExt values. `eq_polys` writes
    /// `2^(num_rounds+1)-1` QuinticExt values, with layer r at offset `2^r-1`.
    /// Counts and offsets must fit u32. The buffers must not overlap.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub unsafe fn build_eq_polynomial_pyramid_cuda(
        num_rounds: u32,
        eq_challenges: *const c_void,
        eq_polys: *mut c_void,
        prepend: bool,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;

}
